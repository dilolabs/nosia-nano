#pragma once
#include "prefill.cuh"

namespace prefill_qk {
// A lane consumes four pairs of BF16 values from each group of 32 columns.
// Transpose the 4x4 words once per projection so both MMAs can use a single
// vector load. The cache and the order of the dot product stay unchanged.
__global__ void pack(const BF *query, const BF *kv, BF *queries, BF *keys, int rows, int end) {
    int vec = blockIdx.x * 2 + threadIdx.x / 128;
    if (vec >= rows * 16 + end)
        return;
    int i = threadIdx.x % 128;
    int dst = (i & ~15) + (i % 4) * 4 + i / 4 % 4;
    bool q = vec < rows * 16;
    const BF *src = q ? query + vec * 256 : kv + (vec - rows * 16) * 512;
    BF *out = q ? queries + vec * 256 : keys + (vec - rows * 16) * 256;
    memcpy(out + 2 * dst, src + 2 * i, sizeof(unsigned));
}

// Neighboring queries often reuse keys at similar ranks in their sorted
// selections. Visit a band of queries at each rank without permuting the dots.
template <int Band = 1, bool PairHeads = false>
__global__ void packed_score(const uint4 *__restrict__ queries, const uint4 *__restrict__ keys,
                             const int *__restrict__ selected, float *__restrict__ scores) {
    static_assert(ATTN_TILE % Band == 0);
    constexpr int stripes = WINDOW / 32;
    int block = blockIdx.x + blockIdx.y * stripes;
    int row = block % Band + block / (Band * stripes) * Band;
    int t = threadIdx.x, head = t % 32 / 4, lane = t % 4;
    int j = (block / Band % stripes * 4 + t / 32) * 8;
    queries += (row * 16 + head) * 32 + lane;
    keys += selected[row * WINDOW + j + head] * 32 + lane;
    float v[4] = {};
#pragma unroll
    for (int k = 0; k < 32; k += 4) {
        uint4 a = queries[k], b = queries[k + 8 * 32], c = keys[k];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                     : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(c.x), "r"(c.y));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                     : "r"(a.z), "r"(b.z), "r"(a.w), "r"(b.w), "r"(c.z), "r"(c.w));
    }
    if constexpr (PairHeads) {
        // The lane owns two adjacent keys for heads h and h + 8. Keep the
        // four scores together for the two independent softmax reductions.
        static_assert((offsetof(Prompt, rows) + offsetof(Rows<CHUNK>, q)) % 16 == 0);
        int first = head * (2 * WINDOW) + j * 2;
        auto *dst = scores + row * (16 * WINDOW) + first + lane * 4;
        float4 pair = make_float4(v[0] * .0625f, v[1] * .0625f, v[2] * .0625f, v[3] * .0625f);
        memcpy(__builtin_assume_aligned(dst, 16), &pair, sizeof(pair));
    } else {
        scores += (row * 16 + head) * WINDOW + j + 2 * lane;
        *reinterpret_cast<float2 *>(scores) = make_float2(v[0] * .0625f, v[1] * .0625f);
        *reinterpret_cast<float2 *>(scores + 8 * WINDOW) = make_float2(v[2] * .0625f, v[3] * .0625f);
    }
}

// One warp computes eight groups of eight keys at stride 256. Reuse each
// query fragment across all eight groups without changing the order of K.
__device__ __forceinline__ void window_scores(const uint4 *queries, const uint4 *keys,
                                              const int *selected, int lane, float4 *v) {
    int index[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        index[j] = selected[256 * j] * 32 + lane;
#pragma unroll 1
    for (int k = 0; k < 32; k += 4) {
        uint4 a = queries[k], b = queries[k + 8 * 32];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint4 c = keys[index[j] + k];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(v[j].x), "+f"(v[j].y), "+f"(v[j].z), "+f"(v[j].w)
                         : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(c.x), "r"(c.y));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(v[j].x), "+f"(v[j].y), "+f"(v[j].z), "+f"(v[j].w)
                         : "r"(a.z), "r"(b.z), "r"(a.w), "r"(b.w), "r"(c.z), "r"(c.w));
        }
    }
}

template <bool Max> __device__ __forceinline__ float4 combine(float4 a, float4 b) {
    if constexpr (Max)
        return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w));
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

// Each group stores 32 lane results with padding for the transposed reads.
constexpr int group_stride = 36;

template <bool Max>
__device__ __forceinline__ void reduce_window(const float4 *partial, float2 *out) {
    __syncthreads();
    int warp = threadIdx.x / 32, t = threadIdx.x % 32;
    if (warp < 8) {
        // One warp per head pair. Reproduce the original 32-column tree:
        // distances 16 and 8 across groups, 4 and 2 across lanes, then 1.
        const auto *p = partial + (t / 4) * 4 * group_stride + warp * 4 + t % 4;
        auto v = combine<Max>(combine<Max>(p[0], p[2 * group_stride]),
                              combine<Max>(p[group_stride], p[3 * group_stride]));
        auto merge = [](float x, float y) { return Max ? fmaxf(x, y) : x + y; };
#pragma unroll
        for (int d = 2; d; d /= 2) {
            v.x = merge(v.x, __shfl_xor_sync(0xffffffff, v.x, d));
            v.y = merge(v.y, __shfl_xor_sync(0xffffffff, v.y, d));
            v.z = merge(v.z, __shfl_xor_sync(0xffffffff, v.z, d));
            v.w = merge(v.w, __shfl_xor_sync(0xffffffff, v.w, d));
        }
        float x = merge(v.x, v.y), y = merge(v.z, v.w);
        // Each of the eight partial results now occupies four lanes.
#pragma unroll
        for (int d = 16; d >= 4; d /= 2) {
            x = merge(x, __shfl_xor_sync(0xffffffff, x, d));
            y = merge(y, __shfl_xor_sync(0xffffffff, y, d));
        }
        if (!t)
            out[warp] = make_float2(x, y);
    }
    __syncthreads();
}

// One CTA owns a complete sparse query. Its 16 warps each cover two of
// the 32 groups within every 256-key interval. Keep all 64 scores per
// thread in registers through softmax. Only the test reads back scores.
template <bool SaveScores>
__global__ void __launch_bounds__(512) probabilities(const uint4 *__restrict__ q,
                                                     const uint4 *__restrict__ k,
                                                     const int *__restrict__ ids,
                                                     float *__restrict__ scores, BF *__restrict__ p) {
    static_assert(WINDOW == 2048);
    static_assert((offsetof(Prompt, rows) + offsetof(Rows<CHUNK>, intermediate)) % 16 == 0);
    __shared__ float4 partial[32 * group_stride];
    __shared__ float2 peaks[8], totals[8];
    int row = blockIdx.x, t = threadIdx.x, warp = t / 32, h = t % 32 / 4, lane = t % 4;
    q += (row * 16 + h) * 32 + lane;
    ids += row * WINDOW + h;
    float4 v[2][8] = {};
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        int group = warp + g * 16;
        window_scores(q, k, ids + 8 * group, lane, v[g]);
        float4 peak = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            auto &a = v[g][j];
            a = make_float4(a.x * .0625f, a.y * .0625f, a.z * .0625f, a.w * .0625f);
            if constexpr (SaveScores) {
                auto *dst = scores + row * 32768 + h * 4096 + group * 16 + lane * 4 + j * 512;
                memcpy(__builtin_assume_aligned(dst, 16), &a, sizeof(a));
            }
            peak = combine<true>(peak, a);
        }
        partial[group * group_stride + t % 32] = peak;
    }
    reduce_window<true>(partial, peaks);
    float2 high = peaks[h];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        float4 sum = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            auto &a = v[g][j];
            a = make_float4(expf(a.x - high.x), expf(a.y - high.x), expf(a.z - high.y),
                            expf(a.w - high.y));
            sum = combine<false>(sum, a);
        }
        partial[(warp + g * 16) * group_stride + t % 32] = sum;
    }
    reduce_window<false>(partial, totals);
    float x = 1.f / totals[h].x, y = 1.f / totals[h].y;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        // Two consecutive groups supply the two halves of one PV fragment.
        int group = warp + g * 16;
        BF *dst = p + row * 32768 + (group / 2) * 256 + h * 32 + lane * 8 + 4 * (group % 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 a = v[g][j];
            alignas(8) BF values[4] = {BF(a.x * x), BF(a.y * x), BF(a.z * y), BF(a.w * y)};
            memcpy(__builtin_assume_aligned(dst + 4096 * j, 8), values, sizeof(values));
        }
    }
}

// The projection buffer alone holds 64K keys. Cold double-buffered passes
// can also use the inactive expert buffer for a larger history.
constexpr int key_limit = 65536;
// A pass shorter than a window must have enough rows to pay for packing the history.
constexpr bool pack_history(int rows, int end) {
    return cold_pass(rows) && (rows >= WINDOW || end / 64 <= rows);
}
constexpr bool use_packed(bool pipeline, int rows, int end, bool cold_pair = false,
                          bool double_buffer = false) {
    return pipeline && pack_history(rows, end) && end >= CHUNK &&
           end <= (double_buffer ? CONTEXT : key_limit);
}

// Each warp covers all 16 heads and 8 selected keys. Four warps reuse one tile.
// Preserve the original order of the 16 BF16 matrix products per score.
__global__ void score(const BF *__restrict__ q, const BF *__restrict__ kv,
                      const int *__restrict__ selected, float *__restrict__ scores) {
    constexpr int stride = 132;
    int row = blockIdx.y, t = threadIdx.x, lane = t % 32, h = lane / 4, sub = lane % 4;
    int start = (blockIdx.x * 4 + t / 32) * 8;
    const unsigned *query = reinterpret_cast<const unsigned *>(q + row * 4096);
    // The extra four words distribute 8 groups of 4 lanes over 32 banks.
    __shared__ __align__(16) unsigned tile[16 * stride];
#pragma unroll
    for (int i = t; i < 16 * 32; i += 128) {
        uint4 v;
        memcpy(&v, __builtin_assume_aligned(query + 4 * i, 16), 16);
        memcpy(__builtin_assume_aligned(tile + i / 32 * stride + 4 * (i % 32), 16), &v, 16);
    }
    __syncthreads();
    query = tile + h * stride + sub;
    int id = selected[row * WINDOW + start + h];
    auto *key = reinterpret_cast<const unsigned *>(kv + id * 512) + sub;
    float v[4] = {};
#pragma unroll 2
    for (int i = 0; i < 128; i += 8) {
        unsigned a0 = query[i], a1 = query[i + 8 * stride], a2 = query[i + 4],
                 a3 = query[i + 8 * stride + 4];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(key[i]), "r"(key[i + 4]));
    }
    scores += (row * 16 + h) * WINDOW + start + 2 * sub;
    *reinterpret_cast<float2 *>(scores) = make_float2(v[0] * .0625f, v[1] * .0625f);
    *reinterpret_cast<float2 *>(scores + 8 * WINDOW) = make_float2(v[2] * .0625f, v[3] * .0625f);
}
} // namespace prefill_qk
