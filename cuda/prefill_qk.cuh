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

// The projection buffer alone holds 64K keys. Cold double-buffered passes
// can also use the inactive expert buffer for a larger history.
constexpr int key_limit = 65536;
constexpr bool use_packed(bool pipeline, int rows, int end, bool cold_pair = false,
                          bool double_buffer = false) {
    return pipeline && cold_pass(rows, cold_pair) && end >= CHUNK &&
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
