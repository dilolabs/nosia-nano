#pragma once
#include <mma.h>
#include "prefill.cuh"
#include "prefill_pv.cuh"
#include "prefill_qk.cuh"

// Each warp multiplies 16 query heads by 8 selected keys. The key index is
// common to all heads. The score matrix is stored as [row, head, key].
__global__ void sparse_qk(const BF *q, const BF *kv, const int *selected, float *scores) {
    int row = blockIdx.y, tid = threadIdx.x, lane = tid % 32;
    int h = lane / 4, d = (lane % 4) * 2;
    int j = blockIdx.x * 32 + tid / 32 * 8;
    int s = selected[row * WINDOW + j + h];
    auto *a = reinterpret_cast<const unsigned *>(q + row * 4096 + h * 256 + d);
    auto *b = reinterpret_cast<const unsigned *>(kv + s * 512 + d);
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
    for (int i = 0; i < 128; i += 8)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                     : "r"(a[i]), "r"(a[i + 1024]), "r"(a[i + 4]), "r"(a[i + 1028]), "r"(b[i]),
                       "r"(b[i + 4]));
    scores += (row * 16 + h) * WINDOW + j + d;
    *reinterpret_cast<float2 *>(scores) = make_float2(c0 * .0625f, c1 * .0625f);
    *reinterpret_cast<float2 *>(scores + 8 * WINDOW) = make_float2(c2 * .0625f, c3 * .0625f);
}

__global__ void sparse_pv(const BF *p, const BF *kv, const int *selected, float *out) {
    using namespace nvcuda;
    constexpr int width = 64;
    __shared__ __align__(32) BF v[16][width + 16];
    int row = blockIdx.y, t = threadIdx.x;
    int d = blockIdx.x * width, warp = t / 32;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, BF, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, BF, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.f);
    p += row * WINDOW * 16;
    selected += row * WINDOW;
#pragma unroll 4
    for (int k = 0; k < WINDOW; k += 16) {
        int src = selected[k + t / 8];
        auto val = *reinterpret_cast<const int4 *>(kv + src * 512 + 256 + d + t % 8 * 8);
        wmma::load_matrix_sync(a, p + k, WINDOW);
        __syncthreads();
        *reinterpret_cast<int4 *>(&v[t / 8][t % 8 * 8]) = val;
        __syncthreads();
        wmma::load_matrix_sync(b, &v[0][warp * 16], width + 16);
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(out + row * 4096 + d + warp * 16, c, 256, wmma::mem_row_major);
}

// A half-warp owns the even and odd lanes of one original 32-lane reduction.
// XOR 8..1 reproduces distances 16..2. Combine neighbors last (distance 1).
// Max and sum have separate scratch so each needs only one barrier.
template <bool Max> __device__ float window_reduce(float x, float y) {
    __shared__ float partial[8];
    auto combine = [](float a, float b) { return Max ? fmaxf(a, b) : a + b; };
    int t = threadIdx.x;
#pragma unroll
    for (int d = 8; d; d >>= 1) {
        x = combine(x, __shfl_xor_sync(0xffffffff, x, d));
        y = combine(y, __shfl_xor_sync(0xffffffff, y, d));
    }
    x = combine(x, y);
    if (!(t % 16))
        partial[t / 16] = x;
    __syncthreads();
    x = partial[t % 8];
#pragma unroll
    for (int d = 4; d; d >>= 1)
        x = combine(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
}

// For each group of 16 keys, store the four BF16 pairs of a PV lane
// consecutively: (h, h + 8) at k, then (h, h + 8) at k + 8.
__device__ inline unsigned projection_pair(unsigned vec, unsigned t) {
    unsigned first = (vec & ~15u) * WINDOW + (t & 3) * 8 + (t & 4) + (vec & 8) / 4;
    return first + ((vec & 7) * 32 + (t / 8) * 256);
}

// Each selected window is full and causal. Process neighboring scores in
// pairs, preserving the eight FP32 additions at stride 256 in each lane.
template <bool Projection>
__global__ void sparse_softmax(const float *__restrict__ scores, BF *__restrict__ p) {
    static_assert(WINDOW == 2048);
    static_assert(offsetof(Prompt, scores) % 8 == 0 && offsetof(Prompt, probabilities) % 4 == 0);
    static_assert((offsetof(Prompt, rows) + offsetof(Rows<CHUNK>, q)) % 8 == 0);
    static_assert((offsetof(Prompt, rows) + offsetof(Rows<CHUNK>, intermediate)) % 4 == 0);
    int index = blockIdx.x * WINDOW + threadIdx.x * 2;
    unsigned first = projection_pair(blockIdx.x, threadIdx.x);
    float2 v[8];
    float x = -INFINITY, y = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        auto *src = scores + index + j * 256;
        memcpy(&v[j], __builtin_assume_aligned(src, 8), sizeof(float2));
        x = fmaxf(x, v[j].x);
        y = fmaxf(y, v[j].y);
    }
    float high = window_reduce<true>(x, y);
    x = y = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j].x = expf(v[j].x - high);
        v[j].y = expf(v[j].y - high);
        x += v[j].x;
        y += v[j].y;
    }
    float inv = 1.f / window_reduce<false>(x, y);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        auto *dst = p + index + j * 256;
        if constexpr (Projection)
            dst = p + first + j * 4096;
        alignas(4) BF values[2] = {BF(v[j].x * inv), BF(v[j].y * inv)};
        memcpy(__builtin_assume_aligned(dst, 4), values, sizeof(values));
    }
}

// Reduce heads h and h + 8 in parallel, using the same two barriers and
// addition order as window_reduce. Each float2 in shared memory holds one
// partial result per head.
template <bool Max> __device__ __forceinline__ float2 reduce_heads(float4 v) {
    __shared__ float2 partial[8];
    auto combine = [](float a, float b) { return Max ? fmaxf(a, b) : a + b; };
    int t = threadIdx.x;
#pragma unroll
    for (int d = 8; d; d >>= 1) {
        v.x = combine(v.x, __shfl_xor_sync(0xffffffff, v.x, d));
        v.y = combine(v.y, __shfl_xor_sync(0xffffffff, v.y, d));
        v.z = combine(v.z, __shfl_xor_sync(0xffffffff, v.z, d));
        v.w = combine(v.w, __shfl_xor_sync(0xffffffff, v.w, d));
    }
    if (!(t % 16))
        partial[t / 16] = make_float2(combine(v.x, v.y), combine(v.z, v.w));
    __syncthreads();
    float2 s = partial[t % 8];
#pragma unroll
    for (int d = 4; d; d >>= 1) {
        s.x = combine(s.x, __shfl_xor_sync(0xffffffff, s.x, d));
        s.y = combine(s.y, __shfl_xor_sync(0xffffffff, s.y, d));
    }
    return s;
}

// packed_score writes a float4 per key pair. One block normalizes the
// two heads and writes both pairs directly into the PV fragment.
__global__ void paired_softmax(const float *__restrict__ scores, BF *__restrict__ p) {
    static_assert(WINDOW == 2048);
    static_assert((offsetof(Prompt, rows) + offsetof(Rows<CHUNK>, q)) % 16 == 0);
    static_assert((offsetof(Prompt, rows) + offsetof(Rows<CHUNK>, intermediate)) % 16 == 0);
    unsigned row = blockIdx.x / 8, h = blockIdx.x % 8, t = threadIdx.x;
    scores += row * (16 * WINDOW) + (h * (2 * WINDOW) + t * 4);
    // Same fragment as projection_pair, writing both heads at once.
    p += row * (16 * WINDOW) + (t / 8) * 256 + h * 32 + (t % 4) * 8 + (t & 4);
    float4 v[8];
    float4 peak = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        memcpy(&v[j], __builtin_assume_aligned(scores + j * 512, 16), sizeof(float4));
        peak.x = fmaxf(peak.x, v[j].x);
        peak.y = fmaxf(peak.y, v[j].y);
        peak.z = fmaxf(peak.z, v[j].z);
        peak.w = fmaxf(peak.w, v[j].w);
    }
    float2 high = reduce_heads<true>(peak);
    float4 sum = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j].x = expf(v[j].x - high.x);
        v[j].y = expf(v[j].y - high.x);
        v[j].z = expf(v[j].z - high.y);
        v[j].w = expf(v[j].w - high.y);
        sum.x += v[j].x;
        sum.y += v[j].y;
        sum.z += v[j].z;
        sum.w += v[j].w;
    }
    float2 total = reduce_heads<false>(sum);
    float x = 1.f / total.x, y = 1.f / total.y;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        alignas(8) BF values[4] = {BF(v[j].x * x), BF(v[j].y * x), BF(v[j].z * y), BF(v[j].w * y)};
        memcpy(__builtin_assume_aligned(p + j * 4096, 8), values, sizeof(values));
    }
}

constexpr bool stage_queries(bool enabled, int end) {
    return enabled && end > WINDOW && end <= 4096;
}

// A resumed prompt packs its whole key and value history once per layer and
// pass, about 12 ns a key. The fused kernels save over 3 us a query, so they
// pay off from about one query per 300 keys. Stay well clear of that.
constexpr bool warm_projection(int rows, int end) {
    return CHUNK > PAIR_ROWS && rows >= 256 && end >= PAIR_ROWS && end <= CONTEXT &&
           end / 64 <= rows;
}

// Projection packs NVFP4 rows, Exact native MXFP8 rows.
enum class AttentionOutput { Rows, Projection, Exact };

// Return the packed projection input when available. Otherwise the caller
// consumes the BF16 rows in Prompt::input, including on all fallback paths.
inline Nvfp4 fast_attend(Gemm &g, const BF *kv, const int *selected, bool double_buffer = false,
                         bool pipeline = false, int position = 0, int offset = 0,
                         AttentionOutput output = AttentionOutput::Rows) {
    if (g.status != CUBLAS_STATUS_SUCCESS)
        return {};
    auto *p = g.p;
    const BF *query = p->result + offset * 4096;
    int end = position + offset + g.n;
    bool staged = stage_queries(pipeline, end);
    bool packed = prefill_qk::use_packed(pipeline, g.n + offset, end, g.cold_pair, double_buffer);
    const bool warm = pipeline && double_buffer && output != AttentionOutput::Rows &&
                      warm_projection(g.n, end);
    bool cold = warm || (pipeline && double_buffer && prefill_qk::pack_history(g.n + offset, end));
    // The first dense window has finished using the scratch beyond Q.
    // The two remaining bands hold packed queries and the key history.
    static_assert(2 * CHUNK * 4096 + prefill_qk::key_limit * 256 <=
                  std::extent_v<decltype(Prompt::result)>);
    auto *queries = p->result + CHUNK * 4096;
    auto *keys = queries + CHUNK * 4096;
    constexpr int large = 128;
    // On GB10, four groups of 48 blocks cover one full tile. Keep the
    // original tile and score paths for partial projections and BF16 output.
    constexpr int width = 192;
    bool full = warm || (cold && output != AttentionOutput::Rows && end >= PAIR_ROWS &&
                         end <= CONTEXT && g.n % large == 0);
    packed = packed || full;
    // Below 64K the key history lives in result, leaving room before V.
    int capacity = full && end > prefill_qk::key_limit ? width : large;
    int probability_rows = capacity * 16 * WINDOW;
    BF *values = nullptr;
    if constexpr (CHUNK > PAIR_ROWS) {
        // W1 scratch holds the largest probability tile, then independent
        // key and value histories. The first sparse suffix also packs V.
        static_assert(width * 16 * WINDOW <= large * 16 * WINDOW + CONTEXT * 256);
        static_assert(CHUNK == PAIR_ROWS || width * 16 * WINDOW + 2 * CONTEXT * 256 <=
                      std::extent_v<decltype(Rows<CHUNK>::intermediate)>);
        static_assert((offsetof(Prompt, rows) + offsetof(Rows<CHUNK>, intermediate)) % 16 == 0);
        if (packed && end > prefill_qk::key_limit)
            keys = p->rows.intermediate + probability_rows;
        if (cold && end <= CONTEXT)
            values = p->rows.intermediate + probability_rows + CONTEXT * 256;
    }
    if (packed)
        prefill_qk::pack<<<(g.n * 16 + end + 1) / 2, 256>>>(query, kv, queries, keys, g.n, end);
    if (values)
        prefill_qk::pack<<<(end + 1) / 2, 256>>>(nullptr, kv + 256, nullptr, values, 0, end);
    // Q lives in result. The old FP32 queries and W1 scratch can hold an
    // entire 128-row tile, including on the first sparse suffix.
    static_assert(large * 16 * WINDOW <= std::extent_v<decltype(Rows<CHUNK>::q)>);
    static_assert(large * 16 * WINDOW <= std::extent_v<decltype(Rows<CHUNK>::intermediate)>);
    Nvfp4 low{};
    const bool exact = output == AttentionOutput::Exact;
    if (values && output != AttentionOutput::Rows)
        low = exact ? mx8::layout(p->low, g.n + offset, 4096)
                    : fp4_layout(p->low, g.n + offset, 4096);
    bool expand = low.values || (packed && double_buffer && end >= 20480);
    int tile = full ? width : expand ? large : ATTN_TILE;
    auto *scores = expand ? p->rows.q : p->scores;
    auto *probabilities = expand ? p->rows.intermediate : p->probabilities;
    for (int i = 0; i < g.n; i += tile) {
        int count = std::min(g.n - i, tile);
        bool paired = low.values && packed && count % ATTN_TILE == 0;
        bool fused = full || (paired && count == large);
        if (packed) {
            auto *q = reinterpret_cast<const uint4 *>(queries + i * 4096);
            auto *k = reinterpret_cast<const uint4 *>(keys);
            dim3 grid(WINDOW / 32, count);
            bool narrow = end > 20480 && end <= prefill_qk::key_limit;
            if (fused)
                prefill_qk::probabilities<false><<<count, 512>>>(q, k, selected + i * WINDOW, nullptr,
                                                                probabilities);
            else if (paired) {
                auto score = narrow ? prefill_qk::packed_score<16, true>
                                    : prefill_qk::packed_score<64, true>;
                score<<<grid, 128>>>(q, k, selected + i * WINDOW, scores);
            } else if (!cold || count % ATTN_TILE)
                prefill_qk::packed_score<<<grid, 128>>>(q, k, selected + i * WINDOW, scores);
            else if (narrow)
                prefill_qk::packed_score<16><<<grid, 128>>>(q, k, selected + i * WINDOW, scores);
            else
                prefill_qk::packed_score<64><<<grid, 128>>>(q, k, selected + i * WINDOW, scores);
        } else if (staged)
            prefill_qk::score<<<dim3(WINDOW / 32, count), 128>>>(query + i * 4096, kv,
                                                                 selected + i * WINDOW, scores);
        else
            sparse_qk<<<dim3(WINDOW / 32, count), 128>>>(query + i * 4096, kv,
                                                         selected + i * WINDOW, scores);
        if (low.values) {
            if (!fused) {
                if (paired)
                    paired_softmax<<<count * 8, 128>>>(scores, probabilities);
                else
                    sparse_softmax<true><<<count * 16, 128>>>(scores, probabilities);
            }
            auto projection = exact ? prefill_pv::packed_projection<true>
                                    : prefill_pv::packed_projection<false>;
            projection<<<dim3(4, count), 64>>>(
                probabilities, values, selected + i * WINDOW, low, offset + i);
            continue;
        }
        if (cold)
            sparse_softmax<false><<<count * 16, 128>>>(scores, probabilities);
        else
            causal_softmax<<<count * 16, 256>>>(scores, probabilities, WINDOW, WINDOW);
        auto *out = p->rows.mixed + i * 4096;
        if (values)
            prefill_pv::launch_packed(count, probabilities, values, selected + i * WINDOW, out);
        else if (double_buffer)
            prefill_pv::launch(4, count, probabilities, kv, selected + i * WINDOW, out);
        else
            sparse_pv<<<dim3(4, count), 128>>>(p->probabilities, kv, selected + i * WINDOW, out);
    }
    if (!low.values)
        cast_rows<<<16 * g.n, 256>>>(p->rows.mixed, p->input + offset * 4096, g.n * 4096);
    else if (offset && exact) {
        int blocks = offset * (4096 / 32);
        mx8::pack<false><<<blocks / 64, 256>>>(p->input, low, 4096, blocks);
    } else if (offset) {
        // Pack only the dense prefix, keeping the scale table after all rows.
        int blocks = offset * (4096 / 16);
        packing::pack<2, true, false><<<blocks * 2 / 128, 128>>>(p->input, low, 4096, blocks);
    }
    return low;
}

// Dense GEMM scratch starts after all query windows. Only the first window
// is dense; the sparse suffix uses the remaining original query rows.
inline Nvfp4 first_pair_attention(Gemm &g, const BF *kv, const int *selected, bool double_buffer,
                                   bool pipeline, AttentionOutput output = AttentionOutput::Rows) {
    Gemm part = g;
    part.n = WINDOW;
    part.attend(g.p->result, kv, g.p->input);
    part.n = g.n - WINDOW;
    auto low = fast_attend(part, kv, selected, double_buffer, pipeline, 0, WINDOW, output);
    g.status = part.status;
    return low;
}
