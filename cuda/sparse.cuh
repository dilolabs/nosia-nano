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

__global__ void sparse_qk_nvfp4(const BF *q, const uint8_t *kv, const int *selected,
                                float *scores) {
    int row = blockIdx.y, tid = threadIdx.x, lane = tid % 32;
    int h = lane / 4, d = (lane % 4) * 2;
    int j = blockIdx.x * 32 + tid / 32 * 8;
    int s = selected[row * WINDOW + j + h];
    auto *a = reinterpret_cast<const unsigned *>(q + row * 4096 + h * 256 + d);
    const uint8_t *kr = kv + size_t(s) * ::nvfp4::KV_ROW_BYTES;
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
    for (int i = 0; i < 128; i += 8) {
        unsigned b0 = nvfp4_kv_pair(kr, d + 2 * i);
        unsigned b4 = nvfp4_kv_pair(kr, d + 2 * i + 8);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                     : "r"(a[i]), "r"(a[i + 1024]), "r"(a[i + 4]), "r"(a[i + 1028]), "r"(b0),
                       "r"(b4));
    }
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

__global__ void sparse_pv_nvfp4(const BF *p, const uint8_t *kv, const int *selected, float *out) {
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
        BF decoded[8];
        nvfp4_kv_load8(kv + size_t(src) * ::nvfp4::KV_ROW_BYTES, 256 + d + t % 8 * 8, decoded);
        int4 val;
        memcpy(&val, decoded, sizeof(val));
        wmma::load_matrix_sync(a, p + k, WINDOW);
        __syncthreads();
        *reinterpret_cast<int4 *>(&v[t / 8][t % 8 * 8]) = val;
        __syncthreads();
        wmma::load_matrix_sync(b, &v[0][warp * 16], width + 16);
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(out + row * 4096 + d + warp * 16, c, 256, wmma::mem_row_major);
}

constexpr bool stage_queries(bool enabled, int end) {
    return enabled && end > WINDOW && end <= 4096;
}

template <bool Nvfp4 = false>
inline void fast_attend(Gemm &g, const void *kv_arg, const int *selected,
                        bool double_buffer = false, bool staged = false, int offset = 0) {
    if (g.status != CUBLAS_STATUS_SUCCESS)
        return;
    auto *p = g.p;
    const BF *query = p->result + offset * 4096;
    for (int i = 0; i < g.n; i += ATTN_TILE) {
        int count = std::min(g.n - i, ATTN_TILE);
        if constexpr (Nvfp4) {
            const uint8_t *kv = static_cast<const uint8_t *>(kv_arg);
            if (staged)
                prefill_qk::score_nvfp4<<<dim3(WINDOW / 32, count), 128>>>(
                    query + i * 4096, kv, selected + i * WINDOW, p->scores);
            else
                sparse_qk_nvfp4<<<dim3(WINDOW / 32, count), 128>>>(
                    query + i * 4096, kv, selected + i * WINDOW, p->scores);
            causal_softmax<<<count * 16, 256>>>(p->scores, p->probabilities, WINDOW, WINDOW);
            auto *out = p->rows.mixed + i * 4096;
            if (double_buffer)
                prefill_pv::launch_nvfp4(4, count, p->probabilities, kv, selected + i * WINDOW,
                                         out);
            else
                sparse_pv_nvfp4<<<dim3(4, count), 128>>>(p->probabilities, kv, selected + i * WINDOW,
                                                        out);
        } else {
            const BF *kv = static_cast<const BF *>(kv_arg);
            if (staged)
                prefill_qk::score<<<dim3(WINDOW / 32, count), 128>>>(
                    query + i * 4096, kv, selected + i * WINDOW, p->scores);
            else
                sparse_qk<<<dim3(WINDOW / 32, count), 128>>>(query + i * 4096, kv,
                                                             selected + i * WINDOW, p->scores);
            causal_softmax<<<count * 16, 256>>>(p->scores, p->probabilities, WINDOW, WINDOW);
            auto *out = p->rows.mixed + i * 4096;
            if (double_buffer)
                prefill_pv::launch(4, count, p->probabilities, kv, selected + i * WINDOW, out);
            else
                sparse_pv<<<dim3(4, count), 128>>>(p->probabilities, kv, selected + i * WINDOW,
                                                  out);
        }
    }
    cast_rows<<<16 * g.n, 256>>>(p->rows.mixed, p->input + offset * 4096, g.n * 4096);
}

// Dense GEMM scratch starts after both query windows. The sparse suffix
// consumes the remaining query rows and writes only the post-WINDOW outputs.
template <bool Nvfp4 = false>
inline void first_pair_attention(Gemm &g, const void *kv, const int *selected,
                                 bool double_buffer, bool staged, int prefix = 0) {
    int dense = WINDOW - prefix;
    int sparse = g.n - dense;
    Gemm part = g;
    part.n = dense;
    if constexpr (Nvfp4)
        part.attend(g.p->result, static_cast<const uint8_t *>(kv), g.p->input, prefix);
    else
        part.attend(g.p->result, static_cast<const BF *>(kv), g.p->input, prefix);
    part.n = sparse;
    fast_attend<Nvfp4>(part, kv, selected, double_buffer, staged, dense);
    g.status = part.status;
}
