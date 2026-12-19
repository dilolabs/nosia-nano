#pragma once
#include <mma.h>
#include "prefill.cuh"
#include <cassert>

namespace prefill_pv {
// Preserve the original sequence of 128 WMMA operations for every output
// fragment. Alternate shared tiles so a single barrier per step publishes
// the next tile and retires all reads from the preceding one.
template <int Warps>
__global__ void multiply(const BF *__restrict__ p, const BF *__restrict__ kv,
                         const int *__restrict__ selected, float *__restrict__ out) {
    using namespace nvcuda;
    constexpr int width = 16 * Warps, stride = width + 16, segments = width / 8;
    static_assert(Warps == 1 || Warps == 2 || Warps == 4 || Warps == 8);
    __shared__ __align__(32) BF v[2][16][stride];
    int row = blockIdx.y, t = threadIdx.x, warp = t / 32;
    int d = blockIdx.x * width;
    int r = t / segments, col = (t % segments) * 8;
    p += row * WINDOW * 16;
    selected += row * WINDOW + r;
    kv += 256 + d + col;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, BF, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, BF, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.f);
#pragma unroll 4
    for (int k = 0; k < WINDOW; k += 16) {
        int buffer = (k / 16) & 1;
        int4 value;
        memcpy(&value, __builtin_assume_aligned(kv + selected[k] * 512, 16), sizeof(value));
        wmma::load_matrix_sync(a, p + k, WINDOW);
        memcpy(__builtin_assume_aligned(&v[buffer][r][col], 16), &value, sizeof(value));
        if constexpr (Warps == 1)
            __syncwarp();
        else
            __syncthreads();
        wmma::load_matrix_sync(b, &v[buffer][0][warp * 16], stride);
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(out + row * 4096 + d + warp * 16, c, 256, wmma::mem_row_major);
}

inline void launch(int warps, int rows, const BF *p, const BF *kv, const int *selected,
                   float *out) {
    switch (warps) {
    case 1:
        return multiply<1><<<dim3(16, rows), 32>>>(p, kv, selected, out);
    case 2:
        return multiply<2><<<dim3(8, rows), 64>>>(p, kv, selected, out);
    case 4:
        return multiply<4><<<dim3(4, rows), 128>>>(p, kv, selected, out);
    case 8:
        return multiply<8><<<dim3(2, rows), 256>>>(p, kv, selected, out);
    default:
        assert(false && "invalid sparse PV geometry");
    }
}

template <int Warps>
__global__ void multiply_nvfp4(const BF *__restrict__ p, const uint8_t *__restrict__ kv,
                               const int *__restrict__ selected, float *__restrict__ out) {
    using namespace nvcuda;
    constexpr int width = 16 * Warps, stride = width + 16, segments = width / 8;
    static_assert(Warps == 1 || Warps == 2 || Warps == 4 || Warps == 8);
    __shared__ __align__(32) BF v[2][16][stride];
    int row = blockIdx.y, t = threadIdx.x, warp = t / 32;
    int d = blockIdx.x * width;
    int r = t / segments, col = (t % segments) * 8;
    p += row * WINDOW * 16;
    selected += row * WINDOW + r;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, BF, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, BF, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.f);
#pragma unroll 4
    for (int k = 0; k < WINDOW; k += 16) {
        int buffer = (k / 16) & 1;
        int4 value;
        BF decoded[8];
        nvfp4_kv_load8(kv + size_t(selected[k]) * ::nvfp4::KV_ROW_BYTES, 256 + d + col, decoded);
        memcpy(&value, decoded, sizeof(value));
        wmma::load_matrix_sync(a, p + k, WINDOW);
        memcpy(__builtin_assume_aligned(&v[buffer][r][col], 16), &value, sizeof(value));
        if constexpr (Warps == 1)
            __syncwarp();
        else
            __syncthreads();
        wmma::load_matrix_sync(b, &v[buffer][0][warp * 16], stride);
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(out + row * 4096 + d + warp * 16, c, 256, wmma::mem_row_major);
}

inline void launch_nvfp4(int warps, int rows, const BF *p, const uint8_t *kv,
                         const int *selected, float *out) {
    switch (warps) {
    case 1:
        return multiply_nvfp4<1><<<dim3(16, rows), 32>>>(p, kv, selected, out);
    case 2:
        return multiply_nvfp4<2><<<dim3(8, rows), 64>>>(p, kv, selected, out);
    case 4:
        return multiply_nvfp4<4><<<dim3(4, rows), 128>>>(p, kv, selected, out);
    case 8:
        return multiply_nvfp4<8><<<dim3(2, rows), 256>>>(p, kv, selected, out);
    default:
        assert(false && "invalid sparse PV geometry");
    }
}
} // namespace prefill_pv
