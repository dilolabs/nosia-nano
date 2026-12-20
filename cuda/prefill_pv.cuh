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

__device__ inline unsigned transpose(unsigned pair) {
    unsigned result;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(result) : "r"(pair));
    return result;
}

__device__ inline unsigned probability_pair(const BF *p) {
    unsigned word;
    memcpy(&word, __builtin_assume_aligned(p, 4), sizeof(word));
    return word;
}

__device__ inline uint4 packed_values(const BF *v) {
    uint4 words;
    memcpy(&words, __builtin_assume_aligned(v, 16), sizeof(words));
    return words;
}

__device__ inline void accumulate(float (&c)[4], uint4 a, unsigned lo, unsigned hi) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(transpose(lo)), "r"(transpose(hi)));
}

// One warp owns 16 heads by 32 output columns. The QK packing permutation
// puts four pairs eight columns apart in one load. Transpose each 8x8 block
// in registers, keeping the same 128 products in selected-key order as WMMA.
__global__ void packed_product(const BF *__restrict__ p, const BF *__restrict__ v,
                               const int *__restrict__ selected, float *__restrict__ out) {
    int warp = threadIdx.x / 32, h = threadIdx.x % 32 / 4, lane = threadIdx.x % 4;
    int row = blockIdx.y, d = blockIdx.x * blockDim.x + warp * 32;
    p += (row * 16 + h) * WINDOW + 2 * lane;
    selected += row * WINDOW + h;
    float c[4][4] = {};
#pragma unroll 4
    for (int k = 0; k < WINDOW; k += 16) {
        uint4 lo = packed_values(v + selected[k] * 256 + d + 8 * lane);
        uint4 hi = packed_values(v + selected[k + 8] * 256 + d + 8 * lane);
        uint4 a = make_uint4(probability_pair(p + k), probability_pair(p + 8 * WINDOW + k),
                             probability_pair(p + k + 8), probability_pair(p + 8 * WINDOW + k + 8));
        accumulate(c[0], a, lo.x, hi.x);
        accumulate(c[1], a, lo.y, hi.y);
        accumulate(c[2], a, lo.z, hi.z);
        accumulate(c[3], a, lo.w, hi.w);
    }
    float *dst = out + (row * 16 + h) * 256 + d + 2 * lane;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        memcpy(__builtin_assume_aligned(dst + 8 * j, 8), c[j], 2 * sizeof(float));
        memcpy(__builtin_assume_aligned(dst + 8 * 256 + 8 * j, 8), c[j] + 2, 2 * sizeof(float));
    }
}

inline void launch_packed(int rows, const BF *p, const BF *values, const int *selected, float *out) {
    packed_product<<<dim3(4, rows), 64>>>(p, values, selected, out);
}
} // namespace prefill_pv
