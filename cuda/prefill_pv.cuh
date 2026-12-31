#pragma once
#include <mma.h>
#include "prefill.cuh"
#include "pack_lanes.cuh"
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

// Each group of 16 keys holds all 32 lanes in MMA register order.
__device__ __forceinline__ uint4 probability_fragment(const BF *p, int k, int head, int lane) {
    int start = k * 16 + head * 32;
    return packed_values(p + start + 8 * lane);
}

// One warp owns 16 heads by 32 output columns. The QK packing permutation
// puts four pairs eight columns apart in one load. Transpose each 8x8 block
// in registers, keeping the same 128 products in selected-key order as WMMA.
template <bool Projection>
__device__ __forceinline__ void packed_tile(const BF *p, const BF *v, const int *selected,
                                           int h, int d, int lane, float (&c)[4][4]) {
    int row = blockIdx.y;
    if constexpr (Projection)
        p += row * 16 * WINDOW;
    else
        p += (row * 16 + h) * WINDOW + 2 * lane;
    selected += row * WINDOW + h;
#pragma unroll 4
    for (int k = 0; k < WINDOW; k += 16) {
        uint4 lo = packed_values(v + selected[k] * 256 + d + 8 * lane);
        uint4 hi = packed_values(v + selected[k + 8] * 256 + d + 8 * lane);
        uint4 a;
        if constexpr (Projection)
            a = probability_fragment(p, k, h, lane);
        else
            a = make_uint4(probability_pair(p + k), probability_pair(p + 8 * WINDOW + k),
                           probability_pair(p + k + 8), probability_pair(p + 8 * WINDOW + k + 8));
        accumulate(c[0], a, lo.x, hi.x);
        accumulate(c[1], a, lo.y, hi.y);
        accumulate(c[2], a, lo.z, hi.z);
        accumulate(c[3], a, lo.w, hi.w);
    }
}

__global__ void packed_product(const BF *__restrict__ p, const BF *__restrict__ v,
                               const int *__restrict__ selected, float *__restrict__ out) {
    int warp = threadIdx.x / 32, h = threadIdx.x % 32 / 4, lane = threadIdx.x % 4;
    int row = blockIdx.y, d = blockIdx.x * blockDim.x + warp * 32;
    float c[4][4] = {};
    packed_tile<false>(p, v, selected, h, d, lane, c);
    float *dst = out + (row * 16 + h) * 256 + d + 2 * lane;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        memcpy(__builtin_assume_aligned(dst + 8 * j, 8), c[j], 2 * sizeof(float));
        memcpy(__builtin_assume_aligned(dst + 8 * 256 + 8 * j, 8), c[j] + 2, 2 * sizeof(float));
    }
}

// Four lanes cover 32 columns of one head. Each lane holds four pairs
// eight columns apart. Round to BF16 before MXFP8, then use a separate
// NVFP4 scale for each half of the 32 columns.
__device__ __forceinline__ void pack_head(const float (&c)[4][4], int half, int row, int col,
                                          int lane, Nvfp4 low) {
    float2 pairs[4];
    float peak = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        pairs[j] = make_float2(bf(c[j][2 * half]), bf(c[j][2 * half + 1]));
        peak = fmaxf(peak, fmaxf(fabsf(pairs[j].x), fabsf(pairs[j].y)));
    }
    float a = packing::maximum<4>(peak) / 448.f;
    float mx = __uint_as_float((__float_as_uint(a) + 0x7fffffU) & 0x7f800000U);
    float inverse = mx ? 1.f / mx : 0.f;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        float2 values[2];
        peak = 0;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            float2 x = pairs[part * 2 + k];
            float2 scaled = make_float2(x.x * inverse, x.y * inverse);
            float2 y = static_cast<float2>(__nv_fp8x2_e4m3(scaled));
            values[k] = make_float2(mx ? bf(y.x * mx) : 0.f, mx ? bf(y.y * mx) : 0.f);
            peak = fmaxf(peak, fmaxf(fabsf(values[k].x), fabsf(values[k].y)));
        }
        __nv_fp8_e4m3 scale(packing::maximum<4>(peak) * (4.f / 6));
        if (!lane)
            low.scales[fp4_scale_index(row, col / 16 + part, 4096)] = scale.__x;
        float inv = scale.__x ? 4.f / float(scale) : 0.f;
        int index = (row * 4096 + col) / 2 + lane + 8 * part;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            float2 pair = make_float2(values[k].x * inv, values[k].y * inv);
            low.values[index + 4 * k] = __nv_fp4x2_e2m1(pair).__x;
        }
    }
}

// The same MXFP8 rows as pack_head, kept as native codes.
__device__ __forceinline__ void exact_head(const float (&c)[4][4], int half, int row, int col,
                                           int lane, Nvfp4 out) {
    float2 pairs[4];
    float peak = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        pairs[j] = make_float2(bf(c[j][2 * half]), bf(c[j][2 * half + 1]));
        peak = fmaxf(peak, fmaxf(fabsf(pairs[j].x), fabsf(pairs[j].y)));
    }
    unsigned e = (__float_as_uint(packing::maximum<4>(peak) / 448.f) + 0x7fffffU) >> 23;
    float inv = e ? __uint_as_float((254u - e) << 23) : 0.f;
    if (!lane)
        out.scales[mx8::scale_index(row, col / 32, 4096)] = e;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        auto code = __nv_fp8x2_e4m3(make_float2(pairs[j].x * inv, pairs[j].y * inv)).__x;
        memcpy(__builtin_assume_aligned(out.values + row * 4096 + col + 2 * lane + 8 * j, 2), &code,
               2);
    }
}

template <bool Exact>
__global__ void packed_projection(const BF *__restrict__ p, const BF *__restrict__ v,
                                  const int *__restrict__ selected, Nvfp4 low, int base) {
    int warp = threadIdx.x / 32, h = threadIdx.x % 32 / 4, lane = threadIdx.x % 4;
    int row = blockIdx.y, d = blockIdx.x * blockDim.x + warp * 32;
    float c[4][4] = {};
    packed_tile<true>(p, v, selected, h, d, lane, c);
#pragma unroll
    for (int half = 0; half < 2; ++half)
        if constexpr (Exact)
            exact_head(c, half, row + base, (h + 8 * half) * 256 + d, lane, low);
        else
            pack_head(c, half, row + base, (h + 8 * half) * 256 + d, lane, low);
}

inline void launch_packed(int rows, const BF *p, const BF *values, const int *selected, float *out) {
    packed_product<<<dim3(4, rows), 64>>>(p, values, selected, out);
}
} // namespace prefill_pv
