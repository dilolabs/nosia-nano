#pragma once
#include "low.cuh"

namespace low {
// Modes from the standalone INT4 trial: 2 = two rows per warp and
// one DP4A chain, 3 = two rows with two independent half-group sums.
template <int Batch>
constexpr int shared_mode(bool enabled, char kind, int slot, int rows, int width) {
    static_assert(Batch >= 1 && Batch <= 8);
    if (!enabled || kind != 'E' || Batch < 3)
        return 0;
    if ((slot == 4 && rows == 4096 && width == D) || (slot == 5 && rows == D && width == 4096))
        return Batch <= 5 ? 3 : 2;
    return 0;
}

// Each group is bounded by 32*128*128. Combining the integer sums before
// scaling preserves every FP32 FMA and the final warp reduction.
template <bool Split> __device__ inline int shared_dot(uint4 w, int4 a, int4 b) {
    int lo = dot8(w.x, a.x, a.y, 0);
    lo = dot8(w.y, a.z, a.w, lo);
    int hi = dot8(w.z, b.x, b.y, Split ? 0 : lo);
    hi = dot8(w.w, b.z, b.w, hi);
    return Split ? lo + hi : hi;
}

template <int Batch, int Width>
__global__ void shared_project(const uint8_t *__restrict__ packed, const BF *__restrict__ scales,
                               const int8_t *__restrict__ x, const float *__restrict__ xs,
                               float *__restrict__ out) {
    static_assert(Batch >= 3 && Batch <= 8 && (Width == D || Width == 4096));
    constexpr int rows = Width == D ? 4096 : D;
    static_assert(rows % 8 == 0 && Width % 1024 == 0);
    int base = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 2;
    int lane = threadIdx.x % 32;
    auto *weights = reinterpret_cast<const uint4 *>(packed) + base * (Width / 32);
    scales += base * (Width / 32);
    float acc[2][Batch] = {};
#pragma unroll 1
    for (int stripe = 0; stripe < Width; stripe += 1024) {
        int i = stripe + lane * 32;
        uint4 w[2];
        float factor[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int group = (r * Width + i) / 32;
            w[r] = __ldcs(weights + group);
            factor[r] = float(scales[group]);
        }
#pragma unroll
        for (int k = 0; k < Batch; ++k) {
            const auto *in = x + k * Width + i;
            auto a = q8::load16(in), b = q8::load16(in + 16);
            float gain = xs[k * (Width / 64) + i / 64];
#pragma unroll
            for (int r = 0; r < 2; ++r)
                acc[r][k] =
                    fmaf(float(shared_dot<(Batch <= 5)>(w[r], a, b)), factor[r] * gain, acc[r][k]);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int k = 0; k < Batch; ++k) {
            float total = warp_sum(acc[r][k]);
            if (!lane)
                out[k * rows + base + r] = bf(total);
        }
    }
}

template <int Batch>
inline void decode(bool enabled, char kind, int slot, Matrix w, const int8_t *x, const float *xs,
                   float *out, int rows, int width, bool pdl = false) {
    if constexpr (Batch >= 3) {
        if (shared_mode<Batch>(enabled, kind, slot, rows, width)) {
            if (width == D)
                shared_project<Batch, D>
                    <<<4096 / 8, 128, 0, cudaStreamPerThread>>>(w.data, w.scales, x, xs, out);
            else
                shared_project<Batch, 4096>
                    <<<D / 8, 128, 0, cudaStreamPerThread>>>(w.data, w.scales, x, xs, out);
            return;
        }
    }
    gemv<false, Batch>(w, x, xs, out, rows, width, pdl);
}
} // namespace low
