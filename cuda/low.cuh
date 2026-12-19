#pragma once
#include "graph.cuh"
#include "q8.cuh"

// Signed INT4 weights, one BF16 multiplier per 32 consecutive columns.
// As in Q8, cols is a multiple of 64. Use 16-byte aligned packed buffers.
namespace low {
struct Matrix {
    uint8_t *data;
    BF *scales;
};

constexpr size_t bytes(int rows, int cols) {
    size_t groups = size_t(rows) * (cols / 32);
    return (groups * (16 + sizeof(BF)) + 15) & ~size_t(15);
}

__device__ inline int nearest(float x, float scale) {
    return scale == 0 ? 0 : __float2int_rn(fminf(7.f, fmaxf(-8.f, x / scale)));
}

// One warp fits one group. Put the largest magnitude on the -8 side of the
// codebook. Try peak/6, peak/7 and peak/8, refining each by least squares with
// the codes fixed. Score the actual BF16 multipliers, including their rounding.
__global__ void quantize(const BF *__restrict__ src, Matrix dst, int groups) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, group = t / 32, lane = t & 31;
    if (group >= groups)
        return;
    float v = float(src[t]);
    unsigned bits = __float_as_uint(v);
    unsigned key = __reduce_max_sync(0xffffffff, (bits << 1) | (bits >> 31));
    float peak = __uint_as_float(key >> 1);
    float oriented = (key & 1) ? peak : -peak;
    float normalized = peak ? v / peak : 0;
    float best = 0, error = INFINITY;
#pragma unroll
    for (int divisor = 6; divisor <= 8; ++divisor) {
        float s = oriented / (16 * divisor);
#pragma unroll
        for (int iteration = 0; iteration < 3; ++iteration) {
            s = float(BF(s));
            int q = nearest(v, s * 16);
            float delta = normalized - q * (peak ? (s * 16) / peak : 0);
            float loss = warp_sum(delta * delta);
            if (loss < error) {
                best = s;
                error = loss;
            }
            float product = warp_sum(normalized * q);
            int norm = __reduce_add_sync(0xffffffff, q * q);
            s = norm ? peak * (product / (16 * norm)) : 0;
        }
    }
    if (!lane)
        dst.scales[group] = BF(best);
    int q = nearest(v, best * 16) & 15;
    int hi = __shfl_xor_sync(0xffffffff, q, 4);
    if (!(lane & 4))
        dst.data[group * 16 + (lane / 8) * 4 + lane % 4] = q | (hi << 4);
}

inline Matrix pack(const BF *w, uint8_t *dest, int rows, int cols) {
    Matrix result{dest, reinterpret_cast<BF *>(dest + size_t(rows) * (cols / 2))};
    int groups = rows * (cols / 32);
    if (groups)
        quantize<<<(groups + 7) / 8, 256, 0, cudaStreamPerThread>>>(w, result, groups);
    return result;
}

// Move signed nibbles into the upper half of each byte. The factor 1/16
// is already in scales, so neither sign extension nor a zero point is needed.
__device__ inline int dot8(unsigned w, int x0, int x1, int sum) {
    int a = int((w << 4) & 0xf0f0f0f0u);
    int b = int(w & 0xf0f0f0f0u);
    return __dp4a(b, x1, __dp4a(a, x0, sum));
}

template <bool Full, int Batch, int Width, bool Pdl = false>
__global__ void project(const uint8_t *__restrict__ data, const BF *__restrict__ scales,
                        const int8_t *__restrict__ x, const float *__restrict__ xs,
                        float *__restrict__ out, int rows, int cols) {
    if constexpr (Width)
        cols = Width;
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (row >= rows)
        return;
    auto weights = reinterpret_cast<const uint4 *>(data) + size_t(row) * (cols / 32);
    scales += row * (cols / 32);
    float acc[Batch] = {};
    constexpr int stripes = Width ? (Width + 1023) / 1024 : 2;
    constexpr int unroll = stripes <= 4 ? stripes : (Batch == 1 ? 6 : 2);
#pragma unroll(unroll)
    for (int base = 0; base < cols; base += 1024) {
        int i = base + lane * 32;
        if (i >= cols)
            continue;
        uint4 w = __ldcs(weights + i / 32);
        float scale = float(scales[i / 32]);
        // Only immutable weights may be read before the activation producer finishes.
        if constexpr (Pdl) {
            static_assert(Width == D && D % 1024 == 0);
            if (base == 0)
                nano_pdl_wait();
        }
#pragma unroll
        for (int k = 0; k < Batch; ++k) {
            const int8_t *p = x + k * cols + i;
            int4 a = q8::load16(p), b = q8::load16(p + 16);
            int dot = dot8(w.x, a.x, a.y, 0);
            dot = dot8(w.y, a.z, a.w, dot);
            dot = dot8(w.z, b.x, b.y, dot);
            dot = dot8(w.w, b.z, b.w, dot);
            acc[k] = fmaf(float(dot), scale * xs[k * (cols / 64) + i / 64], acc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < Batch; ++k)
        acc[k] = warp_sum(acc[k]);
    if (!lane) {
#pragma unroll
        for (int k = 0; k < Batch; ++k)
            out[k * rows + row] = Full ? acc[k] : bf(acc[k]);
    }
}

template <bool Full, int Batch>
inline void gemv(Matrix w, const int8_t *x, const float *xs, float *out, int rows, int cols,
                 bool pdl = false) {
    static_assert(Batch >= 1 && Batch <= 8);
    if (!rows)
        return;
    int warps = rows < 512 ? 1 : rows >= 8192 ? 8 : 4;
    int grid = (rows + warps - 1) / warps;
    if constexpr (!Full) {
        if (pdl && cols == D) {
            nano_pdl_register(reinterpret_cast<const void *>(project<false, Batch, D, true>));
            project<false, Batch, D, true>
                <<<grid, warps * 32, 0, cudaStreamPerThread>>>(w.data, w.scales, x, xs, out, rows, cols);
            return;
        }
    }
    auto launch = [&](auto width) {
        project<Full, Batch, decltype(width)::value>
            <<<grid, warps * 32, 0, cudaStreamPerThread>>>(w.data, w.scales, x, xs, out, rows, cols);
    };
    if (cols == D)
        launch(std::integral_constant<int, D>{});
    else if (cols == 1536)
        launch(std::integral_constant<int, 1536>{});
    else if (cols == 4096)
        launch(std::integral_constant<int, 4096>{});
    else if (cols == 12288)
        launch(std::integral_constant<int, 12288>{});
    else
        launch(std::integral_constant<int, 0>{});
}
} // namespace low
