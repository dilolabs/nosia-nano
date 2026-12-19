#pragma once
#include "ops.cuh"
#include <type_traits>

// Contiguous 64-element blocks in row-major order. Packed buffers are 16-byte
// aligned; source buffers are aligned for pairs of their element type.
namespace q8 {

// One warp per scale. The bit ordering of nonnegative floats lets a single
// integer warp reduction broadcast the absolute maximum.
template <class T>
__global__ void quantize(const T *__restrict__ src, int8_t *__restrict__ packed,
                         T *__restrict__ factors, int blocks) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, b = t / 32;
    if (b >= blocks)
        return;
    alignas(2 * sizeof(T)) T pair[2];
    memcpy(pair, __builtin_assume_aligned(src + 2 * t, sizeof(pair)), sizeof(pair));
    float x = float(pair[0]), y = float(pair[1]);
    unsigned peak = __float_as_uint(fmaxf(fabsf(x), fabsf(y)));
    float maximum = __uint_as_float(__reduce_max_sync(0xffffffff, peak));
    float scale = maximum / 127.f;
    if (!(t & 31)) {
        // A maximum of BF16 weights is exactly representable in BF16.
        // Activations are reused by all output rows: keep their FP32 scales.
        if constexpr (std::is_same_v<T, BF>)
            factors[b] = BF(maximum);
        else
            factors[b] = scale;
    }
    int8_t q[2] = {};
    if (scale != 0.f) {
        // Even when a subnormal scale loses precision, keep the signed range.
        q[0] = max(-127, min(127, __float2int_rn(x / scale)));
        q[1] = max(-127, min(127, __float2int_rn(y / scale)));
    }
    memcpy(__builtin_assume_aligned(packed + 2 * t, 2), q, sizeof(q));
}

__device__ inline int4 load16(const int8_t *p) {
    int4 v;
    memcpy(&v, __builtin_assume_aligned(p, 16), sizeof(v));
    return v;
}

// One warp streams a row in 512-byte stripes. Each lane reuses its weight
// vector and scale across inputs, with one independent accumulator per input.
template <bool Full, int Width, int Batch, bool Gather>
__device__ __forceinline__ void project(const int8_t *__restrict__ w, const BF *__restrict__ peaks,
                                       const int8_t *__restrict__ x, const float *__restrict__ xs,
                                       float *__restrict__ out, int stride, int cols,
                                       const uint32_t *ids) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if constexpr (Width)
        cols = Width;
    int source = Gather ? int(ids[row]) : row;
    w += size_t(source) * cols;
    peaks += source * (cols / 64);
    float acc[Batch] = {};
    // Limit live vectors as the batch grows, using whole groups of stripes.
    constexpr int stripes = Width ? (Width + 511) / 512 : 2;
    // At width D unrolling the six stripes also reduces register pressure
    // for the three- and four-row verifier on SM121.
    constexpr int group =
        Batch == 1 || Width == D ? (stripes > 8 ? 6 : stripes) : (stripes % 3 == 0 ? 3 : 2);
#pragma unroll(group)
    for (int base = 0; base < cols; base += 512) {
        int i = base + lane * 16;
        if (i >= cols)
            continue;
        // Stream single-use rows so the cache can retain activations across
        // warps. Gather can revisit a weight row, including repeated padding.
        int4 a = Gather ? load16(w + i) : __ldcs(reinterpret_cast<const int4 *>(w + i));
        // Recreate the original FP32 scale. Multiplying by the rounded
        // reciprocal of 127 would change some results by one ULP.
        float scale = float(peaks[i / 64]) / 127.f;
#pragma unroll
        for (int k = 0; k < Batch; k++) {
            int4 b = load16(x + k * cols + i);
            int dot = __dp4a(a.x, b.x, 0);
            dot = __dp4a(a.y, b.y, dot);
            dot = __dp4a(a.z, b.z, dot);
            dot = __dp4a(a.w, b.w, dot);
            acc[k] = fmaf(float(dot), scale * xs[k * (cols / 64) + i / 64], acc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < Batch; k++)
        acc[k] = warp_sum(acc[k]);
    if (!lane) {
#pragma unroll
        for (int k = 0; k < Batch; k++)
            out[k * stride + row] = Full ? acc[k] : bf(acc[k]);
    }
}

template <bool Full, int Width, int Batch, bool Gather = false>
__global__ void gemv(const int8_t *__restrict__ w, const BF *__restrict__ peaks,
                     const int8_t *__restrict__ x, const float *__restrict__ xs,
                     float *__restrict__ out, int stride, int cols, const uint32_t *ids = nullptr) {
    project<Full, Width, Batch, Gather>(w, peaks, x, xs, out, stride, cols, ids);
}

} // namespace q8

inline void pack_q8(const BF *w, int8_t *packed, BF *peaks, int n, cudaStream_t stream) {
    int blocks = n / 64;
    q8::quantize<<<(blocks + 7) / 8, 256, 0, stream>>>(w, packed, peaks, blocks);
}

inline void quant_q8(const float *x, int8_t *packed, float *scales, int n, cudaStream_t stream) {
    // Spread even a short activation vector across SMs.
    q8::quantize<<<n / 64, 32, 0, stream>>>(x, packed, scales, n / 64);
}

// Packed batch strides: cols bytes in x, cols / 64 scales in xs, rows floats in out.
template <bool Full = false, int Batch = 1>
inline void gemv_q8(const int8_t *w, const BF *peaks, const int8_t *x, const float *xs, float *out,
                    int rows, int cols, cudaStream_t stream) {
    static_assert(Batch >= 1 && Batch <= DECODE_ROWS);
    // Rows are multiples of eight. Use smaller CTAs for narrow projections.
    int threads = rows < 512 ? 32 : rows >= 8192 ? 256 : 128;
    int grid = rows * 32 / threads;
    if (cols == 3072)
        q8::gemv<Full, 3072, Batch><<<grid, threads, 0, stream>>>(w, peaks, x, xs, out, rows, cols);
    else if (cols == 1536)
        q8::gemv<Full, 1536, Batch><<<grid, threads, 0, stream>>>(w, peaks, x, xs, out, rows, cols);
    else if (cols == 4096)
        q8::gemv<Full, 4096, Batch><<<grid, threads, 0, stream>>>(w, peaks, x, xs, out, rows, cols);
    else if (cols == 12288)
        q8::gemv<Full, 12288, Batch>
            <<<grid, threads, 0, stream>>>(w, peaks, x, xs, out, rows, cols);
    else if (cols == 768)
        q8::gemv<Full, 768, Batch><<<grid, threads, 0, stream>>>(w, peaks, x, xs, out, rows, cols);
    else // Other multiples of 64
        q8::gemv<Full, 0, Batch><<<grid, threads, 0, stream>>>(w, peaks, x, xs, out, rows, cols);
}
