#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <type_traits>

using BF = __nv_bfloat16;
constexpr int D = 3072, VOCAB = 262144, WINDOW = 2048;
#if defined(NANO_PAGED_CONTEXT) && defined(NANO_LONG_CONTEXT)
#error "select only one context profile"
#elif defined(NANO_PAGED_CONTEXT)
constexpr int CONTEXT = 1048576;
#elif defined(NANO_LONG_CONTEXT)
constexpr int CONTEXT = 524288;
#else
constexpr int CONTEXT = 270336;
#endif
// The MTP bank alone starts at BF16 element 2^31 with 512K positions.
__host__ __device__ constexpr size_t kv_offset(int layer, int capacity, int row = 0) {
    return (size_t(layer) * capacity + row) * 512;
}

constexpr int Q = 3072, K = 9216, V = 4608, CONV = Q + K + V;
constexpr int SLOTS = 8;
// Only the short profile can verify two dense rows for all eight sessions.
constexpr int DECODE_ROWS = CONTEXT == 270336 ? 2 * SLOTS : SLOTS;
constexpr int GDP_SIZE = 24 * 64 * 128, TAPS = 3 * CONV;
constexpr int GDP_BANK = 32 * GDP_SIZE, TAP_BANK = 32 * TAPS;
struct Workspace;
struct Lane {
    float *state, *history;
    BF *kv, *keys;
    Workspace *workspace;
    int capacity, position, allow_eos;
    // Draft bank 8 contains the preceding hidden state paired with this input.
    __host__ __device__ constexpr int decode_length(int layer) const {
        return position + (layer != 8);
    }
};

__device__ inline float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float warp_sum(float x) {
    for (int d = 16; d; d >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}
template <bool Max = false> __device__ inline float reduce(float x) {
    __shared__ float partial[32];
    int t = threadIdx.x;
    for (int d = 16; d; d >>= 1) {
        float y = __shfl_xor_sync(0xffffffff, x, d);
        x = Max ? fmaxf(x, y) : x + y;
    }
    if (!(t & 31))
        partial[t / 32] = x;
    __syncthreads();
    if (t < 32) {
        x = t < blockDim.x / 32 ? partial[t] : (Max ? -INFINITY : 0.f);
        for (int d = 16; d; d >>= 1) {
            float y = __shfl_xor_sync(0xffffffff, x, d);
            x = Max ? fmaxf(x, y) : x + y;
        }
        if (!t)
            partial[0] = x;
    }
    __syncthreads();
    float result = partial[0];
    __syncthreads();
    return result;
}

// One warp per row. Weights stay BF16; FP32 accumulation and rounding
// at the output boundary. Only router logits and the vocabulary stay FP32.
template <bool Full = false>
__global__ void matvec(const BF *w, const float *x, float *out, int rows, int cols) {
    x += blockIdx.y * cols;
    out += blockIdx.y * rows;
    int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= rows)
        return;
    float acc = 0;
#pragma unroll 2
    for (int i = lane * 8; i < cols; i += 256) {
        // The upload aligns every matrix to 128 bytes and each row has a
        // multiple of eight BF16 values. Keep the 128-bit load alias-safe.
        alignas(16) BF p[8];
        alignas(16) float in[8];
        memcpy(p, __builtin_assume_aligned(w + size_t(r) * cols + i, 16), sizeof(p));
        memcpy(in, __builtin_assume_aligned(x + i, 16), sizeof(in));
#pragma unroll
        for (int j = 0; j < 8; j++)
            acc = fmaf(float(p[j]), in[j], acc);
    }
    acc = warp_sum(acc);
    if (!lane)
        out[r] = Full ? acc : bf(acc);
}

__device__ inline float fp8(float v, float scale) {
    return scale == 0 ? 0.f : float(__nv_fp8_e4m3(v / scale)) * scale;
}

// Round once on loading per the supplied block scales. Keeping dequantized
// weight values in BF16 lets all non-expert layers share the same GEMV.
__global__ void prepare_mx(BF *weights, const float *scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        weights[i] = BF(fp8(float(weights[i]), scale[i / 32]));
}

// One warp per MXFP8 activation scale. Positive float bit patterns have
// the same ordering as unsigned integers.
__device__ inline float warp_mx(float x) {
    float a = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(fabsf(x)))) / 448.f;
    float scale = __uint_as_float((__float_as_uint(a) + 0x7fffffU) & 0x7f800000U);
    return fp8(x, scale);
}

__global__ void dynamic_mx(float *x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = warp_mx(x[i]);
}

template <bool Visual = false, class T>
__global__ void embed(const BF *table, T *streams, const uint32_t *ids,
                      const BF *const *images = nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    streams += blockIdx.y * 3 * D;
    table += size_t(ids[blockIdx.y]) * D;
    if constexpr (Visual)
        if (images[blockIdx.y])
            table = images[blockIdx.y];
    if (i < D)
        streams[i] = streams[i + D] = streams[i + 2 * D] = T(table[i]);
}

// For routed latent vectors pass nullptr for read. Otherwise mix all three
// independent residuals *before* taking the norm.
template <int N, class In, class Out>
__device__ __forceinline__ void norm_row(const In *src, const BF *read, const BF *weight, Out *dst,
                                         bool mx) {
    src += blockIdx.x * (read ? 3 * N : N);
    dst += blockIdx.x * N;
    constexpr int columns = N / 256;
    // The gate divisions and the MXFP8 rounding branch. Issue the loads of all
    // columns together outside them, rather than waiting for one at a time.
    float x[columns], sum = 0;
    BF scale[columns];
#pragma unroll
    for (int j = 0; j < columns; j++)
        scale[j] = weight[threadIdx.x + 256 * j];
    if (read) {
        float gate[3];
#pragma unroll
        for (int s = 0; s < 3; s++)
            gate[s] = bf(sigmoid(float(read[s])));
#pragma unroll
        for (int j = 0; j < columns; j++)
            x[j] = 0;
#pragma unroll
        for (int s = 0; s < 3; s++) {
            In v[columns];
#pragma unroll
            for (int j = 0; j < columns; j++)
                v[j] = src[s * N + threadIdx.x + 256 * j];
#pragma unroll
            for (int j = 0; j < columns; j++)
                x[j] = fmaf(gate[s], float(v[j]), x[j]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < columns; j++)
            x[j] = float(src[threadIdx.x + 256 * j]);
    }
#pragma unroll
    for (int j = 0; j < columns; j++) {
        x[j] = bf(x[j]);
        sum = fmaf(x[j], x[j], sum);
    }
    float inv = rsqrtf(reduce(sum) / N + 1.e-5f);
#pragma unroll
    for (int j = 0; j < columns; j++) {
        float result = bf(x[j] * inv * float(scale[j]));
        dst[threadIdx.x + 256 * j] = Out(mx ? warp_mx(result) : result);
    }
}

template <int N, bool MX = false, class In, class Out>
__global__ void norm(const In *src, const BF *read, const BF *weight, Out *dst) {
    norm_row<N>(src, read, weight, dst, MX);
}

// Both readers see the streams as they were before the paired mixer.
// The shortcut always feeds full BF16 projections, even for an MXFP8 main input.
__global__ void norm_pair(const float *src, const BF *read, const BF *weight, float *dst, bool mx,
                          const BF *route, const BF *other, float *shortcut) {
    bool side = blockIdx.y != 0;
    norm_row<D>(src, side ? route : read, side ? other : weight, side ? shortcut : dst,
                mx && !side);
}

template <class T>
__global__ void write_stream(T *streams, const BF *write, const BF *keep, const float *update,
                             const float *extra) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int s = blockIdx.y;
    streams += blockIdx.z * 3 * D;
    update += blockIdx.z * D;
    if (extra)
        extra += blockIdx.z * D;
    float a = 2 * sigmoid(float(write[s])), b = 1 - 0.1f * sigmoid(-float(keep[s]));
    float u = update[i] + (extra ? extra[i] : 0.f);
    streams[s * D + i] = T(bf(fmaf(u, a, b * float(streams[s * D + i]))));
}

__global__ void conv(float *proj, float *history, const BF *w, int stride, int n = 1, int width = 0,
                     float *snapshots = nullptr, int pitch = 0, const Lane *lanes = nullptr,
                     int offset = 0) {
    if (lanes) {
        int first = blockIdx.y * n;
        history = lanes[first].history + offset;
        proj += first * width;
        snapshots = n > 1 ? history + pitch : nullptr;
    }
    int c = blockIdx.x * 256 + threadIdx.x;
    float a = history[c], b = history[stride + c], d = history[2 * stride + c];
    w += c * 4;
    for (int t = 0; t < n; t++) {
        float u = proj[c + t * width];
        float z = a * float(w[0]) + b * float(w[1]) + d * float(w[2]) + u * float(w[3]);
        proj[c + t * width] = bf(z * sigmoid(z));
        a = b;
        b = d;
        d = u;
        if (snapshots && t + 1 < n) {
            float *saved = snapshots + t * pitch;
            saved[c] = a;
            saved[stride + c] = b;
            saved[2 * stride + c] = d;
        }
    }
    history[c] = a;
    history[stride + c] = b;
    history[2 * stride + c] = d;
}

struct GdpCoefficients {
    float decay, query_inv, key_inv[3], gain[3];
};

__device__ inline float gdp_decay(float z, float a) {
    return expf(-expf(a) * (z > 20.f ? z : log1pf(expf(z))));
}

// One contiguous load per lane for the four coordinates used in the original
// FP32 dot product. The convolution has already rounded these values to BF16.
struct alignas(8) GdpVector {
    BF x[4];
};
struct GdpInput {
    GdpVector vectors[4][32];
};

// The previous block's taps are immutable until every row has read them.
__device__ inline float convolve_row(const BF *proj, int t, int c, int width, int n, const BF *w,
                                     float *history, const float *prev) {
    int idx = t * width + c;
    float a = t >= 3 ? float(proj[idx - 3 * width]) : prev ? prev[t * CONV + c] : 0.f;
    float b = t >= 2 ? float(proj[idx - 2 * width]) : prev ? prev[(t + 1) * CONV + c] : 0.f;
    float d = t >= 1 ? float(proj[idx - width]) : prev ? prev[2 * CONV + c] : 0.f;
    float u = float(proj[idx]);
    if (t >= n - 3)
        history[(t + 3 - n) * CONV + c] = u;
    if (prev && t == 0)
        for (int j = 0; j < 3 - n; ++j)
            history[j * CONV + c] = prev[(n + j) * CONV + c];
    return a * float(w[0]) + b * float(w[1]) + d * float(w[2]) + u * float(w[3]);
}

// Read the three preceding taps once, reuse them for adjacent V rows and save
// the last three raw projections. An odd pass ends with a pair whose second row
// is past the end: its value is never used and must not reach the history.
template <int Width, int Rows, class Write>
__device__ inline void cold_convolution(const BF *__restrict__ proj, int t, int c, int n,
                                        const BF *__restrict__ weight, float *__restrict__ history,
                                        const float *__restrict__ prev, Write store) {
    static_assert(Rows == 1 || Rows == 2);
    GdpVector w;
    memcpy(&w, __builtin_assume_aligned(weight + 4 * c, 8), sizeof(w));
    auto *p = proj + t * Width + c;
    float x[Rows + 3];
#pragma unroll
    for (int j = 0; j < 3; j++)
        x[j] = t + j >= 3 ? float(p[(j - 3) * Width]) : prev ? prev[(t + j) * CONV + c] : 0.f;
#pragma unroll
    for (int j = 0; j < Rows; j++)
        x[j + 3] = float(p[j * Width]);
#pragma unroll
    for (int j = 0; j < Rows; j++) {
        float z = x[j] * float(w.x[0]) + x[j + 1] * float(w.x[1]) +
                  x[j + 2] * float(w.x[2]) + x[j + 3] * float(w.x[3]);
        store(j, bf(z * sigmoid(z)));
        if (t + j >= n - 3 && t + j < n)
            history[(t + j + 3 - n) * CONV + c] = x[j + 3];
    }
}

__global__ void cold_values(const BF *__restrict__ proj, float *__restrict__ out,
                            float *__restrict__ history, const BF *__restrict__ weight, int n,
                            const float *__restrict__ prev) {
    int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y * 2;
    cold_convolution<V, 2>(proj, t, c, n, weight, history, prev,
                           [&](int i, float value) { out[(t + i) * V + c] = value; });
}

// The convolution already rounded V to BF16. Store two consecutive steps
// of each channel in one word of the existing V buffer, earlier step first.
__global__ void cold_value_pairs(const BF *__restrict__ proj, float *__restrict__ out,
                                 float *__restrict__ history, const BF *__restrict__ weight, int n,
                                 const float *__restrict__ prev) {
    int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y * 2;
    float row[2];
    cold_convolution<V, 2>(proj, t, c, n, weight, history, prev,
                           [&](int i, float value) { row[i] = value; });
    auto pair = __floats2bfloat162_rn(row[0], row[1]);
    static_assert(sizeof(pair) == sizeof(float));
    auto *dst = out + (t * (V / 2) + c);
    memcpy(__builtin_assume_aligned(dst, 4), &pair, sizeof(pair));
}

// Compute Q or K, the corresponding gate and the FP32 norm directly from
// the GEMM output. No full-size FP32 convolution output is needed.
template <bool Query, bool Cold = false>
__global__ void gdp_conv(const BF *proj, float *history, const BF *weight, int n, const float *gate,
                         const BF *a, const BF *bias, GdpCoefficients *out, GdpInput *packed,
                         const float *prev = nullptr) {
    constexpr int width = Query ? Q : K;
    int vec = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int row = Query ? vec : vec / 3, z = Query ? 3 : vec % 3;
    int t = row / 24;
    float sum = 0;
    GdpVector v;
    int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float x;
        if constexpr (Cold) {
            int c = vec % (width / 128) * 128 + 32 * i + lane;
            cold_convolution<width, 1>(proj, t, c, n, weight, history, prev,
                                       [&](int, float value) { x = value; });
        } else {
            int idx = vec * 128 + 32 * i + lane, c = idx % width;
            float f = convolve_row(proj, t, c, width, n, weight + 4 * c, history, prev);
            x = bf(f * sigmoid(f));
        }
        v.x[i] = BF(x);
        sum = fmaf(x, x, sum);
    }
    packed[row].vectors[z][lane] = v;
    float inv = rsqrtf(warp_sum(sum) + 1.e-6f);
    if (!lane) {
        if constexpr (Query) {
            int h = row % 24;
            out[row].decay = gdp_decay(gate[vec] + float(bias[h]), float(a[h]));
            out[row].query_inv = inv;
        } else {
            out[row].key_inv[z] = inv;
            out[row].gain[z] = sigmoid(gate[vec]);
        }
    }
}

template <bool Save = false>
__global__ void prompt_recurrent(const GdpInput *__restrict__ packed, const float *__restrict__ v,
                                 const GdpCoefficients *__restrict__ coeff,
                                 float *__restrict__ state, float *__restrict__ out, int n,
                                 float *first = nullptr, float *second = nullptr,
                                 float *third = nullptr, int edge = WINDOW) {
    int h = blockIdx.y, j = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8;
    int row = h * 64 + j, lane = threadIdx.x % 8;
    float x[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            x[r][i] = state[row * 128 + lane + 8 * r + 32 * i];
    auto store = [&](float *dst) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int i = 0; i < 4; i++)
                dst[row * 128 + lane + 8 * r + 32 * i] = x[r][i];
    };
    struct Step {
        GdpVector vec[4][4];
        GdpCoefficients c;
        float value[3];
    };
    auto load = [&](int t) {
        int idx = t * 24 + h;
        Step step;
        step.c = coeff[idx];
#pragma unroll
        for (int z = 0; z < 4; z++) {
#pragma unroll
            for (int r = 0; r < 4; ++r)
                step.vec[r][z] = packed[idx].vectors[z][lane + 8 * r];
            if (z < 3)
                step.value[z] = v[(idx * 3 + z) * 64 + j];
        }
        return step;
    };
    auto advance = [&](const Step &step, int t) {
        auto c = step.c;
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int i = 0; i < 4; i++)
                x[r][i] *= c.decay;
#pragma unroll
        for (int z = 0; z < 4; z++) {
            float key[4][4], dots[4] = {};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    key[r][i] = float(step.vec[r][z].x[i]);
                    dots[r] = fmaf(x[r][i], key[r][i], dots[r]);
                }
            }
            // Four original lanes per thread: perform XOR 16 and XOR 8 in
            // registers, then finish the same tree within each eight lanes.
            float pred = (dots[0] + dots[2]) + (dots[1] + dots[3]);
#pragma unroll
            for (int b = 4; b; b /= 2)
                pred += __shfl_xor_sync(0xffffffff, pred, b);
            if (z == 3) {
                if (!lane)
                    out[t * 1536 + row] = bf(pred * c.query_inv * 0.08838834765f);
            } else {
                float inv = c.key_inv[z];
                float delta = (step.value[z] - pred * inv) * c.gain[z];
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int i = 0; i < 4; i++)
                        x[r][i] = fmaf(delta * inv, key[r][i], x[r][i]);
            }
        }
    };
    auto checkpoint = [&](int t) {
        if constexpr (Save) {
            // Each lane owns its slice of the state at every time step.
            // Save it before the next decay without rereading global memory.
            if (t + 1 >= edge && (t + 1 - edge) % WINDOW == 0 && t + 1 < n) {
                int i = (t + 1 - edge) / WINDOW;
                float *dst = i == 0 ? first : i == 1 ? second : third;
                if (dst)
                    store(dst);
            }
        }
    };
    Step next = load(0);
#pragma unroll 1
    for (int t = 0; t < n; t++) {
        Step step = next;
        next = load(min(t + 1, n - 1));
        advance(step, t);
        checkpoint(t);
    }
    store(state);
}

// The recurrence on paired values, with the same sums as prompt_recurrent. A
// block owns half the rows of a head. Steps go through shared memory in spans,
// each fetched one span ahead, so waiting for memory holds few registers. The
// expert projections that run beside this kernel need the rest of them.
// Four lanes per row hold 32 coordinates each. The tree is unchanged: distances
// 16, 8 and 4 in registers, then 2 and 1 across lanes.
__global__ void __launch_bounds__(128)
    wide_recurrent(const GdpInput *__restrict__ packed, const float *__restrict__ v,
                   const GdpCoefficients *__restrict__ coeff, float *__restrict__ state,
                   float *__restrict__ out, int n, float *first, float *second, float *third,
                   int edge) {
    constexpr int R = 32, T = 128, Span = 8;
    static_assert(sizeof(GdpInput) == 1024 && sizeof(GdpCoefficients) == 32);
    // [step][vector][lane * 8 + q], where q counts steps of four columns.
    __shared__ __align__(16) uint2 keys[2][Span][4][32];
    __shared__ __align__(16) GdpCoefficients coeffs[2][Span];
    __shared__ __align__(16) unsigned values[2][Span / 2][R][4];
    const int h = blockIdx.y, tid = threadIdx.x, j = tid / 4, lane = tid % 4;
    const int first_row = blockIdx.x * R, row = h * 64 + first_row + j;
    float x[8][4];
#pragma unroll
    for (int q = 0; q < 8; ++q)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            x[q][i] = state[row * 128 + lane + 4 * q + 32 * i];
    auto store = [&](float *dst) {
#pragma unroll
        for (int q = 0; q < 8; ++q)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                dst[row * 128 + lane + 4 * q + 32 * i] = x[q][i];
    };
    constexpr int K = Span * 64 / T, W = Span / 2 * 3 * R / T;
    static_assert(Span / 2 * 3 * R % T == 0 && 8 * Span <= T);
    struct {
        uint4 keys[K];
        unsigned values[W], coeff;
    } next = {};
    // A pass shorter than its buffers may read past its last row, never past them.
    auto fetch = [&](int start) {
#pragma unroll
        for (int i = 0; i < K; ++i) {
            int u = tid + T * i;
            auto *src = reinterpret_cast<const uint4 *>(packed + (start + u / 64) * 24 + h);
            memcpy(&next.keys[i], __builtin_assume_aligned(src + u % 64, 16), sizeof(uint4));
        }
#pragma unroll
        for (int i = 0; i < W; ++i) {
            int u = tid + T * i, pair = u / (3 * R), z = u / R % 3;
            auto *src = v + (start + 2 * pair) * (V / 2) + (h * 3 + z) * 64 + first_row + u % R;
            memcpy(&next.values[i], __builtin_assume_aligned(src, 4), sizeof(unsigned));
        }
        // The coefficients are only aligned to a word.
        if (tid < 8 * Span)
            next.coeff =
                reinterpret_cast<const unsigned *>(coeff + (start + tid / 8) * 24 + h)[tid % 8];
    };
    auto publish = [&](int b) {
#pragma unroll
        for (int i = 0; i < K; ++i) {
            int u = tid + T * i, col = u % 16 * 2;
            auto *dst = keys[b][u / 64][u % 64 / 16];
            dst[col % 4 * 8 + col / 4] = {next.keys[i].x, next.keys[i].y};
            dst[(col + 1) % 4 * 8 + col / 4] = {next.keys[i].z, next.keys[i].w};
        }
#pragma unroll
        for (int i = 0; i < W; ++i) {
            int u = tid + T * i;
            values[b][u / (3 * R)][u % R][u / R % 3] = next.values[i];
        }
        if (tid < 8 * Span)
            reinterpret_cast<unsigned *>(coeffs[b])[tid] = next.coeff;
    };
    fetch(0);
#pragma unroll 1
    for (int start = 0; start < n; start += Span) {
        // The barrier of the preceding span retired all reads of this buffer.
        const int b = start / Span & 1;
        publish(b);
        if (start + Span < n)
            fetch(start + Span);
        __syncthreads();
#pragma unroll 1
        for (int s = 0; s < Span && start + s < n; ++s) {
            // Load the step once: all fields are needed below.
            struct alignas(16) {
                uint4 a, b;
            } raw;
            auto *src = reinterpret_cast<const uint4 *>(&coeffs[b][s]);
            raw = {src[0], src[1]};
            GdpCoefficients c;
            memcpy(&c, &raw, sizeof(c));
            const uint4 word = *reinterpret_cast<const uint4 *>(values[b][s / 2][j]);
            const unsigned words[3] = {word.x, word.y, word.z};
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    x[q][i] *= c.decay;
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                float key[8][4], dots[8] = {};
                auto *tile = reinterpret_cast<const uint4 *>(keys[b][s][z] + lane * 8);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    // A BF16 is the high half of the corresponding FP32 value.
                    uint4 u = tile[p];
                    const unsigned pairs[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        key[2 * p + i / 2][i % 2 * 2] = __uint_as_float(pairs[i] << 16);
                        key[2 * p + i / 2][i % 2 * 2 + 1] =
                            __uint_as_float(pairs[i] & 0xffff0000u);
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int q = 0; q < 8; ++q)
                        dots[q] = fmaf(x[q][i], key[q][i], dots[q]);
                float pred = ((dots[0] + dots[4]) + (dots[2] + dots[6])) +
                             ((dots[1] + dots[5]) + (dots[3] + dots[7]));
                pred += __shfl_xor_sync(0xffffffff, pred, 2);
                pred += __shfl_xor_sync(0xffffffff, pred, 1);
                if (z == 3) {
                    if (!lane)
                        out[(start + s) * 1536 + row] = bf(pred * c.query_inv * 0.08838834765f);
                } else {
                    float value =
                        __uint_as_float(s & 1 ? words[z] & 0xffff0000u : words[z] << 16);
                    float inv = c.key_inv[z], delta = (value - pred * inv) * c.gain[z];
                    float scale = delta * inv;
#pragma unroll
                    for (int q = 0; q < 8; ++q)
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            x[q][i] = fmaf(scale, key[q][i], x[q][i]);
                }
            }
            // The state at a window boundary, unless the pass ends there.
            if (start + s + 1 == edge && edge < n) {
                if (first)
                    store(first);
                first = second;
                second = third;
                edge += WINDOW;
            }
        }
    }
    store(state);
}

// One vector of 128 recurrent values per warp.
// Each of the three updates sees the state left by the preceding one.
__global__ void recurrent(const float *q, const float *k, const float *v, const float *dt,
                          const float *beta, const BF *a, const BF *bias, float *state, float *out,
                          int n = 1, float *snapshots = nullptr, int pitch = 0,
                          const Lane *lanes = nullptr, int layer = 0) {
    if (lanes) {
        int i = blockIdx.z * n;
        state = lanes[i].state + layer * GDP_SIZE;
        snapshots = n > 1 ? state + pitch : nullptr;
        q += i * Q;
        k += i * K;
        v += i * V;
        dt += i * 24;
        beta += i * 72;
        out += i * 1536;
    }
    int h = blockIdx.y, j = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32,
        lane = threadIdx.x & 31;
    int row = h * 64 + j;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
        x[i] = state[row * 128 + lane + 32 * i];
#pragma unroll 1
    for (int token = 0; token < n; token++) {
        float decay = gdp_decay(dt[h] + float(bias[h]), float(a[h]));
#pragma unroll
        for (int i = 0; i < 4; i++)
            x[i] *= decay;
#pragma unroll
        for (int r = 0; r < 3; r++) {
            float key[4], kk = 0, pred = 0;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                key[i] = k[(h * 3 + r) * 128 + lane + 32 * i];
                kk = fmaf(key[i], key[i], kk);
                pred = fmaf(x[i], key[i], pred);
            }
            float inv = rsqrtf(warp_sum(kk) + 1.e-6f);
            float gain = sigmoid(beta[h * 3 + r]);
            float delta = (v[(h * 3 + r) * 64 + j] - warp_sum(pred) * inv) * gain;
#pragma unroll
            for (int i = 0; i < 4; i++)
                x[i] = fmaf(delta * inv, key[i], x[i]);
        }
        float dot = 0, qq = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float t = q[h * 128 + lane + 32 * i];
            dot = fmaf(t, x[i], dot);
            qq = fmaf(t, t, qq);
        }
        float inv = rsqrtf(warp_sum(qq) + 1.e-6f);
        float y = warp_sum(dot) * inv * 0.08838834765f;
        if (!lane)
            out[row] = bf(y);
        if (snapshots && token + 1 < n) {
#pragma unroll
            for (int i = 0; i < 4; i++)
                snapshots[token * pitch + row * 128 + lane + 32 * i] = x[i];
        }
        q += Q;
        k += K;
        v += V;
        dt += 24;
        beta += 72;
        out += 1536;
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
        state[row * 128 + lane + 32 * i] = x[i];
}

__global__ void gate_norm(float *out, const float *gate, const BF *weight) {
    int i = blockIdx.x * 64 + threadIdx.x;
    float y = out[i] * gate[i] * sigmoid(gate[i]);
    out[i] = bf(y * rsqrtf(reduce(y * y) / 64 + 1.e-5f) * float(weight[i % 1536]));
}

// Current position is device-side for CUDA graph replay. The cache uses a
// separate E4M3 scale per 128 values, including the current position.
template <class T>
__global__ void cache_rows(const float *k, const float *v, T *kv, int start, const int *position,
                           const Lane *lanes = nullptr, int layer = 0) {
    int i = blockIdx.x * 128 + threadIdx.x;
    float value = (i < 256 ? k : v)[blockIdx.y * 256 + i % 256];
    float a = reduce<true>(fabsf(value)) / 448.f;
    float scale = __uint_as_float((__float_as_uint(a) + 0x7fffffU) & 0x7f800000U);
    if constexpr (std::is_same_v<T, BF>) {
        if (lanes) {
            const auto &l = lanes[blockIdx.y];
            int row = l.position - (layer == 8);
            l.kv[kv_offset(layer, l.capacity, row) + i] = BF(fp8(value, scale));
            return;
        }
    }
    kv[((position ? *position : start) + blockIdx.y) * 512 + i] = fp8(value, scale);
}

// Up to WINDOW positions the DSA top-k includes the whole causal prefix.
// In longer sessions read only the causally selected rows of the E4M3 cache.
// During prefill one CTA shares K and V across four query heads. For a
// single token keep separate CTAs to spread the heads across more SMs.
template <int Heads = 1, class T>
__global__ void attention(const float *q, const T *kv, float *out, int length,
                          const int *position = nullptr, const int *selected = nullptr,
                          const Lane *lanes = nullptr, int layer = 0) {
    length = (position ? *position + 1 : length) + blockIdx.y;
    if constexpr (std::is_same_v<T, BF>) {
        if (lanes) {
            const auto &l = lanes[blockIdx.y];
            kv = l.kv + kv_offset(layer, l.capacity);
            length = l.position + 1;
        }
    }
    selected = length > WINDOW ? selected + blockIdx.y * WINDOW : nullptr;
    length = min(length, WINDOW);
    q += blockIdx.y * 4096 + blockIdx.x * Heads * 256;
    out += blockIdx.y * 4096 + blockIdx.x * Heads * 256;
    __shared__ float scores[Heads][WINDOW];
    int t = threadIdx.x;
    int lane = t & 31;
    float hi[Heads], sum[Heads] = {}, value[Heads] = {}, query[Heads][8];
#pragma unroll
    for (int h = 0; h < Heads; h++) {
        hi[h] = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; i++)
            query[h][i] = q[h * 256 + i * 32 + lane];
    }
#pragma unroll 1
    for (int s = t / 32; s < length; s += 8) {
        float dot[Heads] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float key = kv[(selected ? selected[s] : s) * 512 + i * 32 + lane];
#pragma unroll
            for (int h = 0; h < Heads; h++)
                dot[h] = fmaf(query[h][i], key, dot[h]);
        }
#pragma unroll
        for (int h = 0; h < Heads; h++) {
            float score = warp_sum(dot[h]) * 0.0625f;
            if (!lane)
                scores[h][s] = score;
            hi[h] = fmaxf(hi[h], score);
        }
    }
#pragma unroll
    for (int h = 0; h < Heads; h++)
        hi[h] = reduce<true>(hi[h]);
    for (int s = t; s < length; s += 256) {
#pragma unroll
        for (int h = 0; h < Heads; h++) {
            float p = expf(scores[h][s] - hi[h]);
            scores[h][s] = p;
            sum[h] += p;
        }
    }
#pragma unroll
    for (int h = 0; h < Heads; h++)
        sum[h] = reduce(sum[h]);
#pragma unroll 8
    for (int s = 0; s < length; s++) {
        float v = kv[(selected ? selected[s] : s) * 512 + 256 + t];
#pragma unroll
        for (int h = 0; h < Heads; h++)
            value[h] = fmaf(scores[h][s], v, value[h]);
    }
#pragma unroll
    for (int h = 0; h < Heads; h++)
        out[h * 256 + t] = bf(value[h] / sum[h]);
}

// A warp scores a key for four heads. Multiple CTAs can work on a
// single long prompt, without changing the order of the FP32 additions.
__global__ void score_keys(const float *q, const BF *kv, float *scores, int length,
                           const int *position, const int *selected, const Lane *lanes, int layer) {
    int row = blockIdx.y;
    length = (position ? *position + 1 : length) + row;
    if (lanes) {
        const auto &l = lanes[row];
        kv = l.kv + kv_offset(layer, l.capacity);
        length = l.decode_length(layer);
    }
    int key = blockIdx.x * 8 + threadIdx.x / 32;
    if (key >= length)
        return;
    int lane = threadIdx.x % 32, first = row * 16 + blockIdx.z * 4;
    int idx = length > WINDOW ? selected[row * WINDOW + key] : key;
    float dot[4] = {};
#pragma unroll
    for (int d = lane; d < 256; d += 32) {
        float k = float(kv[idx * 512 + d]);
#pragma unroll
        for (int h = 0; h < 4; ++h)
            dot[h] = fmaf(q[(first + h) * 256 + d], k, dot[h]);
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float s = warp_sum(dot[h]) * .0625f;
        if (!lane)
            scores[(first + h) * WINDOW + key] = s;
    }
}

__global__ void mix_values(const float *scores, const BF *kv, float *out, int length,
                           const int *position, const int *selected, const Lane *lanes, int layer) {
    int row = blockIdx.y, head = row * 16 + blockIdx.x, t = threadIdx.x;
    length = (position ? *position + 1 : length) + row;
    if (lanes) {
        const auto &l = lanes[row];
        kv = l.kv + kv_offset(layer, l.capacity);
        length = l.decode_length(layer);
    }
    __shared__ float p[WINDOW];
    __shared__ int source[WINDOW];
    bool sparse = length > WINDOW;
    length = min(length, WINDOW);
    float hi = -INFINITY, sum = 0, acc = 0;
    for (int i = t; i < length; i += 256) {
        source[i] = (sparse ? selected[row * WINDOW + i] : i) * 512 + 256;
        p[i] = scores[head * WINDOW + i];
        hi = fmaxf(hi, p[i]);
    }
    hi = reduce<true>(hi);
    for (int i = t; i < length; i += 256) {
        p[i] = expf(p[i] - hi);
        sum += p[i];
    }
    sum = reduce(sum);
#pragma unroll 8
    for (int i = 0; i < length; i++)
        acc = fmaf(p[i], float(kv[source[i] + t]), acc);
    out[head * 256 + t] = bf(acc / sum);
}

inline void decode_attention(const float *q, const BF *kv, float *out, float *scores, int n,
                             int length, const int *position, const int *selected,
                             const Lane *lanes = nullptr, int layer = 0) {
    score_keys<<<dim3(WINDOW / 8, n, 4), 256>>>(q, kv, scores, length, position, selected, lanes,
                                                layer);
    mix_values<<<dim3(16, n), 256>>>(scores, kv, out, length, position, selected, lanes, layer);
}

struct Route {
    int id[10];
    float weight[10];
};
__global__ void top10(const float *logits, const float *bias, Route *route, int *invalid,
                      bool per_row = false) {
    int i = threadIdx.x;
    logits += blockIdx.x * 512;
    route += blockIdx.x;
    if (per_row)
        invalid += blockIdx.x;
    float score = sigmoid(logits[i]), key = score + bias[i];
    // A captured graph cannot exit early on the host. Always supply valid
    // expert indices and report a sticky failure at the next prediction.
    if (__syncthreads_or(!isfinite(logits[i]) || !isfinite(key))) {
        if (!i)
            atomicExch(invalid, 1);
        if (i < 10) {
            route->id[i] = i;
            route->weight[i] = 0;
        }
        return;
    }
    __shared__ int winner;
    for (int j = 0; j < 10; j++) {
        float best = reduce<true>(key);
        if (!i)
            winner = 512;
        __syncthreads();
        if (key == best)
            atomicMin(&winner, i);
        __syncthreads();
        if (i == winner) {
            route->id[j] = i;
            route->weight[j] = score;
            key = -INFINITY;
        }
        __syncthreads();
    }
    if (!i) {
        float sum = 0;
        for (int j = 0; j < 10; j++)
            sum += route->weight[j];
        float factor = 3.16f / sum;
        if (!isfinite(factor)) {
            atomicExch(invalid, 1);
            factor = 0;
        }
        for (int j = 0; j < 10; j++)
            route->weight[j] *= factor;
    }
}

// Direct E2M1 -> BF16x2. The two byte lookups encode the high and low
// bytes of {0, .5, 1, 1.5, 2, 3, 4, 6}; signs are inserted separately.
__device__ inline __nv_bfloat162 fp4_pair(uint8_t pair) {
    unsigned hi = __byte_perm(0x3f3f3f00u, 0x40404040u, pair);
    unsigned lo = __byte_perm(0xc0800000u, 0xc0804000u, pair);
    unsigned bits = __byte_perm(lo, hi, 0x5140) | ((pair & 8u) << 12) | ((pair & 128u) << 24);
    __nv_bfloat162 values;
    memcpy(&values, &bits, sizeof(values));
    return values;
}
__device__ inline float ue8m0(uint8_t scale) {
    return scale ? __uint_as_float(unsigned(scale) << 23) : 0x1p-127f;
}

// Transpose each 8-row panel in place at load: [row, K/128, 64 bytes]
// becomes [K/128, row, word in block, block, 4 bytes]. The FP4 tensor core
// reads its four MX groups in one load. Scales stay in logical group order.
template <int Cols> __global__ void pack_experts(uint8_t *w, uint8_t *scales) {
    constexpr int stripes = Cols / 128;
    __shared__ unsigned weights[8 * stripes * 16];
    __shared__ unsigned factors[8 * stripes];
    w += size_t(blockIdx.x) * 8 * (Cols / 2);
    scales += blockIdx.x * 8 * (Cols / 32);
    int t = threadIdx.x;
    for (int i = t; i < 8 * stripes * 16; i += blockDim.x)
        memcpy(&weights[i], __builtin_assume_aligned(w + 4 * i, 4), 4);
    if (t < 8 * stripes)
        memcpy(&factors[t], __builtin_assume_aligned(scales + 4 * t, 4), 4);
    __syncthreads();
    for (int i = t; i < 8 * stripes * 16; i += blockDim.x) {
        int src = ((i / 16 % 8) * stripes + i / 128) * 16 + (i % 4) * 4 + (i / 4 % 4);
        memcpy(__builtin_assume_aligned(w + 4 * i, 4), &weights[src], 4);
    }
    if (t < 8 * stripes)
        memcpy(__builtin_assume_aligned(scales + 4 * t, 4), &factors[(t % 8) * stripes + t / 8], 4);
}

// All E2M1 values, including signed zeros, are exactly representable in half.
__device__ inline float2 native_pair(uint8_t pair) {
    __half2 h = __nv_cvt_fp4x2_to_halfraw2(pair, __NV_E2M1);
    return __half22float2(h);
}
template <bool Routed> __device__ inline float activation(float x);

// The expert id selects a matrix on device. No expansion of the 512 banks
// to BF16 and no host/device round trip for routing.
//
// A warp computes Rows neighbouring rows of a panel from one set of activation
// loads. Each lane keeps the same words and columns of every row, so each row's
// partial sums and warp_sum tree are those of the one-row kernel.
template <bool Second, bool Native = false, int Rows = 1>
__global__ void expert_mv(const uint8_t *w, const uint8_t *scales, const float *x,
                          const Route *route, float *y, int rows, int cols) {
    static_assert(Rows == 1 || (Rows == 2 && Native && !Second));
    if constexpr (Native) {
        rows = Second ? 768 : 4096;
        cols = Second ? 4096 : 768;
    }
    int slot = blockIdx.y,
        r = ((blockIdx.z * gridDim.x + blockIdx.x) * 8 + threadIdx.x / 32) * Rows,
        lane = threadIdx.x & 31;
    int row = route[slot / 10].id[slot % 10] * rows + r;
    const uint32_t *p =
        reinterpret_cast<const uint32_t *>(w) + size_t(row & ~7) * (cols / 8) + (row & 7) * 16;
    scales += (row & ~7) * (cols / 32) + (row & 7) * 4;
    x += (Second ? slot : slot / 10) * cols;
    float acc[Rows] = {};
#pragma unroll 3
    for (int i = lane; i < cols / 8; i += 32) {
        int stripe = (i / 16) * 128;
        // Two vector loads per lane rather than eight strided scalar loads.
        // Both the 768 and 4096 element activation rows are 16-byte aligned.
        alignas(16) float act[8];
        memcpy(act, __builtin_assume_aligned(x + i * 8, 16), sizeof(act));
#pragma unroll
        for (int k = 0; k < Rows; k++) {
            // The panel holds 16 words, or 4 scale bytes, of each row in turn.
            uint32_t bits = p[stripe + k * 16 + (lane % 4) * 4 + (lane / 4 % 4)];
            float coeff = ue8m0(scales[stripe / 4 + k * 4 + lane / 4 % 4]);
            float dot = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                uint8_t byte = bits >> (8 * j);
                float2 f = Native ? native_pair(byte) : __bfloat1622float2(fp4_pair(byte));
                dot = fmaf(f.x, act[2 * j], dot);
                dot = fmaf(f.y, act[2 * j + 1], dot);
            }
            acc[k] = fmaf(dot, coeff, acc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < Rows; k++) {
        float sum = warp_sum(acc[k]);
        if (!lane) {
            // Preserve the projection's BF16 rounding before the routed activation.
            y[slot * rows + r + k] = Native && !Second ? activation<true>(bf(sum)) : bf(sum);
        }
    }
}

// Column-major copy of the experts' W2 for decode. Most activations after the
// clamped squared ReLU are exactly zero; with the 768 outputs of a column side by
// side, a zero skips the column's 384 bytes. Per expert: 4096 columns (output 2i in
// the low nibble of byte i), then the UE8M0 scales as 128 rows of 768 outputs.
// Follows the design of Loke-60000's sparse W2 patch for TensorFold (0067, Apache-2.0):
// https://github.com/Loke-60000/Mistral-5-NemoChonk-Nano-Single-DGX-Spark
namespace sparse_w2 {
constexpr int cols = 4096, rows = 768;
constexpr size_t scales_at = size_t(cols) * (rows / 2), stride = scales_at + cols / 32 * rows;

// From w and scales after pack_experts<4096>. Grid: (any, experts). A 0xFF scale is a
// NaN that project would skip with an empty word, so report it in invalid.
__global__ void pack(const uint8_t *w, const uint8_t *scales, uint8_t *out, int *invalid) {
    size_t e = blockIdx.y;
    auto *words = reinterpret_cast<const uint32_t *>(w + e * rows * (cols / 2));
    scales += e * rows * (cols / 32);
    out += e * stride;
    int t = blockIdx.x * blockDim.x + threadIdx.x, step = gridDim.x * blockDim.x;
    // A thread writes 8 outputs of one column.
    for (int i = t; i < cols * (rows / 8); i += step) {
        int k = i / (rows / 8), r = i % (rows / 8) * 8, word = k % 128 / 8;
        const uint32_t *p = words + r * (cols / 8) + k / 128 * 128 + word % 4 * 4 + word / 4;
        uint32_t v = 0;
        for (int j = 0; j < 8; j++)
            v |= (p[j * 16] >> (k % 8 * 4) & 15) << (4 * j);
        reinterpret_cast<uint32_t *>(out)[i] = v;
    }
    for (int i = t; i < cols / 32 * rows; i += step) {
        int b = i / rows, r = i % rows;
        uint8_t scale = scales[(r & ~7) * (cols / 32) + b / 4 * 32 + r % 8 * 4 + b % 4];
        if (scale == 0xff)
            atomicExch(invalid, 1);
        out[scales_at + i] = scale;
    }
}

// Same values as expert_mv<true, true> for the scales that pack accepts. Warp g owns that
// kernel's lanes 4g..4g+3 and a lane 8 outputs: every fmaf chain, less its exact zeros, and
// the warp_sum tree over the lanes are replayed in order. Only the sign of a zero output can
// differ: an exact zero that is skipped here turns a sum that underflowed to -0 into +0 there.
// Ahead columns are loaded at once.
template <int Ahead>
__global__ void project(const uint8_t *w, const float *x, const Route *route, float *y) {
    __shared__ float leaf[32][256];
    __shared__ uint16_t live[8][cols / 8];
    int slot = blockIdx.y, lane = threadIdx.x & 31, g = threadIdx.x / 32, first = blockIdx.x * 256;
    w += route[slot / 10].id[slot % 10] * stride;
    const uint8_t *scales = w + scales_at + first + lane * 8;
    w += first / 2 + lane * 4;
    x += slot * cols;
    int n = 0;
    for (int b = g; b < cols / 32; b += 8) {
        bool on = x[b * 32 + lane] != 0.f;
        unsigned mask = __ballot_sync(0xffffffff, on);
        if (on)
            live[g][n + __popc(mask & ((1u << lane) - 1))] = b * 32 + lane;
        n += __popc(mask);
    }
    __syncwarp();
    float acc[4][8] = {}, dot[8] = {};
    int word = -1, block = -1; // the 8 columns of dot, the 32 columns of factors
    uint2 factors{};
    auto flush = [&] {
        if (word < 0)
            return;
        if (word / 4 != block) {
            block = word / 4;
            factors = *reinterpret_cast<const uint2 *>(scales + block * rows);
        }
#pragma unroll
        for (int l = 0; l < 4; l++)
            if (l == word % 4)
#pragma unroll
                for (int o = 0; o < 8; o++) {
                    uint8_t scale = (o < 4 ? factors.x : factors.y) >> (o % 4 * 8);
                    acc[l][o] = fmaf(dot[o], ue8m0(scale), acc[l][o]);
                    dot[o] = 0;
                }
    };
    for (int b = 0; b < n; b += Ahead) {
        uint32_t bits[Ahead];
        int col[Ahead];
        float act[Ahead];
#pragma unroll
        for (int j = 0; j < Ahead; j++)
            if (b + j < n) {
                col[j] = live[g][b + j];
                bits[j] = *reinterpret_cast<const uint32_t *>(w + col[j] * (rows / 2));
                act[j] = x[col[j]];
            }
#pragma unroll
        for (int j = 0; j < Ahead; j++)
            if (b + j < n) {
                if (col[j] / 8 != word) {
                    flush();
                    word = col[j] / 8;
                }
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    float2 f = native_pair(bits[j] >> (8 * k));
                    dot[2 * k] = fmaf(f.x, act[j], dot[2 * k]);
                    dot[2 * k + 1] = fmaf(f.y, act[j], dot[2 * k + 1]);
                }
            }
    }
    flush();
#pragma unroll
    for (int l = 0; l < 4; l++)
#pragma unroll
        for (int o = 0; o < 8; o++)
            leaf[4 * g + l][lane * 8 + o] = acc[l][o];
    __syncthreads();
    float sum[32];
#pragma unroll
    for (int l = 0; l < 32; l++)
        sum[l] = leaf[l][threadIdx.x];
#pragma unroll
    for (int d = 16; d; d >>= 1)
#pragma unroll
        for (int l = 0; l < d; l++)
            sum[l] += sum[l + d];
    y[slot * rows + first + threadIdx.x] = bf(sum[0]);
}
} // namespace sparse_w2

template <bool Routed> __device__ inline float activation(float x) {
    float a = 16.f * tanhf(fmaxf(x, 0.f) / 16.f);
    if (Routed)
        a = bf(a);
    return bf(a * a);
}

template <bool Routed> __global__ void relu2(float *x) {
    int i = blockIdx.x * 256 + threadIdx.x;
    x[i] = activation<Routed>(x[i]);
}

template <class T> __global__ void combine(const T *bank, const Route *route, float *latent) {
    int i = blockIdx.x * 256 + threadIdx.x;
    bank += blockIdx.y * 10 * 768;
    latent += blockIdx.y * 768;
    route += blockIdx.y;
    float sum = 0;
    for (int j = 0; j < 10; j++)
        sum = fmaf(route->weight[j], float(bank[j * 768 + i]), sum);
    latent[i] = bf(sum);
}
