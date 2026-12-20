#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include "kv.cuh"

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
constexpr int GDP_SIZE = 24 * 64 * 128, TAPS = 3 * CONV;
constexpr int GDP_BANK = 32 * GDP_SIZE, TAP_BANK = 32 * TAPS;
struct Workspace;
struct Lane {
    float *state, *history;
    BF *kv, *keys;
    Workspace *workspace;
    int capacity, position, allow_eos;
    int nvfp4;
    int bank;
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

// Fused parallel BF16 K+V projection (256 + 256 rows) sharing the input row
// and launching across blockIdx.y = 0..n-1 so all batch rows hit L2 in parallel.
__global__ void matvec_kv(const BF *__restrict__ wk, const BF *__restrict__ wv,
                          const float *__restrict__ x, float *__restrict__ out_k,
                          float *__restrict__ out_v, int cols) {
    int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    bool is_v = r >= 256;
    if (is_v)
        r -= 256;
    const BF *wr = (is_v ? wv : wk) + size_t(r) * cols;
    x += blockIdx.y * cols;
    float acc = 0.f;
#pragma unroll 2
    for (int i = lane * 8; i < cols; i += 256) {
        alignas(16) BF p[8];
        alignas(16) float in[8];
        memcpy(p, __builtin_assume_aligned(wr + i, 16), sizeof(p));
        memcpy(in, __builtin_assume_aligned(x + i, 16), sizeof(in));
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc = fmaf(float(p[j]), in[j], acc);
    }
    acc = warp_sum(acc);
    if (!lane)
        (is_v ? out_v : out_k)[blockIdx.y * 256 + r] = bf(acc);
}

// Fused parallel BF16 DSA key (128 floats) + DSA weights (4 BFs) projection
// sharing the same pre-MX normalized input row r->ff.
__global__ void matvec_idx_kw(const BF *__restrict__ wk, const BF *__restrict__ ww,
                              const float *__restrict__ x, float *__restrict__ out_k,
                              BF *__restrict__ out_w, int cols) {
    int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= 132)
        return;
    bool is_w = r >= 128;
    int idx = is_w ? r - 128 : r;
    const BF *wr = (is_w ? ww : wk) + size_t(idx) * cols;
    x += blockIdx.y * cols;
    float acc = 0.f;
#pragma unroll 2
    for (int i = lane * 8; i < cols; i += 256) {
        alignas(16) BF p[8];
        alignas(16) float in[8];
        memcpy(p, __builtin_assume_aligned(wr + i, 16), sizeof(p));
        memcpy(in, __builtin_assume_aligned(x + i, 16), sizeof(in));
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc = fmaf(float(p[j]), in[j], acc);
    }
    acc = warp_sum(acc);
    if (!lane) {
        if (is_w)
            out_w[blockIdx.y * 4 + idx] = BF(bf(acc));
        else
            out_k[blockIdx.y * 128 + idx] = bf(acc);
    }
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
    float r_coef[3];
    if (read) {
#pragma unroll
        for (int s = 0; s < 3; s++)
            r_coef[s] = bf(sigmoid(float(read[s])));
    }
    float x[N / 256], sum = 0;
#pragma unroll
    for (int j = 0; j < N / 256; j++) {
        int i = threadIdx.x + 256 * j;
        float v = float(src[i]);
        if (read) {
            v = 0;
#pragma unroll
            for (int s = 0; s < 3; s++)
                v = fmaf(r_coef[s], float(src[s * N + i]), v);
        }
        x[j] = bf(v);
        sum = fmaf(x[j], x[j], sum);
    }
    float inv = rsqrtf(reduce(sum) / N + 1.e-5f);
#pragma unroll
    for (int j = 0; j < N / 256; j++) {
        int i = threadIdx.x + 256 * j;
        float result = bf(x[j] * inv * float(weight[i]));
        dst[i] = Out(mx ? warp_mx(result) : result);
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

// Fused decode boundary kernel: optionally updates the 3 residual streams,
// computes the next layer's RMSNorm (plus optional shortcut norm and raw pre-MX
// output for attention indexers), and quantizes the main norm directly to Q8.
// Uses 1024 threads (4 groups of 256) while preserving exact 256-thread j=0..11
// FMA reduction order. Bitwise identical to write_stream -> norm / norm_pair -> quant_q8.
template <bool DoWrite, bool HasExtra, bool HasShortcut, bool MX, bool DoQ8, bool WriteX,
          bool WriteRaw>
__global__ void decode_stream_norm(float *__restrict__ streams, const BF *__restrict__ w_write,
                                   const BF *__restrict__ w_keep, const float *__restrict__ update,
                                   const float *__restrict__ extra, const BF *__restrict__ read,
                                   const BF *__restrict__ weight, float *__restrict__ dst_x,
                                   float *__restrict__ dst_raw, const BF *__restrict__ route_read,
                                   const BF *__restrict__ route_weight,
                                   float *__restrict__ dst_shortcut, int8_t *__restrict__ q_out,
                                   float *__restrict__ q_scales) {
    constexpr int Stripes = D / 256;
    constexpr int PerGroup = Stripes / 4;
    static_assert(Stripes == 12 && PerGroup == 3);
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    const int grp = t >> 8;
    const int tid = t & 255;
    const int warp = tid >> 5, lane = tid & 31;
    streams += row * 3 * D;

    float a[3], b[3], r_coef[3], s_coef[3];
    if constexpr (DoWrite) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            a[s] = 2.f * sigmoid(float(w_write[s]));
            b[s] = 1.f - 0.1f * sigmoid(-float(w_keep[s]));
        }
    }
#pragma unroll
    for (int s = 0; s < 3; ++s)
        r_coef[s] = bf(sigmoid(float(read[s])));
    if constexpr (HasShortcut) {
#pragma unroll
        for (int s = 0; s < 3; ++s)
            s_coef[s] = bf(sigmoid(float(route_read[s])));
    }

    __shared__ float xs[Stripes][256];
    __shared__ float ys[HasShortcut ? Stripes : 1][256];
    __shared__ float partial[2][8];
    __shared__ float inv_s[2];

    float x_loc[PerGroup], y_loc[PerGroup];
#pragma unroll
    for (int k = 0; k < PerGroup; ++k) {
        int j = grp * PerGroup + k;
        int i = tid + 256 * j;
        float u = 0.f;
        if constexpr (DoWrite)
            u = update[row * D + i] + (HasExtra ? extra[row * D + i] : 0.f);
        float vx = 0.f, vy = 0.f;
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            float sv = streams[s * D + i];
            if constexpr (DoWrite) {
                sv = bf(fmaf(u, a[s], b[s] * sv));
                streams[s * D + i] = sv;
            }
            vx = fmaf(r_coef[s], sv, vx);
            if constexpr (HasShortcut)
                vy = fmaf(s_coef[s], sv, vy);
        }
        x_loc[k] = bf(vx);
        xs[j][tid] = x_loc[k];
        if constexpr (HasShortcut) {
            y_loc[k] = bf(vy);
            ys[j][tid] = y_loc[k];
        }
    }
    __syncthreads();

    if (grp == 0) {
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < Stripes; ++j) {
            float xv = xs[j][tid];
            sum = fmaf(xv, xv, sum);
        }
        sum = warp_sum(sum);
        if (!lane)
            partial[0][warp] = sum;
        asm volatile("bar.sync 1, 256;");
        if (tid < 32) {
            float v0 = warp_sum(tid < 8 ? partial[0][tid] : 0.f);
            if (!tid)
                inv_s[0] = rsqrtf(v0 / D + 1.e-5f);
        }
    } else if constexpr (HasShortcut) {
        if (grp == 1) {
            float rsum = 0.f;
#pragma unroll
            for (int j = 0; j < Stripes; ++j) {
                float yv = ys[j][tid];
                rsum = fmaf(yv, yv, rsum);
            }
            rsum = warp_sum(rsum);
            if (!lane)
                partial[1][warp] = rsum;
            asm volatile("bar.sync 2, 256;");
            if (tid < 32) {
                float v1 = warp_sum(tid < 8 ? partial[1][tid] : 0.f);
                if (!tid)
                    inv_s[1] = rsqrtf(v1 / D + 1.e-5f);
            }
        }
    }
    __syncthreads();
    float inv = inv_s[0];
    float rinv = HasShortcut ? inv_s[1] : 0.f;

    __shared__ unsigned wmax[Stripes][8];
    float out_v[PerGroup];
#pragma unroll
    for (int k = 0; k < PerGroup; ++k) {
        int j = grp * PerGroup + k;
        int i = tid + 256 * j;
        float raw = bf(x_loc[k] * inv * float(weight[i]));
        if constexpr (WriteRaw)
            dst_raw[row * D + i] = raw;
        float res = MX ? warp_mx(raw) : raw;
        out_v[k] = res;
        if constexpr (WriteX)
            dst_x[row * D + i] = res;
        if constexpr (DoQ8) {
            unsigned m = __reduce_max_sync(0xffffffff, __float_as_uint(fabsf(res)));
            if (!lane)
                wmax[j][warp] = m;
        }
        if constexpr (HasShortcut)
            dst_shortcut[row * D + i] = bf(y_loc[k] * rinv * float(route_weight[i]));
    }
    if constexpr (DoQ8) {
        if (grp == 0)
            asm volatile("bar.sync 3, 256;");
        else if (grp == 1)
            asm volatile("bar.sync 4, 256;");
        else if (grp == 2)
            asm volatile("bar.sync 5, 256;");
        else
            asm volatile("bar.sync 6, 256;");
        const int pair = warp >> 1;
#pragma unroll
        for (int k = 0; k < PerGroup; ++k) {
            int j = grp * PerGroup + k;
            int i = tid + 256 * j;
            unsigned m = max(wmax[j][pair * 2], wmax[j][pair * 2 + 1]);
            float scale = __uint_as_float(m) / 127.f;
            if (!(tid & 63))
                q_scales[row * (D / 64) + j * 4 + pair] = scale;
            int q = scale != 0.f ? max(-127, min(127, __float2int_rn(out_v[k] / scale))) : 0;
            q_out[row * D + i] = int8_t(q);
        }
    }
}

template <bool MX = false, class In, class Out>
__global__ void norm_wide(const In *__restrict__ src, const BF *__restrict__ read,
                          const BF *__restrict__ weight, Out *__restrict__ dst) {
    constexpr int Stripes = D / 256;
    constexpr int PerGroup = Stripes / 4;
    static_assert(Stripes == 12 && PerGroup == 3);
    const int t = threadIdx.x;
    const int grp = t >> 8;
    const int tid = t & 255;
    const int warp = tid >> 5, lane = tid & 31;
    src += blockIdx.x * (read ? 3 * D : D);
    dst += blockIdx.x * D;

    float r_coef[3];
    if (read) {
#pragma unroll
        for (int s = 0; s < 3; ++s)
            r_coef[s] = bf(sigmoid(float(read[s])));
    }

    __shared__ float xs[Stripes][256];
    __shared__ float partial[8];
    __shared__ float inv_s;

    float x_loc[PerGroup];
#pragma unroll
    for (int k = 0; k < PerGroup; ++k) {
        int j = grp * PerGroup + k;
        int i = tid + 256 * j;
        float v = float(src[i]);
        if (read) {
            v = 0.f;
#pragma unroll
            for (int s = 0; s < 3; ++s)
                v = fmaf(r_coef[s], float(src[s * D + i]), v);
        }
        x_loc[k] = bf(v);
        xs[j][tid] = x_loc[k];
    }
    __syncthreads();

    if (grp == 0) {
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < Stripes; ++j) {
            float xv = xs[j][tid];
            sum = fmaf(xv, xv, sum);
        }
        sum = warp_sum(sum);
        if (!lane)
            partial[warp] = sum;
    }
    __syncthreads();

    if (t < 32) {
        float v0 = warp_sum(t < 8 ? partial[t] : 0.f);
        if (!t)
            inv_s = rsqrtf(v0 / D + 1.e-5f);
    }
    __syncthreads();

    float inv = inv_s;
#pragma unroll
    for (int k = 0; k < PerGroup; ++k) {
        int j = grp * PerGroup + k;
        int i = tid + 256 * j;
        float result = bf(x_loc[k] * inv * float(weight[i]));
        dst[i] = Out(MX ? warp_mx(result) : result);
    }
}

template <bool DoWrite, bool HasExtra>
inline void launch_decode_stream_norm(int n, float *streams, const BF *w_write, const BF *w_keep,
                                      const float *update, const float *extra, const BF *read,
                                      const BF *weight, float *dst_x, float *dst_raw,
                                      const BF *route_read, const BF *route_weight,
                                      float *dst_shortcut, int8_t *q_out, float *q_scales,
                                      bool mx, bool do_q8, bool write_x) {
    auto dispatch_raw = [&](auto shortcut_t, auto mx_t, auto q8_t, auto wx_t) {
        constexpr bool S = decltype(shortcut_t)::value;
        constexpr bool M = decltype(mx_t)::value;
        constexpr bool Q = decltype(q8_t)::value;
        constexpr bool WX = decltype(wx_t)::value;
        if (dst_raw)
            decode_stream_norm<DoWrite, HasExtra, S, M, Q, WX, true><<<n, 1024>>>(
                streams, w_write, w_keep, update, extra, read, weight, dst_x, dst_raw, route_read,
                route_weight, dst_shortcut, q_out, q_scales);
        else
            decode_stream_norm<DoWrite, HasExtra, S, M, Q, WX, false><<<n, 1024>>>(
                streams, w_write, w_keep, update, extra, read, weight, dst_x, dst_raw, route_read,
                route_weight, dst_shortcut, q_out, q_scales);
    };
    auto dispatch_q8 = [&](auto shortcut_t, auto mx_t) {
        if (do_q8) {
            if (write_x)
                dispatch_raw(shortcut_t, mx_t, std::true_type{}, std::true_type{});
            else
                dispatch_raw(shortcut_t, mx_t, std::true_type{}, std::false_type{});
        } else {
            dispatch_raw(shortcut_t, mx_t, std::false_type{}, std::true_type{});
        }
    };
    if (route_read) {
        if (mx)
            dispatch_q8(std::true_type{}, std::true_type{});
        else
            dispatch_q8(std::true_type{}, std::false_type{});
    } else {
        if (mx)
            dispatch_q8(std::false_type{}, std::true_type{});
        else
            dispatch_q8(std::false_type{}, std::false_type{});
    }
}

template <bool Rotate = false>
__global__ void conv(float *proj, float *history, const BF *w, int stride, int n = 1, int width = 0,
                     float *snapshots = nullptr, int pitch = 0, const Lane *lanes = nullptr,
                     int offset = 0, const int *state_bank = nullptr) {
    int bank = 0;
    if (lanes) {
        int first = blockIdx.y * n;
        history = lanes[first].history + offset;
        bank = lanes[first].bank;
        proj += first * width;
        if constexpr (!Rotate)
            snapshots = n > 1 ? history + pitch : nullptr;
    } else if (state_bank) {
        bank = *state_bank;
    }
    int c = blockIdx.x * 256 + threadIdx.x;
    float *h0 = history + bank * pitch;
    float a = h0[c], b = h0[stride + c], d = h0[2 * stride + c];
    w += c * 4;
    for (int t = 0; t < n; t++) {
        float u = proj[c + t * width];
        float z = a * float(w[0]) + b * float(w[1]) + d * float(w[2]) + u * float(w[3]);
        proj[c + t * width] = bf(z * sigmoid(z));
        a = b;
        b = d;
        d = u;
        if (t + 1 < n) {
            if constexpr (Rotate) {
                int nb = bank + t + 1;
                if (nb >= 6)
                    nb -= 6;
                float *saved = history + nb * pitch;
                saved[c] = a;
                saved[stride + c] = b;
                saved[2 * stride + c] = d;
            } else if (snapshots) {
                float *saved = snapshots + t * pitch;
                saved[c] = a;
                saved[stride + c] = b;
                saved[2 * stride + c] = d;
            }
        }
    }
    int out_bank = bank;
    if constexpr (Rotate) {
        if (n > 1) {
            out_bank = bank + n;
            if (out_bank >= 6)
                out_bank -= 6;
        }
    }
    float *dst = history + out_bank * pitch;
    dst[c] = a;
    dst[stride + c] = b;
    dst[2 * stride + c] = d;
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

// Compute Q or K, the corresponding gate and the FP32 norm directly from
// the GEMM output. No full-size FP32 convolution output is needed.
template <bool Query>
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
        int idx = vec * 128 + 32 * i + lane, c = idx % width;
        const BF *w = weight + 4 * c;
        float f = convolve_row(proj, t, c, width, n, w, history, prev);
        float x = bf(f * sigmoid(f));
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

__global__ void prompt_recurrent(const GdpInput *__restrict__ packed, const float *__restrict__ v,
                                 const GdpCoefficients *__restrict__ coeff,
                                 float *__restrict__ state, float *__restrict__ out, int n) {
    int h = blockIdx.y, j = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8;
    int row = h * 64 + j, lane = threadIdx.x % 8;
    float x[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            x[r][i] = state[row * 128 + lane + 8 * r + 32 * i];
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
    // Load the next step while the current recurrent update is in flight.
    Step next = load(0);
#pragma unroll 1
    for (int t = 0; t < n; t++) {
        Step step = next;
        next = load(min(t + 1, n - 1));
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
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    key[r][i] = float(step.vec[r][z].x[i]);
                    dots[r] = fmaf(x[r][i], key[r][i], dots[r]);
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
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int i = 0; i < 4; i++)
            state[row * 128 + lane + 8 * r + 32 * i] = x[r][i];
}

// One vector of 128 recurrent values per warp.
// Each of the three updates sees the state left by the preceding one.
template <bool Rotate = false>
__global__ void recurrent(const float *q, const float *k, const float *v, const float *dt,
                          const float *beta, const BF *a, const BF *bias, float *state, float *out,
                          int n = 1, float *snapshots = nullptr, int pitch = 0,
                          const Lane *lanes = nullptr, int layer = 0,
                          const int *state_bank = nullptr) {
    int bank = 0;
    if (lanes) {
        int i = blockIdx.z * n;
        state = lanes[i].state + layer * GDP_SIZE;
        bank = lanes[i].bank;
        if constexpr (!Rotate)
            snapshots = n > 1 ? state + pitch : nullptr;
        q += i * Q;
        k += i * K;
        v += i * V;
        dt += i * 24;
        beta += i * 72;
        out += i * 1536;
    } else if (state_bank) {
        bank = *state_bank;
    }
    int h = blockIdx.y, j = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32,
        lane = threadIdx.x & 31;
    int row = h * 64 + j;
    float *s0 = state + bank * pitch;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
        x[i] = s0[row * 128 + lane + 32 * i];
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
        if (token + 1 < n) {
            if constexpr (Rotate) {
                int nb = bank + token + 1;
                if (nb >= 6)
                    nb -= 6;
                float *saved = state + nb * pitch;
#pragma unroll
                for (int i = 0; i < 4; i++)
                    saved[row * 128 + lane + 32 * i] = x[i];
            } else if (snapshots) {
#pragma unroll
                for (int i = 0; i < 4; i++)
                    snapshots[token * pitch + row * 128 + lane + 32 * i] = x[i];
            }
        }
        q += Q;
        k += K;
        v += V;
        dt += 24;
        beta += 72;
        out += 1536;
    }
    int out_bank = bank;
    if constexpr (Rotate) {
        if (n > 1) {
            out_bank = bank + n;
            if (out_bank >= 6)
                out_bank -= 6;
        }
    }
    float *dst = state + out_bank * pitch;
#pragma unroll
    for (int i = 0; i < 4; i++)
        dst[row * 128 + lane + 32 * i] = x[i];
}

__global__ void gate_norm(float *out, const float *gate, const BF *weight) {
    int i = blockIdx.x * 64 + threadIdx.x;
    float y = out[i] * gate[i] * sigmoid(gate[i]);
    out[i] = bf(y * rsqrtf(reduce(y * y) / 64 + 1.e-5f) * float(weight[i % 1536]));
}

// Fused gate_norm + quant_q8: each 64-channel head is exactly one Q8 block.
// Bitwise identical to gate_norm<<<24 * n, 64>>> followed by quant_q8(..., 1536 * n).
__global__ void gate_norm_q8(const float *__restrict__ mixed, const float *__restrict__ gate,
                             const BF *__restrict__ weight, int8_t *__restrict__ packed,
                             float *__restrict__ scales) {
    int block = blockIdx.x;
    int t = threadIdx.x;
    int i = block * 64 + t;
    float y = mixed[i] * gate[i] * sigmoid(gate[i]);
    __shared__ float partial[2];
    float sq = y * y;
#pragma unroll
    for (int d = 16; d; d >>= 1)
        sq += __shfl_xor_sync(0xffffffff, sq, d);
    if (!(t & 31))
        partial[t >> 5] = sq;
    __syncthreads();
    float sum = partial[0] + partial[1];
    float out = bf(y * rsqrtf(sum / 64.f + 1.e-5f) * float(weight[i % 1536]));

    __shared__ unsigned wmax[2];
    unsigned peak = __reduce_max_sync(0xffffffff, __float_as_uint(fabsf(out)));
    if (!(t & 31))
        wmax[t >> 5] = peak;
    __syncthreads();
    float maximum = __uint_as_float(max(wmax[0], wmax[1]));
    float scale = maximum / 127.f;
    if (!t)
        scales[block] = scale;
    int8_t q = 0;
    if (scale != 0.f)
        q = int8_t(max(-127, min(127, __float2int_rn(out / scale))));
    packed[i] = q;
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

// All E2M1 values, including signed zeros, are exactly representable in half.
__device__ inline float2 native_pair(uint8_t pair) {
    __half2 h = __nv_cvt_fp4x2_to_halfraw2(pair, __NV_E2M1);
    return __half22float2(h);
}

// Clear negative-zero E2M1 nibbles (0x8 -> 0x0) in 8 packed nibbles so hardware
// cvt.rn.f16x2.e2m1x2 matches the reference kvalues_mxfp4 (+0) bit-for-bit.
__device__ __forceinline__ uint32_t sanitize_e2m1x8(uint32_t w) {
    uint32_t nz = w & 0x77777777u;
    uint32_t any = (nz | (nz >> 1) | (nz >> 2)) & 0x11111111u;
    return w & (0x77777777u | (any << 3));
}

// One element of a 288-byte NVFP4 K/V row, rounded to BF16 like the
// reference kernel's BF16 cache values.
__device__ __forceinline__ float nvfp4_kv_element(const uint8_t *row, int elem) {
    const uint8_t *blk = row + (elem / ::nvfp4::QK) * ::nvfp4::BLOCK_BYTES;
    const auto &b = *reinterpret_cast<const ::nvfp4::Block *>(blk);
    return float(BF(::nvfp4::value(b, elem % ::nvfp4::QK)));
}

// Eight contiguous K/V elements. The element offset must be a multiple of 8,
// so all eight codes share one 16-element sub-block scale.
__device__ __forceinline__ uint4 nvfp4_kv_load8_u4(const uint8_t *row, int elem) {
    const uint8_t *blk = row + (elem / ::nvfp4::QK) * ::nvfp4::BLOCK_BYTES;
    const int sub = (elem % ::nvfp4::QK) / ::nvfp4::SUB;
    const bool high = (elem % ::nvfp4::SUB) >= ::nvfp4::SUB / 2;
    const float sc = ::nvfp4::ue4m3_full(blk[sub]);
    const uint8_t *qs = blk + ::nvfp4::SUB_BLOCKS + sub * (::nvfp4::SUB / 2);
    uint32_t q0, q1;
    memcpy(&q0, qs, 4);
    memcpy(&q1, qs + 4, 4);
    if (high) {
        q0 >>= 4;
        q1 >>= 4;
    }
    q0 = sanitize_e2m1x8(q0 & 0x0f0f0f0fu);
    q1 = sanitize_e2m1x8(q1 & 0x0f0f0f0fu);
    float2 f0 = native_pair(uint8_t(q0 | (q0 >> 4)));
    float2 f1 = native_pair(uint8_t((q0 >> 16) | (q0 >> 20)));
    float2 f2 = native_pair(uint8_t(q1 | (q1 >> 4)));
    float2 f3 = native_pair(uint8_t((q1 >> 16) | (q1 >> 20)));
    __nv_bfloat162 p[4] = {
        __floats2bfloat162_rn(sc * f0.x, sc * f0.y),
        __floats2bfloat162_rn(sc * f1.x, sc * f1.y),
        __floats2bfloat162_rn(sc * f2.x, sc * f2.y),
        __floats2bfloat162_rn(sc * f3.x, sc * f3.y),
    };
    uint4 v;
    memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ void nvfp4_kv_load8(const uint8_t *row, int elem, BF out[8]) {
    uint4 v = nvfp4_kv_load8_u4(row, elem);
    memcpy(out, &v, sizeof(v));
}

// Two contiguous BF16 values packed as one 32-bit word, matching the
// unsigned* view of a legacy BF16 cache row.
__device__ __forceinline__ unsigned nvfp4_kv_pair(const uint8_t *row, int elem) {
    const uint8_t *blk = row + (elem / ::nvfp4::QK) * ::nvfp4::BLOCK_BYTES;
    const int sub = (elem % ::nvfp4::QK) / ::nvfp4::SUB;
    const int in_sub = elem % ::nvfp4::SUB;
    const bool high = in_sub >= ::nvfp4::SUB / 2;
    const int j = in_sub % (::nvfp4::SUB / 2);
    const float sc = ::nvfp4::ue4m3_full(blk[sub]);
    const uint8_t *qs = blk + ::nvfp4::SUB_BLOCKS + sub * (::nvfp4::SUB / 2) + j;
    uint32_t raw = uint32_t(qs[0]) | (uint32_t(qs[1]) << 8);
    if (high)
        raw >>= 4;
    raw = sanitize_e2m1x8(raw & 0x0f0fu);
    float2 f = native_pair(uint8_t(raw | (raw >> 4)));
    __nv_bfloat162 p = __floats2bfloat162_rn(sc * f.x, sc * f.y);
    unsigned bits;
    memcpy(&bits, &p, sizeof(bits));
    return bits;
}

// Decode two pairs (elem, elem+1) and (elem+8, elem+9) from the same
// 16-element NVFP4 sub-block (elem % 16 in {0, 2, 4, 6}) in one 16-bit load.
__device__ __forceinline__ void nvfp4_kv_pair_lo_hi(const uint8_t *row, int elem, unsigned &b0,
                                                    unsigned &b4) {
    const uint8_t *blk = row + (elem / ::nvfp4::QK) * ::nvfp4::BLOCK_BYTES;
    const int sub = (elem % ::nvfp4::QK) / ::nvfp4::SUB;
    const int j = elem % (::nvfp4::SUB / 2);
    const float sc = ::nvfp4::ue4m3_full(blk[sub]);
    const uint8_t *qs = blk + ::nvfp4::SUB_BLOCKS + sub * (::nvfp4::SUB / 2) + j;
    uint16_t raw;
    memcpy(&raw, qs, 2);
    uint32_t clean = sanitize_e2m1x8(raw);
    float2 f0 = native_pair(uint8_t(clean));
    float2 f1 = native_pair(uint8_t(clean >> 8));
    __nv_bfloat162 p0 = __floats2bfloat162_rn(sc * f0.x, sc * f1.x);
    __nv_bfloat162 p4 = __floats2bfloat162_rn(sc * f0.y, sc * f1.y);
    memcpy(&b0, &p0, sizeof(b0));
    memcpy(&b4, &p4, sizeof(b4));
}

// K/V row writer for NVFP4: four K blocks then four V blocks in 288 bytes.
// One thread per element (512 threads/row, 16 threads per 16-element sub-block).
__global__ void cache_rows_nvfp4(const float *k, const float *v, uint8_t *kv_layer, int rows_n,
                                 int start, const int *position, const Lane *lanes, int layer) {
    int row = blockIdx.x;
    if (row >= rows_n)
        return;
    int t = threadIdx.x;
    int block = t >> 6;
    int sub = (t >> 4) & 3;
    int in_sub = t & 15;
    float x = block < ::nvfp4::KV_BLOCKS
                  ? k[size_t(row) * 256 + block * ::nvfp4::QK + (t & 63)]
                  : v[size_t(row) * 256 + (block - ::nvfp4::KV_BLOCKS) * ::nvfp4::QK + (t & 63)];
    unsigned mask = (t & 16) ? 0xffff0000u : 0x0000ffffu;
    float amax = fabsf(x);
    if (!(amax >= 0.f))
        amax = 0.f;
#pragma unroll
    for (int d = 8; d; d >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, d));
    uint8_t ue = ::nvfp4::fp32_to_ue4m3(amax / 6.0f);
    float scale = ::nvfp4::ue4m3_to_fp32(ue);
    uint8_t code = ::nvfp4::e2m1_index(x, scale);
    uint8_t hi = __shfl_xor_sync(mask, code, 8);

    uint8_t *dst;
    if (lanes) {
        const auto &l = lanes[row];
        int lrow = l.position - (layer == 8);
        dst = reinterpret_cast<uint8_t *>(l.kv) +
              (size_t(layer) * l.capacity + lrow) * ::nvfp4::KV_ROW_BYTES;
    } else {
        int lrow = (position ? *position : start) + row;
        dst = kv_layer + size_t(lrow) * ::nvfp4::KV_ROW_BYTES;
    }
    auto *blk = reinterpret_cast<::nvfp4::Block *>(dst + block * ::nvfp4::BLOCK_BYTES);
    if (!in_sub)
        blk->d[sub] = ue;
    if (in_sub < 8)
        blk->qs[sub * 8 + in_sub] = uint8_t(code | (hi << 4));
}

inline void write_cache_rows_nvfp4(const float *k, const float *v, uint8_t *kv_layer, int n,
                                   int start, const int *position, const Lane *lanes = nullptr,
                                   int layer = 0) {
    if (n <= 0)
        return;
    cache_rows_nvfp4<<<n, 512>>>(k, v, kv_layer, n, start, position, lanes, layer);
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

// NVFP4 K/V variant of attention with the same FP32 accumulation order.
// The cache pointer is the layer base (row stride 288 bytes); lanes carry
// their own base and capacity.
template <int Heads = 1>
__global__ void attention_nvfp4(const float *q, const uint8_t *kv, float *out, int length,
                                const int *position = nullptr, const int *selected = nullptr,
                                const Lane *lanes = nullptr, int layer = 0) {
    const uint8_t *base = kv;
    length = (position ? *position + 1 : length) + blockIdx.y;
    if (lanes) {
        const auto &l = lanes[blockIdx.y];
        base = reinterpret_cast<const uint8_t *>(l.kv) +
               size_t(layer) * l.capacity * ::nvfp4::KV_ROW_BYTES;
        length = l.position + 1;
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
        int row = selected ? selected[s] : s;
        const uint8_t *kr = base + size_t(row) * ::nvfp4::KV_ROW_BYTES;
        float dot[Heads] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float key = nvfp4_kv_element(kr, i * 32 + lane);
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
        int row = selected ? selected[s] : s;
        float v = nvfp4_kv_element(base + size_t(row) * ::nvfp4::KV_ROW_BYTES, 256 + t);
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
        length = l.position + 1;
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
        length = l.position + 1;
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

__global__ void score_keys_nvfp4(const float *q, const uint8_t *kv, float *scores, int length,
                                 const int *position, const int *selected, const Lane *lanes,
                                 int layer) {
    int row = blockIdx.y;
    const uint8_t *base = kv;
    length = (position ? *position + 1 : length) + row;
    if (lanes) {
        const auto &l = lanes[row];
        base = reinterpret_cast<const uint8_t *>(l.kv) +
               size_t(layer) * l.capacity * ::nvfp4::KV_ROW_BYTES;
        length = l.position + 1;
    }
    int key = blockIdx.x * 8 + threadIdx.x / 32;
    if (key >= length)
        return;
    int lane = threadIdx.x % 32, first = row * 16 + blockIdx.z * 4;
    int idx = length > WINDOW ? selected[row * WINDOW + key] : key;
    float dot[4] = {};
    const uint8_t *kr = base + size_t(idx) * ::nvfp4::KV_ROW_BYTES;
#pragma unroll
    for (int d = lane; d < 256; d += 32) {
        float k = nvfp4_kv_element(kr, d);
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

__global__ void mix_values_nvfp4(const float *scores, const uint8_t *kv, float *out, int length,
                                 const int *position, const int *selected, const Lane *lanes,
                                 int layer) {
    int row = blockIdx.y, head = row * 16 + blockIdx.x, t = threadIdx.x;
    const uint8_t *base = kv;
    length = (position ? *position + 1 : length) + row;
    if (lanes) {
        const auto &l = lanes[row];
        base = reinterpret_cast<const uint8_t *>(l.kv) +
               size_t(layer) * l.capacity * ::nvfp4::KV_ROW_BYTES;
        length = l.position + 1;
    }
    __shared__ float p[WINDOW];
    __shared__ int source[WINDOW];
    bool sparse = length > WINDOW;
    length = min(length, WINDOW);
    float hi = -INFINITY, sum = 0, acc = 0;
    for (int i = t; i < length; i += 256) {
        source[i] = sparse ? selected[row * WINDOW + i] : i;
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
    for (int i = 0; i < length; i++) {
        float v = nvfp4_kv_element(base + size_t(source[i]) * ::nvfp4::KV_ROW_BYTES, 256 + t);
        acc = fmaf(p[i], v, acc);
    }
    out[head * 256 + t] = bf(acc / sum);
}

inline void decode_attention_nvfp4(const float *q, const uint8_t *kv, float *out, float *scores,
                                   int n, int length, const int *position, const int *selected,
                                   const Lane *lanes = nullptr, int layer = 0) {
    score_keys_nvfp4<<<dim3(WINDOW / 8, n, 4), 256>>>(q, kv, scores, length, position, selected,
                                                      lanes, layer);
    mix_values_nvfp4<<<dim3(16, n), 256>>>(scores, kv, out, length, position, selected, lanes,
                                           layer);
}

// Dense prefill cuBLAS attention wants contiguous BF16 rows. Decode n rows
// of one NVFP4 K/V layer into the existing scratch layout [row, 512 BF].
__global__ void dequantize_kv_nvfp4(const uint8_t *kv_layer, BF *out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    int row = i / 512, elem = i % 512;
    out[i] = BF(nvfp4_kv_element(kv_layer + size_t(row) * ::nvfp4::KV_ROW_BYTES, elem));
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

template <bool Routed> __device__ inline float activation(float x);

// The expert id selects a matrix on device. No expansion of the 512 banks
// to BF16 and no host/device round trip for routing.
template <bool Second, bool Native, bool Pair, bool Dual = false>
__device__ __forceinline__ void expert_rows(const uint8_t *w, const uint8_t *scales, const float *x,
                                            int expert, float *y, int rows, int cols, int peer) {
    static_assert(!Dual || (Native && !Pair));
    if constexpr (Native) {
        rows = Second ? 768 : 4096;
        cols = Second ? 4096 : 768;
    }
    int slot = blockIdx.y, r = (blockIdx.z * gridDim.x + blockIdx.x) * 8 + threadIdx.x / 32 * (Dual ? 2 : 1),
        lane = threadIdx.x & 31;
    int row = expert * rows + r;
    const uint32_t *p =
        reinterpret_cast<const uint32_t *>(w) + size_t(row & ~7) * (cols / 8) + (row & 7) * 16;
    scales += (row & ~7) * (cols / 32) + (row & 7) * 4;
    const float *in = x + (Second ? slot : slot / 10) * cols;
    float acc = 0, peer_acc = 0;
#pragma unroll (Dual && Second ? 2 : 3)
    for (int i = lane; i < cols / 8; i += 32) {
        int stripe = (i / 16) * 128;
        int word = stripe + (lane % 4) * 4 + (lane / 4 % 4);
        int scale = stripe / 4 + lane / 4 % 4;
        uint32_t bits = __ldcs(p + word);
        float coeff = ue8m0(scales[scale]);
        // Four warps cover one eight-row panel, so the adjacent row stays in this stripe.
        uint32_t bits2 = Dual ? __ldcs(p + word + 16) : 0;
        float coeff2 = Dual ? ue8m0(scales[scale + 4]) : coeff;
        // Two vector loads per lane rather than eight strided scalar loads.
        // Both the 768 and 4096 element activation rows are 16-byte aligned.
        alignas(16) float act[8], other[8];
        memcpy(act, __builtin_assume_aligned(in + i * 8, 16), sizeof(act));
        if constexpr (Pair) {
            const float *p2 = x + (Second ? peer : peer / 10) * cols;
            memcpy(other, __builtin_assume_aligned(p2 + i * 8, 16), sizeof(other));
        }
        float dot = 0, peer_dot = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            uint8_t byte = bits >> (8 * j);
            float2 f = Native ? native_pair(byte) : __bfloat1622float2(fp4_pair(byte));
            dot = fmaf(f.x, act[2 * j], dot);
            dot = fmaf(f.y, act[2 * j + 1], dot);
            if constexpr (Pair) {
                peer_dot = fmaf(f.x, other[2 * j], peer_dot);
                peer_dot = fmaf(f.y, other[2 * j + 1], peer_dot);
            } else if constexpr (Dual) {
                float2 g = native_pair(bits2 >> (8 * j));
                peer_dot = fmaf(g.x, act[2 * j], peer_dot);
                peer_dot = fmaf(g.y, act[2 * j + 1], peer_dot);
            }
        }
        acc = fmaf(dot, coeff, acc);
        if constexpr (Pair || Dual)
            peer_acc = fmaf(peer_dot, coeff2, peer_acc);
    }
    acc = warp_sum(acc);
    if constexpr (Pair || Dual)
        peer_acc = warp_sum(peer_acc);
    if (!lane) {
        // Preserve the projection's BF16 rounding before the routed activation.
        y[slot * rows + r] = Native && !Second ? activation<true>(bf(acc)) : bf(acc);
        if constexpr (Pair || Dual)
            y[Dual ? slot * rows + r + 1 : peer * rows + r] =
                !Second ? activation<true>(bf(peer_acc)) : bf(peer_acc);
    }
}

template <bool Second>
__global__ void expert_two_rows(const uint8_t *w, const uint8_t *scales, const float *x,
                                const Route *route, float *y) {
    int expert = route[blockIdx.y / 10].id[blockIdx.y % 10];
    expert_rows<Second, true, false, true>(w, scales, x, expert, y, 0, 0, 0);
}

template <bool Second, bool Native = false, bool Reuse = false>
__global__ void expert_mv(const uint8_t *w, const uint8_t *scales, const float *x,
                          const Route *route, float *y, int rows, int cols) {
    int token = blockIdx.y / 10;
    int expert = route[token].id[blockIdx.y % 10];
    if constexpr (Reuse) {
        static_assert(Native);
        // Top-10 IDs are distinct within a row. The even token owns each shared expert.
        int peer = token ^ 1, lane = threadIdx.x & 31;
        if (peer < gridDim.y / 10) {
            unsigned matches = __ballot_sync(0xffffffff, lane < 10 && route[peer].id[lane] == expert);
            if (matches) {
                if (!(token & 1))
                    expert_rows<Second, true, true>(w, scales, x, expert, y, rows, cols,
                                                    peer * 10 + __ffs(matches) - 1);
                return;
            }
        }
    }
    expert_rows<Second, Native, false>(w, scales, x, expert, y, rows, cols, 0);
}

namespace sparse_w2 {
constexpr int rows = 768, cols = 4096, tiles = rows / 64;
constexpr int panel_bytes = 8 * (cols / 2);

// Transpose eight 8-row panels in place, keeping each 128-column stripe disjoint.
__global__ void pack(uint8_t *w) {
    int tile = blockIdx.x, stripe = blockIdx.y, t = threadIdx.x;
    __shared__ unsigned panel[64][17];
    w += tile * 64 * (cols / 2) + stripe * 512;
    auto src = reinterpret_cast<const unsigned *>(w);
    for (int i = t; i < 64 * 16; i += 256)
        panel[i / 16][i % 16] = src[i / 128 * cols + i % 128];
    __syncthreads();
    for (int i = t; i < 128 * 32; i += 256) {
        int k = i / 32, r = (i % 32) / 8 * 16 + i % 8;
        int word = (k / 8 % 4) * 4 + k / 32, shift = (k % 8) * 4;
        unsigned lo = panel[r][word] >> shift, hi = panel[r + 8][word] >> shift;
        w[k % 8 * panel_bytes + k / 8 * 32 + i % 32] = (lo & 15) | (hi << 4);
    }
}

// Each warp follows one lane of the native dot product across 64 output rows.
__device__ __forceinline__ void project_impl(const uint8_t *__restrict__ packed,
                                             const uint8_t *__restrict__ scales,
                                             const float *__restrict__ x, const Route *route,
                                             float *y) {
    int slot = blockIdx.y, expert = route[slot / 10].id[slot % 10];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int tile = expert * tiles + blockIdx.x, row = lane / 8 * 16 + lane % 8;
    auto w = packed + tile * 64 * (cols / 2) + lane;
    // Load each scale once. The padding puts successive row pairs on different banks.
    constexpr int panel = cols / 4;
    __shared__ __align__(16) uint8_t factors[8][panel + 16];
    int t = threadIdx.x;
    memcpy(__builtin_assume_aligned(factors[t / 64] + t % 64 * 16, 16),
           __builtin_assume_aligned(scales + tile * 8 * panel + t * 16, 16), 16);
    __syncthreads();
    x += slot * cols;
    float2 acc[2] = {};
#pragma unroll 1
    for (int base = 0; base < cols; base += 256) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int k = base + (warp + 16 * h) * 8;
            int scale = k / 128 * 32 + k / 32 % 4 + row % 8 * 4;
            float lo = ue8m0(factors[row / 8][scale]), hi = ue8m0(factors[row / 8 + 1][scale]);
            alignas(16) float act[8];
            memcpy(act, __builtin_assume_aligned(x + k, 16), sizeof(act));
            float2 dot = {};
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float a = act[j];
                if (a != 0.f) {
                    float2 f = native_pair(w[k * 4 + j * panel_bytes]);
                    dot.x = fmaf(f.x, a, dot.x);
                    dot.y = fmaf(f.y, a, dot.y);
                }
            }
            acc[h].x = fmaf(dot.x, lo, acc[h].x);
            acc[h].y = fmaf(dot.y, hi, acc[h].y);
        }
    }
    // Fold distance 16 first, then reproduce the remaining native XOR reduction.
    __shared__ float partial[64][17];
    partial[row][warp] = acc[0].x + acc[1].x;
    partial[row + 8][warp] = acc[0].y + acc[1].y;
    __syncthreads();
    for (int r = threadIdx.x / 16; r < 64; r += 32) {
        float sum = partial[r][lane % 16];
        for (int d = 8; d; d >>= 1)
            sum += __shfl_xor_sync(0xffffffff, sum, d, 16);
        if (!(lane % 16))
            y[slot * rows + blockIdx.x * 64 + r] = bf(sum);
    }
}

// Keep target-only non-templated symbol _ZN9sparse_w27projectE for spark_decode.py.
__global__ void project(const uint8_t *__restrict__ packed, const uint8_t *__restrict__ scales,
                        const float *__restrict__ x, const Route *route, float *y) {
    project_impl(packed, scales, x, route, y);
}

// Separate symbol for the MTP draft layer W2 so target W2 counters stay untouched.
__global__ void project_draft(const uint8_t *__restrict__ packed,
                              const uint8_t *__restrict__ scales, const float *__restrict__ x,
                              const Route *route, float *y) {
    project_impl(packed, scales, x, route, y);
}
} // namespace sparse_w2

template <bool Routed> __device__ inline float activation(float x) {
    if (!(x > 0.f))
        return 0.f;
    float a = 16.f * tanhf(x / 16.f);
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
