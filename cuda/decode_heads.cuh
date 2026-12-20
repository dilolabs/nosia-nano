#pragma once
#include "ops.cuh"
#include <cassert>

namespace decode_heads {
constexpr int mode(bool dense, int rows) {
    if (dense)
        return rows == 1 ? 8 : rows == 2 ? 6 : 1;
    return rows <= 5 ? 7 : rows == 7 ? 2 : 1;
}

// A graph is reused at many positions. Limit the grid at capture, then
// advance by a whole grid if the current request has more keys.
template <bool Dense, int Heads>
__global__ void score(const float *__restrict__ q, const BF *kv, float *__restrict__ scores,
                      const int *position, const int *selected, const Lane *lanes, int layer) {
    int row = blockIdx.y;
    int length = lanes ? lanes[row].position + 1 : *position + row + 1;
    if (lanes)
        kv = lanes[row].kv + kv_offset(layer, lanes[row].capacity);
    int lane = threadIdx.x % 32, first = row * 16 + blockIdx.z * Heads;
    int key = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (key >= length)
        return;
    float query[Heads][8];
#pragma unroll
    for (int h = 0; h < Heads; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i)
            query[h][i] = q[(first + h) * 256 + i * 32 + lane];
    for (; key < min(length, WINDOW); key += gridDim.x * blockDim.x / 32) {
        int idx = !Dense && length > WINDOW ? selected[row * WINDOW + key] : key;
        float dot[Heads] = {};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float k = float(kv[idx * 512 + i * 32 + lane]);
#pragma unroll
            for (int h = 0; h < Heads; ++h)
                dot[h] = fmaf(query[h][i], k, dot[h]);
        }
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
            float value = warp_sum(dot[h]) * .0625f;
            if (!lane)
                scores[(first + h) * WINDOW + key] = value;
        }
    }
}

// Keep the 256-thread softmax reduction and the serial FMA order in each
// channel. Dense graphs can load directly from contiguous cache positions.
template <bool Dense, int Unroll, int Parts>
__global__ void mix(const float *scores, const BF *kv, float *out, const int *position,
                    const int *selected, const Lane *lanes, int layer) {
    int row = blockIdx.y, head = row * 16 + blockIdx.x, t = threadIdx.x;
    int length = lanes ? lanes[row].position + 1 : *position + row + 1;
    if (lanes)
        kv = lanes[row].kv + kv_offset(layer, lanes[row].capacity);
    __shared__ float p[WINDOW];
    __shared__ int source[Dense ? 1 : WINDOW];
    bool sparse = length > WINDOW;
    length = min(length, WINDOW);
    float hi = -INFINITY, sum = 0;
    for (int i = t; i < length; i += 256) {
        if constexpr (!Dense)
            source[i] = (sparse ? selected[row * WINDOW + i] : i) * 512;
        p[i] = scores[head * WINDOW + i];
        hi = fmaxf(hi, p[i]);
    }
    hi = reduce<true>(hi);
    for (int i = t; i < length; i += 256) {
        p[i] = expf(p[i] - hi);
        sum += p[i];
    }
    sum = reduce(sum);
    if (t >= 256 / Parts)
        return;
    int d = blockIdx.z * (256 / Parts) + t;
    float acc = 0;
#pragma unroll(Unroll)
    for (int i = 0; i < length; ++i)
        acc = fmaf(p[i], float(kv[(Dense ? i * 512 : source[i]) + 256 + d]), acc);
    out[head * 256 + d] = bf(acc / sum);
}

template <bool Dense, int Heads, int Keys, int Unroll, int Parts>
inline void run(const float *q, const BF *kv, float *out, float *scores, int n, const int *position,
                const int *selected, const Lane *lanes, int layer) {
    score<Dense, Heads>
        <<<dim3(Keys / 8, n, 16 / Heads), 256>>>(q, kv, scores, position, selected, lanes, layer);
    mix<Dense, Unroll, Parts>
        <<<dim3(16, n, Parts), 256>>>(scores, kv, out, position, selected, lanes, layer);
}

template <bool Dense>
inline void dispatch(int mode, const float *q, const BF *kv, float *out, float *scores, int n,
                     const int *position, const int *selected, const Lane *lanes, int layer) {
    using F = decltype(&run<Dense, 4, 256, 8, 1>);
    constexpr F kernels[] = {
        run<Dense, 4, 128, 8, 1>,  run<Dense, 4, 256, 8, 1>,  run<Dense, 4, 512, 8, 1>,
        run<Dense, 4, 1024, 8, 1>, run<Dense, 2, 256, 16, 1>, run<Dense, 4, 256, 16, 1>,
        run<Dense, 4, 512, 32, 1>, run<Dense, 4, 512, 16, 2>, run<Dense, 4, 512, 16, 4>,
    };
    assert(mode >= 1 && mode <= 9);
    kernels[mode - 1](q, kv, out, scores, n, position, selected, lanes, layer);
}

inline void launch(int mode, bool dense, const float *q, const BF *kv, float *out, float *scores,
                   int n, const int *position, const int *selected, const Lane *lanes, int layer) {
    auto call = dense ? dispatch<true> : dispatch<false>;
    call(mode, q, kv, out, scores, n, position, selected, lanes, layer);
}

// NVFP4 cache variants with the same reduction and accumulation order.
// Keep 8 query heads in registers per warp (4 warps/CTA, 2 head-groups),
// halving K loads vs Heads=4 while using hardware E2M1 pair conversion.
template <bool Dense, int Heads>
__global__ void score_nvfp4(const float *__restrict__ q, const uint8_t *__restrict__ kv,
                            float *__restrict__ scores, const int *position,
                            const int *__restrict__ selected, const Lane *lanes, int layer) {
    const int row = blockIdx.y;
    int length = lanes ? lanes[row].position + 1 : *position + row + 1;
    const int limit = min(length, WINDOW);
    int key = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (key >= limit)
        return;
    const uint8_t *base = kv;
    if (lanes)
        base = reinterpret_cast<const uint8_t *>(lanes[row].kv) +
               size_t(layer) * lanes[row].capacity * ::nvfp4::KV_ROW_BYTES;
    const int lane = threadIdx.x & 31;
    const int first = row * 16 + blockIdx.z * Heads;
    float query[Heads][8];
#pragma unroll
    for (int h = 0; h < Heads; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i)
            query[h][i] = q[(first + h) * 256 + i * 32 + lane];
    const int sub_bit = lane >> 4;
    const int high_nib = (lane >> 3) & 1;
    const int j = lane & 7;
    const int stride = (gridDim.x * blockDim.x) >> 5;
    const int *row_sel = selected + row * WINDOW;
    for (; key < limit; key += stride) {
        int idx = !Dense && length > WINDOW ? row_sel[key] : key;
        const uint8_t *kr = base + size_t(idx) * ::nvfp4::KV_ROW_BYTES;
        float dot[Heads] = {};
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint8_t *blk = kr + b * ::nvfp4::BLOCK_BYTES;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                int sub = p * 2 + sub_bit;
                float sc = ::nvfp4::ue4m3_full(blk[sub]);
                uint8_t byte = uint8_t(sanitize_e2m1x8(blk[::nvfp4::SUB_BLOCKS + sub * 8 + j]));
                float2 f = native_pair(byte);
                float k = float(BF(sc * (high_nib ? f.y : f.x)));
                int idx_i = b * 2 + p;
#pragma unroll
                for (int h = 0; h < Heads; ++h)
                    dot[h] = fmaf(query[h][idx_i], k, dot[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
            float value = warp_sum(dot[h]) * .0625f;
            if (!lane)
                scores[(first + h) * WINDOW + key] = value;
        }
    }
}

// Exact 256-thread softmax reduction over H=8 heads into shared p[8][WINDOW].
template <int Threads>
__device__ __forceinline__ void softmax_nvfp4_8(const float *__restrict__ row_scores, int length,
                                                float (*p)[WINDOW], float *sum_s) {
    constexpr int H = 8;
    constexpr int Stride256 = 256 / Threads;
    constexpr int Warps = Threads / 32;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float hi_s[H];
    __shared__ float red[H][8];

    float hi_acc[H][Stride256];
#pragma unroll
    for (int h = 0; h < H; ++h)
#pragma unroll
        for (int s = 0; s < Stride256; ++s)
            hi_acc[h][s] = -INFINITY;

    for (int i = t; i < length; i += 256) {
#pragma unroll
        for (int s = 0; s < Stride256; ++s) {
            int idx = i + s * Threads;
            if (idx < length) {
#pragma unroll
                for (int h = 0; h < H; ++h) {
                    float v = row_scores[h * WINDOW + idx];
                    p[h][idx] = v;
                    hi_acc[h][s] = fmaxf(hi_acc[h][s], v);
                }
            }
        }
    }
#pragma unroll
    for (int h = 0; h < H; ++h) {
#pragma unroll
        for (int s = 0; s < Stride256; ++s) {
            float v = hi_acc[h][s];
#pragma unroll
            for (int d = 16; d; d >>= 1)
                v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, d));
            if (!lane)
                red[h][s * Warps + warp] = v;
        }
    }
    __syncthreads();
    if (t < 32) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            float v = t < 8 ? red[h][t] : -INFINITY;
#pragma unroll
            for (int d = 16; d; d >>= 1)
                v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, d));
            if (!t)
                hi_s[h] = v;
        }
    }
    __syncthreads();

    float sum_acc[H][Stride256];
#pragma unroll
    for (int h = 0; h < H; ++h)
#pragma unroll
        for (int s = 0; s < Stride256; ++s)
            sum_acc[h][s] = 0.f;

    for (int i = t; i < length; i += 256) {
#pragma unroll
        for (int s = 0; s < Stride256; ++s) {
            int idx = i + s * Threads;
            if (idx < length) {
#pragma unroll
                for (int h = 0; h < H; ++h) {
                    float e = expf(p[h][idx] - hi_s[h]);
                    p[h][idx] = e;
                    sum_acc[h][s] += e;
                }
            }
        }
    }
#pragma unroll
    for (int h = 0; h < H; ++h) {
#pragma unroll
        for (int s = 0; s < Stride256; ++s) {
            float v = sum_acc[h][s];
#pragma unroll
            for (int d = 16; d; d >>= 1)
                v += __shfl_xor_sync(0xffffffff, v, d);
            if (!lane)
                red[h][s * Warps + warp] = v;
        }
    }
    __syncthreads();
    if (t < 32) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            float v = t < 8 ? red[h][t] : 0.f;
#pragma unroll
            for (int d = 16; d; d >>= 1)
                v += __shfl_xor_sync(0xffffffff, v, d);
            if (!t)
                sum_s[h] = v;
        }
    }
    __syncthreads();
}

// Share NVFP4 V loads and dequantization across 8 query heads while preserving
// exact 256-thread softmax reduction and serial FMA accumulation order.
template <bool Dense, int SubBlocks, int ChPerThread, int Tile>
__global__ void mix_nvfp4_tiled(const float *__restrict__ scores, const uint8_t *__restrict__ kv,
                                float *__restrict__ out, const int *position,
                                const int *__restrict__ selected, const Lane *lanes, int layer) {
    constexpr int H = 8;
    constexpr int Ch = SubBlocks * 16;
    constexpr int Groups = Ch / ChPerThread;
    constexpr int Threads = H * Groups;
    static_assert(ChPerThread == 1 || ChPerThread == 2 || ChPerThread == 4);
    static_assert(Threads <= 256 && 256 % Threads == 0);
    constexpr int Stride = ChPerThread == 1 ? (Ch + 1) : (Ch / 2 + 1);

    extern __shared__ float smem[];
    float (*p)[WINDOW] = reinterpret_cast<float (*)[WINDOW]>(smem);
    __shared__ float sum_s[H];

    const int sb_base = blockIdx.x * SubBlocks;
    const int row = blockIdx.y;
    const int h_base = blockIdx.z * H;
    const int t = threadIdx.x;

    int length = lanes ? lanes[row].position + 1 : *position + row + 1;
    const uint8_t *base = kv;
    if (lanes)
        base = reinterpret_cast<const uint8_t *>(lanes[row].kv) +
               size_t(layer) * lanes[row].capacity * ::nvfp4::KV_ROW_BYTES;
    const bool sparse = length > WINDOW;
    length = min(length, WINDOW);
    const int *row_sel = selected + row * WINDOW;

    softmax_nvfp4_8<Threads>(scores + (row * 16 + h_base) * WINDOW, length, p, sum_s);

    const int my_h = t / Groups;
    const int my_g = t % Groups;
    const float *my_p = p[my_h];
    float acc[ChPerThread] = {};

    constexpr int UnitsPerKey = SubBlocks * 2;
    for (int i0 = 0; i0 < length; i0 += Tile) {
        const int tlen = min(Tile, length - i0);
        for (int u = t; u < tlen * UnitsPerKey; u += Threads) {
            int k = u / UnitsPerKey;
            int rem = u % UnitsPerKey;
            int sb_loc = rem >> 1;
            int half = rem & 1;
            int sb = sb_base + sb_loc;
            int blk = sb >> 2, sub = sb & 3;
            int scale_off = 144 + blk * ::nvfp4::BLOCK_BYTES + sub;
            int qs_off =
                144 + blk * ::nvfp4::BLOCK_BYTES + ::nvfp4::SUB_BLOCKS + sub * 8 + half * 4;
            int idx = Dense ? (i0 + k) : (sparse ? row_sel[i0 + k] : (i0 + k));
            const uint8_t *rptr = base + size_t(idx) * ::nvfp4::KV_ROW_BYTES;
            float sc = ::nvfp4::ue4m3_full(rptr[scale_off]);
            uint32_t qword;
            memcpy(&qword, rptr + qs_off, 4);
            qword = sanitize_e2m1x8(qword);
            if constexpr (ChPerThread == 1) {
                float (*v_tile)[Stride] = reinterpret_cast<float (*)[Stride]>(smem + H * WINDOW);
                int c0 = sb_loc * 16 + half * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = native_pair((qword >> (8 * j)) & 0xffu);
                    v_tile[k][c0 + j] = float(BF(sc * f.x));
                    v_tile[k][c0 + 8 + j] = float(BF(sc * f.y));
                }
            } else {
                __nv_bfloat162 (*v_tile)[Stride] =
                    reinterpret_cast<__nv_bfloat162 (*)[Stride]>(smem + H * WINDOW);
                float2 f0 = native_pair(qword & 0xffu);
                float2 f1 = native_pair((qword >> 8) & 0xffu);
                float2 f2 = native_pair((qword >> 16) & 0xffu);
                float2 f3 = native_pair(qword >> 24);
                int p0 = sb_loc * 8 + half * 2;
                v_tile[k][p0 + 0] = __floats2bfloat162_rn(sc * f0.x, sc * f1.x);
                v_tile[k][p0 + 1] = __floats2bfloat162_rn(sc * f2.x, sc * f3.x);
                v_tile[k][p0 + 4] = __floats2bfloat162_rn(sc * f0.y, sc * f1.y);
                v_tile[k][p0 + 5] = __floats2bfloat162_rn(sc * f2.y, sc * f3.y);
            }
        }
        __syncthreads();
        if constexpr (ChPerThread == 1) {
            float (*v_tile)[Stride] = reinterpret_cast<float (*)[Stride]>(smem + H * WINDOW);
#pragma unroll 16
            for (int k = 0; k < tlen; ++k)
                acc[0] = fmaf(my_p[i0 + k], v_tile[k][my_g], acc[0]);
        } else if constexpr (ChPerThread == 2) {
            __nv_bfloat162 (*v_tile)[Stride] =
                reinterpret_cast<__nv_bfloat162 (*)[Stride]>(smem + H * WINDOW);
#pragma unroll 16
            for (int k = 0; k < tlen; ++k) {
                float prob = my_p[i0 + k];
                float2 vv = __bfloat1622float2(v_tile[k][my_g]);
                acc[0] = fmaf(prob, vv.x, acc[0]);
                acc[1] = fmaf(prob, vv.y, acc[1]);
            }
        } else {
            __nv_bfloat162 (*v_tile)[Stride] =
                reinterpret_cast<__nv_bfloat162 (*)[Stride]>(smem + H * WINDOW);
#pragma unroll 16
            for (int k = 0; k < tlen; ++k) {
                float prob = my_p[i0 + k];
                float2 v0 = __bfloat1622float2(v_tile[k][my_g * 2 + 0]);
                float2 v1 = __bfloat1622float2(v_tile[k][my_g * 2 + 1]);
                acc[0] = fmaf(prob, v0.x, acc[0]);
                acc[1] = fmaf(prob, v0.y, acc[1]);
                acc[2] = fmaf(prob, v1.x, acc[2]);
                acc[3] = fmaf(prob, v1.y, acc[3]);
            }
        }
        __syncthreads();
    }

    float s = sum_s[my_h];
    int base_out = (row * 16 + h_base + my_h) * 256 + sb_base * 16 + my_g * ChPerThread;
#pragma unroll
    for (int c = 0; c < ChPerThread; ++c)
        out[base_out + c] = bf(acc[c] / s);
}

template <bool Dense, int SubBlocks, int ChPerThread, int Tile>
inline void launch_mix_nvfp4_tiled(const float *scores, const uint8_t *kv, float *out, int n,
                                   const int *position, const int *selected, const Lane *lanes,
                                   int layer) {
    constexpr int Ch = SubBlocks * 16;
    constexpr int Stride = ChPerThread == 1 ? (Ch + 1) : (Ch / 2 + 1);
    constexpr int Threads = 8 * (Ch / ChPerThread);
    constexpr size_t smem = (8 * size_t(WINDOW) + size_t(Tile) * Stride) * sizeof(float);
    static const bool configured = []() {
        if constexpr (smem > 48 * 1024)
            cudaFuncSetAttribute(mix_nvfp4_tiled<Dense, SubBlocks, ChPerThread, Tile>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        return true;
    }();
    (void)configured;
    mix_nvfp4_tiled<Dense, SubBlocks, ChPerThread, Tile>
        <<<dim3(16 / SubBlocks, n, 2), Threads, smem>>>(scores, kv, out, position, selected, lanes,
                                                        layer);
}

template <bool Dense, int Heads, int Keys, int Unroll, int Parts>
inline void run_nvfp4(const float *q, const uint8_t *kv, float *out, float *scores, int n,
                      const int *position, const int *selected, const Lane *lanes, int layer) {
    score_nvfp4<Dense, 8>
        <<<dim3(Keys / 4, n, 2), 128>>>(q, kv, scores, position, selected, lanes, layer);
    if (n == 1)
        launch_mix_nvfp4_tiled<Dense, 1, 1, 128>(scores, kv, out, n, position, selected, lanes,
                                                 layer);
    else if (n <= 3)
        launch_mix_nvfp4_tiled<Dense, 2, 1, 128>(scores, kv, out, n, position, selected, lanes,
                                                 layer);
    else if (n <= 6)
        launch_mix_nvfp4_tiled<Dense, 4, 2, 128>(scores, kv, out, n, position, selected, lanes,
                                                 layer);
    else
        launch_mix_nvfp4_tiled<Dense, 8, 4, 64>(scores, kv, out, n, position, selected, lanes,
                                                layer);
}

template <bool Dense>
inline void dispatch_nvfp4(int mode, const float *q, const uint8_t *kv, float *out,
                           float *scores, int n, const int *position, const int *selected,
                           const Lane *lanes, int layer) {
    using F = decltype(&run_nvfp4<Dense, 4, 256, 8, 1>);
    constexpr F kernels[] = {
        run_nvfp4<Dense, 4, 128, 8, 1>,  run_nvfp4<Dense, 4, 256, 8, 1>,
        run_nvfp4<Dense, 4, 512, 8, 1>,  run_nvfp4<Dense, 4, 1024, 8, 1>,
        run_nvfp4<Dense, 2, 256, 16, 1>, run_nvfp4<Dense, 4, 256, 16, 1>,
        run_nvfp4<Dense, 4, 512, 32, 1>, run_nvfp4<Dense, 4, 512, 16, 2>,
        run_nvfp4<Dense, 4, 512, 16, 4>,
    };
    assert(mode >= 1 && mode <= 9);
    kernels[mode - 1](q, kv, out, scores, n, position, selected, lanes, layer);
}

inline void launch_nvfp4(int mode, bool dense, const float *q, const uint8_t *kv, float *out,
                         float *scores, int n, const int *position, const int *selected,
                         const Lane *lanes, int layer) {
    auto call = dense ? dispatch_nvfp4<true> : dispatch_nvfp4<false>;
    call(mode, q, kv, out, scores, n, position, selected, lanes, layer);
}
} // namespace decode_heads
