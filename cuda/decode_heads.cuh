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
template <bool Dense, int Heads>
__global__ void score_nvfp4(const float *__restrict__ q, const uint8_t *kv,
                            float *__restrict__ scores, const int *position,
                            const int *selected, const Lane *lanes, int layer) {
    int row = blockIdx.y;
    int length = lanes ? lanes[row].position + 1 : *position + row + 1;
    const uint8_t *base = kv;
    if (lanes)
        base = reinterpret_cast<const uint8_t *>(lanes[row].kv) +
               size_t(layer) * lanes[row].capacity * ::nvfp4::KV_ROW_BYTES;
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
        const uint8_t *kr = base + size_t(idx) * ::nvfp4::KV_ROW_BYTES;
        float dot[Heads] = {};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float k = nvfp4_kv_element(kr, i * 32 + lane);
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

template <bool Dense, int Unroll, int Parts>
__global__ void mix_nvfp4(const float *scores, const uint8_t *kv, float *out,
                          const int *position, const int *selected, const Lane *lanes, int layer) {
    int row = blockIdx.y, head = row * 16 + blockIdx.x, t = threadIdx.x;
    int length = lanes ? lanes[row].position + 1 : *position + row + 1;
    const uint8_t *base = kv;
    if (lanes)
        base = reinterpret_cast<const uint8_t *>(lanes[row].kv) +
               size_t(layer) * lanes[row].capacity * ::nvfp4::KV_ROW_BYTES;
    __shared__ float p[WINDOW];
    __shared__ int source[Dense ? 1 : WINDOW];
    bool sparse = length > WINDOW;
    length = min(length, WINDOW);
    float hi = -INFINITY, sum = 0;
    for (int i = t; i < length; i += 256) {
        if constexpr (!Dense)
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
    if (t >= 256 / Parts)
        return;
    int d = blockIdx.z * (256 / Parts) + t;
    float acc = 0;
#pragma unroll(Unroll)
    for (int i = 0; i < length; ++i) {
        int idx = Dense ? i : source[i];
        float v = nvfp4_kv_element(base + size_t(idx) * ::nvfp4::KV_ROW_BYTES, 256 + d);
        acc = fmaf(p[i], v, acc);
    }
    out[head * 256 + d] = bf(acc / sum);
}

template <bool Dense, int Heads, int Keys, int Unroll, int Parts>
inline void run_nvfp4(const float *q, const uint8_t *kv, float *out, float *scores, int n,
                      const int *position, const int *selected, const Lane *lanes, int layer) {
    score_nvfp4<Dense, Heads>
        <<<dim3(Keys / 8, n, 16 / Heads), 256>>>(q, kv, scores, position, selected, lanes, layer);
    mix_nvfp4<Dense, Unroll, Parts>
        <<<dim3(16, n, Parts), 256>>>(scores, kv, out, position, selected, lanes, layer);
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
