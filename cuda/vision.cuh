#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <cuda_bf16.h>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math_constants.h>

namespace nc_vision {
using Bf = __nv_bfloat16;
constexpr int patch = 14, patch_elements = 3 * patch * patch, max_side = 1540;
constexpr int hidden = 2048, heads = 16, head_dim = hidden / heads, ff = 6144, output = 3072;
constexpr int layers = 30, per_layer = 9, projector = 2 + per_layer * layers, tensors = projector + 4;
constexpr int tile = 128, threads = 256;
constexpr size_t workspace_bytes = 4 << 20;

inline const char *check(cudaError_t status) {
    if (status == cudaSuccess)
        return nullptr;
    // In particular, don't leave an allocation failure in the engine thread's
    // last-error slot for the next text request.
    cudaGetLastError();
    return cudaGetErrorString(status);
}

inline const char *check(cublasStatus_t status) {
    if (status == CUBLAS_STATUS_SUCCESS)
        return nullptr;
    cudaGetLastError();
    return cublasGetStatusString(status);
}

#define NC_VISION_TRY(call)                                                                        \
    do {                                                                                           \
        if (const char *error = nc_vision::check(call))                                            \
            return error;                                                                          \
    } while (0)

inline const char *capacity(size_t bytes) {
    constexpr size_t margin = 256 << 20;
    size_t available, total;
    NC_VISION_TRY(cudaMemGetInfo(&available, &total));
    // On GB10 cached checkpoint pages are reclaimable unified memory, excluded
    // by cudaMemGetInfo. Use the same fallback as the language engine.
    if (available < margin || bytes > available - margin) {
        if (FILE *f = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            size_t kib;
            while (std::fgets(line, sizeof(line), f)) {
                if (std::sscanf(line, "MemAvailable: %zu kB", &kib) == 1) {
                    available = std::min(total, kib * 1024);
                    break;
                }
            }
            std::fclose(f);
        }
        if (available < margin || bytes > available - margin)
            return "insufficient GPU memory for vision encoder";
    }
    return nullptr;
}

// Each tensor is a contiguous BF16 array. Upload order can differ from both
// the logical order below and the order of the offsets in device memory.
inline bool valid_layout(size_t bytes, const uint64_t *offsets) {
    constexpr size_t input[] = {hidden * patch_elements, hidden};
    constexpr size_t block[] = {hidden, hidden * hidden, hidden * hidden, hidden * hidden,
                                hidden * hidden, hidden, ff * hidden, hidden * ff, ff * hidden};
    constexpr size_t tail[] = {hidden, hidden * 4 * hidden, output * hidden, output * output};
    size_t ends[tensors];
    for (int i = 0; i < tensors; ++i) {
        size_t count = i < 2 ? input[i] : i < projector ? block[(i - 2) % per_layer]
                                                        : tail[i - projector];
        uint64_t start = offsets[i];
        if (start % sizeof(Bf) || start > bytes || count * sizeof(Bf) > bytes - start)
            return false;
        ends[i] = start + count * sizeof(Bf);
        for (int j = 0; j < i; ++j)
            if (start < ends[j] && offsets[j] < ends[i])
                return false;
    }
    return true;
}

struct Encoder {
    uint8_t *storage = nullptr, *work = nullptr;
    size_t bytes, work_bytes = 0;
    uint64_t offsets[tensors];
    cublasHandle_t handle = nullptr;
    bool fused = false; // attend() instead of separate score, softmax and value steps

    Encoder() = default;
    Encoder(const Encoder &) = delete;
    Encoder &operator=(const Encoder &) = delete;
    ~Encoder() {
        if (handle)
            cublasDestroy(handle);
        release();
        if (storage)
            cudaFree(storage);
    }
    // One work buffer for the images of a request.
    const char *reserve(size_t size) {
        if (size <= work_bytes)
            return nullptr;
        release();
        if (auto *error = capacity(size))
            return error;
        NC_VISION_TRY(cudaMalloc(&work, size));
        work_bytes = size;
        return nullptr;
    }
    void release() {
        if (work)
            cudaFree(work);
        work = nullptr;
        work_bytes = 0;
    }

    const char *open(size_t size, const uint64_t *table) {
        bytes = size;
        std::memcpy(offsets, table, sizeof(offsets));
        if (auto *error = capacity(bytes + workspace_bytes))
            return error;
        NC_VISION_TRY(cudaMalloc(&storage, bytes + workspace_bytes));
        NC_VISION_TRY(cublasCreate(&handle));
        NC_VISION_TRY(cublasSetStream(handle, cudaStreamPerThread));
        NC_VISION_TRY(cublasSetMathMode(handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
        NC_VISION_TRY(cublasSetWorkspace(handle, storage, workspace_bytes));
        return nullptr;
    }

    uint8_t *base() const { return storage + workspace_bytes; }
    const Bf *weight(int i) const { return reinterpret_cast<const Bf *>(base() + offsets[i]); }

    // Row-major X[n,k] W[m,k]^T, expressed as the column-major transpose.
    cublasStatus_t linear(int index, const Bf *in, Bf *out, int n, int m = hidden,
                          int k = hidden) const {
        float one = 1, zero = 0;
        return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, weight(index),
                            CUDA_R_16BF, k, in, CUDA_R_16BF, k, &zero, out, CUDA_R_16BF, m,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
};

// Unfold the CHW input in the checkpoint's [channel, ky, kx] order.
__global__ void im2col(const float *pixels, Bf *out, int cols, int n) {
    int p = blockIdx.x, width = cols * patch;
    int origin = (p / cols * width + p % cols) * patch;
    for (int c = threadIdx.x; c < patch_elements; c += threads) {
        int plane = c / (patch * patch);
        int pos = plane * n * patch * patch + origin + (c / patch % patch) * width + c % patch;
        out[p * patch_elements + c] = Bf(pixels[pos]);
    }
}

template <bool Max = false> __device__ float block_reduce(float x) {
    __shared__ float partial[threads / 32];
    int lane = threadIdx.x % 32;
    for (int step = 16; step; step /= 2) {
        float y = __shfl_xor_sync(0xffffffff, x, step);
        x = Max ? fmaxf(x, y) : x + y;
    }
    if (!lane)
        partial[threadIdx.x / 32] = x;
    __syncthreads();
    x = lane < threads / 32 ? partial[lane] : (Max ? -CUDART_INF_F : 0.f);
    for (int step = 16; step; step /= 2) {
        float y = __shfl_xor_sync(0xffffffff, x, step);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

__global__ void rms(const Bf *in, const Bf *weight, Bf *out) {
    in += blockIdx.x * hidden;
    out += blockIdx.x * hidden;
    float v[hidden / threads], sum = 0;
#pragma unroll
    for (int j = 0; j < hidden / threads; ++j) {
        v[j] = float(in[threadIdx.x + threads * j]);
        sum = fmaf(v[j], v[j], sum);
    }
    float inv = rsqrtf(block_reduce(sum) / hidden + 1.e-5f);
#pragma unroll
    for (int j = 0; j < hidden / threads; ++j) {
        int i = threadIdx.x + threads * j;
        out[i] = Bf(float(Bf(v[j] * inv)) * float(weight[i]));
    }
}

__device__ inline void rotate_pair(Bf *z, float2 phase) {
    float re = float(z[0]), im = float(z[1]);
    z[0] = Bf(re * phase.x - im * phase.y);
    z[1] = Bf(re * phase.y + im * phase.x);
}

// Consolidated Pixtral: adjacent complex pairs, first half on the vertical
// axis with even frequency indices, second half horizontal with odd indices.
__global__ void rope(Bf *q, Bf *k, int cols) {
    constexpr int pairs = head_dim / 2;
    __shared__ float2 phases[pairs];
    int t = threadIdx.x, p = blockIdx.x;
    if (t < pairs) {
        int axis = t / (pairs / 2);
        int frequency = t % (pairs / 2) * 2 + axis;
        float angle = (axis ? p % cols : p / cols) / powf(10000.f, float(frequency) / pairs);
        sincosf(angle, &phases[t].y, &phases[t].x);
    }
    __syncthreads();
    for (int j = t; j < hidden / 2; j += threads) {
        int i = p * hidden + 2 * j;
        rotate_pair(q + i, phases[j % pairs]);
        rotate_pair(k + i, phases[j % pairs]);
    }
}

// One block per head and query. Keep the row in registers until the FP32
// softmax is complete. All keys participate, including later image patches.
template <int Items> __global__ void softmax(const float *scores, Bf *prob, int n) {
    scores += blockIdx.x * n;
    prob += blockIdx.x * n;
    float values[Items], high = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        int i = threadIdx.x + j * threads;
        values[j] = i < n ? scores[i] : -CUDART_INF_F;
        high = fmaxf(high, values[j]);
    }
    high = block_reduce<true>(high);
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        values[j] = __expf(values[j] - high);
        sum += values[j];
    }
    float inv = 1.f / block_reduce(sum);
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        int i = threadIdx.x + j * threads;
        if (i < n)
            prob[i] = Bf(values[j] * inv);
    }
}

// Fused attention. Scores stay in registers and multiply the values at once,
// so no [query, key] matrix reaches memory. Keys and values are first arranged
// in panels of 64 keys: K as [head, panel, key, dim], and V as [head, panel,
// dim, key], where each word holds the two keys of one MMA operand.
constexpr int panel = 64, panel_elements = panel * head_dim;

__global__ void arrange(const Bf *__restrict__ in, Bf *__restrict__ out, int n, int panels,
                        bool transpose) {
    const int head = blockIdx.y, base = blockIdx.x * panel;
    out += (size_t(head) * panels + blockIdx.x) * panel_elements;
    for (int i = threadIdx.x; i < panel_elements; i += threads) {
        int key = transpose ? i % panel : i / head_dim;
        int dim = transpose ? i / panel : i % head_dim;
        out[i] = base + key < n ? in[size_t(base + key) * hidden + head * head_dim + dim] : Bf(0.f);
    }
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A block computes 128 queries of a head, and a warp 16 of them. Its lanes
// hold the scores exactly as the next MMA takes the probabilities: lane
// 4 * g + l has keys 2 * l and 2 * l + 1 of every 8, for queries g and g + 8.
// The running maximum only shrinks what is already summed.
__global__ void __launch_bounds__(threads)
    attend(const Bf *__restrict__ q, const Bf *__restrict__ k, const Bf *__restrict__ v,
           Bf *__restrict__ out, int n, int panels) {
    // Strides of 4 words modulo 32 keep the lanes of an MMA in different banks.
    constexpr int ring = 2, kstride = head_dim + 8, vstride = panel + 8;
    __shared__ __align__(16) Bf ks[ring][panel][kstride];
    __shared__ __align__(16) Bf vs[ring][head_dim][vstride];
    const int head = blockIdx.y, lane = threadIdx.x % 32, g = lane / 4, l = lane % 4;
    const int row = blockIdx.x * tile + threadIdx.x / 32 * 16 + g;
    q += head * head_dim, out += head * head_dim;
    k += size_t(head) * panels * panel_elements, v += size_t(head) * panels * panel_elements;
    auto pair = [](const Bf *p) { return *reinterpret_cast<const unsigned *>(p); };
    unsigned query[head_dim / 16][4];
#pragma unroll
    for (int d = 0; d < head_dim / 16; ++d)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int at = row + i % 2 * 8;
            query[d][i] = at < n ? pair(q + size_t(at) * hidden + d * 16 + i / 2 * 8 + 2 * l) : 0u;
        }
    auto fetch = [&](int p) {
#pragma unroll
        for (int i = threadIdx.x; i < panel_elements / 8; i += threads) {
            __pipeline_memcpy_async(&ks[p % ring][i / 16][i % 16 * 8],
                                    k + size_t(p) * panel_elements + i * 8, 16);
            __pipeline_memcpy_async(&vs[p % ring][i / 8][i % 8 * 8],
                                    v + size_t(p) * panel_elements + i * 8, 16);
        }
        __pipeline_commit();
    };
    const float scale = 1.f / sqrtf(float(head_dim));
    float sum[head_dim / 8][4] = {}, high[2] = {-CUDART_INF_F, -CUDART_INF_F}, total[2] = {};
    fetch(0);
#pragma unroll 1
    for (int p = 0; p < panels; ++p) {
        if (p + 1 < panels) {
            fetch(p + 1);
            __pipeline_wait_prior(1);
        } else
            __pipeline_wait_prior(0);
        __syncthreads();
        float s[panel / 8][4] = {}, top[2] = {high[0], high[1]};
#pragma unroll
        for (int j = 0; j < panel / 8; ++j) {
#pragma unroll
            for (int d = 0; d < head_dim / 16; ++d) {
                const Bf *key = &ks[p % ring][j * 8 + g][d * 16 + 2 * l];
                mma_bf16(s[j], query[d], pair(key), pair(key + 8));
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                bool real = p * panel + j * 8 + 2 * l + i % 2 < n;
                s[j][i] = real ? s[j][i] * scale : -CUDART_INF_F;
                top[i / 2] = fmaxf(top[i / 2], s[j][i]);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffff, top[i], 1));
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffff, top[i], 2));
            float shrink = __expf(high[i] - top[i]);
            high[i] = top[i];
            total[i] *= shrink;
#pragma unroll
            for (int d = 0; d < head_dim / 8; ++d)
                sum[d][2 * i] *= shrink, sum[d][2 * i + 1] *= shrink;
        }
#pragma unroll
        for (int j = 0; j < panel / 8; j += 2) {
            unsigned prob[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { // queries g, g + 8, then the next 8 keys
                float a = __expf(s[j + i / 2][i % 2 * 2] - high[i % 2]);
                float b = __expf(s[j + i / 2][i % 2 * 2 + 1] - high[i % 2]);
                Bf both[2] = {Bf(a), Bf(b)};
                total[i % 2] += float(both[0]) + float(both[1]); // the weights that are used
                memcpy(&prob[i], both, 4);
            }
#pragma unroll
            for (int d = 0; d < head_dim / 8; ++d) {
                const Bf *value = &vs[p % ring][d * 8 + g][j * 8 + 2 * l];
                mma_bf16(sum[d], prob, pair(value), pair(value + 8));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        total[i] += __shfl_xor_sync(0xffffffff, total[i], 1);
        total[i] += __shfl_xor_sync(0xffffffff, total[i], 2);
        int at = row + i * 8;
        float inv = 1.f / total[i];
        if (at < n)
#pragma unroll
            for (int d = 0; d < head_dim / 8; ++d) {
                Bf both[2] = {Bf(sum[d][2 * i] * inv), Bf(sum[d][2 * i + 1] * inv)};
                memcpy(__builtin_assume_aligned(out + size_t(at) * hidden + d * 8 + 2 * l, 4), both, 4);
            }
    }
}

__global__ void residual(Bf *x, const Bf *delta) {
    int i = blockIdx.x * threads + threadIdx.x;
    x[i] = Bf(float(x[i]) + float(delta[i]));
}

__global__ void swiglu(Bf *gate, const Bf *up) {
    int i = blockIdx.x * threads + threadIdx.x;
    float x = float(gate[i]);
    gate[i] = Bf(float(Bf(x / (1.f + expf(-x)))) * float(up[i]));
}

// Like unfold(kernel=2, stride=2) on [channel, height, width]: the four
// samples of a channel are adjacent, then the next channel.
__global__ void merge(const Bf *in, Bf *out, int cols) {
    int p = blockIdx.x;
    in += (p / (cols / 2) * cols + p % (cols / 2)) * 2 * hidden;
    out += p * 4 * hidden;
    for (int d = threadIdx.x; d < hidden; d += threads) {
        out[4 * d] = in[d];
        out[4 * d + 1] = in[hidden + d];
        out[4 * d + 2] = in[cols * hidden + d];
        out[4 * d + 3] = in[(cols + 1) * hidden + d];
    }
}

__global__ void gelu_tanh(Bf *data) {
    int i = blockIdx.x * threads + threadIdx.x;
    float x = float(data[i]);
    data[i] = Bf(.5f * x * (1.f + tanhf(.7978845608028654f * (x + .044715f * x * x * x))));
}

// One buffer shared by all layers. Each slot is n * hidden BF16.
// Attention: x | norm/mixed | q | k | v | scores (FP32, 2 slots) | probabilities
// MLP:       x | norm/delta | gate (3 slots) | up (3 slots)
struct Image {
    Encoder &encoder;
    int cols, n, slot;
    Bf *x = nullptr, *norm = nullptr, *temp = nullptr;

    Image(Encoder &e, int width, int height)
        : encoder(e), cols(width / patch), n(cols * (height / patch)), slot(n * hidden) {}
    Image(const Image &) = delete;
    Image &operator=(const Image &) = delete;

    const char *embed(const float *pixels) {
        static_assert(2 * ff == 6 * hidden && heads * tile == hidden);
        static_assert(48 * threads >= (max_side / patch) * (max_side / patch));
        // The fused kernel rounds the keys and values up to whole panels.
        size_t bytes = (8 * size_t(slot) + 2 * panel * hidden) * sizeof(Bf);
        if (auto *error = encoder.reserve(bytes))
            return error;
        x = reinterpret_cast<Bf *>(encoder.work);
        norm = x + slot;
        temp = norm + slot;
        float *chw = reinterpret_cast<float *>(temp);
        NC_VISION_TRY(cudaMemcpy(chw, pixels, n * patch_elements * sizeof(float), cudaMemcpyHostToDevice));
        im2col<<<n, threads>>>(chw, norm, cols, n);
        NC_VISION_TRY(cudaGetLastError());
        NC_VISION_TRY(encoder.linear(0, norm, x, n, hidden, patch_elements));
        rms<<<n, threads>>>(x, encoder.weight(1), x);
        return check(cudaGetLastError());
    }

    const char *attention(Bf *q, Bf *k, Bf *v) {
        float *scores = reinterpret_cast<float *>(temp + 3 * slot);
        Bf *prob = temp + 5 * slot;
        float scale = 1.f / sqrtf(float(head_dim)), one = 1, zero = 0;
        rope<<<n, threads>>>(q, k, cols);
        NC_VISION_TRY(cudaGetLastError());
        if (encoder.fused) {
            const int panels = (n + panel - 1) / panel;
            Bf *keys = temp + 3 * slot, *values = keys + size_t(panels) * panel * hidden;
            arrange<<<dim3(panels, heads), threads>>>(k, keys, n, panels, false);
            arrange<<<dim3(panels, heads), threads>>>(v, values, n, panels, true);
            attend<<<dim3((n + tile - 1) / tile, heads), threads>>>(q, keys, values, norm, n, panels);
            return check(cudaGetLastError());
        }
        // Q, K, V and mixed are [patch, head, head_dim]. Each strided batch
        // steps by one head; scores and probabilities are [head, query, key].
        for (int start = 0; start < n; start += tile) {
            int count = std::min(tile, n - start);
            NC_VISION_TRY(cublasGemmStridedBatchedEx(
                encoder.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, count, head_dim, &scale, k,
                CUDA_R_16BF, hidden, head_dim, q + start * hidden, CUDA_R_16BF, hidden, head_dim,
                &zero, scores, CUDA_R_32F, n, count * n, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            if (n <= 8 * threads)
                softmax<8><<<heads * count, threads>>>(scores, prob, n);
            else if (n <= 24 * threads)
                softmax<24><<<heads * count, threads>>>(scores, prob, n);
            else
                softmax<48><<<heads * count, threads>>>(scores, prob, n);
            NC_VISION_TRY(cudaGetLastError());
            NC_VISION_TRY(cublasGemmStridedBatchedEx(
                encoder.handle, CUBLAS_OP_N, CUBLAS_OP_N, head_dim, count, n, &one, v,
                CUDA_R_16BF, hidden, head_dim, prob, CUDA_R_16BF, n, count * n, &zero,
                norm + start * hidden, CUDA_R_16BF, hidden, head_dim, heads, CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT));
        }
        return nullptr;
    }

    const char *block(int layer) {
        int w = 2 + per_layer * layer;
        Bf *q = temp, *k = temp + slot, *v = temp + 2 * slot;
        rms<<<n, threads>>>(x, encoder.weight(w), norm);
        NC_VISION_TRY(cudaGetLastError());
        NC_VISION_TRY(encoder.linear(w + 1, norm, q, n));
        NC_VISION_TRY(encoder.linear(w + 2, norm, k, n));
        NC_VISION_TRY(encoder.linear(w + 3, norm, v, n));
        if (auto *error = attention(q, k, v))
            return error;
        NC_VISION_TRY(encoder.linear(w + 4, norm, temp, n));
        residual<<<slot / threads, threads>>>(x, temp);
        rms<<<n, threads>>>(x, encoder.weight(w + 5), norm);
        NC_VISION_TRY(cudaGetLastError());
        Bf *gate = temp, *up = temp + n * ff;
        NC_VISION_TRY(encoder.linear(w + 6, norm, gate, n, ff));
        NC_VISION_TRY(encoder.linear(w + 8, norm, up, n, ff));
        swiglu<<<n * ff / threads, threads>>>(gate, up);
        NC_VISION_TRY(cudaGetLastError());
        NC_VISION_TRY(encoder.linear(w + 7, gate, norm, n, hidden, ff));
        residual<<<slot / threads, threads>>>(x, norm);
        return check(cudaGetLastError());
    }

    const char *project(uint16_t *out) {
        int rows = n / 4;
        rms<<<n, threads>>>(x, encoder.weight(projector), norm);
        merge<<<rows, threads>>>(norm, temp, cols);
        NC_VISION_TRY(cudaGetLastError());
        NC_VISION_TRY(encoder.linear(projector + 1, temp, norm, rows, hidden, 4 * hidden));
        NC_VISION_TRY(encoder.linear(projector + 2, norm, temp, rows, output));
        gelu_tanh<<<rows * output / threads, threads>>>(temp);
        NC_VISION_TRY(cudaGetLastError());
        NC_VISION_TRY(encoder.linear(projector + 3, temp, norm, rows, output, output));
        return check(cudaMemcpy(out, norm, rows * output * sizeof(Bf), cudaMemcpyDeviceToHost));
    }
};
#undef NC_VISION_TRY
} // namespace nc_vision

extern "C" const char *nc_vision_open(void **out, size_t bytes, const uint64_t *offsets,
                                      bool fused) {
    if (!out)
        return "missing vision context destination";
    *out = nullptr;
    if (!offsets || bytes > SIZE_MAX - nc_vision::workspace_bytes ||
        !nc_vision::valid_layout(bytes, offsets))
        return "invalid vision tensor layout";
    auto *encoder = new (std::nothrow) nc_vision::Encoder;
    if (!encoder)
        return "cannot allocate vision context";
    if (auto *error = encoder->open(bytes, offsets)) {
        delete encoder;
        return error;
    }
    encoder->fused = fused;
    *out = encoder;
    return nullptr;
}

extern "C" const char *nc_vision_copy(void *ctx, size_t offset, const void *src, size_t bytes) {
    auto *encoder = static_cast<nc_vision::Encoder *>(ctx);
    if (!encoder || !src || offset > encoder->bytes || bytes > encoder->bytes - offset)
        return "invalid vision upload range";
    return nc_vision::check(cudaMemcpy(encoder->base() + offset, src, bytes, cudaMemcpyHostToDevice));
}

extern "C" const char *nc_vision_encode(void *ctx, const float *pixels, int width, int height,
                                       uint16_t *out) {
    constexpr int stride = 2 * nc_vision::patch;
    if (!ctx || !pixels || !out)
        return "missing vision buffer or context";
    if (width <= 0 || height <= 0 || width > nc_vision::max_side || height > nc_vision::max_side ||
        width % stride || height % stride)
        return "invalid vision image dimensions";
    nc_vision::Image image(*static_cast<nc_vision::Encoder *>(ctx), width, height);
    if (auto *error = image.embed(pixels))
        return error;
    for (int layer = 0; layer < nc_vision::layers; ++layer)
        if (auto *error = image.block(layer))
            return error;
    return image.project(out);
}

// Return the work buffer to text requests until the next image.
extern "C" void nc_vision_release(void *ctx) {
    static_cast<nc_vision::Encoder *>(ctx)->release();
}

extern "C" void nc_vision_close(void *ctx) { delete static_cast<nc_vision::Encoder *>(ctx); }
