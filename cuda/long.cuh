#pragma once
#include "prefill.cuh"

// Separate index keys for each target attention and for the MTP drafter.
// The storage type preserves the dequantized E4M3 values exactly.
struct IndexBuffers {
    BF query[CHUNK * 512], weights[CHUNK * 4], projected[CHUNK * 128];
    BF normed[CHUNK * D], input[CHUNK * D];
    int selected[CHUNK * WINDOW];
    float logprobs[CONTEXT];
};

// Ordinary LayerNorm with learned bias, distinct from the model's RMSNorm.
template <int Width, class T>
__global__ void index_norm(const T *src, const BF *weight, const BF *bias, T *out) {
    constexpr int threads = Width == 128 ? 128 : 256;
    constexpr int items = Width / threads;
    src += blockIdx.x * Width;
    out += blockIdx.x * Width;
    float values[items], sum = 0;
#pragma unroll
    for (int j = 0; j < items; j++) {
        values[j] = float(src[threadIdx.x + threads * j]);
        sum += values[j];
    }
    float mean = reduce(sum) / Width;
    sum = 0;
#pragma unroll
    for (int j = 0; j < items; j++) {
        values[j] -= mean;
        sum = fmaf(values[j], values[j], sum);
    }
    float inv = rsqrtf(reduce(sum) / Width + 1.e-6f);
#pragma unroll
    for (int j = 0; j < items; j++) {
        int i = threadIdx.x + threads * j;
        float x = bf(fmaf(values[j] * inv, float(weight[i]), float(bias[i])));
        out[i] = T(Width == D ? warp_mx(x) : x);
    }
}

template <class T>
__global__ void index_fp8(const T *src, BF *out, int start, const int *position,
                          const Lane *lanes = nullptr, int layer = 0) {
    int i = blockIdx.x * 128 + threadIdx.x;
    float x = float(src[i]);
    float a = fmaxf(reduce<true>(fabsf(x)), 1.e-10f) / 448.f;
    float scale = __uint_as_float((__float_as_uint(a) + 0x7fffffU) & 0x7f800000U);
    if (lanes) {
        const auto &l = lanes[blockIdx.x];
        int row = l.position - (layer == 8);
        l.keys[(layer * l.capacity + row) * 128 + threadIdx.x] = BF(fp8(x, scale));
    } else {
        out[(position ? *position : start) * 128 + i] = BF(fp8(x, scale));
    }
}

// DSA index key writer for NVFP4: two 64-element blocks in 72 bytes, with
// an 80-byte row stride whose eight trailing padding bytes are cleared.
template <class T>
__global__ void index_nvfp4(const T *src, uint8_t *out, int rows_n, int start,
                            const int *position, const Lane *lanes, int layer) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int row = t / ::nvfp4::KEY_BLOCKS, part = t % ::nvfp4::KEY_BLOCKS;
    if (row >= rows_n)
        return;
    const T *values = src + size_t(row) * 128 + part * ::nvfp4::QK;
    uint8_t *dst;
    if (lanes) {
        const auto &l = lanes[row];
        int lrow = l.position - (layer == 8);
        dst = reinterpret_cast<uint8_t *>(l.keys) +
              (size_t(layer) * l.capacity + lrow) * ::nvfp4::KEY_STRIDE;
    } else {
        int lrow = (position ? *position : start) + row;
        dst = out + size_t(lrow) * ::nvfp4::KEY_STRIDE;
    }
    auto *block = reinterpret_cast<::nvfp4::Block *>(dst + part * ::nvfp4::BLOCK_BYTES);
    if constexpr (std::is_same_v<T, float>) {
        ::nvfp4::quantize_block(values, block);
    } else {
        float x[::nvfp4::QK];
#pragma unroll
        for (int j = 0; j < ::nvfp4::QK; ++j)
            x[j] = float(values[j]);
        ::nvfp4::quantize_block(x, block);
    }
    if (!part) {
        for (int j = ::nvfp4::KEY_ROW_BYTES; j < ::nvfp4::KEY_STRIDE; ++j)
            dst[j] = 0;
    }
}

template <class T>
inline void write_index_nvfp4(const T *src, uint8_t *out, int n, int start,
                              const int *position, const Lane *lanes = nullptr, int layer = 0) {
    int total = n * ::nvfp4::KEY_BLOCKS;
    index_nvfp4<T><<<(total + 127) / 128, 128>>>(src, out, n, start, position, lanes, layer);
}

#ifdef CHECK_SPARSE_REFERENCE
// The same selected rows feed all sixteen heads of one query. Gather only
// the current tile, so temporary storage does not grow with prefix length.
__global__ void gather_kv(const float *kv, const int *selected, BF *tile) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int row = selected[i / 128];
    float4 v = reinterpret_cast<const float4 *>(kv)[row * 128 + i % 128];
    BF *p = tile + i * 4;
    p[0] = BF(v.x);
    p[1] = BF(v.y);
    p[2] = BF(v.z);
    p[3] = BF(v.w);
}

inline void sparse_attend(Gemm &g, const float *kv, const int *selected, BF *tile) {
    auto *p = g.p;
    float scale = 0.0625f, one = 1, zero = 0;
    for (int i = 0; i < g.n && g.status == CUBLAS_STATUS_SUCCESS; i += ATTN_TILE) {
        int count = std::min(g.n - i, ATTN_TILE);
        gather_kv<<<count * WINDOW / 2, 256>>>(kv, selected + i * WINDOW, tile);
        g.status = cublasGemmStridedBatchedEx(
            g.handle, CUBLAS_OP_T, CUBLAS_OP_N, WINDOW, 16, 256, &scale, tile, CUDA_R_16BF, 512,
            WINDOW * 512, p->result + i * 4096, CUDA_R_16BF, 256, 4096, &zero, p->scores,
            CUDA_R_32F, WINDOW, WINDOW * 16, count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (g.status != CUBLAS_STATUS_SUCCESS)
            return;
        // The index selection is already causal; use all WINDOW keys.
        causal_softmax<<<count * 16, 256>>>(p->scores, p->probabilities, WINDOW, WINDOW);
        g.status = cublasGemmStridedBatchedEx(g.handle, CUBLAS_OP_N, CUBLAS_OP_N, 256, 16, WINDOW,
                                              &one, tile + 256, CUDA_R_16BF, 512, WINDOW * 512,
                                              p->probabilities, CUDA_R_16BF, WINDOW, WINDOW * 16,
                                              &zero, p->input + i * 4096, CUDA_R_16BF, 256, 4096,
                                              count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
}

#endif

// Every score uses the full output distribution for the previous token.
__global__ void prompt_logprob(const float *logits, const uint32_t *next, float *out) {
    logits += blockIdx.x * VOCAB;
    float high = -INFINITY, sum = 0;
    for (int i = threadIdx.x; i < VOCAB; i += blockDim.x)
        high = fmaxf(high, logits[i]);
    high = reduce<true>(high);
    for (int i = threadIdx.x; i < VOCAB; i += blockDim.x)
        sum += __expf(logits[i] - high);
    sum = reduce(sum);
    if (!threadIdx.x)
        out[blockIdx.x] = (logits[next[blockIdx.x]] - high) - logf(sum);
}
