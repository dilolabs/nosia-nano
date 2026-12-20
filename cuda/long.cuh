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

// 1024-thread LayerNorm for decode (Width == D == 3072), bitwise identical to
// index_norm<D><<<n, 256>>>.
template <class T>
__global__ void index_norm_wide(const T *__restrict__ src, const BF *__restrict__ weight,
                                const BF *__restrict__ bias, T *__restrict__ out) {
    constexpr int Stripes = D / 256;
    constexpr int PerGroup = Stripes / 4;
    static_assert(Stripes == 12 && PerGroup == 3);
    const int t = threadIdx.x;
    const int grp = t >> 8;
    const int tid = t & 255;
    const int warp = tid >> 5, lane = tid & 31;
    src += blockIdx.x * D;
    out += blockIdx.x * D;

    __shared__ float xs[Stripes][256];
    __shared__ float partial[8];
    __shared__ float mean_s, inv_s;

    float v_loc[PerGroup];
#pragma unroll
    for (int k = 0; k < PerGroup; ++k) {
        int j = grp * PerGroup + k;
        v_loc[k] = float(src[tid + 256 * j]);
        xs[j][tid] = v_loc[k];
    }
    __syncthreads();

    if (grp == 0) {
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < Stripes; ++j)
            sum += xs[j][tid];
        sum = warp_sum(sum);
        if (!lane)
            partial[warp] = sum;
    }
    __syncthreads();
    if (t < 32) {
        float total = warp_sum(t < 8 ? partial[t] : 0.f);
        if (!t)
            mean_s = total / D;
    }
    __syncthreads();

    float mean = mean_s;
    if (grp == 0) {
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < Stripes; ++j) {
            float v = xs[j][tid] - mean;
            sum = fmaf(v, v, sum);
        }
        sum = warp_sum(sum);
        if (!lane)
            partial[warp] = sum;
    }
    __syncthreads();
    if (t < 32) {
        float total = warp_sum(t < 8 ? partial[t] : 0.f);
        if (!t)
            inv_s = rsqrtf(total / D + 1.e-6f);
    }
    __syncthreads();

    float inv = inv_s;
#pragma unroll
    for (int k = 0; k < PerGroup; ++k) {
        int j = grp * PerGroup + k;
        int i = tid + 256 * j;
        float x = bf(fmaf((v_loc[k] - mean) * inv, float(weight[i]), float(bias[i])));
        out[i] = T(warp_mx(x));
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
// One thread per element (128 threads/row, 16 threads per 16-element sub-block).
template <class T>
__global__ void index_nvfp4(const T *src, uint8_t *out, int rows_n, int start,
                            const int *position, const Lane *lanes, int layer) {
    int row = blockIdx.x;
    if (row >= rows_n)
        return;
    int t = threadIdx.x;
    int part = t >> 6;
    int sub = (t >> 4) & 3;
    int in_sub = t & 15;
    float x = float(src[size_t(row) * 128 + t]);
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
        dst = reinterpret_cast<uint8_t *>(l.keys) +
              (size_t(layer) * l.capacity + lrow) * ::nvfp4::KEY_STRIDE;
    } else {
        int lrow = (position ? *position : start) + row;
        dst = out + size_t(lrow) * ::nvfp4::KEY_STRIDE;
    }
    auto *blk = reinterpret_cast<::nvfp4::Block *>(dst + part * ::nvfp4::BLOCK_BYTES);
    if (!in_sub)
        blk->d[sub] = ue;
    if (in_sub < 8)
        blk->qs[sub * 8 + in_sub] = uint8_t(code | (hi << 4));
    if (t < int(::nvfp4::KEY_STRIDE - ::nvfp4::KEY_ROW_BYTES))
        dst[::nvfp4::KEY_ROW_BYTES + t] = 0;
}

template <class T>
inline void write_index_nvfp4(const T *src, uint8_t *out, int n, int start,
                              const int *position, const Lane *lanes = nullptr, int layer = 0) {
    if (n <= 0)
        return;
    index_nvfp4<T><<<n, 128>>>(src, out, n, start, position, lanes, layer);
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
