#pragma once
#include "ops.cuh"
#include <cublasLt.h>

struct Nvfp4 {
    uint8_t *values = nullptr, *scales = nullptr;
};

constexpr size_t LT_WORKSPACE = 32u << 20;
constexpr size_t fp4_bytes(int rows, int k) {
    return size_t((rows + 127) / 128) * 128 * (k / 2 + k / 16);
}
inline Nvfp4 fp4_layout(uint8_t *dest, int rows, int k) {
    return {dest, dest + size_t((rows + 127) / 128) * 128 * (k / 2)};
}

// cuBLASLt groups four adjacent E4M3 scales for each row in a 128 x 4 tile.
__device__ inline int fp4_scale_index(int row, int col, int k) {
    int tile = (row / 128) * (k / 64) + col / 4;
    return tile * 512 + (row % 32) * 16 + (row % 128) / 32 * 4 + col % 4;
}

// Multipliers put small weights and activations in the normal scale range.
template <int Factor, bool MX, bool Activate>
__device__ inline void pack_fp4_block(const BF *src, Nvfp4 out, int k, int block) {
    int row = block / (k / 16), col = block % (k / 16);
    alignas(16) BF v[16];
    memcpy(v, __builtin_assume_aligned(src, 16), sizeof(v));
    float peak = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        if constexpr (Activate)
            v[j] = BF(activation<false>(float(v[j])));
        peak = fmaxf(peak, fabsf(float(v[j])));
    }
    if constexpr (MX) {
        // Two neighbouring NVFP4 blocks share the original MXFP8 scale.
        // k is a multiple of 64, so even a partial warp has complete pairs.
        unsigned mask = 3u << (threadIdx.x & 30);
        float a = fmaxf(peak, __shfl_xor_sync(mask, peak, 1)) / 448.f;
        float mx = __uint_as_float((__float_as_uint(a) + 0x7fffffU) & 0x7f800000U);
        peak = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            v[j] = BF(fp8(float(v[j]), mx));
            peak = fmaxf(peak, fabsf(float(v[j])));
        }
    }
    __nv_fp8_e4m3 scale(peak * (Factor / 6.f));
    out.scales[fp4_scale_index(row, col, k)] = scale.__x;
    float inv = scale.__x ? Factor / float(scale) : 0.f;
    alignas(8) uint8_t bytes[8];
#pragma unroll
    for (int j = 0; j < 8; j++)
        bytes[j] =
            __nv_fp4x2_e2m1(make_float2(float(v[j * 2]) * inv, float(v[j * 2 + 1]) * inv)).__x;
    memcpy(__builtin_assume_aligned(out.values + block * 8, 8), bytes, sizeof(bytes));
}

template <int Factor, bool MX, bool Activate>
__global__ void quant_fp4(const BF *x, Nvfp4 out, int k, int blocks) {
    int block = blockIdx.x * blockDim.x + threadIdx.x;
    if (block < blocks)
        pack_fp4_block<Factor, MX, Activate>(x + block * 16, out, k, block);
}

template <int Factor, bool MX = false, bool Activate = false>
Nvfp4 pack_fp4(const BF *x, uint8_t *dest, int rows, int k) {
    auto out = fp4_layout(dest, rows, k);
    int blocks = rows * (k / 16);
    quant_fp4<Factor, MX, Activate><<<(blocks + 127) / 128, 128>>>(x, out, k, blocks);
    return out;
}

inline cublasStatus_t fp4_gemm(cublasLtHandle_t handle, void *workspace, Nvfp4 w, Nvfp4 x, BF *out,
                               int m, int n, int k, bool whole = true) {
    cublasLtMatmulDescOpaque_t desc;
    cublasLtMatrixLayoutOpaque_t a, b, c;
    auto op = CUBLAS_OP_T;
    auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    auto status = cublasLtMatmulDescInit(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    auto set = [&](cublasLtMatmulDescAttributes_t attr, auto value) {
        if (status == CUBLAS_STATUS_SUCCESS)
            status = cublasLtMatmulDescSetAttribute(&desc, attr, &value, sizeof(value));
    };
    set(CUBLASLT_MATMUL_DESC_TRANSA, op);
    set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, mode);
    set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, mode);
    set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, w.scales);
    set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, x.scales);
    if (status == CUBLAS_STATUS_SUCCESS)
        status = cublasLtMatrixLayoutInit(&a, CUDA_R_4F_E2M1, k, m, k);
    if (status == CUBLAS_STATUS_SUCCESS)
        status = cublasLtMatrixLayoutInit(&b, CUDA_R_4F_E2M1, k, n, k);
    if (status == CUBLAS_STATUS_SUCCESS)
        status = cublasLtMatrixLayoutInit(&c, CUDA_R_16BF, m, n, m);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    // Exclude split-K unless all windows are full: it can round the same FFN rows
    // differently in the saved prefix, the suffix and the cold pass.
    float alpha = 1.f / (64 * 4), beta = 0;
    return cublasLtMatmul(handle, &desc, &alpha, w.values, &a, x.values, &b, &beta, out, &c, out,
                          &c, nullptr, workspace, whole && n % WINDOW == 0 ? LT_WORKSPACE : 0, cudaStreamPerThread);
}
