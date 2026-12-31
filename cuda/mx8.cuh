#pragma once
#include "fp4.cuh"

// Native MXFP8 products for the prompt layers that the checkpoint stores in
// MXFP8. Weights and activations are already rounded to E4M3 with one power
// of two per 32 values, so packing them loses nothing: only the order and
// width of the accumulation can differ from the BF16 products.
namespace mx8 {
constexpr size_t scale_bytes(int rows, int k) {
    return size_t((rows + 127) / 128) * 128 * (k / 32);
}
constexpr size_t bytes(int rows, int k) { return size_t(rows) * k + scale_bytes(rows, k); }
// Values first, as in fp4_layout. rows * k is a multiple of 128 for every matrix here.
inline Nvfp4 layout(uint8_t *dest, int rows, int k) { return {dest, dest + size_t(rows) * k}; }

// Four adjacent block scales per row in each 128 x 4 tile, as for NVFP4.
__device__ inline int scale_index(int row, int col, int k) {
    int tile = (row / 128) * (k / 128) + col / 4;
    return tile * 512 + (row % 32) * 16 + (row % 128) / 32 * 4 + col % 4;
}

struct Code {
    uint8_t value, scale;
    __device__ float rounded() const {
        __nv_fp8_e4m3 v;
        v.__x = value;
        return scale ? float(v) * __uint_as_float(unsigned(scale) << 23) : 0.f;
    }
};
// warp_mx before the product with its scale.
__device__ inline Code warp_code(float x) {
    float peak = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(fabsf(x))));
    unsigned e = (__float_as_uint(peak / 448.f) + 0x7fffffU) >> 23;
    float inv = e ? __uint_as_float((254u - e) << 23) : 0.f;
    return {uint8_t(__nv_fp8_e4m3(x * inv).__x), uint8_t(e)};
}

// Four lanes share a block of 32 values. The scale is the one of warp_mx.
template <bool Activate>
__global__ void pack(const BF *__restrict__ x, Nvfp4 out, int k, int blocks) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, block = t / 4;
    if (block >= blocks)
        return;
    alignas(16) BF raw[8];
    memcpy(raw, __builtin_assume_aligned(x + size_t(t) * 8, 16), sizeof(raw));
    float v[8], peak = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = Activate ? activation<false>(float(raw[j])) : float(raw[j]);
        peak = fmaxf(peak, fabsf(v[j]));
    }
#pragma unroll
    for (int d = 2; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    unsigned e = (__float_as_uint(peak / 448.f) + 0x7fffffU) >> 23;
    if (!(t % 4))
        out.scales[scale_index(block / (k / 32), block % (k / 32), k)] = e;
    // e < 254 for finite BF16, so the reciprocal is a normal power of two.
    float inv = e ? __uint_as_float((254u - e) << 23) : 0.f;
    alignas(8) unsigned word[2] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j)
        word[j / 4] |= unsigned(__nv_fp8_e4m3(v[j] * inv).__x) << (8 * (j % 4));
    memcpy(__builtin_assume_aligned(out.values + size_t(t) * 8, 8), word, 8);
}

template <bool Activate = false>
inline Nvfp4 launch(const BF *x, uint8_t *dest, int rows, int k) {
    auto out = layout(dest, rows, k);
    int blocks = rows * (k / 32);
    pack<Activate><<<(blocks + 63) / 64, 256>>>(x, out, k, blocks);
    return out;
}

// Weights keep the checkpoint's own scales. A value that the pair cannot
// represent is counted, and the engine then refuses to start.
__global__ void pack_weight(const BF *__restrict__ w, const float *__restrict__ scale, Nvfp4 out,
                            int k, int blocks, int *lost) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, block = t / 4;
    if (block >= blocks)
        return;
    unsigned bits = __float_as_uint(scale[block]), e = bits >> 23;
    bool ok = !(bits & 0x7fffff) && e > 0 && e < 254;
    float inv = ok ? __uint_as_float((254u - e) << 23) : 0.f, unit = __uint_as_float(e << 23);
    if (!(t % 4))
        out.scales[scale_index(block / (k / 32), block % (k / 32), k)] = e;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v = float(w[size_t(t) * 8 + j]);
        __nv_fp8_e4m3 q(v * inv);
        ok = ok && float(q) * unit == v;
        out.values[size_t(t) * 8 + j] = q.__x;
    }
    if (!ok)
        atomicAdd(lost, 1);
}

// Never offer a workspace. It admits split-K plans, which are up to 2.6 times
// slower for the 12288-wide FFN on GB10 and can round the rows of a partial
// window differently from those of a full pass.
inline cublasStatus_t gemm(cublasLtHandle_t handle, Nvfp4 w, Nvfp4 x, BF *out, int m, int n,
                           int k) {
    cublasLtMatmulDescOpaque_t desc;
    cublasLtMatrixLayoutOpaque_t a, b, c;
    auto op = CUBLAS_OP_T;
    auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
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
        status = cublasLtMatrixLayoutInit(&a, CUDA_R_8F_E4M3, k, m, k);
    if (status == CUBLAS_STATUS_SUCCESS)
        status = cublasLtMatrixLayoutInit(&b, CUDA_R_8F_E4M3, k, n, k);
    if (status == CUBLAS_STATUS_SUCCESS)
        status = cublasLtMatrixLayoutInit(&c, CUDA_R_16BF, m, n, m);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    float alpha = 1, beta = 0;
    return cublasLtMatmul(handle, &desc, &alpha, w.values, &a, x.values, &b, &beta, out, &c, out,
                          &c, nullptr, nullptr, 0, cudaStreamPerThread);
}
} // namespace mx8
