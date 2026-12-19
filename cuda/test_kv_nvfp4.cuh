#pragma once
#include "ops.cuh"
#include <type_traits>

// Test-only helpers: quantize legacy-layout BF16/FP32 rows into packed
// NVFP4 K/V rows (blocks 0..7 map to elements 0..511 of each 512-element row).
template <class T>
__device__ __forceinline__ void test_quantize_block(const T *src, ::nvfp4::Block *dst) {
    if constexpr (std::is_same_v<T, float>) {
        ::nvfp4::quantize_block(src, dst);
    } else {
        float x[::nvfp4::QK];
#pragma unroll
        for (int j = 0; j < ::nvfp4::QK; ++j)
            x[j] = float(src[j]);
        ::nvfp4::quantize_block(x, dst);
    }
}

template <class T>
__global__ void test_quantize_contiguous_rows(const T *rows, uint8_t *nv, int rows_n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int row = t / ::nvfp4::KV_ROW_BLOCKS, block = t % ::nvfp4::KV_ROW_BLOCKS;
    if (row >= rows_n)
        return;
    const T *src = rows + size_t(row) * 512 + block * ::nvfp4::QK;
    test_quantize_block(src, reinterpret_cast<::nvfp4::Block *>(
                                 nv + size_t(row) * ::nvfp4::KV_ROW_BYTES +
                                 block * ::nvfp4::BLOCK_BYTES));
}

template <class T>
inline void quantize_contiguous_rows(const T *rows, uint8_t *nv, int rows_n) {
    int total = rows_n * ::nvfp4::KV_ROW_BLOCKS;
    test_quantize_contiguous_rows<T><<<(total + 127) / 128, 128>>>(rows, nv, rows_n);
}

__global__ void test_dequantize_index_nvfp4(const uint8_t *rows, BF *out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    int row = i / 128, elem = i % 128;
    const auto *block = reinterpret_cast<const ::nvfp4::Block *>(
        rows + size_t(row) * ::nvfp4::KEY_STRIDE +
        (elem / ::nvfp4::QK) * ::nvfp4::BLOCK_BYTES);
    out[i] = BF(::nvfp4::value(*block, elem % ::nvfp4::QK));
}

inline void dequantize_index_rows_nvfp4(const uint8_t *rows, BF *out, int rows_n) {
    int count = rows_n * 128;
    test_dequantize_index_nvfp4<<<(count + 255) / 256, 256>>>(rows, out, count);
}
