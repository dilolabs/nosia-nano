#pragma once
#include "prefill.cuh"

namespace prefill_qk {
// Each warp covers all 16 heads and 8 selected keys. Four warps reuse one tile.
// Preserve the original order of the 16 BF16 matrix products per score.
__global__ void score(const BF *__restrict__ q, const BF *__restrict__ kv,
                      const int *__restrict__ selected, float *__restrict__ scores) {
    constexpr int stride = 132;
    int row = blockIdx.y, t = threadIdx.x, lane = t % 32, h = lane / 4, sub = lane % 4;
    int start = (blockIdx.x * 4 + t / 32) * 8;
    const unsigned *query = reinterpret_cast<const unsigned *>(q + row * 4096);
    // The extra four words distribute 8 groups of 4 lanes over 32 banks.
    __shared__ __align__(16) unsigned tile[16 * stride];
#pragma unroll
    for (int i = t; i < 16 * 32; i += 128) {
        uint4 v;
        memcpy(&v, __builtin_assume_aligned(query + 4 * i, 16), 16);
        memcpy(__builtin_assume_aligned(tile + i / 32 * stride + 4 * (i % 32), 16), &v, 16);
    }
    __syncthreads();
    query = tile + h * stride + sub;
    int id = selected[row * WINDOW + start + h];
    auto *key = reinterpret_cast<const unsigned *>(kv + id * 512) + sub;
    float v[4] = {};
#pragma unroll 2
    for (int i = 0; i < 128; i += 8) {
        unsigned a0 = query[i], a1 = query[i + 8 * stride], a2 = query[i + 4],
                 a3 = query[i + 8 * stride + 4];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(key[i]), "r"(key[i + 4]));
    }
    scores += (row * 16 + h) * WINDOW + start + 2 * sub;
    *reinterpret_cast<float2 *>(scores) = make_float2(v[0] * .0625f, v[1] * .0625f);
    *reinterpret_cast<float2 *>(scores + 8 * WINDOW) = make_float2(v[2] * .0625f, v[3] * .0625f);
}

__global__ void score_nvfp4(const BF *__restrict__ q, const uint8_t *__restrict__ kv,
                            const int *__restrict__ selected, float *__restrict__ scores) {
    constexpr int stride = 132;
    int row = blockIdx.y, t = threadIdx.x, lane = t % 32, h = lane / 4, sub = lane % 4;
    int start = (blockIdx.x * 4 + t / 32) * 8;
    const unsigned *query = reinterpret_cast<const unsigned *>(q + row * 4096);
    __shared__ __align__(16) unsigned tile[16 * stride];
#pragma unroll
    for (int i = t; i < 16 * 32; i += 128) {
        uint4 v;
        memcpy(&v, __builtin_assume_aligned(query + 4 * i, 16), 16);
        memcpy(__builtin_assume_aligned(tile + i / 32 * stride + 4 * (i % 32), 16), &v, 16);
    }
    __syncthreads();
    query = tile + h * stride + sub;
    int id = selected[row * WINDOW + start + h];
    const uint8_t *kr = kv + size_t(id) * ::nvfp4::KV_ROW_BYTES;
    int d = 2 * sub;
    float v[4] = {};
#pragma unroll 2
    for (int i = 0; i < 128; i += 8) {
        unsigned a0 = query[i], a1 = query[i + 8 * stride], a2 = query[i + 4],
                 a3 = query[i + 8 * stride + 4];
        unsigned b0 = nvfp4_kv_pair(kr, d + 2 * i);
        unsigned b4 = nvfp4_kv_pair(kr, d + 2 * i + 8);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b4));
    }
    scores += (row * 16 + h) * WINDOW + start + 2 * sub;
    *reinterpret_cast<float2 *>(scores) = make_float2(v[0] * .0625f, v[1] * .0625f);
    *reinterpret_cast<float2 *>(scores + 8 * WINDOW) = make_float2(v[2] * .0625f, v[3] * .0625f);
}
} // namespace prefill_qk
