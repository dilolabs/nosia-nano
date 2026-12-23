#pragma once
#include "ops.cuh"

// Exact alternative to top10. Keep the weights separate from the biased
// ranking keys; only the original sigmoid scores enter the normalization.
namespace routing {
struct Best {
    unsigned key;
    int id;
};

// All valid keys are finite. Reserve zero for removed candidates and make
// both signs of floating-point zero equivalent before comparing IDs.
__device__ inline unsigned ordered(float key) {
    unsigned bits = key == 0.f ? 0u : __float_as_uint(key);
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

__device__ inline Best winner(Best local) {
    unsigned key = __reduce_max_sync(0xffffffff, local.key);
    int id = __reduce_min_sync(0xffffffff, local.key == key ? local.id : 512);
    return {key, id};
}

template <int Threads>
__global__ void select(const float *logits, const float *bias, Route *route, int *invalid,
                       bool per_row) {
    constexpr int groups = 512 / Threads, warps = Threads / 32;
    static_assert(Threads == 32 || Threads == 128 || Threads == 512);
    __shared__ float scores[512];
    __shared__ Best candidates[warps];
    int t = threadIdx.x;
    logits += blockIdx.x * 512;
    route += blockIdx.x;
    if (per_row)
        invalid += blockIdx.x;
    unsigned keys[groups];
    bool bad = false;
#pragma unroll
    for (int j = 0; j < groups; ++j) {
        int i = j * Threads + t;
        float logit = logits[i], value = sigmoid(logit), key = value + bias[i];
        scores[i] = value;
        bad |= !isfinite(logit) || !isfinite(key);
        keys[j] = ordered(key);
    }
    if (__syncthreads_or(bad)) {
        if (!t)
            atomicExch(invalid, 1);
        if (t < 10) {
            route->id[t] = t;
            route->weight[t] = 0;
        }
        return;
    }
    float sum = 0;
    __shared__ float selected[10];
#pragma unroll 1
    for (int r = 0; r < 10; ++r) {
        Best best = {0, 512};
#pragma unroll
        for (int j = 0; j < groups; ++j)
            if (keys[j] > best.key)
                best = {keys[j], j * Threads + t};
        best = winner(best);
        if constexpr (warps > 1) {
            int lane = t & 31;
            if (!lane)
                candidates[t / 32] = best;
            __syncthreads();
            // Every warp obtains the same winning ID before reusing shared storage.
            best = winner(lane < warps ? candidates[lane] : Best{0, 512});
            __syncthreads();
        }
        if (!t) {
            route->id[r] = best.id;
            selected[r] = scores[best.id];
            sum += selected[r];
        }
#pragma unroll
        for (int j = 0; j < groups; ++j)
            if (j * Threads + t == best.id)
                keys[j] = 0;
    }
    if (!t) {
        float factor = 3.16f / sum;
        if (!isfinite(factor)) {
            atomicExch(invalid, 1);
            factor = 0;
        }
#pragma unroll
        for (int j = 0; j < 10; ++j)
            route->weight[j] = selected[j] * factor;
    }
}

inline void launch(int threads, int n, const float *scores, const float *bias, Route *out,
                   int *error, bool separate, cudaStream_t stream = cudaStreamPerThread) {
    if (threads == 32)
        select<32><<<n, 32, 0, stream>>>(scores, bias, out, error, separate);
    else if (threads == 128)
        select<128><<<n, 128, 0, stream>>>(scores, bias, out, error, separate);
    else
        select<512><<<n, 512, 0, stream>>>(scores, bias, out, error, separate);
}
} // namespace routing
