#pragma once
#include "ops.cuh"
#include <curand_kernel.h>

namespace sampling {
struct Options {
    uint64_t seed;
    float temperature;
    int start; // Position of the final prompt token, predicting output token zero.
    int top_k = VOCAB;
    double top_p = 1;
    float min_p = 0;
    __host__ __device__ bool ranked() const { return top_k < VOCAB || top_p < 1; }
    __host__ __device__ bool filtered() const {
        return temperature > 0 && (ranked() || min_p > 0);
    }
};
struct Candidate {
    float score;
    int id;
};
constexpr int blocks = VOCAB / (4 * 256);
static_assert(blocks == 256);

// Draw from an open interval. Keep the small tail accurate even when the
// corresponding uniform would round to 1 in float.
__device__ inline float gumbel(uint32_t bits) {
    float log_u = bits < 0x80000000u ? logf((float(bits) + 0.5f) * 0x1p-32f)
                                     : log1pf(-(float(~bits) + 0.5f) * 0x1p-32f);
    return -logf(-log_u);
}

// Compact lists are not indexed by vocabulary ID. Reconstruct the same
// Philox counter and component used by the full four-way draw below.
__device__ inline float gumbel_at(int id, int position, uint64_t seed) {
    constexpr int stride = blocks * 256;
    uint4 counter = make_uint4(id % stride, position, 0, 0);
    uint2 key = make_uint2(uint32_t(seed), uint32_t(seed >> 32));
    uint4 r = curand_Philox4x32_10(counter, key);
    int lane = id / stride;
    return gumbel(lane < 2 ? (lane == 0 ? r.x : r.y) : (lane == 2 ? r.z : r.w));
}

// Gumbel-max gives softmax(logits / temperature) without changing the scores
// used by the draft and prefix cache. Reduce the perturbed values themselves.
template <bool Last>
__device__ inline void draw(Options opt, int position, bool mask_eos, const float *logits,
                            Candidate *scratch, int *out, const Candidate *cut = nullptr) {
    if (opt.temperature == 0)
        return;
    int t = threadIdx.x;
    Candidate best{-INFINITY, VOCAB};
    if constexpr (Last) {
        best = scratch[t];
    } else {
        // No RNG cursor: rejected rows, batch order and cache hits cannot
        // change the next draw. Each thread covers four vocabulary IDs.
        int group = blockIdx.x * 256 + t;
        uint4 counter = make_uint4(group, position - opt.start, 0, 0);
        uint2 key = make_uint2(uint32_t(opt.seed), uint32_t(opt.seed >> 32));
        uint4 r = curand_Philox4x32_10(counter, key);
        uint32_t bits[] = {r.x, r.y, r.z, r.w};
        // A common shift preserves softmax. Center on the greedy score so
        // tiny perturbations survive FP32 rounding when leaders are tied.
        int greedy = *out;
        float center = greedy >= 0 && greedy < VOCAB ? logits[greedy] : 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int id = group + j * blocks * 256;
            float value = logits[id];
            if (!isfinite(value)) {
                best = {INFINITY, -1};
            } else if (!(mask_eos && id == 2) &&
                       (!cut || value > cut->score || (value == cut->score && id <= cut->id))) {
                float score = fmaf(opt.temperature, gumbel(bits[j]), value - center);
                if (score > best.score)
                    best = {score, id};
            }
        }
    }
    __shared__ int winner;
    if (!t)
        winner = VOCAB;
    float high = reduce<true>(best.score);
    if (best.score == high)
        atomicMin(&winner, best.id);
    __syncthreads();
    if (!t) {
        if constexpr (Last) {
            if (*out >= 0) // Preserve errors detected before sampling.
                *out = winner;
        } else {
            scratch[blockIdx.x] = {high, winner};
        }
    }
}
} // namespace sampling
