#pragma once
#include "ops.cuh"

// Only the draft distribution is truncated. Keep the first WINDOW prefix
// slots for uncommon vocabulary and the full history for suffix matching.
constexpr int COMMON = 12288;
constexpr int BUCKETS = VOCAB / 256, GATHER = WINDOW + BUCKETS;
static_assert((COMMON + GATHER) % 1024 == 0 && COMMON + GATHER <= VOCAB);

struct DraftList {
    uint32_t ids[GATHER], seen[VOCAB / 32], prefix[CONTEXT];
    float maximum, probability;
    int copied; // tokens copy_draft::fill placed after the first draft

    __device__ void remember(uint32_t id, int pos) {
        prefix[pos] = id;
        if (pos < WINDOW && id >= COMMON) {
            unsigned mask = 1u << (id % 32);
            if (!(atomicOr(seen + id / 32, mask) & mask))
                ids[pos] = id;
        }
    }
};

// A name, line of code or phrase often repeats. Boost only the draft
// continuation of the longest matching suffix, preferring the latest tie.
// Draft K/V row p pairs the target state at p with the token at p+1.
__device__ inline void boost_suffix(float *scores, DraftList *list, const uint32_t *token, int pos) {
    if (!threadIdx.x)
        list->prefix[pos] = *token;
    __syncthreads();
    int best = 0;
    for (int j = threadIdx.x; j < pos; j += blockDim.x) {
        int n = 0;
        while (n <= j && n < 6 && list->prefix[j - n] == list->prefix[pos - n])
            n++;
        if (n)
            best = max(best, n * CONTEXT + j);
    }
    best = int(reduce<true>(float(best)));
    if (!best)
        return;
    uint32_t next = list->prefix[best % CONTEXT + 1];
    float bonus = 0.6f * (best / CONTEXT);
    if (next < COMMON) {
        if (!threadIdx.x)
            scores[next] += bonus;
    } else {
        for (int j = threadIdx.x; j < GATHER; j += blockDim.x)
            if (list->ids[j] == next)
                scores[COMMON + j] += bonus;
    }
}

__global__ void suffix_bonus(float *scores, DraftList *list, const uint32_t *token,
                             const int *draft_position) {
    boost_suffix(scores, list, token, *draft_position + 1);
}

// Reuse the last committed target distribution to suggest rarer tokens.
// The buckets are disjoint. Never count an ID already present in the
// common vocabulary or prompt a second time in the draft softmax.
__global__ void shortlist(const float *logits, DraftList *list, const int *committed) {
    if (committed)
        logits += (*committed - 1) * VOCAB;
    int id = blockIdx.x * 256 + threadIdx.x;
    float score = logits[id];
    __shared__ int best;
    if (!threadIdx.x)
        best = VOCAB;
    float high = reduce<true>(score);
    if (score == high)
        atomicMin(&best, id);
    __syncthreads();
    if (!threadIdx.x) {
        bool use = best >= COMMON && best < VOCAB && !(list->seen[best / 32] & (1u << (best % 32)));
        list->ids[WINDOW + blockIdx.x] = use ? best : 0;
    }
}

__global__ void add_candidates(DraftList *list, const uint32_t *ids, int n, int position) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        list->remember(ids[i], position + i);
}

// Normalize only over the distinct candidate IDs. Duplicate entries in
// the gathered prefix are padded with ID zero, already in the common set.
__device__ inline void draft_confidence(const float *logits, DraftList *list, const int *invalid) {
    if ((invalid && *invalid) || !isfinite(list->maximum)) {
        if (!threadIdx.x)
            list->probability = 0;
        return;
    }
    float sum = 0;
    for (int i = threadIdx.x; i < COMMON + GATHER; i += blockDim.x)
        if (i < COMMON || list->ids[i - COMMON])
            sum += __expf(logits[i] - list->maximum);
    sum = reduce(sum);
    if (!threadIdx.x)
        list->probability = 1.f / sum;
}

__global__ void confidence(const float *logits, DraftList *list, const int *invalid = nullptr) {
    draft_confidence(logits, list, invalid);
}

// MTP row p joins the normalized target state at p and embedding at p+1.
// Each half is normalized independently before the 6144 -> 3072 projection.
template <bool Visual = false>
__global__ void join_draft(const BF *table, const uint32_t *ids, const float *hidden,
                           const BF *norm_e, const BF *norm_h, float *pair,
                           const BF *const *images = nullptr) {
    int row = blockIdx.x / 2;
    bool h = blockIdx.x % 2;
    const BF *w = h ? norm_h : norm_e;
    const BF *embedding = table + size_t(ids[row]) * D;
    if constexpr (Visual)
        if (images[row])
            embedding = images[row];
    float v[D / 256], sum = 0;
#pragma unroll
    for (int j = 0; j < D / 256; j++) {
        int i = j * 256 + threadIdx.x;
        v[j] = h ? hidden[row * D + i] : float(embedding[i]);
        sum = fmaf(v[j], v[j], sum);
    }
    float inv = rsqrtf(reduce(sum) / D + 1.e-5f);
#pragma unroll
    for (int j = 0; j < D / 256; j++) {
        int i = j * 256 + threadIdx.x;
        pair[blockIdx.x * D + i] = bf(v[j] * inv * float(w[i]));
    }
}

__global__ void add_residual(float *x, const float *update, const float *extra = nullptr) {
    int i = blockIdx.x * 256 + threadIdx.x;
    x[i] = bf(x[i] + (extra ? bf(update[i] + extra[i]) : update[i]));
}

// The first row always consumes the real input. A mismatch emits the
// verifier's correction and discards all following predictions.
__host__ __device__ constexpr int accepted_rows(const uint32_t *ids, const int *tokens, int batch) {
    int n = 1;
    while (n < batch && tokens[n - 1] != 2 && tokens[n - 1] == int(ids[n]))
        n++;
    return n;
}
