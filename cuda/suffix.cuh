#pragma once
#include "mtp.cuh"
#include <algorithm>

// Experimental replacement for suffix_bonus on long histories. Keep the two
// launches independent of the current position so they can be captured once.
namespace suffix {
constexpr int blocks = 128;
static_assert(7 * CONTEXT <= 1 << 24); // rank is still exact in the float reduction

__global__ void matches(const DraftList *list, const uint32_t *token, const int *draft_position,
                        int *winners) {
    const int pos = *draft_position + 1;
    const uint32_t last = *token;
    const auto *p = list->prefix;
    int best = 0;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < pos; j += blockDim.x * gridDim.x) {
        if (p[j] != last)
            continue;
        int n = 1;
#pragma unroll
        for (; n < 6; ++n)
            if (n > j || p[j - n] != p[pos - n])
                break;
        best = max(best, n * CONTEXT + j);
    }
    int winner = int(reduce<true>(float(best)));
    if (!threadIdx.x)
        winners[blockIdx.x] = winner;
}

__global__ void update(float *scores, DraftList *list, const uint32_t *token,
                       const int *draft_position, const int *winners) {
    // No search block reads prefix[pos]. Install it before looking up the
    // continuation of a match ending at pos-1, including repeated tokens.
    if (!threadIdx.x)
        list->prefix[*draft_position + 1] = *token;
    __syncthreads();
    int best = int(reduce<true>(float(winners[threadIdx.x])));
    if (!best)
        return;
    uint32_t next = list->prefix[best % CONTEXT + 1];
    float bonus = 0.6f * (best / CONTEXT);
    if (next < COMMON) {
        if (!threadIdx.x)
            scores[next] += bonus;
    } else {
        for (int i = threadIdx.x; i < GATHER; i += blockDim.x)
            if (list->ids[i] == next)
                scores[COMMON + i] += bonus;
    }
}

inline void apply(float *scores, DraftList *list, const uint32_t *token, const int *draft_position,
                  int *winners) {
    matches<<<blocks, 256>>>(list, token, draft_position, winners);
    update<<<1, blocks>>>(scores, list, token, draft_position, winners);
}
} // namespace suffix

// Draft a whole continuation when the text repeats: file edits, quotes, JSON. Runs after
// the first MTP draft, which has stored prefix[pos] and must agree with the copy.
namespace copy_draft {
// A rank below 1 << 24 is exact in the float reduction.
constexpr int shortest = 12, longest = std::min(24, (1 << 24) / CONTEXT - 1);
static_assert(longest >= shortest);

__global__ void matches(const DraftList *list, const int *draft_position, int *winners) {
    const int pos = *draft_position + 1;
    const auto *p = list->prefix;
    const uint32_t last = p[pos];
    int best = 0;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < pos; j += blockDim.x * gridDim.x) {
        int n = 0;
        while (n < longest && n <= j && p[j - n] == (n ? p[pos - n] : last))
            n++;
        if (n)
            best = max(best, n * CONTEXT + j);
    }
    int winner = int(reduce<true>(float(best)));
    if (!threadIdx.x)
        winners[blockIdx.x] = winner;
}

// ids[0] is the input at pos, ids[1] the first draft. Copies up to count - 1 more.
__global__ void fill(DraftList *list, const int *draft_position, const int *winners,
                     uint32_t *ids, int count) {
    int best = int(reduce<true>(float(winners[threadIdx.x])));
    if (threadIdx.x)
        return;
    const int pos = *draft_position + 1, from = best % CONTEXT + 1;
    int copied = 0;
    if (best / CONTEXT >= shortest && list->prefix[from] == ids[1])
        for (; copied + 1 < count && from + copied + 1 <= pos; copied++)
            ids[copied + 2] = list->prefix[from + copied + 1];
    list->copied = copied;
}
} // namespace copy_draft
