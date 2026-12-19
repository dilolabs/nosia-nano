#pragma once
#include "prefill.cuh"
#include <cassert>

namespace route_tiles {
constexpr int mode(int rows) { return rows >= 2048 ? 2 : rows >= 1024 ? 1 : 0; }
constexpr int words = (64 + 1) * 512 + 10 * CHUNK;
static_assert(sizeof(Prompt::low) >= words * sizeof(int));
constexpr int bits = 17;
static_assert(10 * CHUNK < (1 << bits) && group_limit(CHUNK) < (1 << (32 - bits)));

// Each block handles a disjoint stripe of assignments. Capture the local
// rank while counting, so the final scatter has no contended atomics.
__global__ void count(const Route *routes, int n, int *counts, int *ranks) {
    __shared__ int hist[512];
    int t = threadIdx.x;
    hist[t] = 0;
    __syncthreads();
    for (int i = blockIdx.x * 512 + t; i < 10 * n; i += gridDim.x * 512) {
        int expert = routes[i / 10].id[i % 10];
        ranks[i] = atomicAdd(hist + expert, 1);
    }
    __syncthreads();
    counts[blockIdx.x * 512 + t] = hist[t];
}

__device__ inline unsigned inclusive(unsigned v) {
    for (int d = 1; d < 32; d *= 2) {
        unsigned prev = __shfl_up_sync(0xffffffff, v, d);
        if (threadIdx.x % 32 >= d)
            v += prev;
    }
    return v;
}

// The low 17 bits count assignments, the high 15 bits count tiles. Neither
// total overflows for a full CHUNK. Tiles retain the canonical expert order.
__global__ void offsets(int blocks, int *counts, int *base, Groups *g) {
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    int n = 0;
#pragma unroll 4
    for (int k = 0; k < blocks; ++k) {
        int current = counts[512 * k + t];
        counts[512 * k + t] = n;
        n += current;
    }
    unsigned own = unsigned(n) + (unsigned((n + 15) / 16) << bits);
    unsigned sum = inclusive(own);
    __shared__ unsigned totals[16];
    if (lane == 31)
        totals[warp] = sum;
    __syncthreads();
    if (!warp) {
        unsigned v = inclusive(lane < 16 ? totals[lane] : 0u);
        if (lane < 16)
            totals[lane] = v;
    }
    __syncthreads();
    if (warp)
        sum += totals[warp - 1];
    if (t == 511)
        g->size = int(sum >> bits);
    sum -= own;
    int begin = sum & ((1u << bits) - 1), first = sum >> bits;
    base[t] = begin;
    for (int k = 0; k < n; k += 16)
        g->tiles[first + k / 16] = {t, begin + k, min(16, n - k)};
}

__global__ void scatter(const Route *routes, int n, int blocks, const int *counts, const int *base,
                        const int *ranks, Groups *g) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n * 10) {
        int expert = routes[i / 10].id[i % 10];
        int part = i / 512 & (blocks - 1);
        g->slots[base[expert] + counts[512 * part + expert] + ranks[i]] = i;
    }
}

inline void launch(int mode, int n, const Route *routes, Groups *g, int *scratch) {
    assert(mode >= 1 && mode <= 4 && n >= 1 && n <= CHUNK);
    int blocks = 4 << mode;
    int *base = scratch + blocks * 512, *ranks = base + 512;
    count<<<blocks, 512>>>(routes, n, scratch, ranks);
    offsets<<<1, 512>>>(blocks, scratch, base, g);
    scatter<<<(n * 10 + 255) / 256, 256>>>(routes, n, blocks, scratch, base, ranks, g);
}
} // namespace route_tiles
