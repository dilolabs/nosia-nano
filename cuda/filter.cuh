#pragma once
#include "sampling.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>

namespace sampling {
struct FilterRow {
    Options options;
    bool mask_eos;
};

// Reuse the engine's attention scratch once the target logits are ready.
// The original logits must survive for MTP and exact prefix replays.
struct Filters {
    FilterRow rows[SLOTS];
    Candidate cuts[SLOTS];
    int ids[VOCAB];
    float keys[SLOTS][VOCAB], sorted[SLOTS][VOCAB];
    int ranks[SLOTS][VOCAB];
    double prefix[SLOTS][VOCAB];
};
constexpr int tile = 1024, tiles = VOCAB / tile;
static_assert(tiles == 256);

__device__ inline float filter_key(float value, int id, bool mask_eos) {
    // The draw still checks every original logit for errors.
    if (!isfinite(value) || (id == 2 && mask_eos))
        return -INFINITY;
    return value == 0.f ? 0.f : value;
}

__global__ void prepare_keys(Filters *ws, const float *logits) {
    int row = blockIdx.y, id = blockIdx.x * blockDim.x + threadIdx.x;
    if (!row)
        ws->ids[id] = id;
    ws->keys[row][id] = filter_key(logits[row * VOCAB + id], id, ws->rows[row].mask_eos);
}

constexpr int max_partial = 64;
namespace partial_top_k {
constexpr int fanout = 16, groups = max_partial * fanout;
static_assert(groups == 256 * 4 && groups * fanout * fanout == VOCAB);

__device__ inline float max16(float x, unsigned mask) {
#pragma unroll
    for (int d = 8; d; d >>= 1)
        x = fmaxf(x, __shfl_xor_sync(mask, x, d));
    return x;
}

// Summarize contiguous groups of 256 and 16 in the existing row scratch.
// Each group is represented by its best score; earlier groups win ties.
// The advanced sampler supplies one already-masked row in keys[0]. Keep
// that row intact for the draw and logprob denominator, using keys[1] instead.
template <bool Adjusted = false> __global__ void maxima(Filters *ws, const float *logits) {
    int row = blockIdx.y, group = blockIdx.x, t = threadIdx.x;
    if (!Adjusted && !ws->rows[row].options.filtered())
        return;
    int id = group * 256 + t;
    float x =
        Adjusted ? logits[id] : filter_key(logits[row * VOCAB + id], id, ws->rows[row].mask_eos);
    auto *summary = ws->keys[Adjusted ? 1 : row];
    __shared__ float peaks[fanout];
    x = max16(x, ~0u);
    if (!(t % fanout))
        peaks[t / fanout] = x;
    __syncthreads();
    if (t < fanout) {
        float peak = peaks[t];
        summary[groups + group * fanout + t] = peak;
        peak = max16(peak, 0xffffu);
        if (!t)
            summary[group] = peak;
    }
}

// A discarded group has 64 tokens ahead of it in 64 distinct groups.
// Expand only the winning groups at each level: 1024 coarse maxima, then
// 1024 fine maxima, then 1024 individual scores, irrespective of tie density.
template <bool Adjusted = false> __global__ void rank(Filters *ws, const float *logits) {
    int row = blockIdx.x, t = threadIdx.x;
    if (!Adjusted && !ws->rows[row].options.filtered())
        return;
    using Sort = cub::BlockRadixSort<float, 256, 4, int>;
    __shared__ typename Sort::TempStorage storage;
    __shared__ int selected[max_partial], ordered[max_partial];
    int base = 4 * t;
#pragma unroll 1
    for (int level = 0; level < 3; ++level) {
        auto *values =
            level == 2 ? logits + row * VOCAB : ws->keys[Adjusted ? 1 : row] + level * groups;
        float keys[4];
        int ids[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int id = base + j;
            ids[j] = id;
            keys[j] = !Adjusted && level == 2 ? filter_key(values[id], id, ws->rows[row].mask_eos)
                                              : values[id];
        }
        Sort(storage).SortDescendingBlockedToStriped(keys, ids);
        if (level == 2) {
            if (t < max_partial) {
                ws->sorted[row][t] = keys[0];
                ws->ranks[row][t] = ids[0];
            }
            return;
        }
        // Restore vocabulary order before the next stable sort: tied children
        // can belong to parents with different peaks. Four lanes rank each ID.
        if (t < max_partial)
            selected[t] = ids[0];
        __syncthreads();
        int parent = selected[t / 4], pos = 0;
#pragma unroll
        for (int j = 0; j < max_partial; j += 4)
            pos += selected[j + t % 4] < parent;
        pos += __shfl_xor_sync(~0u, pos, 1);
        pos += __shfl_xor_sync(~0u, pos, 2);
        if (!(t % 4))
            ordered[pos] = parent;
        __syncthreads();
        base = ordered[t / 4] * fanout + 4 * (t % 4);
    }
}
} // namespace partial_top_k

// min-p keeps scores within this distance of the leader. Same comparison as
// advanced::detail::prepare, so both samplers keep the same tokens.
__device__ inline double min_p_delta(const Options &opt) {
    return log(double(opt.min_p)) * opt.temperature;
}

// Without top-k or top-p, min-p only needs the leading score, not an order.
// Return the lowest float it keeps. All tokens tied with it stay eligible.
__device__ inline Candidate min_p_cut(const Options &opt, float peak) {
    if (!isfinite(peak))
        return {-INFINITY, VOCAB};
    double delta = min_p_delta(opt);
    float low = nextafterf(float(peak + delta), -INFINITY);
    while (double(low) - peak < delta)
        low = nextafterf(low, INFINITY);
    return {low, VOCAB};
}

// Both min-p and top-k keep a prefix of the ranked scores.
__device__ inline int kept(const Options &opt, const float *sorted) {
    int k = opt.top_k;
    if (!(opt.min_p > 0) || !isfinite(sorted[0]))
        return k;
    double delta = min_p_delta(opt);
    int lo = 1;
    while (lo < k) {
        int mid = (lo + k) / 2;
        if (double(sorted[mid]) - sorted[0] >= delta)
            lo = mid + 1;
        else
            k = mid;
    }
    return k;
}

// Reduce the group maxima left by partial_top_k::maxima.
__global__ void find_min_p_cut(Filters *ws) {
    int row = blockIdx.x, t = threadIdx.x;
    auto opt = ws->rows[row].options;
    Candidate cut{-INFINITY, VOCAB};
    if (opt.filtered()) {
        float peak = -INFINITY;
#pragma unroll
        for (int i = t; i < partial_top_k::groups; i += 256)
            peak = fmaxf(peak, ws->keys[row][i]);
        peak = reduce<true>(peak);
        if (!t)
            cut = min_p_cut(opt, peak);
    }
    if (!t)
        ws->cuts[row] = cut;
}

// Only the first K scores contribute to the nucleus. Accumulate in double
// so that long, low-probability tails survive the prefix sum.
__global__ void tile_mass(Filters *ws) {
    int row = blockIdx.y, first = blockIdx.x * tile;
    auto opt = ws->rows[row].options;
    if (!opt.filtered() || opt.top_p == 0 || opt.top_p == 1 || first >= opt.top_k)
        return;
    opt.top_k = kept(opt, ws->sorted[row]);
    if (first >= opt.top_k)
        return;
    using Scan = cub::BlockScan<double, 256>;
    __shared__ typename Scan::TempStorage storage;
    double weights[4];
    int start = first + 4 * threadIdx.x;
    const float *values = ws->sorted[row];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = start + j;
        weights[j] = i < opt.top_k && isfinite(values[i])
                         ? exp((double(values[i]) - values[0]) / opt.temperature)
                         : 0.;
    }
    Scan(storage).InclusiveSum(weights, weights);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        ws->prefix[row][start + j] = weights[j];
}

// Find the first tile reaching the requested mass, then the crossing token
// within it. Keep the token itself, including when its mass exceeds top_p.
__global__ void find_cut(Filters *ws) {
    int row = blockIdx.x, t = threadIdx.x;
    auto opt = ws->rows[row].options;
    if (!opt.filtered()) {
        if (!t)
            ws->cuts[row] = {-INFINITY, VOCAB};
        return;
    }
    // The partial ranking stops at 64 tokens, but min-p alone can keep more.
    if (!opt.ranked()) {
        if (!t)
            ws->cuts[row] = min_p_cut(opt, ws->sorted[row][0]);
        return;
    }
    opt.top_k = kept(opt, ws->sorted[row]);
    int rank = opt.top_p == 0 ? 0 : opt.top_k - 1;
    if (opt.top_p > 0 && opt.top_p < 1) {
        using Scan = cub::BlockScan<double, tiles>;
        __shared__ typename Scan::TempStorage storage;
        __shared__ double totals[tiles];
        const double *prefix = ws->prefix[row];
        double mass = t * tile < opt.top_k ? prefix[(t + 1) * tile - 1] : 0.;
        double total;
        Scan(storage).InclusiveSum(mass, total);
        totals[t] = total;
        __syncthreads();
        if (t)
            return;
        double target = totals[tiles - 1] * opt.top_p;
        int lo = 0, hi = (opt.top_k - 1) / tile;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (totals[mid] < target)
                lo = mid + 1;
            else
                hi = mid;
        }
        double before = lo ? totals[lo - 1] : 0.;
        lo *= tile;
        hi = min(lo + tile, opt.top_k) - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (before + prefix[mid] < target)
                lo = mid + 1;
            else
                hi = mid;
        }
        rank = lo;
    }
    if (!t)
        ws->cuts[row] = {ws->sorted[row][rank], ws->ranks[row][rank]};
}

// A partial graph requires 1 <= top_k <= max_partial on every row filtered by
// top-k or top-p at every replay. A min-p graph allows neither of the two.
// Unfiltered and greedy rows may be interleaved freely.
inline cudaError_t filter(Filters *ws, size_t bytes, const float *logits, int rows,
                          bool partial = false, bool min_p = false) {
    constexpr size_t offset = (sizeof(Filters) + 255) & ~size_t(255);
    if (bytes <= offset || rows < 1 || rows > SLOTS)
        return cudaErrorInvalidValue;
    if (min_p) {
        partial_top_k::maxima<<<dim3(partial_top_k::groups, rows), 256>>>(ws, logits);
        find_min_p_cut<<<rows, 256>>>(ws);
        return cudaGetLastError();
    }
    if (partial) {
        partial_top_k::maxima<<<dim3(partial_top_k::groups, rows), 256>>>(ws, logits);
        partial_top_k::rank<<<rows, 256>>>(ws, logits);
        tile_mass<<<dim3(1, rows), 256>>>(ws);
        find_cut<<<rows, 256>>>(ws);
        return cudaGetLastError();
    }
    auto *temp = reinterpret_cast<char *>(ws) + offset;
    prepare_keys<<<dim3(VOCAB / 256, rows), 256>>>(ws, logits);
    for (int i = 0; i < rows; ++i) {
        size_t available = bytes - offset;
        // Stable sort: ascending vocabulary ID breaks score ties.
        auto rc = cub::DeviceRadixSort::SortPairsDescending(
            temp, available, ws->keys[i], ws->sorted[i], ws->ids, ws->ranks[i], VOCAB,
            0, 32, cudaStreamPerThread);
        if (rc != cudaSuccess)
            return rc;
    }
    tile_mass<<<dim3(tiles, rows), 256>>>(ws);
    find_cut<<<rows, 256>>>(ws);
    return cudaGetLastError();
}
} // namespace sampling
