#pragma once
#include "ops.cuh"
#include <cuda_pipeline.h>

namespace dsa {
// Keep score and mask scratch within the 512K profile budget.
constexpr int batch = CONTEXT > 524288 ? 256 : 512;
constexpr int bins = 2048, parts = 32;
// Graphs may be replayed at any position within their captured key grid.
// The caller includes the last speculative row of every participating lane.
constexpr int compact = 16384;
static_assert(WINDOW < compact && compact < CONTEXT && compact % 128 == 0);
constexpr int decode_limit(int end) {
    return end <= WINDOW ? WINDOW : end <= compact ? compact : CONTEXT;
}
constexpr int shortlist = 16384, warps = 16, prune_start = 32768;
static_assert(CONTEXT % 64 == 0, "Score tiles fill the last 64-key block");

struct Cut {
    unsigned value;
    int rank; // One-based rank inside the selected prefix.
};

struct Workspace {
    unsigned scores[batch][CONTEXT];
    uint2 masks[batch][CONTEXT / 32];
    Cut cuts[batch];
    int hist[8][parts][bins];
    uint2 candidates[batch][shortlist];
    unsigned indices[batch][shortlist];
    int lengths[batch];
};

// Unsigned order agrees with floating-point order, including negative scores.
// Canonicalize signed zero so ties are always resolved by the key index.
__device__ inline unsigned ordered(float score) {
    unsigned u = __float_as_uint(score == 0.f ? 0.f : score);
    return u ^ ((u >> 31) ? ~0u : 0x80000000u);
}

__device__ inline uint4 load8(const BF *p) {
    uint4 v;
    memcpy(&v, __builtin_assume_aligned(p, 16), 16);
    return v;
}

// Each group of four lanes loads 32 contiguous BF16 values. Both operands
// use the same K permutation so two successive MMAs consume each uint4.
__device__ inline void mma(float (&acc)[4], unsigned a, unsigned b, unsigned c, unsigned d,
                           unsigned x, unsigned y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a), "r"(b), "r"(c), "r"(d), "r"(x), "r"(y));
}

// Swizzle groups of four vectors so eight lanes accessing different rows
// can read the same columns without shared-memory bank conflicts.
__device__ inline int slot(int row, int col) { return row * 16 + (col ^ ((row & 3) * 4)); }

// A warp computes [8 queries x 4 heads, 32 keys]. Map two heads to the
// upper/lower halves of each MMA so each lane owns all four contributions.
// In decode the whole batch fits in a warp tile; bypass shared memory.
// Cold panels use 16 queries with direct reads, which needs complete tiles of
// queries and keys, or 32 with shared staging, which repeats the last row.
template <bool Decode, int Tile = 0>
__global__ void score(const BF *__restrict__ query, const BF *__restrict__ keys,
                      const BF *__restrict__ weights, Workspace *ws, int n, int start,
                      const int *position, const Lane *lanes = nullptr, int layer = 0) {
    static_assert(Tile == 0 || (!Decode && (Tile == 16 || Tile == 32)));
    constexpr bool full = Tile != 0;
    constexpr int queries = full ? Tile : 16, heads = queries * 4;
    constexpr bool direct = Decode || Tile == 16;
    // Independent histories occupy separate rows of the same workspace.
    // Speculative rows instead share one bank and have consecutive positions.
    int dest = !full && lanes ? blockIdx.y : 0;
    if (!full && lanes) {
        start = lanes[dest].position;
        n = 1;
        query += dest * 512;
        weights += dest * 4;
    }
    if (!full && position)
        start = *position;
    int length = start + n;
    int t = threadIdx.x, warp = t / 32, r = t / 4 % 8, sub = t % 4;
    // Sweep the small query panel first, reusing a key tile from L2.
    int first = Decode ? 0 : blockIdx.x * queries;
    int base = Decode ? (blockIdx.x * 4 + warp) * 32 : blockIdx.y * 64;
    int end = start + first + queries;
    if (full ? base >= end : (length <= WINDOW || base >= min(length, end)))
        return;
    if (!full && lanes)
        keys = lanes[dest].keys + layer * lanes[dest].capacity * 128;
    constexpr int vectors = (heads + 64) * 16;
    static_assert(vectors * sizeof(uint4) <= 48 * 1024);
    __shared__ uint4 cache[direct ? 1 : vectors];
    if constexpr (!direct) {
#pragma unroll
        for (int i = t; i < vectors; i += queries * 8) {
            int row = i / 16, col = i % 16;
            int q = first + row / 32 * 8 + row % 8;
            int head = min(q, n - 1) * 4 + row / 8 % 4;
            int k = base + row - heads;
            const BF *src = row < heads ? query + head * 128
                                         : keys + min(k, length - 1) * 128;
            if constexpr (Tile == 32)
                __pipeline_memcpy_async(cache + slot(row, col), src + col * 8, 16);
            else
                cache[slot(row, col)] = load8(src + col * 8);
        }
        if constexpr (Tile == 32) {
            __pipeline_commit();
            __pipeline_wait_prior(0);
        }
        __syncthreads();
    }
    int row = first + (Decode ? 0 : warp / 2 * 8) + r;
    int key = base + (Decode ? 0 : warp % 2 * 32);
    float acc[2][4][4] = {};
#pragma unroll
    for (int p = 0; p < 4; p++) {
        int col = p * 4 + sub;
        uint4 q[4], k[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            if constexpr (Tile == 16) {
                q[i] = load8(query + (row * 4 + i) * 128 + col * 8);
                k[i] = load8(keys + (key + i * 8 + r) * 128 + col * 8);
            } else if constexpr (Decode) {
                q[i] = load8(query + (min(row, n - 1) * 4 + i) * 128 + col * 8);
                k[i] = load8(keys + min(key + i * 8 + r, length - 1) * 128 + col * 8);
            } else {
                q[i] = cache[slot(warp / 2 * 32 + r + i * 8, col)];
                k[i] = cache[slot(heads + warp % 2 * 32 + r + i * 8, col)];
            }
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            uint4 a = q[2 * h], b = q[2 * h + 1];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                mma(acc[h][i], a.x, b.x, a.y, b.y, k[i].x, k[i].y);
                mma(acc[h][i], a.z, b.z, a.w, b.w, k[i].z, k[i].w);
            }
        }
    }
    if (!full && (row >= n || start + row < WINDOW))
        return;
    float w[4];
#pragma unroll
    for (int h = 0; h < 4; h++)
        w[h] = float(weights[row * 4 + h]);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        unsigned pair[2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float s = 0;
#pragma unroll
            for (int h = 0; h < 4; h++)
                s = fmaf(w[h], fmaxf(acc[h / 2][i][2 * (h % 2) + j], 0.f), s);
            pair[j] = ordered(s);
        }
        auto *dst = ws->scores[dest + row] + key + i * 8 + sub * 2;
        memcpy(__builtin_assume_aligned(dst, 8), pair, 8);
    }
}

// Exclusive block prefix sum. Only one partial sum per warp goes through
// shared memory. The caller synchronizes before reusing the same storage.
template <int Threads> __device__ inline int prefix(int x, int *partial) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int sum = x;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        int y = __shfl_up_sync(~0u, sum, d);
        if (lane >= d)
            sum += y;
    }
    if (lane == 31)
        partial[warp] = sum;
    __syncthreads();
    if (!warp) {
        int total = lane < Threads / 32 ? partial[lane] : 0;
#pragma unroll
        for (int d = 1; d < Threads / 32; d *= 2) {
            int y = __shfl_up_sync(~0u, total, d);
            if (lane >= d)
                total += y;
        }
        if (lane < Threads / 32)
            partial[lane] = total;
    }
    __syncthreads();
    return sum - x + (warp ? partial[warp - 1] : 0);
}

constexpr int threads = 256;

// Count the next radix digit only for scores with the selected prefix.
// The final pass overlaps one already fixed bit, covering all 32 bits.
template <int Stride>
__device__ inline void histogram(const unsigned *scores, int length, int part, int shift, Cut cut,
                                 int *hist) {
    int t = threadIdx.x;
    for (int i = t; i < bins; i += threads)
        hist[i] = 0;
    __syncthreads();
    unsigned mask = shift == 21 ? 0 : shift == 10 ? ~0u << 21 : ~0u << 10;
#pragma unroll 4
    for (int i = t + part * threads; i < length; i += threads * Stride) {
        unsigned value = scores[i];
        if ((value & mask) == cut.value)
            atomicAdd(&hist[(value >> shift) & (bins - 1)], 1);
    }
    __syncthreads();
}

template <int Threads = threads>
__device__ inline Cut choose(const int *hist, int shift, Cut cut) {
    __shared__ int partial[Threads / 32];
    __shared__ Cut result;
    constexpr int per = bins / Threads;
    int local[per] = {}, total = 0;
    int base = bins - 1 - int(threadIdx.x) * per;
#pragma unroll
    for (int j = 0; j < per; j++) {
        local[j] = hist[base - j];
        total += local[j];
    }
    int rank = cut.rank - prefix<Threads>(total, partial);
    if (rank > 0 && rank <= total) {
#pragma unroll
        for (int j = 0; j < per; j++) {
            if (rank > 0 && rank <= local[j])
                result = {cut.value | (unsigned(base - j) << shift), rank};
            rank -= local[j];
        }
    }
    __syncthreads();
    return result;
}

// Estimate the upper tail from one out of every 16 stripes. This is only
// a pruning hint. We keep every score >= the pivot, and always fall back to
// the original row if the candidates overrun a buffer or do not cover top-k.
__global__ void estimate(Workspace *ws, int start) {
    __shared__ int hist[bins];
    int row = blockIdx.x, length = start + row + 1;
    Cut target{0, WINDOW * 3 / 2 / 16};
    histogram<16>(ws->scores[row], length, 0, 21, target, hist);
    Cut pivot = choose(hist, 21, target);
    if (!threadIdx.x)
        ws->cuts[row] = pivot;
}

// Each warp compacts its own contiguous slice. Concatenating in warp order
// keeps original indices sorted, including when many scores are identical.
__global__ void prune(Workspace *ws, int start) {
    constexpr int limit = shortlist / warps;
    __shared__ int counts[warps];
    int row = blockIdx.x, length = start + row + 1;
    int t = threadIdx.x, warp = t / 32, lane = t % 32;
    int size = ((length + warps * 32 - 1) / (warps * 32)) * 32;
    int first = warp * size, end = min(first + size, length);
    unsigned pivot = ws->cuts[row].value;
    auto *candidates = ws->candidates[row] + warp * limit;
    int count = 0;
#pragma unroll 8
    for (int base = first; base < end; base += 32) {
        int i = base + lane;
        unsigned value = ws->scores[row][i];
        bool take = i < end && value >= pivot;
        unsigned mask = __ballot_sync(~0u, take);
        int slot = count + __popc(mask & ((1u << lane) - 1));
        if (take && slot < limit)
            candidates[slot] = {value, unsigned(i)};
        count += __popc(mask);
    }
    if (!lane)
        counts[warp] = count;
    __syncthreads();
    int c = lane < warps ? counts[lane] : 0;
    int total = __reduce_add_sync(~0u, c);
    bool valid = total > WINDOW && !__any_sync(~0u, c > limit);
    if (!t)
        ws->lengths[row] = valid ? total : length;
    if (!valid)
        return;
    int offset = __reduce_add_sync(~0u, lane < warp ? c : 0);
    for (int i = lane; i < count; i += 32) {
        uint2 item = candidates[i];
        ws->scores[row][offset + i] = item.x;
        ws->indices[row][offset + i] = item.y;
    }
}

__global__ void prefill_cut(Workspace *ws, int start) {
    __shared__ int hist[bins];
    int row = blockIdx.x, length = start >= prune_start ? ws->lengths[row] : start + row + 1;
    if (length <= WINDOW)
        return;
    Cut cut{0, WINDOW};
    for (int digit = 0; digit < 3; digit++) {
        int shift = digit == 0 ? 21 : digit == 1 ? 10 : 0;
        histogram<1>(ws->scores[row], length, 0, shift, cut, hist);
        cut = choose(hist, shift, cut);
    }
    if (!threadIdx.x)
        ws->cuts[row] = cut;
}

__device__ inline void write_mask(Workspace *ws, int row, int i, int length, unsigned score,
                                  unsigned threshold) {
    unsigned greater = __ballot_sync(~0u, i < length && score > threshold);
    unsigned equal = __ballot_sync(~0u, i < length && score == threshold);
    if (!(i & 31))
        ws->masks[row][i / 32] = {greater, equal};
}

// Only unpruned prompt rows can take this path. Retain the exact 32-bit
// scores across the three radix passes, including the last partial stripe.
template <int Limit, bool Mark, int Threads>
__device__ __forceinline__ void cached_row(Workspace *ws, int start) {
    static_assert(Limit % Threads == 0 && Limit <= prune_start);
    constexpr int stripes = Limit / Threads;
    int t = threadIdx.x, row = blockIdx.x, length = start + row + 1;
    if (length <= WINDOW)
        return;
    unsigned values[stripes];
#pragma unroll
    for (int j = 0; j < stripes; j++) {
        int i = t + j * Threads;
        values[j] = i < length ? ws->scores[row][i] : 0;
    }
    __shared__ int hist[bins];
    Cut cut{0, WINDOW};
    unsigned mask = 0;
#pragma unroll 1
    for (int digit = 0; digit < 3; digit++) {
        int shift = digit == 0 ? 21 : digit == 1 ? 10 : 0;
#pragma unroll
        for (int i = t; i < bins; i += Threads)
            hist[i] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < stripes; j++)
            if (t + j * Threads < length && (values[j] & mask) == cut.value)
                atomicAdd(&hist[(values[j] >> shift) & (bins - 1)], 1);
        __syncthreads();
        cut = choose<Threads>(hist, shift, cut);
        mask = ~0u << shift;
    }
    if (!t)
        ws->cuts[row] = cut;
    if constexpr (Mark) {
        // All lanes participate, including the unused end of the last warp.
        // The gather reads only masks covering the causal prefix.
#pragma unroll
        for (int j = 0; j < stripes; ++j)
            write_mask(ws, row, t + j * Threads, length, values[j], cut.value);
    }
}

template <int Limit, bool Mark> __global__ void cached_cut(Workspace *ws, int start) {
    cached_row<Limit, Mark, threads>(ws, start);
}

// Bound each thread to 32 live score words for the largest unpruned panels.
template <int Threads = 1024>
__global__ void __launch_bounds__(Threads) wide_cut(Workspace *ws, int start) {
    cached_row<32768, true, Threads>(ws, start);
}

template <bool Mark = false>
inline void threshold(Workspace *ws, int rows, int first, bool cached) {
    int end = first + rows;
    if (!cached || end > prune_start)
        prefill_cut<<<rows, threads>>>(ws, first);
    else if (end <= 4096)
        cached_cut<4096, Mark><<<rows, threads>>>(ws, first);
    else if (end <= 8192)
        cached_cut<8192, Mark><<<rows, threads>>>(ws, first);
    else if (end <= 16384)
        cached_cut<16384, Mark><<<rows, threads>>>(ws, first);
    else
        cached_cut<32768, Mark><<<rows, threads>>>(ws, first);
}

// Decode has too few rows to fill the device. Stripe each histogram over
// multiple CTAs and combine their counts before selecting the next digit.
__device__ inline int row_length(int start, const int *position, int row, const Lane *lanes) {
    return lanes ? lanes[row].position + 1 : (position ? *position : start) + row + 1;
}

template <int Parts>
__global__ void decode_hist(Workspace *ws, int start, const int *position, int shift,
                            const Lane *lanes) {
    __shared__ int hist[bins];
    int row = blockIdx.y, length = row_length(start, position, row, lanes);
    if (length <= WINDOW)
        return;
    Cut cut = shift == 21 ? Cut{0, WINDOW} : ws->cuts[row];
    histogram<Parts>(ws->scores[row], length, blockIdx.x, shift, cut, hist);
    for (int i = threadIdx.x; i < bins; i += threads)
        ws->hist[row][blockIdx.x][i] = hist[i];
}

template <int Parts>
__global__ void decode_cut(Workspace *ws, int start, const int *position, int shift,
                           const Lane *lanes) {
    __shared__ int hist[bins];
    int row = blockIdx.x;
    if (row_length(start, position, row, lanes) <= WINDOW)
        return;
    Cut cut = shift == 21 ? Cut{0, WINDOW} : ws->cuts[row];
    for (int i = threadIdx.x; i < bins; i += threads) {
        int total = 0;
#pragma unroll
        for (int p = 0; p < Parts; p++)
            total += ws->hist[row][p][i];
        hist[i] = total;
    }
    __syncthreads();
    cut = choose(hist, shift, cut);
    if (!threadIdx.x)
        ws->cuts[row] = cut;
}

template <int Parts>
inline void decode_threshold(Workspace *ws, int rows, int first, const int *position,
                             const Lane *lanes) {
    static_assert(Parts > 0 && Parts <= parts);
    for (int shift : {21, 10, 0}) {
        decode_hist<Parts><<<dim3(Parts, rows), threads>>>(ws, first, position, shift, lanes);
        decode_cut<Parts><<<rows, threads>>>(ws, first, position, shift, lanes);
    }
}

__global__ void mark(Workspace *ws, int start, const int *position, bool pruned,
                     const Lane *lanes) {
    int row = blockIdx.y, length = row_length(start, position, row, lanes);
    if (pruned)
        length = ws->lengths[row];
    if (length <= WINDOW)
        return;
    unsigned threshold = ws->cuts[row].value;
    for (int i = blockIdx.x * 256 + threadIdx.x; (i & ~31) < length; i += gridDim.x * 256)
        write_mask(ws, row, i, length, ws->scores[row][i], threshold);
}

// Scan both masks in index order. Take exactly rank of the equal bits,
// preferring earlier keys, and interleave them with all strictly larger keys.
__global__ void gather(Workspace *ws, int *output, int start, const int *position, bool pruned,
                       const Lane *lanes) {
    constexpr int block = 512;
    __shared__ int partial[2][block / 32];
    int row = blockIdx.x, length = row_length(start, position, row, lanes);
    if (pruned && ws->lengths[row] < length)
        length = ws->lengths[row];
    else
        pruned = false;
    if (length <= WINDOW)
        return;
    int count = (length + 31) / 32;
    int chunk = (count + block - 1) / block;
    int begin = threadIdx.x * chunk, end = min(begin + chunk, count);
    int above = 0, same = 0;
    for (int i = begin; i < end; i++) {
        uint2 m = ws->masks[row][i];
        above += __popc(m.x);
        same += __popc(m.y);
    }
    int a = prefix<block>(above, partial[0]);
    int b = prefix<block>(same, partial[1]);
    int rank = ws->cuts[row].rank;
    int dst = row * WINDOW + a + min(b, rank);
    for (int i = begin; i < end; i++) {
        uint2 m = ws->masks[row][i];
        unsigned bits = m.x;
        while (b < rank && m.y) {
            bits |= m.y & -m.y;
            m.y &= m.y - 1;
            b++;
        }
        while (bits) {
            int index = i * 32 + __ffs(bits) - 1;
            output[dst++] = pruned ? ws->indices[row][index] : index;
            bits &= bits - 1;
        }
    }
}

// Before pruning, one thread can cover a whole mask word. There are at most
// 32768 ties and fewer than WINDOW strictly greater scores. The low 16 bits
// of the prefix can therefore count ties without carrying into the high half.
template <int Threads>
__device__ inline void emit_indices(uint2 m, int rank, int *out) {
    int t = threadIdx.x;
    __shared__ int partial[Threads / 32];
    __shared__ int selected[WINDOW];
    int offset = prefix<Threads>((__popc(m.x) << 16) + __popc(m.y), partial);
    int before = offset & 65535;
    int dest = (offset >> 16) + min(before, rank);
    unsigned bits = m.x;
    if (before + __popc(m.y) <= rank)
        bits |= m.y;
    else {
        while (before < rank && m.y) {
            bits |= m.y & -m.y;
            m.y &= m.y - 1;
            ++before;
        }
    }
    while (bits) {
        selected[dest++] = t * 32 + __ffs(bits) - 1;
        bits &= bits - 1;
    }
    // Consecutive lanes now write consecutive indices even for clustered scores.
    __syncthreads();
#pragma unroll
    for (int i = t; i < WINDOW; i += Threads)
        out[i] = selected[i];
}

template <int Threads>
__global__ void __launch_bounds__(Threads) cold_gather(const Workspace *ws, int *output, int start) {
    static_assert(prune_start < 65536 && WINDOW < 32768);
    static_assert(Threads == 512 || Threads == 1024);
    int row = blockIdx.x, t = threadIdx.x, length = start + row + 1;
    if (length <= WINDOW)
        return;
    uint2 m = t * 32 < length ? ws->masks[row][t] : uint2{};
    emit_indices<Threads>(m, ws->cuts[row].rank, output + row * WINDOW);
}

// Bound the working set of the score matrix to 16 MiB. Keep decode,
// short passes, and batches crossing the pruning threshold unchanged.
constexpr int prefill_panel(int n, int start, bool cold_pair = false, bool cold = false) {
    static_assert(prune_start == 32768 && (4 * WINDOW) % 256 == 0);
    if (CONTEXT != 270336 || (!cold && n != 4 * WINDOW && !(cold_pair && n == 2 * WINDOW)) ||
        start < 2 * WINDOW || start + n > prune_start)
        return batch;
    return start + n <= 16384 ? 256 : 128;
}

struct Prefill {
    int panel;
    bool fused, tiled, whole; // whole: complete tiles of queries and keys

    constexpr bool wide_cut(int end) const {
        return fused && tiled && end > 16384 && end <= prune_start;
    }
    constexpr int tile(int end) const { return !tiled ? 0 : whole && end <= 24576 ? 16 : 32; }
};

constexpr Prefill prefill_plan(int n, int start, bool cached, bool cold_pair, bool cold) {
    static_assert(WINDOW % batch == 0 && batch % 128 == 0 && prune_start % WINDOW == 0);
    int panel = cached ? prefill_panel(n, start, cold_pair, cold) : batch;
    bool tiled = CONTEXT == 270336 && cached && cold && start >= WINDOW;
    bool whole = start % WINDOW == 0 && n % WINDOW == 0;
    // Only the original unpruned panels fuse the mask into cached_cut.
    // After pruning even a short panel needs a separate mark kernel.
    bool fused = panel < batch;
    if (tiled && start >= prune_start && start + n <= 131072)
        panel = 128;
    return {panel, fused, tiled, whole};
}
} // namespace dsa

constexpr size_t SELECT_BYTES = sizeof(dsa::Workspace);

// Query and key rows are 16-byte aligned. Dense rows (prefix <= WINDOW)
// leave output untouched. Sparse rows return absolute indices in ascending
// order, with smaller indices winning ties. The scratch buffer is stream-local.
inline void select_dsa(const BF *query, const BF *keys, const BF *weights, int *output,
                       void *scratch, int n, int start, const int *position,
                       const Lane *lanes = nullptr, int layer = 0, bool cached = false,
                       int limit = CONTEXT, bool cold_pair = false, bool cold = false) {
    if (!position && !lanes && start + n <= WINDOW)
        return;
    auto *ws = static_cast<dsa::Workspace *>(scratch);
    auto plan = dsa::prefill_plan(n, start, cached && !position && !lanes, cold_pair, cold);
    for (int offset = 0; offset < n; offset += plan.panel) {
        int rows = std::min(n - offset, plan.panel);
        int length = position || lanes ? limit : start + offset + rows;
        const BF *q = query + offset * 512, *w = weights + offset * 4;
        int first = start + offset;
        bool prune = rows > 8 && first >= dsa::prune_start;
        if (rows <= 8) {
            dsa::score<true><<<dim3((length + 127) / 128, lanes ? rows : 1), 128>>>(
                q, keys, w, ws, rows, first, position, lanes, layer);
            if (limit == dsa::compact)
                dsa::decode_threshold<8>(ws, rows, first, position, lanes);
            else
                dsa::decode_threshold<dsa::parts>(ws, rows, first, position, lanes);
        } else {
            int tile = plan.tile(length);
            if (tile == 16)
                dsa::score<false, 16><<<dim3(rows / 16, length / 64), 128>>>(
                    q, keys, w, ws, rows, first, nullptr);
            else if (tile == 32)
                dsa::score<false, 32><<<dim3((rows + 31) / 32, (length + 63) / 64), 256>>>(
                    q, keys, w, ws, rows, first, nullptr);
            else
                dsa::score<false><<<dim3((rows + 15) / 16, (length + 63) / 64), 128>>>(
                    q, keys, w, ws, rows, first, nullptr);
            if (prune) {
                dsa::estimate<<<rows, dsa::threads>>>(ws, first);
                dsa::prune<<<rows, dsa::warps * 32>>>(ws, first);
            }
            if (plan.wide_cut(length))
                dsa::wide_cut<<<rows, 1024>>>(ws, first);
            else if (plan.fused)
                dsa::threshold<true>(ws, rows, first, true);
            else
                dsa::threshold(ws, rows, first, cached);
        }
        if (!plan.fused || rows <= 8) {
            int blocks = std::min((length + 255) / 256, prune ? dsa::shortlist / 256 : 256);
            dsa::mark<<<dim3(blocks, rows), 256>>>(ws, first, position, prune, lanes);
        }
        if (plan.tiled && start + n <= dsa::prune_start) {
            int *dst = output + offset * WINDOW;
            if (length <= 16384)
                dsa::cold_gather<512><<<rows, 512>>>(ws, dst, first);
            else
                dsa::cold_gather<1024><<<rows, 1024>>>(ws, dst, first);
        } else
            dsa::gather<<<rows, 512>>>(ws, output + offset * WINDOW, first, position, prune, lanes);
    }
}
