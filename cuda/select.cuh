#pragma once
#include "ops.cuh"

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
template <bool Decode>
__global__ void score(const BF *__restrict__ query, const BF *__restrict__ keys,
                      const BF *__restrict__ weights, Workspace *ws, int n, int start,
                      const int *position, const Lane *lanes = nullptr, int layer = 0) {
    // Independent histories occupy separate rows of the same workspace.
    // Speculative rows instead share one bank and have consecutive positions.
    int dest = lanes ? blockIdx.y : 0;
    if (lanes) {
        start = lanes[dest].position;
        n = 1;
        query += dest * 512;
        weights += dest * 4;
    }
    if (position)
        start = *position;
    int length = start + n;
    int t = threadIdx.x, warp = t / 32, r = t / 4 % 8, sub = t % 4;
    // Sweep the small query panel first, reusing a key tile from L2.
    int first = Decode ? 0 : blockIdx.x * 16;
    int key_limit = min(length, start + first + 16);
    if (length <= WINDOW)
        return;
    if (lanes)
        keys = lanes[dest].keys + layer * lanes[dest].capacity * 128;
    __shared__ uint4 cache[Decode ? 1 : 128 * 16];
    int row = first + (Decode ? 0 : warp / 2 * 8) + r;
    float w[4];
    bool active_row = row < n && start + row >= WINDOW;
    if (active_row) {
#pragma unroll
        for (int h = 0; h < 4; h++)
            w[h] = float(weights[row * 4 + h]);
    }
    int base_start = Decode ? (blockIdx.x * 4 + warp) * 32 : blockIdx.y * 64;
    int base_step = Decode ? gridDim.x * 128 : key_limit;
    for (int base = base_start; base < key_limit; base += base_step) {
        if constexpr (!Decode) {
#pragma unroll
            for (int i = t; i < 128 * 16; i += 128) {
                int c_row = i / 16, col = i % 16;
                int q = first + c_row / 32 * 8 + c_row % 8;
                int head = min(q, n - 1) * 4 + c_row / 8 % 4;
                const BF *src =
                    c_row < 64 ? query + head * 128
                               : keys + min(base + c_row - 64, length - 1) * 128;
                cache[slot(c_row, col)] = load8(src + col * 8);
            }
            __syncthreads();
        }
        int key = base + (Decode ? 0 : warp % 2 * 32);
        float acc[2][4][4] = {};
#pragma unroll
        for (int p = 0; p < 4; p++) {
            int col = p * 4 + sub;
            uint4 q[4], k[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                if constexpr (Decode) {
                    q[i] = load8(query + (min(row, n - 1) * 4 + i) * 128 + col * 8);
                    k[i] = load8(keys + min(key + i * 8 + r, length - 1) * 128 + col * 8);
                } else {
                    q[i] = cache[slot(warp / 2 * 32 + r + i * 8, col)];
                    k[i] = cache[slot(64 + warp % 2 * 32 + r + i * 8, col)];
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
        if (active_row) {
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
    }
}

// NVFP4 index key variant: keys are 80-byte rows of two 64-element blocks.
// Scores use the dequantized BF16 key values, matching the legacy kernel.
template <bool Decode>
__global__ void score_nvfp4(const BF *__restrict__ query, const uint8_t *__restrict__ keys,
                            const BF *__restrict__ weights, Workspace *ws, int n, int start,
                            const int *position, const Lane *lanes = nullptr, int layer = 0) {
    int dest = lanes ? blockIdx.y : 0;
    if (lanes) {
        start = lanes[dest].position;
        n = 1;
        query += dest * 512;
        weights += dest * 4;
        keys = reinterpret_cast<const uint8_t *>(lanes[dest].keys) +
               size_t(layer) * lanes[dest].capacity * ::nvfp4::KEY_STRIDE;
    }
    if (position)
        start = *position;
    int length = start + n;
    int t = threadIdx.x, warp = t / 32, r = t / 4 % 8, sub = t % 4;
    int first = Decode ? 0 : blockIdx.x * 16;
    int key_limit = min(length, start + first + 16);
    if (length <= WINDOW)
        return;
    __shared__ uint4 cache[Decode ? 1 : 128 * 16];
    int row = first + (Decode ? 0 : warp / 2 * 8) + r;
    float w[4];
    bool active_row = row < n && start + row >= WINDOW;
    if (active_row) {
#pragma unroll
        for (int h = 0; h < 4; h++)
            w[h] = float(weights[row * 4 + h]);
    }
    int base_start = Decode ? (blockIdx.x * 4 + warp) * 32 : blockIdx.y * 64;
    int base_step = Decode ? gridDim.x * 128 : key_limit;
    for (int base = base_start; base < key_limit; base += base_step) {
        if constexpr (!Decode) {
#pragma unroll
            for (int i = t; i < 128 * 16; i += 128) {
                int c_row = i / 16, col = i % 16;
                int q = first + c_row / 32 * 8 + c_row % 8;
                int head = min(q, n - 1) * 4 + c_row / 8 % 4;
                if (c_row < 64)
                    cache[slot(c_row, col)] = load8(query + head * 128 + col * 8);
                else
                    cache[slot(c_row, col)] = nvfp4_kv_load8_u4(
                        keys + min(base + c_row - 64, length - 1) * ::nvfp4::KEY_STRIDE, col * 8);
            }
            __syncthreads();
        }
        int key = base + (Decode ? 0 : warp % 2 * 32);
        float acc[2][4][4] = {};
#pragma unroll
        for (int p = 0; p < 4; p++) {
            int col = p * 4 + sub;
            uint4 q[4], k[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                if constexpr (Decode) {
                    q[i] = load8(query + (min(row, n - 1) * 4 + i) * 128 + col * 8);
                    k[i] = nvfp4_kv_load8_u4(
                        keys + min(key + i * 8 + r, length - 1) * ::nvfp4::KEY_STRIDE, col * 8);
                } else {
                    q[i] = cache[slot(warp / 2 * 32 + r + i * 8, col)];
                    k[i] = cache[slot(64 + warp % 2 * 32 + r + i * 8, col)];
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
        if (active_row) {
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

__device__ inline Cut choose(const int *hist, int shift, Cut cut) {
    __shared__ int partial[threads / 32];
    __shared__ Cut result;
    constexpr int per = bins / threads;
    int local[per] = {}, total = 0;
    int base = bins - 1 - int(threadIdx.x) * per;
#pragma unroll
    for (int j = 0; j < per; j++) {
        local[j] = hist[base - j];
        total += local[j];
    }
    int rank = cut.rank - prefix<threads>(total, partial);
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

// Only unpruned prompt rows can take this path. Retain the exact 32-bit
// scores across the three radix passes, including the last partial stripe.
template <int Limit> __global__ void cached_cut(Workspace *ws, int start) {
    static_assert(Limit % threads == 0 && Limit <= prune_start);
    constexpr int stripes = Limit / threads;
    int t = threadIdx.x, row = blockIdx.x, length = start + row + 1;
    if (length <= WINDOW)
        return;
    unsigned values[stripes];
#pragma unroll
    for (int j = 0; j < stripes; j++) {
        int i = t + j * threads;
        values[j] = i < length ? ws->scores[row][i] : 0;
    }
    __shared__ int hist[bins];
    Cut cut{0, WINDOW};
    unsigned mask = 0;
#pragma unroll 1
    for (int digit = 0; digit < 3; digit++) {
        int shift = digit == 0 ? 21 : digit == 1 ? 10 : 0;
#pragma unroll
        for (int i = t; i < bins; i += threads)
            hist[i] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < stripes; j++)
            if (t + j * threads < length && (values[j] & mask) == cut.value)
                atomicAdd(&hist[(values[j] >> shift) & (bins - 1)], 1);
        __syncthreads();
        cut = choose(hist, shift, cut);
        mask = ~0u << shift;
    }
    if (!t)
        ws->cuts[row] = cut;
}

inline void threshold(Workspace *ws, int rows, int first, bool cached) {
    int end = first + rows;
    if (!cached || end > prune_start)
        prefill_cut<<<rows, threads>>>(ws, first);
    else if (end <= 4096)
        cached_cut<4096><<<rows, threads>>>(ws, first);
    else if (end <= 8192)
        cached_cut<8192><<<rows, threads>>>(ws, first);
    else if (end <= 16384)
        cached_cut<16384><<<rows, threads>>>(ws, first);
    else
        cached_cut<32768><<<rows, threads>>>(ws, first);
}

// Decode has too few rows to fill the device. Stripe each histogram over
// multiple CTAs and combine their counts before selecting the next digit.
__device__ inline int row_length(int start, const int *position, int row, const Lane *lanes) {
    return lanes ? lanes[row].position + 1 : (position ? *position : start) + row + 1;
}

__device__ inline void histogram_strided(const unsigned *scores, int length, int part, int stride,
                                         int shift, Cut cut, int *hist) {
    int t = threadIdx.x;
    for (int i = t; i < bins; i += threads)
        hist[i] = 0;
    __syncthreads();
    unsigned mask = shift == 21 ? 0 : shift == 10 ? ~0u << 21 : ~0u << 10;
#pragma unroll 4
    for (int i = t + part * threads; i < length; i += threads * stride) {
        unsigned value = scores[i];
        if ((value & mask) == cut.value)
            atomicAdd(&hist[(value >> shift) & (bins - 1)], 1);
    }
    __syncthreads();
}

__device__ __forceinline__ int decode_active_parts(int length, int max_parts) {
    if (length <= 8192)
        return 1;
    int want = length <= 16384 ? 4 : length <= 65536 ? 8 : length <= 262144 ? 16 : max_parts;
    return min(want, max_parts);
}

__global__ void decode_single_cut(Workspace *ws, int start, const int *position,
                                  const Lane *lanes) {
    __shared__ int hist[bins];
    int row = blockIdx.x, length = row_length(start, position, row, lanes);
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

template <int Parts>
__global__ void decode_hist(Workspace *ws, int start, const int *position, int shift,
                            const Lane *lanes) {
    int row = blockIdx.y, length = row_length(start, position, row, lanes);
    if (length <= WINDOW)
        return;
    int active = decode_active_parts(length, Parts);
    if (active == 1) {
        if (blockIdx.x != 0 || shift != 21)
            return;
        __shared__ int hist[bins];
        Cut cut{0, WINDOW};
        for (int digit = 0; digit < 3; digit++) {
            int sh = digit == 0 ? 21 : digit == 1 ? 10 : 0;
            histogram<1>(ws->scores[row], length, 0, sh, cut, hist);
            cut = choose(hist, sh, cut);
        }
        if (!threadIdx.x)
            ws->cuts[row] = cut;
        return;
    }
    if (blockIdx.x >= active)
        return;
    __shared__ int hist[bins];
    Cut cut = shift == 21 ? Cut{0, WINDOW} : ws->cuts[row];
    histogram_strided(ws->scores[row], length, blockIdx.x, active, shift, cut, hist);
    for (int i = threadIdx.x; i < bins; i += threads)
        ws->hist[row][blockIdx.x][i] = hist[i];
}

template <int Parts>
__global__ void decode_cut(Workspace *ws, int start, const int *position, int shift,
                           const Lane *lanes) {
    int row = blockIdx.x, length = row_length(start, position, row, lanes);
    if (length <= WINDOW)
        return;
    int active = decode_active_parts(length, Parts);
    if (active == 1)
        return;
    __shared__ int hist[bins];
    Cut cut = shift == 21 ? Cut{0, WINDOW} : ws->cuts[row];
    for (int i = threadIdx.x; i < bins; i += threads) {
        int total = 0;
        for (int p = 0; p < active; p++)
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
    for (int i = blockIdx.x * 256 + threadIdx.x; (i & ~31) < length; i += gridDim.x * 256) {
        unsigned x = ws->scores[row][i];
        unsigned greater = __ballot_sync(~0u, i < length && x > threshold);
        unsigned equal = __ballot_sync(~0u, i < length && x == threshold);
        if (!(i & 31))
            ws->masks[row][i / 32] = {greater, equal};
    }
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
} // namespace dsa

constexpr size_t SELECT_BYTES = sizeof(dsa::Workspace);

// Query and key rows are 16-byte aligned. Dense rows (prefix <= WINDOW)
// leave output untouched. Sparse rows return absolute indices in ascending
// order, with smaller indices winning ties. The scratch buffer is stream-local.
inline void select_dsa(const BF *query, const void *keys, const BF *weights, int *output,
                       void *scratch, int n, int start, const int *position,
                       const Lane *lanes = nullptr, int layer = 0, bool cached = false,
                       bool nvfp4 = false, int limit = CONTEXT) {
    if (!position && !lanes && start + n <= WINDOW)
        return;
    auto *ws = static_cast<dsa::Workspace *>(scratch);
    for (int offset = 0; offset < n; offset += dsa::batch) {
        int rows = std::min(n - offset, dsa::batch);
        int length = position || lanes ? limit : start + offset + rows;
        const BF *q = query + offset * 512, *w = weights + offset * 4;
        int first = start + offset;
        bool prune = rows > 8 && first >= dsa::prune_start;
        if (rows <= 8) {
            int score_blocks = std::min((length + 127) / 128, 192);
            if (nvfp4)
                dsa::score_nvfp4<true><<<dim3(score_blocks, lanes ? rows : 1), 128>>>(
                    q, static_cast<const uint8_t *>(keys), w, ws, rows, first, position, lanes,
                    layer);
            else
                dsa::score<true><<<dim3(score_blocks, lanes ? rows : 1), 128>>>(
                    q, static_cast<const BF *>(keys), w, ws, rows, first, position, lanes, layer);
            if (limit == dsa::compact)
                dsa::decode_single_cut<<<rows, dsa::threads>>>(ws, first, position, lanes);
            else
                dsa::decode_threshold<dsa::parts>(ws, rows, first, position, lanes);
        } else {
            if (nvfp4)
                dsa::score_nvfp4<false><<<dim3((rows + 15) / 16, (length + 63) / 64), 128>>>(
                    q, static_cast<const uint8_t *>(keys), w, ws, rows, first, nullptr);
            else
                dsa::score<false><<<dim3((rows + 15) / 16, (length + 63) / 64), 128>>>(
                    q, static_cast<const BF *>(keys), w, ws, rows, first, nullptr);
            if (prune) {
                dsa::estimate<<<rows, dsa::threads>>>(ws, first);
                dsa::prune<<<rows, dsa::warps * 32>>>(ws, first);
            }
            dsa::threshold(ws, rows, first, cached);
        }
        int blocks = std::min((length + 255) / 256, prune ? dsa::shortlist / 256 : 256);
        dsa::mark<<<dim3(blocks, rows), 256>>>(ws, first, position, prune, lanes);
        dsa::gather<<<rows, 512>>>(ws, output + offset * WINDOW, first, position, prune, lanes);
    }
}
