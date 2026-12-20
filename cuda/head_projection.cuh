#pragma once
#include "head.cuh"
#include "sampling.cuh"
#include <cassert>

namespace head_projection {
// Minimum savings across both profiles, both series and all candidate overlaps.
constexpr int mode(int rows) { return rows == 1 ? 5 : rows >= 2 && rows <= 5 ? 2 : 0; }

using sampling::Candidate;
constexpr int groups = 256;
constexpr int block_rows = head::count / groups;
static_assert(groups == sampling::blocks && block_rows == 16);

__device__ inline Candidate better(Candidate a, Candidate b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id) ? a : b;
}

__device__ inline Candidate eligible(float score, int id, bool mask) {
    if (!isfinite(score))
        return {INFINITY, -1};
    if (mask && id == 2)
        return {-INFINITY, VOCAB};
    return {score, id};
}

// Each lane owns the same eight adjacent dimensions as head::rescore.
// Reuse the hidden vector across independent vocabulary rows in this warp.
template <int Tile, int Unroll, bool Reduce>
__global__ void score(const BF *__restrict__ weight, const float *__restrict__ hidden,
                      float *__restrict__ logits, const int *__restrict__ ids, const int *start,
                      const int *allow, const Lane *lanes, Candidate *scratch) {
    constexpr int warps = block_rows / Tile;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, row = blockIdx.y;
    int token[Tile];
    float acc[Tile] = {};
#pragma unroll
    for (int k = 0; k < Tile; ++k)
        token[k] = ids[row * head::count + blockIdx.x * block_rows + warp + k * warps];
#pragma unroll(Unroll)
    for (int i = lane * 8; i < D; i += 256) {
        alignas(16) float x[8];
        memcpy(x, __builtin_assume_aligned(hidden + row * D + i, 16), sizeof(x));
#pragma unroll
        for (int k = 0; k < Tile; ++k) {
            uint4 raw = __ldcs(reinterpret_cast<const uint4 *>(weight + size_t(token[k]) * D + i));
            BF w[8];
            memcpy(w, &raw, sizeof(w));
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[k] = fmaf(float(w[j]), x[j], acc[k]);
        }
    }
    Candidate best{-INFINITY, VOCAB};
    bool mask = Reduce && (lanes ? lanes[row].position < lanes[row].allow_eos
                                 : start && *start + row < *allow);
#pragma unroll
    for (int k = 0; k < Tile; ++k) {
        float s = warp_sum(acc[k]);
        if (!lane) {
            logits[row * VOCAB + token[k]] = s;
            if constexpr (Reduce)
                best = better(best, eligible(s, token[k], mask));
        }
    }
    if constexpr (Reduce) {
        __shared__ Candidate partial[warps];
        if (!lane)
            partial[warp] = best;
        __syncthreads();
        if (!threadIdx.x) {
            Candidate top = partial[0];
#pragma unroll
            for (int i = 1; i < warps; ++i)
                top = better(top, partial[i]);
            scratch[row * groups + blockIdx.x] = top;
        }
    }
}

__global__ void finish(const Candidate *scratch, const int *invalid, int *out) {
    int row = blockIdx.x, t = threadIdx.x;
    Candidate c = scratch[row * groups + t];
    __shared__ int winner;
    if (!t)
        winner = VOCAB;
    float high = reduce<true>(c.score);
    if (c.score == high)
        atomicMin(&winner, c.id);
    __syncthreads();
    if (!t)
        out[row] = invalid[row] ? -2 : winner;
}

// Adjacent speculative rows can select the same token at the same rank.
// A mismatched pair reads both weight rows; a final odd row reads just one.
__global__ void pair(const BF *__restrict__ weight, const float *__restrict__ hidden,
                     float *__restrict__ logits, const int *__restrict__ ids, int n) {
    int row = 2 * blockIdx.y, lane = threadIdx.x % 32;
    int idx = row * head::count + blockIdx.x * 8 + threadIdx.x / 32;
    int u = ids[idx], v = row + 1 < n ? ids[idx + head::count] : u;
    float a = 0, b = 0;
#pragma unroll 2
    for (int i = lane * 8; i < D; i += 256) {
        alignas(16) BF p[8];
        alignas(16) float x[8];
        memcpy(p, __builtin_assume_aligned(weight + u * D + i, 16), sizeof(p));
        memcpy(x, __builtin_assume_aligned(hidden + row * D + i, 16), sizeof(x));
#pragma unroll
        for (int j = 0; j < 8; ++j)
            a = fmaf(float(p[j]), x[j], a);
        if (row + 1 < n) {
            if (u != v)
                memcpy(p, __builtin_assume_aligned(weight + v * D + i, 16), sizeof(p));
            memcpy(x, __builtin_assume_aligned(hidden + (row + 1) * D + i, 16), sizeof(x));
#pragma unroll
            for (int j = 0; j < 8; ++j)
                b = fmaf(float(p[j]), x[j], b);
        }
    }
    a = warp_sum(a);
    b = warp_sum(b);
    if (!lane) {
        logits[row * VOCAB + u] = a;
        if (row + 1 < n)
            logits[(row + 1) * VOCAB + v] = b;
    }
}

inline void launch(int mode, int n, const BF *weight, const float *hidden, float *logits,
                   const int *ids, const int *invalid, int *out, const int *start, const int *allow,
                   const Lane *lanes, Candidate *scratch) {
    dim3 grid(groups, n);
    switch (mode) {
    case 1:
        score<2, 2, false>
            <<<grid, 256>>>(weight, hidden, logits, ids, start, allow, lanes, scratch);
        break;
    case 2:
        score<2, 2, true><<<grid, 256>>>(weight, hidden, logits, ids, start, allow, lanes, scratch);
        break;
    case 3:
        score<2, 4, true><<<grid, 256>>>(weight, hidden, logits, ids, start, allow, lanes, scratch);
        break;
    case 4:
        pair<<<dim3(head::count / 8, (n + 1) / 2), 256>>>(weight, hidden, logits, ids, n);
        break;
    case 5:
        score<4, 1, true><<<grid, 128>>>(weight, hidden, logits, ids, start, allow, lanes, scratch);
        break;
    default:
        assert(false && "bad head projection trial");
    }
    if (mode == 1 || mode == 4)
        head::choose<<<n, 256>>>(logits, ids, invalid, out, start, allow, lanes);
    else
        finish<<<n, groups>>>(scratch, invalid, out);
}
} // namespace head_projection
