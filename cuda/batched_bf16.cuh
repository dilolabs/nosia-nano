#pragma once
#include "ops.cuh"
#include <cassert>

// Keep matvec's lane assignment, FP32 accumulation order and output rounding.
// One warp loads a weight row once for up to Tile independent input vectors.
// The router and the latent down projection share the pre-mixer shortcut.
namespace batched_bf16 {
template <int Tile, bool Expand, bool Tail>
__global__ void apply(const BF *__restrict__ first, const BF *__restrict__ down,
                      const float *__restrict__ x, float *__restrict__ out,
                      float *__restrict__ latent, int batch) {
    constexpr int width = Expand ? 768 : D;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    int start = blockIdx.y * Tile;
    bool router = !Expand && row < 512;
    int rows = Expand ? D : router ? 512 : 768;
    const BF *weights = Expand || router ? first : down;
    float *result = Expand || router ? out : latent;
    if (!Expand && !router)
        row -= 512;
    float acc[Tile] = {};
#pragma unroll (Expand ? 3 : 2)
    for (int i = lane * 8; i < width; i += 256) {
        uint4 raw = __ldcs(reinterpret_cast<const uint4 *>(weights + size_t(row) * width + i));
        BF w[8];
        memcpy(w, &raw, sizeof(w));
        float wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            wf[j] = float(w[j]);
#pragma unroll
        for (int b = 0; b < Tile; ++b) {
            if (Tail && start + b >= batch)
                continue;
            alignas(16) float in[8];
            memcpy(in, __builtin_assume_aligned(x + (start + b) * width + i, 16), sizeof(in));
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[b] = fmaf(wf[j], in[j], acc[b]);
        }
    }
#pragma unroll
    for (int b = 0; b < Tile; ++b) {
        float value = warp_sum(acc[b]);
        if (!lane && (!Tail || start + b < batch))
            result[(start + b) * rows + row] = router ? value : bf(value);
    }
}

template <int Batch, int Limit, bool Expand>
inline void launch(const BF *first, const BF *down, const float *x, float *out, float *latent) {
    constexpr int tile = std::min(Batch, Limit);
    constexpr int rows = Expand ? D : 512 + 768;
    constexpr int warps = 4;
    dim3 grid(rows / warps, (Batch + tile - 1) / tile);
    apply<tile, Expand, (Batch % tile != 0)>
        <<<grid, warps * 32>>>(first, down, x, out, latent, Batch);
}

template <int Batch, bool Expand>
inline void dispatch(int tile, const BF *first, const BF *down, const float *x, float *out,
                     float *latent) {
    static_assert(Batch >= 1 && Batch <= 8);
    switch (tile) {
    case 1:
        return launch<Batch, 1, Expand>(first, down, x, out, latent);
    case 2:
        return launch<Batch, 2, Expand>(first, down, x, out, latent);
    case 4:
        return launch<Batch, 4, Expand>(first, down, x, out, latent);
    case 8:
        return launch<Batch, 8, Expand>(first, down, x, out, latent);
    default:
        assert(false && "invalid BF16 projection tile");
    }
}

template <int Batch>
inline void project(int tile, const BF *router, const BF *down, const float *x, float *scores,
                    float *latent) {
    dispatch<Batch, false>(tile, router, down, x, scores, latent);
}

template <int Batch> inline void expand(int tile, const BF *up, const float *x, float *out) {
    dispatch<Batch, true>(tile, up, nullptr, x, out, nullptr);
}
} // namespace batched_bf16
