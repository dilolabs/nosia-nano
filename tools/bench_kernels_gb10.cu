// Cold-L2 GB10 microbenchmarks for Wave 4 kernel candidates.
// Compile:
//   /usr/local/cuda/bin/nvcc -std=c++17 -O3 -gencode=arch=compute_121a,code=sm_121a \
//     --default-stream=per-thread -Icuda tools/bench_kernels_gb10.cu -o /tmp/bench_kernels_gb10
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include "ops.cuh"
#include "low.cuh"
#include "batched_bf16.cuh"

static void chk(cudaError_t e, const char *msg) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(e));
        exit(1);
    }
}

// L2 flush buffer (64 MiB > GB10 24 MiB L2)
static constexpr size_t FLUSH_BYTES = 64ULL << 20;
__global__ void flush_l2_kernel(uint4 *buf, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint4 v = buf[i];
        buf[i] = make_uint4(v.x ^ 1u, v.y ^ 1u, v.z ^ 1u, v.w ^ 1u);
    }
}

static void flush_l2(uint4 *buf) {
    size_t n = FLUSH_BYTES / sizeof(uint4);
    flush_l2_kernel<<<(n + 255) / 256, 256, 0, cudaStreamPerThread>>>(buf, n);
}

template <typename Fn>
static float time_cold_us(uint4 *flush_buf, int iters, Fn &&fn) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    // warmup
    flush_l2(flush_buf);
    fn();
    cudaStreamSynchronize(cudaStreamPerThread);

    std::vector<float> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        flush_l2(flush_buf);
        cudaEventRecord(a, cudaStreamPerThread);
        fn();
        cudaEventRecord(b, cudaStreamPerThread);
        cudaEventSynchronize(b);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, a, b);
        times.push_back(ms * 1000.f);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

// ---------------------------------------------------------------------------
// 1. W1 expert_mv: baseline (__ldcs) vs no-__ldcs vs Unique-Expert Grouped W1
// ---------------------------------------------------------------------------
__global__ void expert_mv_noldcs(const uint8_t *w, const uint8_t *scales, const float *x,
                                 const Route *route, float *y) {
    int slot = blockIdx.y;
    int token = slot / 10;
    int expert = route[token].id[slot % 10];
    constexpr int rows = 4096, cols = 768;
    int r = (blockIdx.z * gridDim.x + blockIdx.x) * 8 + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    int row = expert * rows + r;
    const uint32_t *p =
        reinterpret_cast<const uint32_t *>(w) + size_t(row & ~7) * (cols / 8) + (row & 7) * 16;
    scales += (row & ~7) * (cols / 32) + (row & 7) * 4;
    const float *in = x + token * cols;
    float acc = 0.f;
#pragma unroll 3
    for (int i = lane; i < cols / 8; i += 32) {
        int stripe = (i / 16) * 128;
        int word = stripe + (lane % 4) * 4 + (lane / 4 % 4);
        int scale = stripe / 4 + lane / 4 % 4;
        uint32_t bits = p[word]; // L2-cached!
        float coeff = ue8m0(scales[scale]);
        alignas(16) float act[8];
        memcpy(act, __builtin_assume_aligned(in + i * 8, 16), sizeof(act));
        float dot = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 f = native_pair(bits >> (8 * j));
            dot = fmaf(f.x, act[2 * j], dot);
            dot = fmaf(f.y, act[2 * j + 1], dot);
        }
        acc = fmaf(dot, coeff, acc);
    }
    acc = warp_sum(acc);
    if (!lane)
        y[slot * rows + r] = activation<true>(bf(acc));
}

struct ExpertGroup {
    int expert;
    int count;
    int slots[8];
};
struct ExpertGroups {
    int num_groups;
    ExpertGroup groups[80];
};

__global__ void build_expert_groups(const Route *route, int batch, ExpertGroups *out) {
    // Single-warp fast grouping for <= 80 slots (takes < 1 us).
    if (threadIdx.x != 0)
        return;
    int n_slots = batch * 10;
    int ng = 0;
    for (int s = 0; s < n_slots; ++s) {
        int e = route[s / 10].id[s % 10];
        int found = -1;
        for (int g = 0; g < ng; ++g) {
            if (out->groups[g].expert == e) {
                found = g;
                break;
            }
        }
        if (found >= 0) {
            int c = out->groups[found].count++;
            out->groups[found].slots[c] = s;
        } else {
            out->groups[ng].expert = e;
            out->groups[ng].count = 1;
            out->groups[ng].slots[0] = s;
            ++ng;
        }
    }
    out->num_groups = ng;
}

template <int MaxBatch>
__global__ void expert_mv_grouped(const uint8_t *__restrict__ w, const uint8_t *__restrict__ scales,
                                  const float *__restrict__ x, const ExpertGroups *__restrict__ grp,
                                  float *__restrict__ y) {
    int g = blockIdx.y;
    if (g >= grp->num_groups)
        return;
    const ExpertGroup eg = grp->groups[g];
    constexpr int rows = 4096, cols = 768;
    int r = (blockIdx.z * gridDim.x + blockIdx.x) * 8 + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    int row = eg.expert * rows + r;
    const uint32_t *p =
        reinterpret_cast<const uint32_t *>(w) + size_t(row & ~7) * (cols / 8) + (row & 7) * 16;
    scales += (row & ~7) * (cols / 32) + (row & 7) * 4;

    if (eg.count == 1) {
        int slot = eg.slots[0];
        const float *in = x + (slot / 10) * cols;
        float acc = 0.f;
#pragma unroll 3
        for (int i = lane; i < cols / 8; i += 32) {
            int stripe = (i / 16) * 128;
            int word = stripe + (lane % 4) * 4 + (lane / 4 % 4);
            int scale = stripe / 4 + lane / 4 % 4;
            uint32_t bits = __ldcs(p + word);
            float coeff = ue8m0(scales[scale]);
            alignas(16) float act[8];
            memcpy(act, __builtin_assume_aligned(in + i * 8, 16), sizeof(act));
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 f = native_pair(bits >> (8 * j));
                dot = fmaf(f.x, act[2 * j], dot);
                dot = fmaf(f.y, act[2 * j + 1], dot);
            }
            acc = fmaf(dot, coeff, acc);
        }
        acc = warp_sum(acc);
        if (!lane)
            y[slot * rows + r] = activation<true>(bf(acc));
        return;
    }

    float acc[MaxBatch] = {};
#pragma unroll 3
    for (int i = lane; i < cols / 8; i += 32) {
        int stripe = (i / 16) * 128;
        int word = stripe + (lane % 4) * 4 + (lane / 4 % 4);
        int scale = stripe / 4 + lane / 4 % 4;
        uint32_t bits = __ldcs(p + word);
        float coeff = ue8m0(scales[scale]);
        float2 f[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            f[j] = native_pair(bits >> (8 * j));
        for (int c = 0; c < eg.count; ++c) {
            int tok = eg.slots[c] / 10;
            alignas(16) float act[8];
            memcpy(act, __builtin_assume_aligned(x + tok * cols + i * 8, 16), sizeof(act));
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                dot = fmaf(f[j].x, act[2 * j], dot);
                dot = fmaf(f[j].y, act[2 * j + 1], dot);
            }
            acc[c] = fmaf(dot, coeff, acc[c]);
        }
    }
    for (int c = 0; c < eg.count; ++c) {
        float v = warp_sum(acc[c]);
        if (!lane)
            y[eg.slots[c] * rows + r] = activation<true>(bf(v));
    }
}

// ---------------------------------------------------------------------------
// 2. low::project<false, Batch, 1536>: 16-lane exact half-warp specialization
// ---------------------------------------------------------------------------
template <int Batch>
__global__ void low_project_1536_halfwarp(const uint8_t *__restrict__ data,
                                          const BF *__restrict__ scales,
                                          const int8_t *__restrict__ x,
                                          const float *__restrict__ xs, float *__restrict__ out,
                                          int rows) {
    constexpr int cols = 1536;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid >> 4;
    int lane = tid & 15;
    if (row >= rows)
        return;
    auto weights = reinterpret_cast<const uint4 *>(data) + size_t(row) * (cols / 32);
    scales += row * (cols / 32);

    // Exact bitwise match to 32-lane low::project:
    // 32-lane lane k (0..15) computes fma(g[k+32], s, fma(g[k], s, 0))
    // 32-lane lane k+16 computes fma(g[k+16], s, 0)
    // First xor-16 shuffle adds lane k + lane (k+16), then xor 8, 4, 2, 1!
    uint4 w0 = __ldcs(weights + lane);
    uint4 w1 = __ldcs(weights + lane + 16);
    uint4 w2 = __ldcs(weights + lane + 32);
    float s0 = float(scales[lane]);
    float s1 = float(scales[lane + 16]);
    float s2 = float(scales[lane + 32]);

    float acc[Batch];
#pragma unroll
    for (int k = 0; k < Batch; ++k) {
        const int8_t *xk = x + k * cols;
        const float *xsk = xs + k * (cols / 64);

        const int8_t *p0 = xk + lane * 32;
        int4 a0 = q8::load16(p0), b0 = q8::load16(p0 + 16);
        int d0 = low::dot8(w0.x, a0.x, a0.y, 0);
        d0 = low::dot8(w0.y, a0.z, a0.w, d0);
        d0 = low::dot8(w0.z, b0.x, b0.y, d0);
        d0 = low::dot8(w0.w, b0.z, b0.w, d0);
        float acc_lo = fmaf(float(d0), s0 * xsk[lane >> 1], 0.f);

        const int8_t *p2 = xk + (lane + 32) * 32;
        int4 a2 = q8::load16(p2), b2 = q8::load16(p2 + 16);
        int d2 = low::dot8(w2.x, a2.x, a2.y, 0);
        d2 = low::dot8(w2.y, a2.z, a2.w, d2);
        d2 = low::dot8(w2.z, b2.x, b2.y, d2);
        d2 = low::dot8(w2.w, b2.z, b2.w, d2);
        acc_lo = fmaf(float(d2), s2 * xsk[(lane + 32) >> 1], acc_lo);

        const int8_t *p1 = xk + (lane + 16) * 32;
        int4 a1 = q8::load16(p1), b1 = q8::load16(p1 + 16);
        int d1 = low::dot8(w1.x, a1.x, a1.y, 0);
        d1 = low::dot8(w1.y, a1.z, a1.w, d1);
        d1 = low::dot8(w1.z, b1.x, b1.y, d1);
        d1 = low::dot8(w1.w, b1.z, b1.w, d1);
        float acc_hi = fmaf(float(d1), s1 * xsk[(lane + 16) >> 1], 0.f);

        float v = acc_lo + acc_hi;
#pragma unroll
        for (int d = 8; d; d >>= 1)
            v += __shfl_xor_sync(0xffffffff, v, d, 16);
        acc[k] = v;
    }
    if (!lane) {
#pragma unroll
        for (int k = 0; k < Batch; ++k)
            out[k * rows + row] = bf(acc[k]);
    }
}

// ---------------------------------------------------------------------------
// 3. batched_bf16::apply Expand=true (3072x768) variants
// ---------------------------------------------------------------------------
template <int Tile, int Warps, bool UseLdcs>
__global__ void batched_bf16_expand_v2(const BF *__restrict__ first, const float *__restrict__ x,
                                       float *__restrict__ out) {
    constexpr int width = 768, rows = D;
    int row = blockIdx.x * Warps + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    const uint4 *wr = reinterpret_cast<const uint4 *>(first + size_t(row) * width);
    // Issue all 3 uint4 loads up front to hide LPDDR5X latency!
    uint4 raw[3];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        const uint4 *ptr = wr + (s * 256 + lane * 8) / 8;
        raw[s] = UseLdcs ? __ldcs(ptr) : *ptr;
    }
    float acc[Tile] = {};
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        int i = s * 256 + lane * 8;
        BF w[8];
        memcpy(w, &raw[s], sizeof(w));
        float wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            wf[j] = float(w[j]);
#pragma unroll
        for (int b = 0; b < Tile; ++b) {
            alignas(16) float in[8];
            memcpy(in, __builtin_assume_aligned(x + b * width + i, 16), sizeof(in));
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[b] = fmaf(wf[j], in[j], acc[b]);
        }
    }
#pragma unroll
    for (int b = 0; b < Tile; ++b) {
        float value = warp_sum(acc[b]);
        if (!lane)
            out[b * rows + row] = bf(value);
    }
}

// ---------------------------------------------------------------------------
// 4. Fused gate_norm + quant_q8 (64 elements/block -> 1 Q8 block!)
// ---------------------------------------------------------------------------
__global__ void gate_norm_q8_fused(const float *__restrict__ mixed, const float *__restrict__ gate,
                                   const BF *__restrict__ weight, int8_t *__restrict__ packed,
                                   float *__restrict__ scales) {
    int block = blockIdx.x;
    int t = threadIdx.x; // 0..63
    int i = block * 64 + t;
    float y = mixed[i] * gate[i] * sigmoid(gate[i]);
    // Exact 64-thread reduce(y * y) matching gate_norm's reduce()
    __shared__ float partial[2];
    float sq = y * y;
    for (int d = 16; d; d >>= 1)
        sq += __shfl_xor_sync(0xffffffff, sq, d);
    if (!(t & 31))
        partial[t >> 5] = sq;
    __syncthreads();
    float sum = partial[0] + partial[1];
    float out = bf(y * rsqrtf(sum / 64.f + 1.e-5f) * float(weight[i % 1536]));

    // Exact 64-element Q8 quantization matching q8::quantize
    __shared__ unsigned wmax[2];
    unsigned peak = __reduce_max_sync(0xffffffff, __float_as_uint(fabsf(out)));
    if (!(t & 31))
        wmax[t >> 5] = peak;
    __syncthreads();
    float maximum = __uint_as_float(max(wmax[0], wmax[1]));
    float scale = maximum / 127.f;
    if (!t)
        scales[block] = scale;
    int8_t q = 0;
    if (scale != 0.f)
        q = int8_t(max(-127, min(127, __float2int_rn(out / scale))));
    packed[i] = q;
}

// ---------------------------------------------------------------------------
// 5. sparse_w2::project variants (preserving exact symbol/grid/output)
// ---------------------------------------------------------------------------
__global__ void sparse_w2_opt_v1(const uint8_t *__restrict__ packed,
                                 const uint8_t *__restrict__ scales,
                                 const float *__restrict__ x, const Route *route, float *y) {
    constexpr int rows = sparse_w2::rows, cols = sparse_w2::cols, tiles = sparse_w2::tiles;
    constexpr int panel_bytes = sparse_w2::panel_bytes;
    int slot = blockIdx.y, expert = route[slot / 10].id[slot % 10];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int tile = expert * tiles + blockIdx.x, row = lane / 8 * 16 + lane % 8;
    auto w = packed + tile * 64 * (cols / 2) + lane;
    constexpr int panel = cols / 4;
    __shared__ __align__(16) uint8_t factors[8][panel + 16];
    int t = threadIdx.x;
    memcpy(__builtin_assume_aligned(factors[t / 64] + t % 64 * 16, 16),
           __builtin_assume_aligned(scales + tile * 8 * panel + t * 16, 16), 16);
    __syncthreads();
    x += slot * cols;
    float2 acc[2] = {};
#pragma unroll 1
    for (int base = 0; base < cols; base += 256) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int k = base + (warp + 16 * h) * 8;
            alignas(16) float act[8];
            memcpy(act, __builtin_assume_aligned(x + k, 16), sizeof(act));
            // Fast all-zero skip: avoids scale lookup + ue8m0 + 2 FMAs.
            // Preserve signed zero exactly (acc initialized to +0.0f).
            unsigned nz = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (act[j] != 0.f)
                    nz |= (1u << j);
            if (!nz)
                continue;
            int scale = k / 128 * 32 + k / 32 % 4 + row % 8 * 4;
            float lo = ue8m0(factors[row / 8][scale]), hi = ue8m0(factors[row / 8 + 1][scale]);
            float2 dot = {};
            const uint8_t *wk = w + k * 4;
            while (nz) {
                int j = __ffs(nz) - 1;
                nz &= nz - 1;
                float a = act[j];
                float2 f = native_pair(wk[j * panel_bytes]);
                dot.x = fmaf(f.x, a, dot.x);
                dot.y = fmaf(f.y, a, dot.y);
            }
            acc[h].x = fmaf(dot.x, lo, acc[h].x);
            acc[h].y = fmaf(dot.y, hi, acc[h].y);
        }
    }
    __shared__ float partial[64][17];
    partial[row][warp] = acc[0].x + acc[1].x;
    partial[row + 8][warp] = acc[0].y + acc[1].y;
    __syncthreads();
    for (int r = threadIdx.x / 16; r < 64; r += 32) {
        float sum = partial[r][lane % 16];
        for (int d = 8; d; d >>= 1)
            sum += __shfl_xor_sync(0xffffffff, sum, d, 16);
        if (!(lane % 16))
            y[slot * rows + blockIdx.x * 64 + r] = bf(sum);
    }
}

// Variant 2: Pre-compact nonzero (j, a) in pairs so 2 weight loads issue in parallel
__global__ void sparse_w2_opt_v2(const uint8_t *__restrict__ packed,
                                 const uint8_t *__restrict__ scales,
                                 const float *__restrict__ x, const Route *route, float *y) {
    constexpr int rows = sparse_w2::rows, cols = sparse_w2::cols, tiles = sparse_w2::tiles;
    constexpr int panel_bytes = sparse_w2::panel_bytes;
    int slot = blockIdx.y, expert = route[slot / 10].id[slot % 10];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int tile = expert * tiles + blockIdx.x, row = lane / 8 * 16 + lane % 8;
    auto w = packed + tile * 64 * (cols / 2) + lane;
    constexpr int panel = cols / 4;
    __shared__ __align__(16) uint8_t factors[8][panel + 16];
    int t = threadIdx.x;
    memcpy(__builtin_assume_aligned(factors[t / 64] + t % 64 * 16, 16),
           __builtin_assume_aligned(scales + tile * 8 * panel + t * 16, 16), 16);
    __syncthreads();
    x += slot * cols;
    float2 acc[2] = {};
#pragma unroll 1
    for (int base = 0; base < cols; base += 256) {
        // Load both h=0 and h=1 activations together to overlap loads!
        int k0 = base + warp * 8;
        int k1 = base + (warp + 16) * 8;
        alignas(16) float a0[8], a1[8];
        memcpy(a0, __builtin_assume_aligned(x + k0, 16), sizeof(a0));
        memcpy(a1, __builtin_assume_aligned(x + k1, 16), sizeof(a1));
        unsigned nz0 = 0, nz1 = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (a0[j] != 0.f) nz0 |= (1u << j);
            if (a1[j] != 0.f) nz1 |= (1u << j);
        }
        if (nz0) {
            int sc = k0 / 128 * 32 + k0 / 32 % 4 + row % 8 * 4;
            float lo = ue8m0(factors[row / 8][sc]), hi = ue8m0(factors[row / 8 + 1][sc]);
            // Issue up to all nonzero byte loads for this 8-group into registers first!
            uint8_t wb[8];
            int js[8], cnt = 0;
            unsigned m = nz0;
            const uint8_t *wk = w + k0 * 4;
            while (m) {
                int j = __ffs(m) - 1;
                m &= m - 1;
                js[cnt] = j;
                wb[cnt] = wk[j * panel_bytes];
                ++cnt;
            }
            float2 dot = {};
            for (int c = 0; c < cnt; ++c) {
                float2 f = native_pair(wb[c]);
                float a = a0[js[c]];
                dot.x = fmaf(f.x, a, dot.x);
                dot.y = fmaf(f.y, a, dot.y);
            }
            acc[0].x = fmaf(dot.x, lo, acc[0].x);
            acc[0].y = fmaf(dot.y, hi, acc[0].y);
        }
        if (nz1) {
            int sc = k1 / 128 * 32 + k1 / 32 % 4 + row % 8 * 4;
            float lo = ue8m0(factors[row / 8][sc]), hi = ue8m0(factors[row / 8 + 1][sc]);
            uint8_t wb[8];
            int js[8], cnt = 0;
            unsigned m = nz1;
            const uint8_t *wk = w + k1 * 4;
            while (m) {
                int j = __ffs(m) - 1;
                m &= m - 1;
                js[cnt] = j;
                wb[cnt] = wk[j * panel_bytes];
                ++cnt;
            }
            float2 dot = {};
            for (int c = 0; c < cnt; ++c) {
                float2 f = native_pair(wb[c]);
                float a = a1[js[c]];
                dot.x = fmaf(f.x, a, dot.x);
                dot.y = fmaf(f.y, a, dot.y);
            }
            acc[1].x = fmaf(dot.x, lo, acc[1].x);
            acc[1].y = fmaf(dot.y, hi, acc[1].y);
        }
    }
    __shared__ float partial[64][17];
    partial[row][warp] = acc[0].x + acc[1].x;
    partial[row + 8][warp] = acc[0].y + acc[1].y;
    __syncthreads();
    for (int r = threadIdx.x / 16; r < 64; r += 32) {
        float sum = partial[r][lane % 16];
        for (int d = 8; d; d >>= 1)
            sum += __shfl_xor_sync(0xffffffff, sum, d, 16);
        if (!(lane % 16))
            y[slot * rows + blockIdx.x * 64 + r] = bf(sum);
    }
}

int main() {
    uint4 *flush_buf;
    chk(cudaMalloc(&flush_buf, FLUSH_BYTES), "flush");
    chk(cudaMemset(flush_buf, 0, FLUSH_BYTES), "flush memset");

    // -----------------------------------------------------------------------
    // Benchmark 1: W1 expert_mv vs no-ldcs vs grouped
    // -----------------------------------------------------------------------
    printf("=== 1. W1 expert_mv (512 experts, 4096x768 FP4) ===\n");
    {
        const int E = 512, rows = 4096, cols = 768;
        uint8_t *w, *sc;
        float *x, *y_ref, *y_opt;
        Route *routes;
        ExpertGroups *grps;
        chk(cudaMalloc(&w, size_t(E) * rows * (cols / 2)), "w1");
        chk(cudaMalloc(&sc, size_t(E) * rows * (cols / 32)), "sc1");
        chk(cudaMalloc(&x, 8 * cols * sizeof(float)), "x1");
        chk(cudaMalloc(&y_ref, 80 * rows * sizeof(float)), "yref");
        chk(cudaMalloc(&y_opt, 80 * rows * sizeof(float)), "yopt");
        chk(cudaMalloc(&routes, 8 * sizeof(Route)), "routes");
        chk(cudaMalloc(&grps, sizeof(ExpertGroups)), "grps");

        std::vector<uint8_t> hw(4 << 20);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = uint8_t((i * 131 + 17) & 0xff);
        for (size_t off = 0; off < size_t(E) * rows * (cols / 2); off += hw.size()) {
            size_t chunk = std::min(hw.size(), size_t(E) * rows * (cols / 2) - off);
            cudaMemcpy(w + off, hw.data(), chunk, cudaMemcpyHostToDevice);
        }
        std::vector<uint8_t> hsc(size_t(E) * rows * (cols / 32));
        for (size_t i = 0; i < hsc.size(); ++i) hsc[i] = uint8_t(120 + (i % 15));
        cudaMemcpy(sc, hsc.data(), hsc.size(), cudaMemcpyHostToDevice);
        std::vector<float> hx(8 * cols);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = ((int(i * 37) % 200) - 100) * 0.01f;
        cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);

        struct Case { int B; int uniq; };
        Case cases[] = {
            {1, 10},
            {2, 20}, {2, 16}, {2, 13},
            {3, 30}, {3, 22}, {3, 18},
            {4, 40}, {4, 28}, {4, 22},
            {6, 60}, {6, 38}, {6, 28},
        };
        for (auto tc : cases) {
            Route hr[8]{};
            // Populate routes with exact target unique count
            std::vector<int> pool(tc.uniq);
            for (int i = 0; i < tc.uniq; ++i) pool[i] = (i * 17 + 3) % E;
            for (int b = 0; b < tc.B; ++b) {
                for (int j = 0; j < 10; ++j) {
                    int idx = (b * 10 + j) < tc.uniq ? (b * 10 + j) : ((b * 7 + j * 3) % tc.uniq);
                    // ensure distinct within token
                    bool dup = true;
                    while (dup) {
                        dup = false;
                        for (int p = 0; p < j; ++p)
                            if (hr[b].id[p] == pool[idx]) { dup = true; idx = (idx + 1) % tc.uniq; break; }
                    }
                    hr[b].id[j] = pool[idx];
                    hr[b].weight[j] = 0.1f;
                }
            }
            cudaMemcpy(routes, hr, tc.B * sizeof(Route), cudaMemcpyHostToDevice);

            // Bitwise verify
            dim3 up(32, 10 * tc.B, 16);
            expert_mv<false, true><<<up, 256>>>(w, sc, x, routes, y_ref, 4096, 768);
            build_expert_groups<<<1, 32>>>(routes, tc.B, grps);
            expert_mv_grouped<6><<<up, 256>>>(w, sc, x, grps, y_opt);
            cudaStreamSynchronize(cudaStreamPerThread);
            std::vector<uint32_t> vr(10 * tc.B * rows), vo(10 * tc.B * rows);
            cudaMemcpy(vr.data(), y_ref, vr.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(vo.data(), y_opt, vo.size() * 4, cudaMemcpyDeviceToHost);
            int mism = 0;
            for (size_t i = 0; i < vr.size(); ++i) if (vr[i] != vo[i]) ++mism;

            float t_base = time_cold_us(flush_buf, 11, [&]() {
                expert_mv<false, true><<<up, 256>>>(w, sc, x, routes, y_ref, 4096, 768);
            });
            float t_noldcs = time_cold_us(flush_buf, 11, [&]() {
                expert_mv_noldcs<<<up, 256>>>(w, sc, x, routes, y_opt);
            });
            float t_grp = time_cold_us(flush_buf, 11, [&]() {
                build_expert_groups<<<1, 32>>>(routes, tc.B, grps);
                expert_mv_grouped<6><<<up, 256>>>(w, sc, x, grps, y_opt);
            });
            printf("  B=%d uniq=%2d/%2d | base(__ldcs)=%6.1f us | noldcs=%6.1f us (%+5.1f%%) | grouped=%6.1f us (%+5.1f%%) | mism=%d\n",
                   tc.B, tc.uniq, 10 * tc.B, t_base, t_noldcs, 100.f * (t_noldcs - t_base) / t_base,
                   t_grp, 100.f * (t_grp - t_base) / t_base, mism);
        }
        cudaFree(w); cudaFree(sc); cudaFree(x); cudaFree(y_ref); cudaFree(y_opt); cudaFree(routes); cudaFree(grps);
    }

    // -----------------------------------------------------------------------
    // Benchmark 2: low::project<false, B, 1536> vs 16-lane half-warp
    // -----------------------------------------------------------------------
    printf("\n=== 2. low::project 3072x1536 (INT4) ===\n");
    {
        const int rows = D, cols = 1536;
        uint8_t *wdata;
        int8_t *qx;
        float *qxs, *y_ref, *y_opt;
        chk(cudaMalloc(&wdata, low::bytes(rows, cols)), "lw");
        chk(cudaMalloc(&qx, 8 * cols), "qx");
        chk(cudaMalloc(&qxs, 8 * (cols / 64) * sizeof(float)), "qxs");
        chk(cudaMalloc(&y_ref, 8 * rows * sizeof(float)), "lyref");
        chk(cudaMalloc(&y_opt, 8 * rows * sizeof(float)), "lyopt");
        std::vector<uint8_t> h(low::bytes(rows, cols));
        for (size_t i = 0; i < h.size(); ++i) h[i] = uint8_t((i * 73 + 11) & 0xff);
        cudaMemcpy(wdata, h.data(), h.size(), cudaMemcpyHostToDevice);
        low::Matrix m{wdata, reinterpret_cast<BF *>(wdata + size_t(rows) * (cols / 2))};
        std::vector<int8_t> hq(8 * cols);
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = int8_t((int(i * 19) % 253) - 126);
        cudaMemcpy(qx, hq.data(), hq.size(), cudaMemcpyHostToDevice);
        std::vector<float> hqs(8 * (cols / 64), 0.015f);
        cudaMemcpy(qxs, hqs.data(), hqs.size() * 4, cudaMemcpyHostToDevice);

        auto run_b = [&](auto b_tag) {
            constexpr int B = decltype(b_tag)::value;
            low::gemv<false, B>(m, qx, qxs, y_ref, rows, cols);
            low_project_1536_halfwarp<B><<<rows / 8, 128>>>(m.data, m.scales, qx, qxs, y_opt, rows);
            cudaStreamSynchronize(cudaStreamPerThread);
            std::vector<uint32_t> vr(B * rows), vo(B * rows);
            cudaMemcpy(vr.data(), y_ref, vr.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(vo.data(), y_opt, vo.size() * 4, cudaMemcpyDeviceToHost);
            int mism = 0;
            for (size_t i = 0; i < vr.size(); ++i) if (vr[i] != vo[i]) ++mism;

            float t_base = time_cold_us(flush_buf, 21, [&]() {
                low::gemv<false, B>(m, qx, qxs, y_ref, rows, cols);
            });
            float t_hw128 = time_cold_us(flush_buf, 21, [&]() {
                low_project_1536_halfwarp<B><<<rows / 8, 128>>>(m.data, m.scales, qx, qxs, y_opt, rows);
            });
            float t_hw256 = time_cold_us(flush_buf, 21, [&]() {
                low_project_1536_halfwarp<B><<<rows / 16, 256>>>(m.data, m.scales, qx, qxs, y_opt, rows);
            });
            printf("  B=%d | base=%5.2f us | hw128=%5.2f us (%+5.1f%%) | hw256=%5.2f us (%+5.1f%%) | mism=%d\n",
                   B, t_base, t_hw128, 100.f * (t_hw128 - t_base) / t_base,
                   t_hw256, 100.f * (t_hw256 - t_base) / t_base, mism);
        };
        run_b(std::integral_constant<int, 1>{});
        run_b(std::integral_constant<int, 2>{});
        run_b(std::integral_constant<int, 3>{});
        run_b(std::integral_constant<int, 4>{});
        cudaFree(wdata); cudaFree(qx); cudaFree(qxs); cudaFree(y_ref); cudaFree(y_opt);
    }

    // -----------------------------------------------------------------------
    // Benchmark 3: batched_bf16::apply Expand=true (3072x768)
    // -----------------------------------------------------------------------
    printf("\n=== 3. batched_bf16::apply Expand=true (3072x768 BF16) ===\n");
    {
        BF *w;
        float *x, *y_ref, *y_opt;
        chk(cudaMalloc(&w, size_t(D) * 768 * sizeof(BF)), "bw");
        chk(cudaMalloc(&x, 8 * 768 * sizeof(float)), "bx");
        chk(cudaMalloc(&y_ref, 8 * D * sizeof(float)), "byr");
        chk(cudaMalloc(&y_opt, 8 * D * sizeof(float)), "byo");
        std::vector<BF> hw(D * 768);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = BF(((int(i * 29) % 200) - 100) * 0.01f);
        cudaMemcpy(w, hw.data(), hw.size() * sizeof(BF), cudaMemcpyHostToDevice);
        std::vector<float> hx(8 * 768);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = ((int(i * 41) % 200) - 100) * 0.01f;
        cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);

        auto run_b = [&](auto b_tag) {
            constexpr int B = decltype(b_tag)::value;
            batched_bf16::launch<B, B, true>(w, nullptr, x, y_ref, nullptr);
            batched_bf16_expand_v2<B, 4, true><<<D / 4, 128>>>(w, x, y_opt);
            cudaStreamSynchronize(cudaStreamPerThread);
            std::vector<uint32_t> vr(B * D), vo(B * D);
            cudaMemcpy(vr.data(), y_ref, vr.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(vo.data(), y_opt, vo.size() * 4, cudaMemcpyDeviceToHost);
            int mism = 0;
            for (size_t i = 0; i < vr.size(); ++i) if (vr[i] != vo[i]) ++mism;

            float t_base = time_cold_us(flush_buf, 21, [&]() {
                batched_bf16::launch<B, B, true>(w, nullptr, x, y_ref, nullptr);
            });
            float t_p4c = time_cold_us(flush_buf, 21, [&]() {
                batched_bf16_expand_v2<B, 4, true><<<D / 4, 128>>>(w, x, y_opt);
            });
            float t_p8c = time_cold_us(flush_buf, 21, [&]() {
                batched_bf16_expand_v2<B, 8, true><<<D / 8, 256>>>(w, x, y_opt);
            });
            float t_p8n = time_cold_us(flush_buf, 21, [&]() {
                batched_bf16_expand_v2<B, 8, false><<<D / 8, 256>>>(w, x, y_opt);
            });
            printf("  B=%d | base=%5.2f us | pref4_cs=%5.2f (%+5.1f%%) | pref8_cs=%5.2f (%+5.1f%%) | pref8_ca=%5.2f (%+5.1f%%) | mism=%d\n",
                   B, t_base, t_p4c, 100.f * (t_p4c - t_base) / t_base,
                   t_p8c, 100.f * (t_p8c - t_base) / t_base,
                   t_p8n, 100.f * (t_p8n - t_base) / t_base, mism);
        };
        run_b(std::integral_constant<int, 1>{});
        run_b(std::integral_constant<int, 2>{});
        run_b(std::integral_constant<int, 3>{});
        run_b(std::integral_constant<int, 4>{});
        cudaFree(w); cudaFree(x); cudaFree(y_ref); cudaFree(y_opt);
    }

    // -----------------------------------------------------------------------
    // Benchmark 4: gate_norm + quant_q8 vs gate_norm_q8_fused
    // -----------------------------------------------------------------------
    printf("\n=== 4. gate_norm + quant_q8 vs fused gate_norm_q8 ===\n");
    {
        float *mixed, *mixed_copy, *gate, *s_ref, *s_opt;
        BF *w;
        int8_t *q_ref, *q_opt;
        chk(cudaMalloc(&mixed, 8 * 1536 * sizeof(float)), "gm");
        chk(cudaMalloc(&mixed_copy, 8 * 1536 * sizeof(float)), "gmc");
        chk(cudaMalloc(&gate, 8 * 1536 * sizeof(float)), "gg");
        chk(cudaMalloc(&w, 1536 * sizeof(BF)), "gw");
        chk(cudaMalloc(&q_ref, 8 * 1536), "gqr");
        chk(cudaMalloc(&q_opt, 8 * 1536), "gqo");
        chk(cudaMalloc(&s_ref, 8 * 24 * sizeof(float)), "gsr");
        chk(cudaMalloc(&s_opt, 8 * 24 * sizeof(float)), "gso");
        std::vector<float> hm(8 * 1536), hg(8 * 1536);
        for (size_t i = 0; i < hm.size(); ++i) {
            hm[i] = ((int(i * 53) % 200) - 100) * 0.02f;
            hg[i] = ((int(i * 31) % 200) - 100) * 0.03f;
        }
        std::vector<BF> hw(1536);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = BF(0.5f + (i % 100) * 0.01f);
        cudaMemcpy(mixed, hm.data(), hm.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(gate, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(w, hw.data(), hw.size() * sizeof(BF), cudaMemcpyHostToDevice);

        for (int B : {1, 2, 3, 4}) {
            cudaMemcpy(mixed_copy, mixed, B * 1536 * 4, cudaMemcpyDeviceToDevice);
            gate_norm<<<24 * B, 64>>>(mixed_copy, gate, w);
            quant_q8(mixed_copy, q_ref, s_ref, B * 1536, cudaStreamPerThread);
            gate_norm_q8_fused<<<24 * B, 64>>>(mixed, gate, w, q_opt, s_opt);
            cudaStreamSynchronize(cudaStreamPerThread);
            std::vector<int8_t> qr(B * 1536), qo(B * 1536);
            std::vector<uint32_t> sr(B * 24), so(B * 24);
            cudaMemcpy(qr.data(), q_ref, qr.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(qo.data(), q_opt, qo.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(sr.data(), s_ref, sr.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(so.data(), s_opt, so.size() * 4, cudaMemcpyDeviceToHost);
            int mism = 0;
            for (size_t i = 0; i < qr.size(); ++i) if (qr[i] != qo[i]) ++mism;
            for (size_t i = 0; i < sr.size(); ++i) if (sr[i] != so[i]) ++mism;

            // Measure inside a 32-layer CUDA graph to capture real launch-gap savings!
            cudaGraph_t g_ref, g_opt;
            cudaGraphExec_t e_ref, e_opt;
            cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal);
            for (int l = 0; l < 32; ++l) {
                gate_norm<<<24 * B, 64>>>(mixed_copy, gate, w);
                quant_q8(mixed_copy, q_ref, s_ref, B * 1536, cudaStreamPerThread);
            }
            cudaStreamEndCapture(cudaStreamPerThread, &g_ref);
            cudaGraphInstantiate(&e_ref, g_ref, 0);
            cudaGraphDestroy(g_ref);

            cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal);
            for (int l = 0; l < 32; ++l) {
                gate_norm_q8_fused<<<24 * B, 64>>>(mixed, gate, w, q_opt, s_opt);
            }
            cudaStreamEndCapture(cudaStreamPerThread, &g_opt);
            cudaGraphInstantiate(&e_opt, g_opt, 0);
            cudaGraphDestroy(g_opt);

            float t_ref = time_cold_us(flush_buf, 21, [&]() { cudaGraphLaunch(e_ref, cudaStreamPerThread); });
            float t_opt = time_cold_us(flush_buf, 21, [&]() { cudaGraphLaunch(e_opt, cudaStreamPerThread); });
            printf("  B=%d (32 layers) | unfused=%6.2f us | fused=%6.2f us (%+5.1f%%) | mism=%d\n",
                   B, t_ref, t_opt, 100.f * (t_opt - t_ref) / t_ref, mism);
            cudaGraphExecDestroy(e_ref);
            cudaGraphExecDestroy(e_opt);
        }
        cudaFree(mixed); cudaFree(mixed_copy); cudaFree(gate); cudaFree(w);
        cudaFree(q_ref); cudaFree(q_opt); cudaFree(s_ref); cudaFree(s_opt);
    }

    // -----------------------------------------------------------------------
    // Benchmark 5: sparse_w2::project variants across non-zero densities
    // -----------------------------------------------------------------------
    printf("\n=== 5. sparse_w2::project (512 experts, 768x4096 FP4) ===\n");
    {
        const int E = 512, rows = 768, cols = 4096;
        uint8_t *w, *sc;
        float *x, *y_ref, *y_v1, *y_v2;
        Route *routes;
        chk(cudaMalloc(&w, size_t(E) * rows * (cols / 2)), "w2");
        chk(cudaMalloc(&sc, size_t(E) * rows * (cols / 32)), "sc2");
        chk(cudaMalloc(&x, 40 * cols * sizeof(float)), "x2");
        chk(cudaMalloc(&y_ref, 40 * rows * sizeof(float)), "yr2");
        chk(cudaMalloc(&y_v1, 40 * rows * sizeof(float)), "yv1");
        chk(cudaMalloc(&y_v2, 40 * rows * sizeof(float)), "yv2");
        chk(cudaMalloc(&routes, 4 * sizeof(Route)), "r2");
        std::vector<uint8_t> hw(4 << 20);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = uint8_t((i * 97 + 5) & 0xff);
        for (size_t off = 0; off < size_t(E) * rows * (cols / 2); off += hw.size()) {
            size_t chunk = std::min(hw.size(), size_t(E) * rows * (cols / 2) - off);
            cudaMemcpy(w + off, hw.data(), chunk, cudaMemcpyHostToDevice);
        }
        std::vector<uint8_t> hsc(size_t(E) * rows * (cols / 32));
        for (size_t i = 0; i < hsc.size(); ++i) hsc[i] = uint8_t(120 + (i % 15));
        cudaMemcpy(sc, hsc.data(), hsc.size(), cudaMemcpyHostToDevice);

        Route hr[4]{};
        for (int b = 0; b < 4; ++b)
            for (int j = 0; j < 10; ++j)
                hr[b].id[j] = ((b * 7 + j * 13) % 28) * 17 % E;
        cudaMemcpy(routes, hr, 4 * sizeof(Route), cudaMemcpyHostToDevice);

        for (int pct : {15, 25, 40}) {
            std::vector<float> hx(40 * cols, 0.f);
            for (size_t i = 0; i < hx.size(); ++i) {
                if (int((i * 2654435761u) % 100) < pct)
                    hx[i] = ((int(i * 19) % 100) + 1) * 0.01f;
            }
            cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
            for (int B : {1, 2, 3, 4}) {
                dim3 g(12, 10 * B, 1);
                sparse_w2::project<<<g, 512>>>(w, sc, x, routes, y_ref);
                sparse_w2_opt_v1<<<g, 512>>>(w, sc, x, routes, y_v1);
                sparse_w2_opt_v2<<<g, 512>>>(w, sc, x, routes, y_v2);
                cudaStreamSynchronize(cudaStreamPerThread);
                std::vector<uint32_t> vr(10 * B * rows), v1(10 * B * rows), v2(10 * B * rows);
                cudaMemcpy(vr.data(), y_ref, vr.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(v1.data(), y_v1, v1.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(v2.data(), y_v2, v2.size() * 4, cudaMemcpyDeviceToHost);
                int m1 = 0, m2 = 0;
                for (size_t i = 0; i < vr.size(); ++i) {
                    if (vr[i] != v1[i]) ++m1;
                    if (vr[i] != v2[i]) ++m2;
                }
                float t_ref = time_cold_us(flush_buf, 11, [&]() { sparse_w2::project<<<g, 512>>>(w, sc, x, routes, y_ref); });
                float t_v1 = time_cold_us(flush_buf, 11, [&]() { sparse_w2_opt_v1<<<g, 512>>>(w, sc, x, routes, y_v1); });
                float t_v2 = time_cold_us(flush_buf, 11, [&]() { sparse_w2_opt_v2<<<g, 512>>>(w, sc, x, routes, y_v2); });
                printf("  nz=%2d%% B=%d | ref=%6.1f us | v1(skip)=%6.1f (%+5.1f%%, m=%d) | v2(batch)=%6.1f (%+5.1f%%, m=%d)\n",
                       pct, B, t_ref, t_v1, 100.f * (t_v1 - t_ref) / t_ref, m1,
                       t_v2, 100.f * (t_v2 - t_ref) / t_ref, m2);
            }
        }
        cudaFree(w); cudaFree(sc); cudaFree(x); cudaFree(y_ref); cudaFree(y_v1); cudaFree(y_v2); cudaFree(routes);
    }

    cudaFree(flush_buf);
    return 0;
}
