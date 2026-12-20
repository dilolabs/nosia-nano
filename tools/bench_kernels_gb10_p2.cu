// Cold-L2 GB10 microbenchmarks (Part 2): routing, decode_stream_norm, q8::gemv 6144,
// low::project 1536 (32-layer graph), draft W2 sparse vs dense.
// Compile:
//   /usr/local/cuda/bin/nvcc -std=c++17 -O3 -gencode=arch=compute_121a,code=sm_121a \
//     --default-stream=per-thread -Icuda tools/bench_kernels_gb10_p2.cu -o /tmp/bench_kernels_gb10_p2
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
#include "q8.cuh"
#include "routing.cuh"

static void chk(cudaError_t e, const char *msg) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(e));
        exit(1);
    }
}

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

// 16-lane exact half-warp low::project for cols == 1536
template <int Batch>
__global__ void low_project_1536_hw(const uint8_t *__restrict__ data,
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

// decode_stream_norm with named subgroup barriers (2 full barriers instead of 4!)
template <bool DoWrite, bool HasExtra, bool HasShortcut, bool MX, bool DoQ8, bool WriteX,
          bool WriteRaw>
__global__ void decode_stream_norm_bar(float *__restrict__ streams, const BF *__restrict__ w_write,
                                       const BF *__restrict__ w_keep,
                                       const float *__restrict__ update,
                                       const float *__restrict__ extra, const BF *__restrict__ read,
                                       const BF *__restrict__ weight, float *__restrict__ dst_x,
                                       float *__restrict__ dst_raw,
                                       const BF *__restrict__ route_read,
                                       const BF *__restrict__ route_weight,
                                       float *__restrict__ dst_shortcut,
                                       int8_t *__restrict__ q_out,
                                       float *__restrict__ q_scales) {
    constexpr int Stripes = D / 256;
    constexpr int PerGroup = Stripes / 4;
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    const int grp = t >> 8;
    const int tid = t & 255;
    const int warp = tid >> 5, lane = tid & 31;
    streams += row * 3 * D;

    float a[3], b[3], r_coef[3], s_coef[3];
    if constexpr (DoWrite) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            a[s] = 2.f * sigmoid(float(w_write[s]));
            b[s] = 1.f - 0.1f * sigmoid(-float(w_keep[s]));
        }
    }
#pragma unroll
    for (int s = 0; s < 3; ++s)
        r_coef[s] = bf(sigmoid(float(read[s])));
    if constexpr (HasShortcut) {
#pragma unroll
        for (int s = 0; s < 3; ++s)
            s_coef[s] = bf(sigmoid(float(route_read[s])));
    }

    __shared__ float xs[Stripes][256];
    __shared__ float ys[HasShortcut ? Stripes : 1][256];
    __shared__ float partial[2][8];
    __shared__ float inv_s[2];

    float x_loc[PerGroup], y_loc[PerGroup];
#pragma unroll
    for (int k = 0; k < PerGroup; ++k) {
        int j = grp * PerGroup + k;
        int i = tid + 256 * j;
        float u = 0.f;
        if constexpr (DoWrite)
            u = update[row * D + i] + (HasExtra ? extra[row * D + i] : 0.f);
        float vx = 0.f, vy = 0.f;
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            float sv = streams[s * D + i];
            if constexpr (DoWrite) {
                sv = bf(fmaf(u, a[s], b[s] * sv));
                streams[s * D + i] = sv;
            }
            vx = fmaf(r_coef[s], sv, vx);
            if constexpr (HasShortcut)
                vy = fmaf(s_coef[s], sv, vy);
        }
        x_loc[k] = bf(vx);
        xs[j][tid] = x_loc[k];
        if constexpr (HasShortcut) {
            y_loc[k] = bf(vy);
            ys[j][tid] = y_loc[k];
        }
    }
    __syncthreads();

    if (grp == 0) {
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < Stripes; ++j) {
            float xv = xs[j][tid];
            sum = fmaf(xv, xv, sum);
        }
        sum = warp_sum(sum);
        if (!lane)
            partial[0][warp] = sum;
        asm volatile("bar.sync 1, 256;");
        if (tid < 32) {
            float v0 = warp_sum(tid < 8 ? partial[0][tid] : 0.f);
            if (!tid)
                inv_s[0] = rsqrtf(v0 / D + 1.e-5f);
        }
    } else if constexpr (HasShortcut) {
        if (grp == 1) {
            float rsum = 0.f;
#pragma unroll
            for (int j = 0; j < Stripes; ++j) {
                float yv = ys[j][tid];
                rsum = fmaf(yv, yv, rsum);
            }
            rsum = warp_sum(rsum);
            if (!lane)
                partial[1][warp] = rsum;
            asm volatile("bar.sync 2, 256;");
            if (tid < 32) {
                float v1 = warp_sum(tid < 8 ? partial[1][tid] : 0.f);
                if (!tid)
                    inv_s[1] = rsqrtf(v1 / D + 1.e-5f);
            }
        }
    }
    __syncthreads();
    float inv = inv_s[0];
    float rinv = HasShortcut ? inv_s[1] : 0.f;

    __shared__ unsigned wmax[Stripes][8];
    float out_v[PerGroup];
#pragma unroll
    for (int k = 0; k < PerGroup; ++k) {
        int j = grp * PerGroup + k;
        int i = tid + 256 * j;
        float raw = bf(x_loc[k] * inv * float(weight[i]));
        if constexpr (WriteRaw)
            dst_raw[row * D + i] = raw;
        float res = MX ? warp_mx(raw) : raw;
        out_v[k] = res;
        if constexpr (WriteX)
            dst_x[row * D + i] = res;
        if constexpr (DoQ8) {
            unsigned m = __reduce_max_sync(0xffffffff, __float_as_uint(fabsf(res)));
            if (!lane)
                wmax[j][warp] = m;
        }
        if constexpr (HasShortcut)
            dst_shortcut[row * D + i] = bf(y_loc[k] * rinv * float(route_weight[i]));
    }
    if constexpr (DoQ8) {
        // Each 64-element Q8 block is wholly inside one 256-thread group!
        if (grp == 0) asm volatile("bar.sync 3, 256;");
        else if (grp == 1) asm volatile("bar.sync 4, 256;");
        else if (grp == 2) asm volatile("bar.sync 5, 256;");
        else asm volatile("bar.sync 6, 256;");
        const int pair = warp >> 1;
#pragma unroll
        for (int k = 0; k < PerGroup; ++k) {
            int j = grp * PerGroup + k;
            int i = tid + 256 * j;
            unsigned m = max(wmax[j][pair * 2], wmax[j][pair * 2 + 1]);
            float scale = __uint_as_float(m) / 127.f;
            if (!(tid & 63))
                q_scales[row * (D / 64) + j * 4 + pair] = scale;
            int q = scale != 0.f ? max(-127, min(127, __float2int_rn(out_v[k] / scale))) : 0;
            q_out[row * D + i] = int8_t(q);
        }
    }
}

int main() {
    uint4 *flush_buf;
    chk(cudaMalloc(&flush_buf, FLUSH_BYTES), "flush");
    chk(cudaMemset(flush_buf, 0, FLUSH_BYTES), "flush memset");

    // 1. routing::select<512> vs <128> vs <32> (28-layer graph)
    printf("=== 1. routing::select (28-layer graph) ===\n");
    {
        float *logits, *bias;
        Route *r512, *r128, *r32;
        int *inv;
        chk(cudaMalloc(&logits, 8 * 512 * sizeof(float)), "rl");
        chk(cudaMalloc(&bias, 28 * 512 * sizeof(float)), "rb");
        chk(cudaMalloc(&r512, 8 * sizeof(Route)), "r512");
        chk(cudaMalloc(&r128, 8 * sizeof(Route)), "r128");
        chk(cudaMalloc(&r32, 8 * sizeof(Route)), "r32");
        chk(cudaMalloc(&inv, 8 * sizeof(int)), "rinv");
        std::vector<float> hl(8 * 512), hb(28 * 512);
        for (size_t i = 0; i < hl.size(); ++i) hl[i] = ((int(i * 73) % 1000) - 500) * 0.01f;
        for (size_t i = 0; i < hb.size(); ++i) hb[i] = ((int(i * 41) % 200) - 100) * 0.002f;
        cudaMemcpy(logits, hl.data(), hl.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(bias, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(inv, 0, 8 * sizeof(int));

        for (int B : {1, 2, 3, 4, 6}) {
            routing::launch(512, B, logits, bias, r512, inv, B > 1);
            routing::launch(128, B, logits, bias, r128, inv, B > 1);
            routing::launch(32, B, logits, bias, r32, inv, B > 1);
            cudaStreamSynchronize(cudaStreamPerThread);
            Route h512[8], h128[8], h32[8];
            cudaMemcpy(h512, r512, B * sizeof(Route), cudaMemcpyDeviceToHost);
            cudaMemcpy(h128, r128, B * sizeof(Route), cudaMemcpyDeviceToHost);
            cudaMemcpy(h32, r32, B * sizeof(Route), cudaMemcpyDeviceToHost);
            int m128 = memcmp(h512, h128, B * sizeof(Route)) != 0;
            int m32 = memcmp(h512, h32, B * sizeof(Route)) != 0;

            auto bench_t = [&](int th) {
                cudaGraph_t g;
                cudaGraphExec_t e;
                cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal);
                for (int l = 0; l < 28; ++l)
                    routing::launch(th, B, logits, bias + l * 512, r32, inv, B > 1);
                cudaStreamEndCapture(cudaStreamPerThread, &g);
                cudaGraphInstantiate(&e, g, 0);
                cudaGraphDestroy(g);
                float us = time_cold_us(flush_buf, 21, [&]() { cudaGraphLaunch(e, cudaStreamPerThread); });
                cudaGraphExecDestroy(e);
                return us;
            };
            float t512 = bench_t(512), t128 = bench_t(128), t32 = bench_t(32);
            printf("  B=%d (28 layers) | t512=%6.2f us | t128=%6.2f (%+5.1f%%, m=%d) | t32=%6.2f (%+5.1f%%, m=%d)\n",
                   B, t512, t128, 100.f * (t128 - t512) / t512, m128,
                   t32, 100.f * (t32 - t512) / t512, m32);
        }
        cudaFree(logits); cudaFree(bias); cudaFree(r512); cudaFree(r128); cudaFree(r32); cudaFree(inv);
    }

    // 2. low::project 3072x1536 (32-layer cold graph!)
    printf("\n=== 2. low::project 3072x1536 (32-layer cold graph) ===\n");
    {
        const int L = 32, rows = D, cols = 1536;
        size_t mbytes = low::bytes(rows, cols);
        uint8_t *wdata;
        int8_t *qx;
        float *qxs, *y;
        chk(cudaMalloc(&wdata, L * mbytes), "lw32");
        chk(cudaMalloc(&qx, 8 * cols), "qx32");
        chk(cudaMalloc(&qxs, 8 * (cols / 64) * 4), "qxs32");
        chk(cudaMalloc(&y, 8 * rows * 4), "y32");
        cudaMemset(wdata, 0x35, L * mbytes);
        cudaMemset(qx, 17, 8 * cols);
        cudaMemset(qxs, 0x3c, 8 * (cols / 64) * 4);

        auto run_b = [&](auto b_tag) {
            constexpr int B = decltype(b_tag)::value;
            auto bench = [&](int mode) {
                cudaGraph_t g;
                cudaGraphExec_t e;
                cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal);
                for (int l = 0; l < L; ++l) {
                    uint8_t *p = wdata + l * mbytes;
                    low::Matrix m{p, reinterpret_cast<BF *>(p + size_t(rows) * (cols / 2))};
                    if (mode == 0)
                        low::gemv<false, B>(m, qx, qxs, y, rows, cols);
                    else if (mode == 1)
                        low_project_1536_hw<B><<<rows / 8, 128>>>(m.data, m.scales, qx, qxs, y, rows);
                    else
                        low_project_1536_hw<B><<<rows / 16, 256>>>(m.data, m.scales, qx, qxs, y, rows);
                }
                cudaStreamEndCapture(cudaStreamPerThread, &g);
                cudaGraphInstantiate(&e, g, 0);
                cudaGraphDestroy(g);
                float us = time_cold_us(flush_buf, 11, [&]() { cudaGraphLaunch(e, cudaStreamPerThread); });
                cudaGraphExecDestroy(e);
                return us;
            };
            float t0 = bench(0), t1 = bench(1), t2 = bench(2);
            printf("  B=%d (32 layers) | base=%6.1f us (%.2f/L) | hw128=%6.1f (%+5.1f%%) | hw256=%6.1f (%+5.1f%%)\n",
                   B, t0, t0 / L, t1, 100.f * (t1 - t0) / t0, t2, 100.f * (t2 - t0) / t0);
        };
        run_b(std::integral_constant<int, 1>{});
        run_b(std::integral_constant<int, 2>{});
        run_b(std::integral_constant<int, 3>{});
        run_b(std::integral_constant<int, 4>{});
        cudaFree(wdata); cudaFree(qx); cudaFree(qxs); cudaFree(y);
    }

    // 3. q8::gemv cols=6144 (Width=0 vs Width=6144)
    printf("\n=== 3. q8::gemv 3072x6144 (Width=0 vs Width=6144) ===\n");
    {
        const int rows = D, cols = 2 * D;
        int8_t *w, *x;
        BF *peaks;
        float *xs, *y0, *y1;
        chk(cudaMalloc(&w, size_t(rows) * cols), "qw");
        chk(cudaMalloc(&peaks, size_t(rows) * (cols / 64) * sizeof(BF)), "qp");
        chk(cudaMalloc(&x, 8 * cols), "qx");
        chk(cudaMalloc(&xs, 8 * (cols / 64) * 4), "qxs");
        chk(cudaMalloc(&y0, 8 * rows * 4), "qy0");
        chk(cudaMalloc(&y1, 8 * rows * 4), "qy1");
        cudaMemset(w, 0x23, size_t(rows) * cols);
        cudaMemset(peaks, 0x3f, size_t(rows) * (cols / 64) * sizeof(BF));
        cudaMemset(x, 0x15, 8 * cols);
        cudaMemset(xs, 0x3c, 8 * (cols / 64) * 4);

        auto run_b = [&](auto b_tag) {
            constexpr int B = decltype(b_tag)::value;
            q8::gemv<false, 0, B><<<rows / 4, 128>>>(w, peaks, x, xs, y0, rows, cols);
            q8::gemv<false, 6144, B><<<rows / 4, 128>>>(w, peaks, x, xs, y1, rows, cols);
            cudaStreamSynchronize(cudaStreamPerThread);
            std::vector<uint32_t> v0(B * rows), v1(B * rows);
            cudaMemcpy(v0.data(), y0, v0.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(v1.data(), y1, v1.size() * 4, cudaMemcpyDeviceToHost);
            int mism = (v0 != v1);
            float t0 = time_cold_us(flush_buf, 15, [&]() {
                q8::gemv<false, 0, B><<<rows / 4, 128>>>(w, peaks, x, xs, y0, rows, cols);
            });
            float t1 = time_cold_us(flush_buf, 15, [&]() {
                q8::gemv<false, 6144, B><<<rows / 4, 128>>>(w, peaks, x, xs, y1, rows, cols);
            });
            printf("  B=%d | width=0: %6.2f us | width=6144: %6.2f us (%+5.1f%%) | mism=%d\n",
                   B, t0, t1, 100.f * (t1 - t0) / t0, mism);
        };
        run_b(std::integral_constant<int, 1>{});
        run_b(std::integral_constant<int, 2>{});
        run_b(std::integral_constant<int, 3>{});
        cudaFree(w); cudaFree(peaks); cudaFree(x); cudaFree(xs); cudaFree(y0); cudaFree(y1);
    }

    // 4. decode_stream_norm (original vs named barriers, 32-layer cold-weight graph)
    printf("\n=== 4. decode_stream_norm (32-layer graph, DoWrite+HasExtra+HasShortcut+MX+DoQ8) ===\n");
    {
        const int L = 32;
        float *streams, *streams2, *upd, *ext, *dx, *dsh, *qs, *dx2, *dsh2, *qs2;
        int8_t *qo, *qo2;
        BF *w;
        chk(cudaMalloc(&streams, 4 * 3 * D * 4), "ds");
        chk(cudaMalloc(&streams2, 4 * 3 * D * 4), "ds2");
        chk(cudaMalloc(&upd, 4 * D * 4), "du");
        chk(cudaMalloc(&ext, 4 * D * 4), "de");
        chk(cudaMalloc(&dx, 4 * D * 4), "dx");
        chk(cudaMalloc(&dsh, 4 * D * 4), "dsh");
        chk(cudaMalloc(&qs, 4 * (D / 64) * 4), "dqs");
        chk(cudaMalloc(&qo, 4 * D), "dqo");
        chk(cudaMalloc(&dx2, 4 * D * 4), "dx2");
        chk(cudaMalloc(&dsh2, 4 * D * 4), "dsh2");
        chk(cudaMalloc(&qs2, 4 * (D / 64) * 4), "dqs2");
        chk(cudaMalloc(&qo2, 4 * D), "dqo2");
        chk(cudaMalloc(&w, L * (2 * D + 16) * sizeof(BF)), "dw");
        std::vector<float> h(4 * 3 * D);
        for (size_t i = 0; i < h.size(); ++i) h[i] = ((int(i * 37) % 200) - 100) * 0.01f;
        cudaMemcpy(streams, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(streams2, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(upd, h.data(), 4 * D * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ext, h.data(), 4 * D * 4, cudaMemcpyHostToDevice);
        std::vector<BF> hw(L * (2 * D + 16));
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = BF(0.5f + (i % 100) * 0.01f);
        cudaMemcpy(w, hw.data(), hw.size() * sizeof(BF), cudaMemcpyHostToDevice);

        for (int B : {1, 2, 3, 4}) {
            cudaMemcpy(streams2, streams, B * 3 * D * 4, cudaMemcpyDeviceToDevice);
            decode_stream_norm<true, true, true, true, true, true, false><<<B, 1024>>>(
                streams, w, w + 4, upd, ext, w + 8, w + 16, dx, nullptr, w + 12, w + 16 + D, dsh, qo, qs);
            decode_stream_norm_bar<true, true, true, true, true, true, false><<<B, 1024>>>(
                streams2, w, w + 4, upd, ext, w + 8, w + 16, dx2, nullptr, w + 12, w + 16 + D, dsh2, qo2, qs2);
            cudaStreamSynchronize(cudaStreamPerThread);
            std::vector<uint32_t> a1(B * D), a2(B * D);
            std::vector<int8_t> q1(B * D), q2(B * D);
            cudaMemcpy(a1.data(), dx, a1.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(a2.data(), dx2, a2.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(q1.data(), qo, q1.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(q2.data(), qo2, q2.size(), cudaMemcpyDeviceToHost);
            int mism = (a1 != a2) || (q1 != q2);

            auto bench = [&](bool named) {
                cudaGraph_t g;
                cudaGraphExec_t e;
                cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal);
                for (int l = 0; l < L; ++l) {
                    BF *wl = w + l * (2 * D + 16);
                    if (!named)
                        decode_stream_norm<true, true, true, true, true, true, false><<<B, 1024>>>(
                            streams, wl, wl + 4, upd, ext, wl + 8, wl + 16, dx, nullptr, wl + 12, wl + 16 + D, dsh, qo, qs);
                    else
                        decode_stream_norm_bar<true, true, true, true, true, true, false><<<B, 1024>>>(
                            streams2, wl, wl + 4, upd, ext, wl + 8, wl + 16, dx2, nullptr, wl + 12, wl + 16 + D, dsh2, qo2, qs2);
                }
                cudaStreamEndCapture(cudaStreamPerThread, &g);
                cudaGraphInstantiate(&e, g, 0);
                cudaGraphDestroy(g);
                float us = time_cold_us(flush_buf, 15, [&]() { cudaGraphLaunch(e, cudaStreamPerThread); });
                cudaGraphExecDestroy(e);
                return us;
            };
            float t0 = bench(false), t1 = bench(true);
            printf("  B=%d (32 layers) | orig=%6.2f us (%.2f/L) | bar=%6.2f us (%.2f/L, %+5.1f%%) | mism=%d\n",
                   B, t0, t0 / L, t1, t1 / L, 100.f * (t1 - t0) / t0, mism);
        }
        cudaFree(streams); cudaFree(streams2); cudaFree(upd); cudaFree(ext);
        cudaFree(dx); cudaFree(dsh); cudaFree(qs); cudaFree(qo);
        cudaFree(dx2); cudaFree(dsh2); cudaFree(qs2); cudaFree(qo2); cudaFree(w);
    }

    cudaFree(flush_buf);
    return 0;
}
