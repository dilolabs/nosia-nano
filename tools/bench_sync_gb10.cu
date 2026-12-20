// Measure flat CUDA graph launch + CPU-GPU sync round-trip latency on GB10:
// default cudaStreamSynchronize vs cudaDeviceScheduleSpin vs mapped-memory spin poll.
// Compile:
//   /usr/local/cuda/bin/nvcc -std=c++17 -O3 -gencode=arch=compute_121a,code=sm_121a \
//     --default-stream=per-thread tools/bench_sync_gb10.cu -o /tmp/bench_sync_gb10
#include <cstdio>
#include <cstdint>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

__global__ void dummy_work(float *buf, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        buf[i] = buf[i] * 1.0001f + 0.001f;
}

__global__ void signal_host(volatile uint32_t *flag, volatile float *prob_out, uint32_t val, float p) {
    if (!threadIdx.x) {
        *prob_out = p;
        __threadfence_system();
        *flag = val;
    }
}

static double bench_mode(bool use_mapped_poll, const char *label) {
    float *d_buf, *d_prob;
    cudaMalloc(&d_buf, 256 * 1024 * sizeof(float));
    cudaMalloc(&d_prob, sizeof(float));
    cudaMemset(d_buf, 0, 256 * 1024 * sizeof(float));

    uint32_t *h_flag;
    float *h_prob;
    cudaHostAlloc(&h_flag, sizeof(uint32_t), cudaHostAllocMapped);
    cudaHostAlloc(&h_prob, sizeof(float), cudaHostAllocMapped);
    *h_flag = 0;
    *h_prob = 0.f;
    uint32_t *d_flag;
    float *d_hprob;
    cudaHostGetDevicePointer(&d_flag, h_flag, 0);
    cudaHostGetDevicePointer(&d_hprob, h_prob, 0);

    // Build a 100-node flat graph (~similar node count to draft graph)
    cudaGraph_t g;
    cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal);
    for (int i = 0; i < 60; ++i)
        dummy_work<<<64, 256, 0, cudaStreamPerThread>>>(d_buf, 16384);
    if (use_mapped_poll)
        signal_host<<<1, 1, 0, cudaStreamPerThread>>>(d_flag, d_hprob, 1u, 0.9f);
    cudaStreamEndCapture(cudaStreamPerThread, &g);
    cudaGraphExec_t exec;
    cudaGraphInstantiate(&exec, g, 0);
    cudaGraphDestroy(g);
    cudaGraphUpload(exec, cudaStreamPerThread);
    cudaStreamSynchronize(cudaStreamPerThread);

    // Measure 200 sequential launches with 100% host sync between each (mimics Draft 0 -> Draft 1 -> Verify)
    // Compare against 200 back-to-back launches with 1 sync at end (true GPU floor)
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 200; ++i)
        cudaGraphLaunch(exec, cudaStreamPerThread);
    cudaStreamSynchronize(cudaStreamPerThread);
    auto t1 = std::chrono::steady_clock::now();
    double floor_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 200.0;

    // Warmup
    for (int i = 0; i < 10; ++i) {
        if (use_mapped_poll) *h_flag = 0;
        cudaGraphLaunch(exec, cudaStreamPerThread);
        if (use_mapped_poll) {
            while (*(volatile uint32_t *)h_flag == 0) {}
        } else {
            cudaMemcpyAsync(h_prob, d_prob, sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread);
            cudaStreamSynchronize(cudaStreamPerThread);
        }
    }
    cudaStreamSynchronize(cudaStreamPerThread);

    auto s0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 200; ++i) {
        if (use_mapped_poll) *h_flag = 0;
        cudaGraphLaunch(exec, cudaStreamPerThread);
        if (use_mapped_poll) {
            while (*(volatile uint32_t *)h_flag == 0) {}
        } else {
            cudaMemcpyAsync(h_prob, d_prob, sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread);
            cudaStreamSynchronize(cudaStreamPerThread);
        }
    }
    cudaStreamSynchronize(cudaStreamPerThread);
    auto s1 = std::chrono::steady_clock::now();
    double sync_us = std::chrono::duration<double, std::micro>(s1 - s0).count() / 200.0;

    printf("  %-26s | back-to-back=%6.1f us | synced=%6.1f us | overhead=%+6.1f us/launch\n",
           label, floor_us, sync_us, sync_us - floor_us);

    cudaGraphExecDestroy(exec);
    cudaFreeHost(h_flag);
    cudaFreeHost(h_prob);
    cudaFree(d_buf);
    cudaFree(d_prob);
    return sync_us - floor_us;
}

int main(int argc, char **argv) {
    bool spin = argc > 1 && argv[1][0] == 's';
    if (spin)
        cudaSetDeviceFlags(cudaDeviceScheduleSpin);
    printf("Schedule: %s\n", spin ? "cudaDeviceScheduleSpin" : "default");
    bench_mode(false, "cudaStreamSynchronize");
    bench_mode(true, "mapped_poll (no sync)");
    return 0;
}
