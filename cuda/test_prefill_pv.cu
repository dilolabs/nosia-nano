#include "sparse.cuh"
#include "prefill_pv.cuh"
#include "test_kv_nvfp4.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
constexpr int sizes[] = {4096, 32768, 262144};
constexpr int warps[] = {0, 1, 2, 4, 8};
constexpr int max_rows = 64;

template <typename T> T *allocate(size_t count) {
    T *d;
    assert(!cudaMalloc(&d, count * sizeof(T)));
    return d;
}

__global__ void values(BF *kv, int n, int phase) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * 512; i += gridDim.x * blockDim.x) {
        unsigned value = (unsigned(i) + phase * 3001u) * 0x9e3779b9u;
        value ^= value >> 13;
        int col = i % 512;
        float varied = (int(value % 3917) - 1900) / 512.f;
        // Uniform probabilities over constant V reproduce the exact column.
        kv[i] = BF(col < 256 ? -33.f : phase ? varied : (col - 384) / 64.f);
    }
}

__global__ void scores(float *s, int *ids, int n, int rows, int phase) {
    int i = blockIdx.x * 256 + threadIdx.x;
    unsigned value = (unsigned(i) + phase * 149u) * 34852613u;
    value ^= value >> 11;
    s[i] = phase ? float(int(value % 5003) - 2577) / 512.f : 0.f;
    if (i < rows * WINDOW) {
        int j = i % WINDOW, row = i / WINDOW;
        int width = n / WINDOW;
        // Each token sees a distinct sorted subset. Include the first and
        // last keys, and shift the interior keys on graph replay.
        int offset = (j * 103 + row * 73 + phase * 47 + j / 3) % width;
        ids[i] = j == 0 ? 0 : j == WINDOW - 1 ? n - 1 : j * width + offset;
    }
}

struct Test {
    int capacity;
    BF *kv;
    int *ids = allocate<int>(max_rows * WINDOW);
    float *s = allocate<float>(max_rows * 16 * WINDOW);
    BF *p = allocate<BF>(max_rows * 16 * WINDOW);
    float *out = allocate<float>(max_rows * 4096);
    cudaGraphExec_t graphs[5]{};
    int checked = 0;

    explicit Test(int n) : capacity(n), kv(allocate<BF>(n * 512)) {}

    void capture(int rows) {
        for (int i = 0; i < 5; ++i) {
            if (graphs[i])
                assert(!cudaGraphExecDestroy(graphs[i]));
            cudaGraph_t graph;
            assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            if (!i)
                sparse_pv<<<dim3(4, rows), 128>>>(p, kv, ids, out);
            else
                prefill_pv::launch(warps[i], rows, p, kv, ids, out);
            assert(!cudaGetLastError());
            assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
            assert(!cudaGraphInstantiate(&graphs[i], graph, 0));
            assert(!cudaGraphDestroy(graph));
        }
    }

    void verify(int n, int rows, int phase) {
        assert(n <= capacity);
        values<<<4096, 256>>>(kv, n, phase);
        assert(!cudaGetLastError());
        scores<<<rows * 16 * WINDOW / 256, 256>>>(s, ids, n, rows, phase);
        assert(!cudaGetLastError());
        causal_softmax<<<rows * 16, 256>>>(s, p, WINDOW, WINDOW);
        assert(!cudaGetLastError());
        int count = rows * 4096;
        std::vector<float> ref(count), actual(count);
        for (int i = 0; i < 5; ++i) {
            assert(!cudaMemset(out, 255 - i, max_rows * 4096 * sizeof(float)));
            assert(!cudaGraphLaunch(graphs[i], cudaStreamPerThread));
            assert(!cudaMemcpy(actual.data(), out, count * sizeof(float), cudaMemcpyDeviceToHost));
            if (!i) {
                for (int j = 0; j < count; ++j) {
                    assert(std::isfinite(actual[j]));
                    if (!phase)
                        assert(actual[j] == (j % 256 - 128) / 64.f);
                }
                ref = actual;
            } else {
                assert(!memcmp(ref.data(), actual.data(), count * sizeof(float)));
                checked += count;
            }
        }
    }

    void time(int n) {
        cudaEvent_t a, b;
        assert(!cudaEventCreate(&a));
        assert(!cudaEventCreate(&b));
        constexpr int rounds = 8;
        for (int run = -1; run < 10; ++run) {
            for (int j = 0; j < 5; ++j) {
                int i = (j + 5 + run) % 5;
                assert(!cudaEventRecord(a, cudaStreamPerThread));
                for (int r = 0; r < rounds; ++r)
                    assert(!cudaGraphLaunch(graphs[i], cudaStreamPerThread));
                assert(!cudaEventRecord(b, cudaStreamPerThread));
                assert(!cudaEventSynchronize(b));
                float ms;
                assert(!cudaEventElapsedTime(&ms, a, b));
                if (run >= 0)
                    printf("keys=%d rows=64 run=%d warps=%d us=%.4f\n", n, run, warps[i],
                           1000 * ms / rounds);
            }
        }
        assert(!cudaEventDestroy(a));
        assert(!cudaEventDestroy(b));
    }

    ~Test() {
        for (auto graph : graphs)
            assert(!cudaGraphExecDestroy(graph));
        assert(!cudaFree(kv));
        assert(!cudaFree(p));
        assert(!cudaFree(ids));
        assert(!cudaFree(s));
        assert(!cudaFree(out));
    }
};
void equal_device(const float *a, const float *b, size_t count) {
    std::vector<float> left(count), right(count);
    assert(!cudaMemcpy(left.data(), a, count * sizeof(float), cudaMemcpyDeviceToHost));
    assert(!cudaMemcpy(right.data(), b, count * sizeof(float), cudaMemcpyDeviceToHost));
    assert(!memcmp(left.data(), right.data(), count * sizeof(float)));
}

void test_nvfp4(Test &t) {
    constexpr int n = 4096;
    auto *nv = allocate<uint8_t>(size_t(n) * ::nvfp4::KV_ROW_BYTES);
    auto *oracle = allocate<BF>(size_t(n) * 512);
    auto *out_nv = allocate<float>(max_rows * 4096);
    auto *out_ref = allocate<float>(max_rows * 4096);
    for (int phase = 0; phase < 3; ++phase) {
        values<<<4096, 256>>>(t.kv, n, phase);
        assert(!cudaGetLastError());
        quantize_contiguous_rows(t.kv, nv, n);
        int total = n * 512;
        dequantize_kv_nvfp4<<<(total + 255) / 256, 256>>>(nv, oracle, total);
        assert(!cudaDeviceSynchronize());
        for (int rows : {1, 7, 64}) {
            scores<<<rows * 16 * WINDOW / 256, 256>>>(t.s, t.ids, n, rows, phase);
            assert(!cudaGetLastError());
            causal_softmax<<<rows * 16, 256>>>(t.s, t.p, WINDOW, WINDOW);
            assert(!cudaGetLastError());
            for (int i = 0; i < 5; ++i) {
                assert(!cudaMemset(out_ref, 0, max_rows * 4096 * sizeof(float)));
                assert(!cudaMemset(out_nv, 0, max_rows * 4096 * sizeof(float)));
                if (!i) {
                    sparse_pv<<<dim3(4, rows), 128>>>(t.p, oracle, t.ids, out_ref);
                    sparse_pv_nvfp4<<<dim3(4, rows), 128>>>(t.p, nv, t.ids, out_nv);
                } else {
                    prefill_pv::launch(warps[i], rows, t.p, oracle, t.ids, out_ref);
                    prefill_pv::launch_nvfp4(warps[i], rows, t.p, nv, t.ids, out_nv);
                }
                assert(!cudaDeviceSynchronize());
                equal_device(out_ref, out_nv, rows * 4096);
            }
        }
    }
    cudaGraphExec_t graphs[5]{};
    for (int i = 0; i < 5; ++i) {
        cudaGraph_t graph;
        assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        if (!i)
            sparse_pv_nvfp4<<<dim3(4, 16), 128>>>(t.p, nv, t.ids, out_nv);
        else
            prefill_pv::launch_nvfp4(warps[i], 16, t.p, nv, t.ids, out_nv);
        assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
        assert(!cudaGraphInstantiate(&graphs[i], graph, 0));
        assert(!cudaGraphDestroy(graph));
        if (!i)
            sparse_pv<<<dim3(4, 16), 128>>>(t.p, oracle, t.ids, out_ref);
        else
            prefill_pv::launch(warps[i], 16, t.p, oracle, t.ids, out_ref);
        assert(!cudaMemset(out_nv, 0, 16 * 4096 * sizeof(float)));
        assert(!cudaGraphLaunch(graphs[i], cudaStreamPerThread));
        assert(!cudaDeviceSynchronize());
        equal_device(out_ref, out_nv, 16 * 4096);
        assert(!cudaGraphExecDestroy(graphs[i]));
    }
    assert(!cudaFree(out_ref));
    assert(!cudaFree(out_nv));
    assert(!cudaFree(oracle));
    assert(!cudaFree(nv));
}
} // namespace

int main(int argc, char **argv) {
    bool small = argc == 2 && !strcmp(argv[1], "--sync");
    bool bench = std::getenv("NANO_BENCH_PV");
    assert(argc == 1 || (small && !bench));
    Test t(small ? 4096 : sizes[2]);
    for (int rows : {1, 7, 64}) {
        if (small && rows != 1)
            continue;
        t.capture(rows);
        for (int n : sizes) {
            if (small && n != 4096)
                continue;
            for (int phase = 0; phase < 3; ++phase)
                t.verify(n, rows, phase);
            if (bench && rows == max_rows)
                t.time(n);
        }
    }
    test_nvfp4(t);
    printf("Sparse PV: %d FP32 values exact; uniform and varied inputs, graph replay OK\n",
           t.checked);
    printf("Sparse PV NVFP4: dequantized oracle, all PV geometries and graphs exact\n");
}
