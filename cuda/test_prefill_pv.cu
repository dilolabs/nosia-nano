#include "sparse.cuh"
#include "prefill_pv.cuh"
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
    BF *kv, *packed;
    int *ids = allocate<int>(max_rows * WINDOW);
    float *s = allocate<float>(max_rows * 16 * WINDOW);
    BF *p = allocate<BF>(max_rows * 16 * WINDOW);
    float *out = allocate<float>(max_rows * 4096);
    cudaGraphExec_t graphs[6]{};
    int checked = 0;

    Test(int n, bool bench)
        : capacity(n), kv(allocate<BF>(n * 512)), packed(bench ? nullptr : allocate<BF>(n * 256)) {}

    void capture(int rows) {
        for (int i = 0; i < (packed ? 6 : 5); ++i) {
            if (graphs[i])
                assert(!cudaGraphExecDestroy(graphs[i]));
            cudaGraph_t graph;
            assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            if (!i)
                sparse_pv<<<dim3(4, rows), 128>>>(p, kv, ids, out);
            else if (i == 5)
                prefill_pv::launch_packed(rows, p, packed, ids, out);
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
        for (int i = 0; i < (packed ? 6 : 5); ++i) {
            if (i == 5)
                prefill_qk::pack<<<(n + 1) / 2, 256>>>(nullptr, kv + 256, nullptr, packed, 0, n);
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
            if (graph)
                assert(!cudaGraphExecDestroy(graph));
        if (packed)
            assert(!cudaFree(packed));
        assert(!cudaFree(kv));
        assert(!cudaFree(p));
        assert(!cudaFree(ids));
        assert(!cudaFree(s));
        assert(!cudaFree(out));
    }
};
} // namespace

int main(int argc, char **argv) {
    bool small = argc == 2 && !strcmp(argv[1], "--sync");
    bool bench = std::getenv("NANO_BENCH_PV");
    assert(argc == 1 || (small && !bench));
    Test t(small ? 4096 : sizes[2], bench);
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
    printf("Sparse PV: %d FP32 values exact; uniform and varied inputs, graph replay OK\n",
           t.checked);
}
