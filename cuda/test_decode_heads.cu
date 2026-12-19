#include "decode_heads.cuh"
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
constexpr int modes = 10;
constexpr int lengths[] = {48, 192, 512, 1024, WINDOW, 4096, 32768, 262144};
static_assert(WINDOW == 2048 && SLOTS == 8);
constexpr bool check_modes() {
    constexpr int dense[] = {8, 6, 1, 1, 1, 1, 1, 1};
    constexpr int mixed[] = {7, 7, 7, 7, 7, 1, 2, 1};
    for (int i = 0; i < SLOTS; ++i)
        if (decode_heads::mode(true, i + 1) != dense[i] ||
            decode_heads::mode(false, i + 1) != mixed[i])
            return false;
    return true;
}
static_assert(check_modes());

template <class T> T *allocate(size_t count) {
    T *addr;
    assert(!cudaMalloc(&addr, count * sizeof(T)));
    return addr;
}

__global__ void init(BF *kv, float *query, int capacity) {
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < capacity * 512;
         i += gridDim.x * blockDim.x) {
        unsigned value = (i + 1u) * 2654435761u;
        value ^= value >> 13;
        kv[i] = BF((int(value % 4001) - 2000) / 911.f);
        if (i < SLOTS * 4096)
            query[i] = bf((int(value % 997) - 498) / 129.f);
    }
}

__global__ void positions(BF *kv, int *ids, int *position, Lane *lanes, int n, int width,
                          int capacity, bool ragged) {
    int row = blockIdx.x;
    int length = n - (width - 1 - row);
    if (ragged && row + 1 != width) {
        constexpr int edges[] = {1, 31, 256, 511, 2047, 2048, 2049};
        length = min(n, edges[row]);
    }
    if (!threadIdx.x) {
        if (!row)
            *position = n - width;
        lanes[row] = {nullptr, nullptr, kv, nullptr, nullptr, capacity, length - 1, 0};
    }
    for (int j = threadIdx.x; j < WINDOW; j += blockDim.x) {
        int a = j * length / WINDOW, b = (j + 1) * length / WINDOW;
        int d = (row * 73 + j * 31 + j / 3) % max(b - a, 1);
        ids[row * WINDOW + j] = length <= WINDOW ? -1 : j == WINDOW - 1 ? length - 1 : a + d;
    }
}

struct Test {
    int capacity;
    BF *kv;
    float *q = allocate<float>(SLOTS * 4096);
    float *y = allocate<float>(SLOTS * 4096);
    float *scores = allocate<float>(SLOTS * 16 * WINDOW);
    int *ids = allocate<int>(SLOTS * WINDOW);
    int *position = allocate<int>(1);
    Lane *lanes = allocate<Lane>(SLOTS);
    cudaGraphExec_t graphs[modes]{};

    explicit Test(int count) : capacity(count), kv(allocate<BF>(size_t(count) * 512)) {
        init<<<2048, 256>>>(kv, q, count);
        assert(!cudaDeviceSynchronize());
    }

    void capture(int width, bool dense, bool multi) {
        for (int m = 0; m < modes; ++m) {
            if (graphs[m])
                assert(!cudaGraphExecDestroy(graphs[m]));
            cudaGraph_t graph;
            auto *pos = multi ? nullptr : position;
            auto *batch = multi ? lanes : nullptr;
            assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            if (!m)
                decode_attention(q, kv, y, scores, width, 1, pos, ids, batch);
            else
                decode_heads::launch(m, dense, q, kv, y, scores, width, pos, ids, batch, 0);
            assert(!cudaGetLastError());
            assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
            assert(!cudaGraphInstantiate(&graphs[m], graph, 0));
            assert(!cudaGraphDestroy(graph));
        }
    }

    void check(int width, int length, bool ragged) {
        positions<<<width, 128>>>(kv, ids, position, lanes, length, width, capacity, ragged);
        assert(!cudaGetLastError());
        std::vector<float> truth(width * 4096), actual(truth.size());
        std::vector<float> logits(width * 16 * WINDOW), scratch(logits.size());
        for (int mode = 0; mode < modes; ++mode) {
            auto &a = mode ? actual : truth;
            auto &b = mode ? scratch : logits;
            size_t bytes = a.size() * sizeof(float), total = b.size() * sizeof(float);
            assert(!cudaMemset(y, 255 - mode, bytes));
            // Unused score rows must remain untouched, including after graph replay.
            assert(!cudaMemset(scores, 255, total));
            assert(!cudaGraphLaunch(graphs[mode], cudaStreamPerThread));
            assert(!cudaMemcpy(a.data(), y, bytes, cudaMemcpyDeviceToHost));
            assert(!cudaMemcpy(b.data(), scores, total, cudaMemcpyDeviceToHost));
            if (mode) {
                assert(!memcmp(truth.data(), a.data(), bytes));
                assert(!memcmp(logits.data(), b.data(), total));
            } else {
                for (auto v : a)
                    assert(std::isfinite(v));
            }
        }
    }

    void time(int width, int n) {
        cudaEvent_t a, b;
        assert(!cudaEventCreate(&a));
        assert(!cudaEventCreate(&b));
        const int repeats = n < 512 ? 64 : n <= WINDOW ? 24 : 12;
        for (int run = -1; run < 10; ++run) {
            for (int j = 0; j < modes; ++j) {
                int m = (j + run + modes) % modes;
                assert(!cudaEventRecord(a, cudaStreamPerThread));
                for (int k = 0; k < repeats; ++k)
                    assert(!cudaGraphLaunch(graphs[m], cudaStreamPerThread));
                assert(!cudaEventRecord(b, cudaStreamPerThread));
                assert(!cudaEventSynchronize(b));
                float ms;
                assert(!cudaEventElapsedTime(&ms, a, b));
                if (run >= 0)
                    printf("width=%d keys=%d run=%d mode=%d us=%.4f\n", width, n, run, m,
                           ms * 1000 / repeats);
            }
        }
        assert(!cudaEventDestroy(a));
        assert(!cudaEventDestroy(b));
    }

    ~Test() {
        for (auto graph : graphs)
            assert(!cudaGraphExecDestroy(graph));
        for (void *p : std::vector<void *>{kv, q, y, scores, ids, position, lanes})
            assert(!cudaFree(p));
    }
};

void equal_device(const float *a, const float *b, size_t count) {
    std::vector<float> left(count), right(count);
    assert(!cudaMemcpy(left.data(), a, count * sizeof(float), cudaMemcpyDeviceToHost));
    assert(!cudaMemcpy(right.data(), b, count * sizeof(float), cudaMemcpyDeviceToHost));
    assert(!memcmp(left.data(), right.data(), count * sizeof(float)));
}

void test_nvfp4(Test &t) {
    auto *nv = allocate<uint8_t>(size_t(t.capacity) * ::nvfp4::KV_ROW_BYTES);
    auto *oracle = allocate<BF>(size_t(t.capacity) * 512);
    auto *lanes_nv = allocate<Lane>(SLOTS);
    auto *y_nv = allocate<float>(SLOTS * 4096);
    auto *scores_nv = allocate<float>(SLOTS * 16 * WINDOW);
    quantize_contiguous_rows(t.kv, nv, t.capacity);
    int total = t.capacity * 512;
    dequantize_kv_nvfp4<<<(total + 255) / 256, 256>>>(nv, oracle, total);
    assert(!cudaDeviceSynchronize());
    for (int width : {1, 8}) {
        for (bool dense : {true, false}) {
            for (bool ragged : {false, true}) {
                int lens[2] = {dense ? width : WINDOW + 1, dense ? WINDOW : t.capacity};
                for (int length : lens) {
                    for (bool multi : {false, true}) {
                        // Ragged rows use lane positions; a single device
                        // position describes only contiguous rows.
                        if (ragged && !multi)
                            continue;
                        positions<<<width, 128>>>(oracle, t.ids, t.position, t.lanes, length,
                                                 width, t.capacity, ragged);
                        positions<<<width, 128>>>(reinterpret_cast<BF *>(nv), t.ids, t.position,
                                                 lanes_nv, length, width, t.capacity, ragged);
                        assert(!cudaDeviceSynchronize());
                        for (int mode = 0; mode < modes; ++mode) {
                            const int *pos = multi ? nullptr : t.position;
                            const Lane *batch = multi ? t.lanes : nullptr;
                            const Lane *batch_nv = multi ? lanes_nv : nullptr;
                            assert(!cudaMemset(t.y, 0, width * 4096 * sizeof(float)));
                            assert(!cudaMemset(y_nv, 0, width * 4096 * sizeof(float)));
                            assert(!cudaMemset(t.scores, 0, width * 16 * WINDOW * sizeof(float)));
                            assert(!cudaMemset(scores_nv, 0, width * 16 * WINDOW * sizeof(float)));
                            if (!mode)
                                decode_attention(t.q, oracle, t.y, t.scores, width, 1, pos, t.ids,
                                                 batch);
                            else
                                decode_heads::launch(mode, dense, t.q, oracle, t.y, t.scores, width,
                                                     pos, t.ids, batch, 0);
                            if (!mode)
                                decode_attention_nvfp4(t.q, nv, y_nv, scores_nv, width, 1, pos,
                                                       t.ids, batch_nv);
                            else
                                decode_heads::launch_nvfp4(mode, dense, t.q, nv, y_nv, scores_nv,
                                                           width, pos, t.ids, batch_nv, 0);
                            assert(!cudaDeviceSynchronize());
                            if (cudaGetLastError() != cudaSuccess)
                                std::abort();
                            equal_device(t.y, y_nv, width * 4096);
                            equal_device(t.scores, scores_nv, width * 16 * WINDOW);
                        }
                    }
                }
            }
        }
    }
    // CUDA graph replay for the NVFP4 kernels, including device positions.
    positions<<<8, 128>>>(oracle, t.ids, t.position, t.lanes, t.capacity, 8, t.capacity,
                          false);
    positions<<<8, 128>>>(reinterpret_cast<BF *>(nv), t.ids, t.position, lanes_nv, t.capacity,
                          8, t.capacity, false);
    assert(!cudaDeviceSynchronize());
    cudaGraphExec_t graphs[modes]{};
    for (int mode = 0; mode < modes; ++mode) {
        cudaGraph_t graph;
        assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        if (!mode)
            decode_attention_nvfp4(t.q, nv, y_nv, scores_nv, 8, 1, nullptr, t.ids, lanes_nv);
        else
            decode_heads::launch_nvfp4(mode, false, t.q, nv, y_nv, scores_nv, 8, nullptr, t.ids,
                                       lanes_nv, 0);
        assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
        assert(!cudaGraphInstantiate(&graphs[mode], graph, 0));
        assert(!cudaGraphDestroy(graph));
    }
    for (int mode = 0; mode < modes; ++mode) {
        assert(!cudaMemset(t.y, 0, 8 * 4096 * sizeof(float)));
        assert(!cudaMemset(y_nv, 0, 8 * 4096 * sizeof(float)));
        assert(!cudaMemset(t.scores, 0, 8 * 16 * WINDOW * sizeof(float)));
        assert(!cudaMemset(scores_nv, 0, 8 * 16 * WINDOW * sizeof(float)));
        if (!mode)
            decode_attention(t.q, oracle, t.y, t.scores, 8, 1, nullptr, t.ids, t.lanes);
        else
            decode_heads::launch(mode, false, t.q, oracle, t.y, t.scores, 8, nullptr, t.ids,
                                 t.lanes, 0);
        assert(!cudaGraphLaunch(graphs[mode], cudaStreamPerThread));
        assert(!cudaDeviceSynchronize());
        equal_device(t.y, y_nv, 8 * 4096);
        equal_device(t.scores, scores_nv, 8 * 16 * WINDOW);
    }
    for (auto graph : graphs)
        assert(!cudaGraphExecDestroy(graph));
    assert(!cudaFree(scores_nv));
    assert(!cudaFree(y_nv));
    assert(!cudaFree(lanes_nv));
    assert(!cudaFree(oracle));
    assert(!cudaFree(nv));
}
} // namespace

int main() {
    bool timed = std::getenv("NANO_BENCH_HEADS");
    Test t(timed ? lengths[7] : 4096);
    for (int width = 1; width <= SLOTS; ++width) {
        if (!timed && width != 1 && width != 8)
            continue;
        for (bool dense : {true, false}) {
            t.capture(width, dense, false);
            t.check(width, dense ? width : WINDOW + 1, false);
            t.check(width, dense ? WINDOW : t.capacity, false);
            t.capture(width, dense, true);
            t.check(width, dense ? WINDOW : t.capacity, true);
            if (timed) {
                // Reuse a captured graph at several live device positions.
                t.capture(width, dense, width > 3);
                for (int n : lengths) {
                    if ((n <= WINDOW) == dense) {
                        t.check(width, n, false);
                        t.time(width, n);
                    }
                }
            }
        }
    }
    printf("Decode heads: %d widths, %d lengths, 10 modes; scores and outputs exact\n",
           timed ? 8 : 2, timed ? 8 : 3);
    test_nvfp4(t);
    printf("Decode heads NVFP4: device positions, lanes, ragged batches and graphs exact\n");
}
