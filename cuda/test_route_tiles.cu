#include "route_tiles.cuh"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
struct Guarded {
    int front[64];
    Groups g;
    int tail[64];
};
template <typename T> T *allocate(size_t n) {
    T *p;
    assert(!cudaMalloc(&p, sizeof(T) * n));
    return p;
}

// Model top-10 lists are distinct within a row. Include empty experts, full
// overlap, skewed hot experts and near-uniform traffic over all 512 experts.
std::vector<Route> inputs(int n, int pattern, int pass) {
    std::vector<Route> input(n);
    for (int i = 0; i < n; ++i) {
        unsigned word = (i + 719u * pass) * 2654435761u;
        word ^= word >> 13;
        for (int j = 0; j < 10; j++) {
            unsigned x = pattern == 0   ? 10 * i + j + pass
                         : pattern == 1 ? j + 497 + pass
                         : pattern == 2 ? word + j * ((word >> 8) | 1)
                         : j < 5        ? (j + pass) % 5
                                        : 5 + ((word % 507 + 97 * j) % 507);
            input[i].id[j] = int(x % 512);
        }
    }
    return input;
}

void verify(const std::vector<Route> &input, const Guarded &actual) {
    const Groups &g = actual.g;
    int n = int(input.size());
    std::vector<int> counts(512), seen(n * 10);
    for (auto &row : input)
        for (auto id : row.id)
            ++counts[id];
    int next = 0, first = 0;
    assert(g.size > 0 && g.size <= group_limit(n));
    for (int e = 0; e < 512; ++e) {
        for (int j = 0; j < counts[e]; j += 16) {
            assert(next < g.size);
            auto tile = g.tiles[next++];
            assert(tile.expert == e && tile.begin == first + j);
            assert(tile.count == std::min(16, counts[e] - j));
            for (int k = 0; k < tile.count; ++k) {
                int idx = g.slots[tile.begin + k];
                assert(idx >= 0 && idx < n * 10);
                assert(input[idx / 10].id[idx % 10] == e && !seen[idx]++);
            }
        }
        first += counts[e];
    }
    assert(first == n * 10 && next == g.size);
    for (int value : seen)
        assert(value == 1);
    constexpr int guard = 0x55555555;
    for (int value : actual.front)
        assert(value == guard);
    for (int value : actual.tail)
        assert(value == guard);
    for (int i = n * 10; i < CHUNK * 10; i++)
        assert(g.slots[i] == guard);
    for (int i = g.size; i < group_limit(CHUNK); i++) {
        auto t = g.tiles[i];
        assert(t.expert == guard && t.begin == guard && t.count == guard);
    }
}

struct Test {
    Route *src = allocate<Route>(CHUNK);
    Guarded *out = allocate<Guarded>(1);
    int *scratch = allocate<int>(route_tiles::words);
    cudaGraphExec_t graphs[5]{};
    cudaStream_t stream = cudaStreamPerThread;

    void capture(int n, int loops) {
        for (int mode = 0; mode <= 4; ++mode) {
            cudaGraph_t graph;
            assert(!cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int k = 0; k < loops; ++k) {
                if (!mode)
                    group_routes<<<1, 512>>>(src, &out->g, n);
                else
                    route_tiles::launch(mode, n, src, &out->g, scratch);
            }
            assert(!cudaGetLastError());
            assert(!cudaStreamEndCapture(stream, &graph));
            assert(!cudaGraphInstantiate(&graphs[mode], graph, 0));
            assert(!cudaGraphDestroy(graph));
        }
    }

    void release() {
        for (auto g : graphs)
            assert(!cudaGraphExecDestroy(g));
    }

    void check(int n) {
        capture(n, 1);
        Guarded host;
        for (int case_id = 0; case_id < 4; ++case_id)
            for (int pass = 0; pass < 2; ++pass) {
                auto input = inputs(n, case_id, pass);
                assert(!cudaMemcpy(src, input.data(), n * sizeof(Route), cudaMemcpyHostToDevice));
                for (auto graph : graphs) {
                    assert(!cudaMemset(out, 0x55, sizeof(Guarded)));
                    assert(!cudaMemset(scratch, 0xff, route_tiles::words * sizeof(int)));
                    assert(!cudaGraphLaunch(graph, stream));
                    assert(!cudaMemcpy(&host, out, sizeof(host), cudaMemcpyDeviceToHost));
                    verify(input, host);
                }
            }
        release();
    }

    void bench(int n) {
        constexpr int rounds = 16;
        capture(n, rounds);
        cudaEvent_t begin, end;
        assert(!cudaEventCreate(&begin));
        assert(!cudaEventCreate(&end));
        for (int pattern = 0; pattern < 4; ++pattern)
            for (int run = -1; run < 10; ++run) {
                auto input = inputs(n, pattern, run + 1);
                assert(!cudaMemcpy(src, input.data(), n * sizeof(Route), cudaMemcpyHostToDevice));
                for (int j = 0; j < 5; ++j) {
                    int mode = (run + j + 5) % 5;
                    assert(!cudaEventRecord(begin, stream));
                    assert(!cudaGraphLaunch(graphs[mode], stream));
                    assert(!cudaEventRecord(end, stream));
                    assert(!cudaEventSynchronize(end));
                    float ms;
                    assert(!cudaEventElapsedTime(&ms, begin, end));
                    if (run >= 0)
                        printf("rows=%d case=%d run=%d mode=%d us=%.5f\n", n, pattern, run, mode,
                               ms * 1000 / rounds);
                }
            }
        assert(!cudaEventDestroy(begin));
        assert(!cudaEventDestroy(end));
        release();
    }

    ~Test() {
        assert(!cudaFree(scratch));
        assert(!cudaFree(out));
        assert(!cudaFree(src));
    }
};
} // namespace

int main() {
    Test t;
    for (int n : {1, 15, 17, 51, 52, 256, 1024, 2048, 4095, 4096})
        t.check(n);
    if (CHUNK > PAIR_ROWS)
        for (int n : {6553, 6554, 8192})
            t.check(n);
    if (std::getenv("NANO_BENCH_ROUTE_TILES"))
        for (int n : {256, 1024, 2048, 4096})
            t.bench(n);
    printf("Route tiles: %d shapes, 4 distributions, 5 modes; every slot and expert tile verified\n",
           CHUNK > PAIR_ROWS ? 13 : 10);
}
