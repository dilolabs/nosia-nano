#include "filter.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        auto rc = (expr);                                                                          \
        if (rc) {                                                                                  \
            std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(rc));                       \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

using namespace sampling;
constexpr size_t bytes = 64 << 20;

cudaGraphExec_t capture(Filters *ws, const float *scores, int n, bool partial = false,
                        bool min_p = false) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    CHECK(filter(ws, bytes, scores, n, partial, min_p));
    CHECK(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(cudaGraphDestroy(graph));
    return exec;
}

template <bool Last>
__global__ void repeat_draw(const float *logits, const Filters *ws, Candidate *scratch, int *out) {
    int i = blockIdx.y;
    draw<Last>(ws->rows[0].options, i, false, logits, scratch + i * blocks, out + i, ws->cuts);
}

template <bool Last>
__global__ void draw_rows(const float *logits, const Filters *ws, Candidate *scratch, int *out) {
    int i = blockIdx.y;
    auto row = ws->rows[i];
    draw<Last>(row.options, 101 + i, row.mask_eos, logits + i * VOCAB, scratch + i * blocks,
               out + i, ws->cuts + i);
}

// Time filter graph replay alone, alternating order within each pair.
void benchmark(cudaGraphExec_t (&graphs)[2], int n) {
    const char *enabled = std::getenv("NANO_BENCH_FILTER");
    if (!enabled || std::strcmp(enabled, "1"))
        return;
    constexpr int warmups = 3, runs = 9;
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    float us[2][runs];
    for (int i = 0; i < warmups + runs; ++i) {
        for (int j = 0; j < 2; ++j) {
            int path = (i + j) % 2;
            CHECK(cudaEventRecord(start, cudaStreamPerThread));
            CHECK(cudaGraphLaunch(graphs[path], cudaStreamPerThread));
            CHECK(cudaEventRecord(stop, cudaStreamPerThread));
            CHECK(cudaEventSynchronize(stop));
            if (i >= warmups) {
                float ms;
                CHECK(cudaEventElapsedTime(&ms, start, stop));
                us[path][i - warmups] = ms * 1000;
            }
        }
    }
    for (auto &times : us)
        std::sort(times, times + runs);
    std::printf("Filter graph context=%d rows=%d k=40 T=0.7 p=0.9 (%d warmups, %d runs): "
                "min/median/max us full %.1f/%.1f/%.1f partial %.1f/%.1f/%.1f\n",
                CONTEXT, n, warmups, runs, us[0][0], us[0][runs / 2], us[0][runs - 1],
                us[1][0], us[1][runs / 2], us[1][runs - 1]);
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaEventDestroy(start));
}

void check_partial(Filters *ws, float *scores, Candidate *scratch, int *out, int n) {
    cudaGraphExec_t graphs[] = {capture(ws, scores, n), capture(ws, scores, n, true)};
    FilterRow rows[SLOTS];
    auto set = [&](int i, int k, double p, float t = 0.7f, bool mask = false) {
        rows[i] = {{0xdeadbeef12345678ULL + i, t, 80 - i, k, p}, mask};
    };
    std::vector<float> logits(n * VOCAB), after(logits.size());
    struct Result {
        int ids[SLOTS][64], token[SLOTS];
        float values[SLOTS][64];
        double prefix[SLOTS][64];
        Candidate cuts[SLOTS];
    };
    auto compare = [&](int invalid = 0) {
        size_t size = logits.size() * sizeof(float);
        CHECK(cudaMemcpy(scores, logits.data(), size, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(ws->rows, rows, n * sizeof(FilterRow), cudaMemcpyHostToDevice));
        Result results[2];
        for (int path = 0; path < 2; ++path) {
            auto &r = results[path];
            // Poison both outputs so a previous full sort cannot hide a missing write.
            CHECK(cudaMemset(ws->ranks, 0xff, n * sizeof(ws->ranks[0])));
            CHECK(cudaMemset(ws->sorted, 0xff, n * sizeof(ws->sorted[0])));
            CHECK(cudaMemset(ws->cuts, 0xff, n * sizeof(Candidate)));
            CHECK(cudaMemset2D(ws->prefix, sizeof(ws->prefix[0]), 0xff, sizeof(r.prefix[0]), n));
            CHECK(cudaMemset(out, 0, n * sizeof(int)));
            CHECK(cudaGraphLaunch(graphs[path], cudaStreamPerThread));
            draw_rows<false><<<dim3(blocks, n), 256>>>(scores, ws, scratch, out);
            draw_rows<true><<<dim3(1, n), 256>>>(scores, ws, scratch, out);
            CHECK(cudaMemcpy(r.token, out, n * sizeof(int), cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(r.cuts, ws->cuts, n * sizeof(Candidate), cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy2D(r.ids, sizeof(r.ids[0]), ws->ranks, sizeof(ws->ranks[0]),
                               sizeof(r.ids[0]), n, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy2D(r.values, sizeof(r.values[0]), ws->sorted, sizeof(ws->sorted[0]),
                               sizeof(r.values[0]), n, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy2D(r.prefix, sizeof(r.prefix[0]), ws->prefix, sizeof(ws->prefix[0]),
                               sizeof(r.prefix[0]), n, cudaMemcpyDeviceToHost));
            int tail;
            CHECK(cudaMemcpy(&tail, ws->ranks[0] + VOCAB - 1, sizeof(tail), cudaMemcpyDeviceToHost));
            assert((tail == -1) == bool(path));
        }
        auto &a = results[0], &b = results[1];
        for (int i = 0; i < n; ++i) {
            assert((b.token[i] == -1) == bool(invalid & (1 << i)));
            assert(a.token[i] == b.token[i]);
            assert(!std::memcmp(&a.cuts[i], &b.cuts[i], sizeof(Candidate)));
            auto opt = rows[i].options;
            if (opt.filtered()) {
                int k = opt.top_k;
                assert(!std::memcmp(a.ids[i], b.ids[i], k * sizeof(int)));
                assert(!std::memcmp(a.values[i], b.values[i], k * sizeof(float)));
                if (opt.top_p > 0 && opt.top_p < 1)
                    assert(!std::memcmp(a.prefix[i], b.prefix[i], k * sizeof(double)));
            }
        }
        CHECK(cudaMemcpy(after.data(), scores, size, cudaMemcpyDeviceToHost));
        assert(!std::memcmp(after.data(), logits.data(), size));
    };

    for (int i = 0; i < n * VOCAB; ++i)
        logits[i] = float((uint32_t(i) * 2654435761u) >> 12) / 131072.f - 4.f;
    for (int i = 0; i < n; ++i)
        set(i, 40, 0.9);
    compare();
    benchmark(graphs, n);

    if (n == SLOTS) {
        // Reuse both graphs with different device settings and interleaved draws.
        // All 64 winners in one group, then tied children of out-of-order group peaks.
        std::fill_n(logits.data(), VOCAB, -20.f);
        for (int j = 0; j < 64; ++j)
            logits[VOCAB - 1 - j] = j % 3;
        for (int j = 0; j < VOCAB; ++j)
            logits[2 * VOCAB + j] = j % 2 ? 0.f : -0.f;
        for (int j : {2, 16, 255, 256, 4095, VOCAB - 1})
            logits[2 * VOCAB + j] = float(j);
        logits[3 * VOCAB + 2] = logits[4 * VOCAB + 2] = 100.f;
        std::fill_n(logits.data() + 7 * VOCAB, VOCAB, -1.f);
        set(0, 64, 1);
        set(1, VOCAB, 1);
        set(2, 63, 1, 1, true);
        set(3, 40, 0);
        set(4, 7, 0.91, 1, true);
        set(5, 0, 0, 0);
        set(6, 2, 0.999999999);
        set(7, 64, 0.5, 1, true);
        compare();

        // The ranker sanitizes broken scores, but the draw must still report them.
        logits[2] = NAN;
        logits[2 * VOCAB + 2] = INFINITY;
        std::fill_n(logits.data() + 4 * VOCAB, VOCAB, -INFINITY);
        set(6, 1, 1);
        set(7, 64, std::nextafter(0.5, 1.), 1, true);
        compare((1 << 0) | (1 << 2) | (1 << 4));
    }
    for (auto graph : graphs)
        CHECK(cudaGraphExecDestroy(graph));
}

// Check the tokens kept on every path that accepts min-p against a CPU sort.
void check_min_p(Filters *ws, float *scores, Candidate *scratch, int *out, int n) {
    enum Path { Sorted, Partial, Unranked };
    cudaGraphExec_t graphs[] = {capture(ws, scores, n), capture(ws, scores, n, true),
                                capture(ws, scores, n, false, true)};
    std::vector<float> logits(n * VOCAB);
    FilterRow rows[SLOTS];
    auto set = [&](int i, float min_p, int k = VOCAB, double p = 1, float t = 1, bool mask = false) {
        rows[i % n] = {{123, t, 0, k, p, min_p}, mask};
    };
    auto check = [&](Path path) {
        CHECK(cudaMemcpy(scores, logits.data(), logits.size() * sizeof(float),
                         cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(ws->rows, rows, n * sizeof(FilterRow), cudaMemcpyHostToDevice));
        CHECK(cudaMemset(ws->cuts, 0xff, n * sizeof(Candidate)));
        CHECK(cudaGraphLaunch(graphs[path], cudaStreamPerThread));
        Candidate cuts[SLOTS];
        CHECK(cudaMemcpy(cuts, ws->cuts, n * sizeof(Candidate), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) {
            auto [opt, mask] = rows[i];
            const float *v = logits.data() + i * VOCAB;
            std::vector<int> ids;
            for (int id = 0; id < VOCAB; ++id)
                if (!(mask && id == 2))
                    ids.push_back(id);
            std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return v[a] > v[b]; });
            if (opt.temperature > 0) {
                ids.resize(std::min(ids.size(), size_t(opt.top_k)));
                double delta = std::log(double(opt.min_p)) * opt.temperature, peak = v[ids[0]];
                if (opt.min_p > 0)
                    while (v[ids.back()] - peak < delta)
                        ids.pop_back();
                double mass = 0, sum = 0;
                for (int id : ids)
                    mass += std::exp((v[id] - peak) / opt.temperature);
                size_t keep = 0;
                while (opt.top_p < 1 && keep < ids.size()) {
                    sum += std::exp((v[ids[keep++]] - peak) / opt.temperature);
                    if (sum >= opt.top_p * mass)
                        break;
                }
                if (opt.top_p < 1)
                    ids.resize(keep);
            }
            std::vector<bool> kept(VOCAB);
            for (int id : ids)
                kept[id] = true;
            for (int id = 0; id < VOCAB; ++id)
                if (!(mask && id == 2))
                    assert(kept[id] == (v[id] > cuts[i].score ||
                                        (v[id] == cuts[i].score && id <= cuts[i].id)));
        }
    };
    for (int i = 0; i < n * VOCAB; ++i)
        logits[i] = float((uint32_t(i) * 2654435761u) >> 20) / 256.f - 4.f; // tied scores
    for (int i = 0; i < n; ++i) {
        logits[i * VOCAB + 2] = 15.f; // EOS leads unless it is masked
        logits[i * VOCAB + VOCAB - 1 - i] = 12.5f;
    }
    const float limits[] = {0.005f, 1.f, 0.05f, 1e-6f, 0.5f, 1e-30f, 0.3f, 0.005f};
    for (int i = 0; i < n; ++i)
        set(i, limits[i], VOCAB, 1, i == 6 ? 2.f : 0.25f * (i + 1), i % 2);
    for (auto path : {Unranked, Partial, Sorted})
        check(path);
    // Greedy and unfiltered rows keep everything, next to filtered ones.
    set(0, 0.005f, VOCAB, 1, 0);
    if (n > 1)
        set(1, 0);
    for (auto path : {Unranked, Partial, Sorted})
        check(path);
    // Small top-k rows share the partial graph with rows that only use min-p.
    for (int i = 0; i < n; ++i)
        set(i, limits[i], i % 3 ? 1 + 9 * i : VOCAB, i % 3 == 2 ? 0.7 : 1, 1.3f, i % 2);
    for (auto path : {Partial, Sorted})
        check(path);
    for (int i = 0; i < n; ++i)
        set(i, limits[i], i % 2 ? 5000 : VOCAB, 0.2 + 0.1 * i, 0.5f * (i % 4 + 1), i % 2);
    check(Sorted);
    // The draw must report an invalid score anywhere in its row, also far outside the kept
    // tokens, and the other rows must still get a token that min-p keeps.
    std::fill(logits.begin(), logits.end(), -4.f);
    for (int i = 0; i < n; ++i) {
        logits[i * VOCAB + 7] = 12.f;
        set(i, 0.005f);
    }
    CHECK(cudaMemcpy(ws->rows, rows, n * sizeof(FilterRow), cudaMemcpyHostToDevice));
    const auto valid = logits;
    auto tokens = [&](Path path) {
        CHECK(cudaMemcpy(scores, logits.data(), logits.size() * sizeof(float),
                         cudaMemcpyHostToDevice));
        std::vector<int> token(n, 7); // the greedy choice, as argmax leaves it
        CHECK(cudaMemcpy(out, token.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        CHECK(cudaGraphLaunch(graphs[path], cudaStreamPerThread));
        draw_rows<false><<<dim3(blocks, n), 256>>>(scores, ws, scratch, out);
        draw_rows<true><<<dim3(1, n), 256>>>(scores, ws, scratch, out);
        CHECK(cudaMemcpy(token.data(), out, n * sizeof(int), cudaMemcpyDeviceToHost));
        return token;
    };
    for (auto path : {Unranked, Partial, Sorted}) {
        logits = valid;
        assert(tokens(path) == std::vector<int>(n, 7));
        const int bad = n - 1;
        auto expected = std::vector<int>(n, 7);
        expected[bad] = -1;
        for (float score : {NAN, INFINITY, -INFINITY})
            for (int id : {0, 8, VOCAB / 2 + 5, VOCAB - 1}) {
                logits = valid;
                logits[bad * VOCAB + id] = score;
                assert(tokens(path) == expected);
            }
        // Without any valid score the cut stays open.
        logits = valid;
        std::fill_n(logits.data() + bad * VOCAB, VOCAB, -INFINITY);
        assert(tokens(path) == expected);
        Candidate cut;
        CHECK(cudaMemcpy(&cut, ws->cuts + bad, sizeof(cut), cudaMemcpyDeviceToHost));
        assert(cut.score == -INFINITY && cut.id == VOCAB);
    }
    for (auto graph : graphs)
        CHECK(cudaGraphExecDestroy(graph));
}

int main() {
    // Three leaders have probabilities 0.5, 0.3 and 0.2. The last row
    // exercises the whole vocabulary, including ties across tile boundaries.
    constexpr int n = SLOTS;
    Filters *ws;
    float *scores;
    CHECK(cudaMalloc(&ws, bytes));
    CHECK(cudaMalloc(&scores, n * VOCAB * sizeof(float)));
    std::vector<float> logits(n * VOCAB, -200.f);
    for (int i = 0; i < n - 1; ++i) {
        logits[i * VOCAB + 2] = logf(5);
        logits[i * VOCAB + VOCAB - 1] = logf(3);
        logits[i * VOCAB + 5] = logf(2);
    }
    std::fill_n(logits.data() + (n - 1) * VOCAB, VOCAB, 1.f);
    CHECK(cudaMemcpy(scores, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    FilterRow rows[n];
    auto set = [&](int row, int k, double p, float t = 1.f, bool mask = false) {
        rows[row] = {{123, t, 0, k, p}, mask};
    };
    set(0, 2, 1);
    set(1, VOCAB, 0.81);
    set(2, 2, 0.60); // renormalizing after top-k gives 5/8 > 0.60
    set(3, VOCAB, 0.60);
    set(4, VOCAB, 0.60, 0.5f);
    set(5, 1, 1, 1, true);
    set(6, VOCAB, 1);
    set(7, VOCAB, 0.5);
    auto exec = capture(ws, scores, n);
    Candidate cuts[n];
    auto replay = [&] {
        CHECK(cudaMemcpy(ws->rows, rows, sizeof(rows), cudaMemcpyHostToDevice));
        CHECK(cudaGraphLaunch(exec, cudaStreamPerThread));
        CHECK(cudaMemcpy(cuts, ws->cuts, sizeof(cuts), cudaMemcpyDeviceToHost));
    };
    replay();
    int expected[] = {VOCAB - 1, 5, 2, VOCAB - 1, 2, VOCAB - 1, VOCAB, VOCAB / 2 - 1};
    for (int i = 0; i < n; ++i)
        assert(cuts[i].id == expected[i]);
    constexpr int draws = 2048;
    Candidate *scratch;
    int *out;
    CHECK(cudaMalloc(&scratch, draws * blocks * sizeof(Candidate)));
    CHECK(cudaMallocManaged(&out, draws * sizeof(int)));
    std::fill_n(out, draws, 2);
    repeat_draw<false><<<dim3(blocks, draws), 256>>>(scores, ws, scratch, out);
    repeat_draw<true><<<dim3(1, draws), 256>>>(scores, ws, scratch, out);
    CHECK(cudaDeviceSynchronize());
    int hits = std::count(out, out + draws, 2);
    assert(hits + std::count(out, out + draws, VOCAB - 1) == draws);
    assert(fabs(double(hits) / draws - 0.625) < 0.04);
    set(0, VOCAB, 0);
    set(1, 2, 1, 0);
    set(7, 2050, 0.5, 1, true);
    replay();
    assert(cuts[0].id == 2 && cuts[1].id == VOCAB && cuts[7].id == 1025);
    set(7, VOCAB, 0.999999999);
    replay();
    assert(cuts[7].id == VOCAB - 1);
    std::vector<float> after(logits.size());
    CHECK(cudaMemcpy(after.data(), scores, after.size() * sizeof(float), cudaMemcpyDeviceToHost));
    assert(after == logits);

    // Compare every lane of a replay with an independent CPU calculation.
    // Many tied scores, non-aligned K, and varying temperatures stress both scans.
    for (int i = 0; i < n * VOCAB; ++i)
        logits[i] = float((uint32_t(i) * 2654435761u) >> 20) / 512.f - 4.f;
    int limits[n] = {7, 40, 1024, 1025, 8191, 120001, VOCAB - 1, VOCAB};
    for (int i = 0; i < n; ++i)
        set(i, limits[i], 0.41 + 0.08 * i, 0.25f * (i + 1), i % 2);
    CHECK(cudaMemcpy(scores, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    replay();
    for (int i = 0; i < n; ++i) {
        auto opt = rows[i].options;
        const float *values = logits.data() + i * VOCAB;
        std::vector<int> ids(VOCAB);
        std::iota(ids.begin(), ids.end(), 0);
        if (rows[i].mask_eos)
            ids.erase(ids.begin() + 2);
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return values[a] > values[b]; });
        ids.resize(std::min(ids.size(), size_t(opt.top_k)));
        double mass = 0;
        auto weight = [&](int id) { return std::exp(double(values[id]) / opt.temperature); };
        for (int id : ids)
            mass += weight(id);
        double cumulative = 0;
        int last = -1;
        for (int id : ids) {
            last = id;
            cumulative += weight(id);
            if (cumulative >= opt.top_p * mass)
                break;
        }
        assert(cuts[i].id == last && cuts[i].score == values[last]);
    }
    for (int width = 1; width <= n; ++width)
        check_partial(ws, scores, scratch, out, width);
    for (int width : {1, 2, n})
        check_min_p(ws, scores, scratch, out, width);
    std::printf("Filters: %.4f vs 0.625; full/partial top-k, seeded draws, nucleus, mixed rows, "
                "EOS, ties, min-p, errors and replay OK\n",
                double(hits) / draws);
    cudaGraphExecDestroy(exec);
    cudaFree(out);
    cudaFree(scratch);
    cudaFree(scores);
    cudaFree(ws);
}
