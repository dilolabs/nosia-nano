#include "long.cuh"
#include "select.cuh"
#include "test_kv_nvfp4.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace {
static_assert(SELECT_BYTES <= (size_t(1536) << 20));
static_assert(dsa::decode_limit(WINDOW) == WINDOW);
static_assert(dsa::decode_limit(WINDOW + 1) == 16384);
static_assert(dsa::decode_limit(16384) == 16384);
static_assert(dsa::decode_limit(16385) == CONTEXT);

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template <class T> T *allocate(size_t count) {
    T *p;
    check(cudaMalloc(&p, sizeof(T) * count));
    return p;
}

struct Test {
    std::vector<BF> query = std::vector<BF>(WINDOW * 4 * 128);
    std::vector<BF> keys = std::vector<BF>(CONTEXT * 128);
    std::vector<BF> weights = std::vector<BF>(WINDOW * 4);
    std::vector<int> result = std::vector<int>(WINDOW * WINDOW);
    BF *q = allocate<BF>(query.size()), *k = allocate<BF>(keys.size());
    BF *w = allocate<BF>(weights.size());
    int *out = allocate<int>(result.size()), *pos = allocate<int>(1);
    void *scratch = allocate<char>(SELECT_BYTES);

    ~Test() {
        for (void *p : std::initializer_list<void *>{q, k, w, out, pos, scratch})
            check(cudaFree(p));
    }

    void upload(int rows, int length) {
        check(cudaMemcpy(q, query.data(), rows * 512 * sizeof(BF), cudaMemcpyHostToDevice));
        check(cudaMemcpy(k, keys.data(), length * 128 * sizeof(BF), cudaMemcpyHostToDevice));
        check(cudaMemcpy(w, weights.data(), rows * 4 * sizeof(BF), cudaMemcpyHostToDevice));
    }

    // Independent scalar oracle. The random E4M3 samples are dyadic with small
    // numerators, so even different FP32 reduction orders give exact sums.
    void compare(int row, int length, bool check_scores, int key_offset = 0) {
        std::vector<float> scores(length);
        std::vector<int> ids(length);
        std::iota(ids.begin(), ids.end(), 0);
        for (int j = 0; j < length; j++) {
            float s = 0;
            for (int h = 0; h < 4; h++) {
                int head = row * 4 + h;
                float dot = 0;
                for (int d = 0; d < 128; d++)
                    dot = fmaf(float(query[head * 128 + d]),
                               float(keys[(key_offset + j) * 128 + d]), dot);
                s = fmaf(float(weights[head]), std::max(dot, 0.f), s);
            }
            scores[j] = s;
        }
        // Small, unpruned batches still have all their ordered FP32 scores
        // in scratch. Check the actual score as well as the final selection.
        if (check_scores) {
            std::vector<unsigned> encoded(length);
            auto *ws = static_cast<dsa::Workspace *>(scratch);
            check(cudaMemcpy(encoded.data(), ws->scores[row], length * sizeof(unsigned),
                             cudaMemcpyDeviceToHost));
            for (int j = 0; j < length; j++) {
                unsigned x = encoded[j];
                unsigned bits = (x >> 31) ? x ^ 0x80000000u : ~x;
                float got;
                memcpy(&got, &bits, sizeof(got));
                if (got != scores[j]) {
                    fprintf(stderr, "length %d row %d key %d: score %a, expected %a\n", length, row,
                            j, got, scores[j]);
                    std::exit(1);
                }
            }
        }
        std::nth_element(ids.begin(), ids.begin() + WINDOW, ids.end(), [&](int a, int b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
        std::sort(ids.begin(), ids.begin() + WINDOW);
        for (int i = 0; i < WINDOW; i++) {
            int got = result[row * WINDOW + i];
            if (got != ids[i]) {
                fprintf(stderr, "length %d row %d index %d: got %d, expected %d\n", length, row, i,
                        got, ids[i]);
                std::exit(1);
            }
        }
    }

    void verify(int n, int start) {
        check(cudaGetLastError());
        check(cudaMemcpy(result.data(), out, n * WINDOW * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; i++) {
            int length = start + i + 1;
            int *r = result.data() + i * WINDOW;
            for (int j = 0; j < WINDOW; j++) {
                bool valid = r[j] >= 0 && r[j] < length && (!j || r[j] > r[j - 1]);
                if (length <= WINDOW ? r[j] != -1 : !valid) {
                    fprintf(stderr, "invalid index at length %d row %d col %d: %d\n", length, i, j,
                            r[j]);
                    std::exit(1);
                }
            }
            // Check every short row and sample both ends of each large batch.
            if (length > WINDOW && (n <= 33 || i == n - 1 || i % 512 == 0 || i % 512 == 511))
                compare(i, length, n <= 4 || (n <= 33 && start < dsa::prune_start));
        }
    }

    void heterogeneous(bool compact) {
        Lane rows[SLOTS]{};
        Lane *lanes = allocate<Lane>(SLOTS);
        int lengths[] = {200, 4098, 2016, 2048, 2050, 2049, compact ? 16384 : 30234, 8027};
        for (int i = 0; i < SLOTS; i++) {
            rows[i].position = lengths[i] - 1;
            rows[i].capacity = 32768;
            rows[i].keys = k + i * 128;
        }
        check(cudaMemcpy(lanes, rows, sizeof(rows), cudaMemcpyHostToDevice));
        check(cudaMemset(out, 0xff, SLOTS * WINDOW * sizeof(int)));
        select_dsa(q, k, w, out, scratch, SLOTS, 0, nullptr, lanes, 1, false, false,
                   dsa::decode_limit(lengths[6]));
        check(cudaMemcpy(result.data(), out, SLOTS * WINDOW * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < SLOTS; ++i) {
            if (lengths[i] > WINDOW)
                compare(i, lengths[i], true, rows[i].capacity + i);
            else
                for (int j = 0; j < WINDOW; ++j)
                    if (result[i * WINDOW + j] != -1)
                        std::exit(1);
        }
        check(cudaFree(lanes));
    }

    void prefill(int n, int start) {
        check(cudaMemset(out, 0xff, n * WINDOW * sizeof(int)));
        select_dsa(q, k, w, out, scratch, n, start, nullptr);
        verify(n, start);
        std::vector<int> control(result.begin(), result.begin() + n * WINDOW);
        check(cudaMemset(out, 0xff, n * WINDOW * sizeof(int)));
        select_dsa(q, k, w, out, scratch, n, start, nullptr, nullptr, 0, true);
        check(cudaGetLastError());
        check(cudaMemcpy(result.data(), out, n * WINDOW * sizeof(int), cudaMemcpyDeviceToHost));
        if (!std::equal(control.begin(), control.end(), result.begin())) {
            fprintf(stderr, "DSA cached threshold mismatch n=%d start=%d\n", n, start);
            std::exit(1);
        }
    }

    cudaGraphExec_t capture(int n, int limit = CONTEXT) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        select_dsa(q, k, w, out, scratch, n, 0, pos, nullptr, 0, false, false, limit);
        check(cudaStreamEndCapture(cudaStreamPerThread, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        check(cudaGraphDestroy(graph));
        return exec;
    }

    void decode(int n, std::initializer_list<int> starts) {
        auto exec = capture(n);
        auto compact = capture(n, dsa::decode_limit(WINDOW + 1));
        for (int start : starts) {
            check(cudaMemcpy(pos, &start, sizeof(int), cudaMemcpyHostToDevice));
            check(cudaMemset(out, 0xff, n * WINDOW * sizeof(int)));
            check(cudaGraphLaunch(exec, cudaStreamPerThread));
            verify(n, start);
            if (start + n <= 16384) {
                check(cudaMemset(out, 0xff, n * WINDOW * sizeof(int)));
                check(cudaMemset(scratch, 0xff, n * CONTEXT * sizeof(unsigned)));
                check(cudaGraphLaunch(compact, cudaStreamPerThread));
                verify(n, start);
            }
        }
        check(cudaGraphExecDestroy(compact));
        check(cudaGraphExecDestroy(exec));
    }

    void edges() {
        // Strictly negative scores and ties at the cutoff; later keys win.
        for (int i = 0; i < 17; i++) {
            query[i * 512] = BF(1.f);
            weights[i * 4] = BF(-1.f);
        }
        for (int j = 0; j < 8209; j++)
            keys[j * 128] = BF(float(16 - j % 16));
        upload(17, 8209);
        prefill(17, 8192);
        decode(4, {0, 2045, 2048, 2059, 8205});

        // Only the last mantissa bits distinguish the two groups.
        for (int i = 0; i < 17; i++) {
            query[i * 512 + 129] = BF(1.f);
            weights[i * 4] = BF(1.f);
            weights[i * 4 + 1] = BF(0x1p-23f);
        }
        for (int j = 0; j < 8209; j++) {
            keys[j * 128] = BF(1.f);
            keys[j * 128 + 1] = BF(float(j & 1));
        }
        upload(17, 8209);
        prefill(17, 8192);
        decode(2, {8192});
        std::fill(weights.begin(), weights.end(), BF(-0.f));
        upload(17, 8209);
        prefill(17, 8192);
        decode(3, {2046, 8192});

        // Force an unrepresentative sample, a local buffer overflow, all
        // ties, and exactly WINDOW or WINDOW+1 survivors on adjacent rows.
        constexpr int start = 32768, n = 6;
        std::fill_n(query.data(), n * 512, BF(0.f));
        for (int i = 0; i < n; i++) {
            query[i * 512 + i] = BF(1.f);
            weights[i * 4] = BF(1.f);
        }
        for (int j = 0; j < start + n; j++) {
            BF *key = keys.data() + j * 128;
            key[0] = BF(j < 220 ? 4.f : float(j % 3));
            key[1] = BF(j < 1500 || j >= start - 1500 ? 2.f : 0.f);
            key[2] = BF(0.f);
            key[3] = BF(j % 4096 < 256 && j < start ? 2.f : 0.f);
            key[4] = BF(j % 4096 < 256 && j <= start ? 2.f : 0.f);
            key[5] = BF(j % 8 == 0 ? 1.f : 0.f);
        }
        upload(n, start + n);
        prefill(n, start);
    }

    void randomize() {
        std::mt19937 rng(123);
        for (auto *v : {&query, &keys})
            for (BF &x : *v)
                x = BF(float(int(rng() % 31) - 15) / 8);
        for (BF &x : weights)
            x = BF(float(int(rng() % 241) - 120) / 64);
        upload(WINDOW, CONTEXT);
    }

    void time(int n, int start, int limit = CONTEXT) {
        cudaEvent_t begin, end;
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
        check(cudaMemcpy(pos, &start, sizeof(int), cudaMemcpyHostToDevice));
        auto exec = n <= 8 ? capture(n, limit) : nullptr;
        auto run = [&] {
            if (exec)
                check(cudaGraphLaunch(exec, cudaStreamPerThread));
            else
                select_dsa(q, k, w, out, scratch, n, start, nullptr);
        };
        int reps = exec ? 50 : 4;
        run();
        check(cudaEventRecord(begin));
        for (int i = 0; i < reps; i++)
            run();
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, begin, end));
        printf("%s n=%d start=%d limit=%d: %.4f ms (%d runs)\n", exec ? "decode" : "prefill",
               n, start, limit, ms / reps, reps);
        check(cudaEventDestroy(begin));
        check(cudaEventDestroy(end));
        if (exec)
            check(cudaGraphExecDestroy(exec));
    }
};

void test_nvfp4(Test &t) {
    constexpr int max_rows = 70000;
    auto *src = allocate<BF>(size_t(max_rows) * 128);
    auto *nv = allocate<uint8_t>(size_t(max_rows) * ::nvfp4::KEY_STRIDE);
    auto *oracle = allocate<BF>(size_t(max_rows) * 128);
    auto *out_ref = allocate<int>(17 * WINDOW);
    auto *out_nv = allocate<int>(17 * WINDOW);
    std::vector<BF> host(size_t(max_rows) * 128);
    std::mt19937 rng(77);
    for (int row = 0; row < max_rows; row++) {
        // Repeat some rows to exercise ties after quantization.
        int source = row % 37 == 0 && row > 0 ? row - 1 : row;
        std::mt19937 row_rng(1000 + source);
        for (int d = 0; d < 128; d++)
            host[size_t(row) * 128 + d] =
                BF(float(int(row_rng() % 31) - 15) / 8 * (d % 5 == 0 ? 1.f : 0.5f));
    }
    check(cudaMemcpy(src, host.data(), host.size() * sizeof(BF), cudaMemcpyHostToDevice));
    write_index_nvfp4(src, nv, max_rows, 0, nullptr, nullptr, 0);
    dequantize_index_rows_nvfp4(nv, oracle, max_rows);
    for (int row = 0; row < 17; row++) {
        for (int d = 0; d < 512; d++)
            t.query[row * 512 + d] = BF(float(int(rng() % 31) - 15) / 8);
        for (int h = 0; h < 4; h++)
            t.weights[row * 4 + h] = BF(float(int(rng() % 241) - 120) / 64);
    }
    check(cudaMemcpy(t.q, t.query.data(), 17 * 512 * sizeof(BF), cudaMemcpyHostToDevice));
    check(cudaMemcpy(t.w, t.weights.data(), 17 * 4 * sizeof(BF), cudaMemcpyHostToDevice));
    auto run_pair = [&](int n, int start, const int *position, const Lane *lanes, int layer,
                        bool check_scores) {
        check(cudaMemset(out_ref, 0xff, n * WINDOW * sizeof(int)));
        check(cudaMemset(out_nv, 0xff, n * WINDOW * sizeof(int)));
        select_dsa(t.q, oracle, t.w, out_ref, t.scratch, n, start, position, lanes, layer, false,
                   false);
        std::vector<unsigned> legacy_scores;
        if (check_scores && n <= 8) {
            legacy_scores.resize(n * (start + n));
            auto *ws = static_cast<dsa::Workspace *>(t.scratch);
            for (int row = 0; row < n; row++)
                check(cudaMemcpy(legacy_scores.data() + row * (start + n), ws->scores[row],
                                 (start + n) * sizeof(unsigned), cudaMemcpyDeviceToHost));
        }
        check(cudaGetLastError());
        select_dsa(t.q, nv, t.w, out_nv, t.scratch, n, start, position, lanes, layer, false,
                   true);
        check(cudaGetLastError());
        std::vector<int> a(n * WINDOW), b(n * WINDOW);
        check(cudaMemcpy(a.data(), out_ref, n * WINDOW * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), out_nv, n * WINDOW * sizeof(int), cudaMemcpyDeviceToHost));
        assert(a == b);
        if (check_scores && n <= 8) {
            auto *ws = static_cast<dsa::Workspace *>(t.scratch);
            std::vector<unsigned> got(n * (start + n));
            for (int row = 0; row < n; row++)
                check(cudaMemcpy(got.data() + row * (start + n), ws->scores[row],
                                 (start + n) * sizeof(unsigned), cudaMemcpyDeviceToHost));
            assert(got == legacy_scores);
        }
    };
    for (int start : {0, 17, WINDOW - 1, WINDOW, 4096, 8192, 32768, 33000, max_rows - 1}) {
        if (start >= max_rows)
            continue;
        check(cudaMemcpy(t.pos, &start, sizeof(int), cudaMemcpyHostToDevice));
        run_pair(1, 0, t.pos, nullptr, 0, start > WINDOW && start < 30000);
    }
    for (int start : {0, WINDOW, 4096, 8192, 32768}) {
        if (start + 17 > max_rows)
            continue;
        run_pair(17, start, nullptr, nullptr, 0, start < dsa::prune_start + 1);
    }
    {
        Lane rows[SLOTS]{};
        Lane *lanes = allocate<Lane>(SLOTS);
        int lengths[] = {200, 4098, 2016, 2048, 2050, 2049, 30234, 8027};
        for (int i = 0; i < SLOTS; i++) {
            rows[i].position = lengths[i] - 1;
            rows[i].capacity = 32768;
            rows[i].keys = reinterpret_cast<BF *>(nv + size_t(i) * ::nvfp4::KEY_STRIDE);
            rows[i].nvfp4 = 1;
        }
        check(cudaMemcpy(lanes, rows, sizeof(rows), cudaMemcpyHostToDevice));
        Lane oracle_rows[SLOTS]{};
        Lane *oracle_lanes = allocate<Lane>(SLOTS);
        for (int i = 0; i < SLOTS; i++) {
            oracle_rows[i].position = lengths[i] - 1;
            oracle_rows[i].capacity = 32768;
            oracle_rows[i].keys = oracle + size_t(i) * 128;
        }
        check(cudaMemcpy(oracle_lanes, oracle_rows, sizeof(oracle_rows),
                         cudaMemcpyHostToDevice));
        check(cudaMemset(out_ref, 0xff, SLOTS * WINDOW * sizeof(int)));
        check(cudaMemset(out_nv, 0xff, SLOTS * WINDOW * sizeof(int)));
        select_dsa(t.q, oracle, t.w, out_ref, t.scratch, SLOTS, 0, nullptr, oracle_lanes, 1, false,
                   false);
        check(cudaGetLastError());
        select_dsa(t.q, nv, t.w, out_nv, t.scratch, SLOTS, 0, nullptr, lanes, 1, false, true);
        check(cudaGetLastError());
        std::vector<int> a(SLOTS * WINDOW), b(SLOTS * WINDOW);
        check(cudaMemcpy(a.data(), out_ref, SLOTS * WINDOW * sizeof(int),
                         cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), out_nv, SLOTS * WINDOW * sizeof(int),
                         cudaMemcpyDeviceToHost));
        assert(a == b);
        check(cudaFree(oracle_lanes));
        check(cudaFree(lanes));
    }
    {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        select_dsa(t.q, nv, t.w, out_nv, t.scratch, 1, 0, t.pos, nullptr, 0, false, true);
        check(cudaStreamEndCapture(cudaStreamPerThread, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        check(cudaGraphDestroy(graph));
        for (int s : {33000, 32768, 33123}) {
            check(cudaMemcpy(t.pos, &s, sizeof(int), cudaMemcpyHostToDevice));
            check(cudaMemset(out_ref, 0xff, WINDOW * sizeof(int)));
            check(cudaMemset(out_nv, 0xff, WINDOW * sizeof(int)));
            select_dsa(t.q, oracle, t.w, out_ref, t.scratch, 1, 0, t.pos, nullptr, 0, false,
                       false);
            check(cudaGraphLaunch(exec, cudaStreamPerThread));
            check(cudaStreamSynchronize(cudaStreamPerThread));
            std::vector<int> a(WINDOW), b(WINDOW);
            check(cudaMemcpy(a.data(), out_ref, WINDOW * sizeof(int),
                             cudaMemcpyDeviceToHost));
            check(cudaMemcpy(b.data(), out_nv, WINDOW * sizeof(int),
                             cudaMemcpyDeviceToHost));
            assert(a == b);
        }
        check(cudaGraphExecDestroy(exec));
    }
    for (void *p : std::initializer_list<void *>{out_nv, out_ref, oracle, nv, src})
        check(cudaFree(p));
}
} // namespace

int main(int argc, char **argv) {
    bool bench_only = argc == 2 && !std::strcmp(argv[1], "--bench");
    bool test_only = argc == 2 && !std::strcmp(argv[1], "--test");
    if (argc != 1 && !bench_only && !test_only) {
        fprintf(stderr, "usage: %s [--test|--bench]\n", argv[0]);
        return 2;
    }
    Test t;
    if (!bench_only)
        t.edges();
    t.randomize();
    if (!bench_only) {
        t.prefill(WINDOW, 0);
        t.prefill(1, 2048);
        t.prefill(33, 4096);
        t.prefill(513, 8192);
        for (int end : {2048, 4096, 8192, 16384, 32768}) {
            t.prefill(9, end - 9);
            t.prefill(17, end - 8);
            t.prefill(529, end - 512);
        }
        puts("DSA prefill: exact at threshold boundaries and fallback");
        for (int n = 1; n <= 8; n++)
            t.decode(n, {2044, 2047, 2048, 8193, 4095, 16384 - n, 16385 - n});
        t.decode(8, {CONTEXT - 8, 2048});
        t.heterogeneous(false);
        t.heterogeneous(true);
        t.prefill(WINDOW, CONTEXT - WINDOW);
        printf("CPU/GPU selection and graph replay passed (scratch %zu bytes)\n", SELECT_BYTES);
        test_nvfp4(t);
        puts("DSA NVFP4: dequantized oracle scores, selection, lanes, thresholds and graph replay "
             "exact");
        if (test_only)
            return 0;
    }
    for (int start : {2048, 4096, 8192, 16376})
        for (int n : {1, 2, 4, 6, 8})
            for (int limit : {CONTEXT, 16384, 16384, CONTEXT})
                t.time(n, start, limit);
    for (int start : {8192, 262144}) {
        t.time(WINDOW, start);
        for (int n = 1; n <= 4; n++)
            t.time(n, start);
    }
}
