// Standalone MTP history comparison. The same captured graph sees all positions.
#include "mtp.cuh"
#include "suffix.cuh"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
constexpr int words = COMMON + GATHER;
using Scores = std::array<float, words>;
struct Inputs {
    DraftList history;
    Scores scores;
    uint32_t token;
    int position;
};

struct Test {
    Inputs *dev = nullptr, *cpu = new Inputs{}, *got = new Inputs{};
    int *scratch = nullptr;
    cudaGraphExec_t graphs[2]{};
    int cases = 0;
    Test() {
        static_assert(suffix::blocks <= 256);
        assert(!cudaMalloc(&dev, sizeof(Inputs)));
        assert(!cudaMalloc(&scratch, suffix::blocks * sizeof(int)));
        for (int version = 0; version < 2; ++version) {
            cudaGraph_t graph;
            assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            auto *score = reinterpret_cast<float *>(&dev->scores);
            if (version)
                suffix::apply(score, &dev->history, &dev->token, &dev->position, scratch);
            else
                suffix_bonus<<<1, 256>>>(score, &dev->history, &dev->token, &dev->position);
            assert(!cudaGetLastError());
            assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
            assert(!cudaGraphInstantiate(&graphs[version], graph, 0));
            assert(!cudaGraphDestroy(graph));
        }
    }

    ~Test() {
        for (auto graph : graphs)
            assert(!cudaGraphExecDestroy(graph));
        assert(!cudaFree(scratch));
        assert(!cudaFree(dev));
        delete got;
        delete cpu;
    }

    void prepare(int pos, int shape) {
        assert(pos >= 1 && pos < CONTEXT);
        cpu->position = pos - 1;
        cpu->token = 17;
        auto &h = cpu->history;
        h.ids[0] = COMMON + 1;
        h.ids[GATHER - 1] = COMMON + 1;
        // Include stale data after the position. It must not influence the search.
        std::fill_n(h.prefix, CONTEXT, 17u);
        for (int i = 0; i < words; ++i)
            cpu->scores[i] = float(i % 151 - 73) / 57.f;
        for (int j = 0; j < pos; ++j) {
            uint32_t a = uint32_t(j) * 0x9e3779b9u;
            h.prefix[j] = shape == 0 ? 9 : shape == 1 ? 17 : (a ^ (a >> 13)) % 113;
        }
        h.prefix[pos] = VOCAB - 1;
        if (shape >= 3 && pos >= 32) {
            // Same six-token suffix at two earlier positions; the later match
            // crosses a thread or block boundary for the longer test inputs.
            int j = pos / 2;
            for (int t = 0; t < 6; ++t)
                h.prefix[t] = h.prefix[j - 5 + t] = h.prefix[pos - 5 + t] = 12 + t;
            h.prefix[6] = 7;
            h.prefix[j + 1] = shape == 3 ? COMMON + 1 : shape == 4 ? COMMON + 2 : 11;
            if (shape == 5)
                h.prefix[j - 5] = 4;
        }
    }

    void verify(int pos, int shape) {
        prepare(pos, shape);
        for (int v = 0; v < 2; ++v) {
            assert(!cudaMemcpy(dev, cpu, sizeof(Inputs), cudaMemcpyHostToDevice));
            assert(!cudaGraphLaunch(graphs[v], cudaStreamPerThread));
            assert(!cudaMemcpy(got, dev, sizeof(Inputs), cudaMemcpyDeviceToHost));
            auto *p = cpu->history.prefix;
            uint32_t previous = p[pos];
            p[pos] = cpu->token;
            int length = 0, end = -1;
            for (int j = 0; j < pos; ++j) {
                int n = 0;
                while (n <= j && n < 6 && p[j - n] == p[pos - n])
                    ++n;
                if (n > 0 && n >= length)
                    length = n, end = j;
            }
            auto expected = cpu->scores;
            if (length) {
                uint32_t next = p[end + 1];
                for (int i = 0; i < words; ++i) {
                    if ((next < COMMON && uint32_t(i) == next) ||
                        (next >= COMMON && i >= COMMON && cpu->history.ids[i - COMMON] == next))
                        expected[i] += 0.6f * length;
                }
            }
            assert(!memcmp(expected.data(), got->scores.data(), sizeof(Scores)));
            assert(!memcmp(&cpu->history, &got->history, sizeof(DraftList)));
            assert(got->position == pos - 1 && got->token == cpu->token);
            p[pos] = previous;
        }
        ++cases;
    }

    void bench(int pos, int shape) {
        prepare(pos, shape);
        cudaEvent_t begin, end;
        assert(!cudaEventCreate(&begin));
        assert(!cudaEventCreate(&end));
        constexpr int rounds = 32;
        for (int run = -1; run < 9; ++run) {
            for (int i = 0; i < 2; ++i) {
                int v = (i + run + 1) % 2;
                assert(!cudaMemcpy(dev, cpu, sizeof(Inputs), cudaMemcpyHostToDevice));
                assert(!cudaEventRecord(begin, cudaStreamPerThread));
                for (int n = 0; n < rounds; ++n)
                    assert(!cudaGraphLaunch(graphs[v], cudaStreamPerThread));
                assert(!cudaEventRecord(end, cudaStreamPerThread));
                assert(!cudaEventSynchronize(end));
                float ms;
                assert(!cudaEventElapsedTime(&ms, begin, end));
                if (run >= 0)
                    printf("pos=%d shape=%d run=%d parallel=%d us=%.4f\n", pos, shape, run, v,
                           ms * 1000 / rounds);
            }
        }
        assert(!cudaEventDestroy(begin));
        assert(!cudaEventDestroy(end));
    }
};
} // namespace

// Copy drafts against a host search: latest longest repeat, at least `shortest` tokens,
// agreeing with the first draft, never reading past the input at pos.
int check_copies() {
    DraftList *list;
    int *index, *winners, cases = 0;
    uint32_t *ids;
    assert(!cudaMalloc(&list, sizeof(DraftList)) && !cudaMalloc(&index, sizeof(int)));
    assert(!cudaMalloc(&winners, suffix::blocks * sizeof(int)) && !cudaMalloc(&ids, 9 * 4));
    std::vector<uint32_t> p(CONTEXT);
    for (int pos : {1, 11, 12, 13, 40, 300, 5000, 40000, CONTEXT - 9})
        for (int period : {1, 3, 11, 12, 29, 257, 4096})
            for (int broken : {0, 5, 11, 12, 13, 30})
                for (bool agree : {true, false}) {
                    for (int i = 0; i <= pos; i++)
                        p[i] = 100 + i % period;
                    if (broken && pos >= broken)
                        p[pos - broken] = 7; // limits every match ending at pos
                    int best = 0, from = 0;
                    for (int j = 0; j < pos; j++) {
                        int n = 0;
                        while (n < copy_draft::longest && n <= j && p[j - n] == p[pos - n])
                            n++;
                        if (n && n >= best)
                            best = n, from = j + 1;
                    }
                    uint32_t host[9], got[9];
                    std::fill_n(host, 9, 999u);
                    host[0] = p[pos];
                    host[1] = agree ? p[from] : 5;
                    int position = pos - 1, copied = 0, result;
                    assert(!cudaMemcpy(list->prefix, p.data(), (pos + 1) * 4, cudaMemcpyHostToDevice));
                    assert(!cudaMemcpy(index, &position, 4, cudaMemcpyHostToDevice));
                    assert(!cudaMemcpy(ids, host, sizeof(host), cudaMemcpyHostToDevice));
                    if (best >= copy_draft::shortest && agree)
                        for (; copied + 1 < 7 && from + copied + 1 <= pos; copied++)
                            host[copied + 2] = p[from + copied + 1];
                    copy_draft::matches<<<suffix::blocks, 256>>>(list, index, winners);
                    copy_draft::fill<<<1, suffix::blocks>>>(list, index, winners, ids, 7);
                    assert(!cudaMemcpy(&result, &list->copied, 4, cudaMemcpyDeviceToHost));
                    assert(!cudaMemcpy(got, ids, sizeof(got), cudaMemcpyDeviceToHost));
                    assert(result == copied && !memcmp(host, got, sizeof(got)));
                    cases += copied > 0;
                }
    cudaFree(list), cudaFree(index), cudaFree(winners), cudaFree(ids);
    return cases;
}

int main() {
    int copies = check_copies();
    assert(copies > 100);
    // tests/suffix.py expects only samples and the final line from a benchmark.
    if (!std::getenv("NANO_BENCH_SUFFIX"))
        printf("Copy drafts match the host search; %d cases copied\n", copies);
    Test t;
    for (int pos : {1,     2,     5,     6,           7,          31,          32,
                    127,   255,   256,   257,         WINDOW - 1, WINDOW,      WINDOW + 1,
                    32767, 32768, 32769, CONTEXT - 1, 83,         CONTEXT - 2, 17})
        for (int shape = 0; shape < 6; ++shape)
            t.verify(pos, shape);
    if (std::getenv("NANO_BENCH_SUFFIX"))
        for (int pos : {128, 4096, 32768, 262144, CONTEXT - 1})
            for (int shape : {1, 2})
                t.bench(pos, shape);
    printf("MTP suffix: %d cases exact at context %d; scores, history, rollback and replay OK\n",
           t.cases, CONTEXT);
}
