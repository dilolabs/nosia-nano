#include "sparse.cuh"
#include "pack_lanes.cuh"
#include <cassert>
#include <cstdio>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
template <typename T> T *allocate(size_t count) {
    T *addr;
    assert(!cudaMallocManaged(&addr, count * sizeof(T)));
    return addr;
}

void check_recurrence(Prompt *p) {
    auto *state = allocate<float>(GDP_SIZE), *mid = allocate<float>(3 * GDP_SIZE);
    auto *final = allocate<float>(GDP_SIZE), *expected = allocate<float>(CHUNK * 1536);
    auto *saved = allocate<float>(3 * GDP_SIZE);
    for (int i = 0; i < CHUNK * 24; ++i) {
        p->coeff[i] = {0.999f, 0.17f, {0.1f, 0.21f, 0.12f}, {0.5f, 0.7f, 0.3f}};
        for (int j = 0; j < 4; ++j)
            for (int a = 0; a < 32; ++a)
                for (int b = 0; b < 4; ++b)
                    p->gdp[i].vectors[j][a].x[b] = BF(((i + j * 7 + a * 3 + b) % 79 - 39) / 128.f);
    }
    for (int i = 0; i < CHUNK * V; ++i)
        p->rows.v[i] = ((i * 13 + i / 47) % 73 - 36) / 64.f;
    for (int i = 0; i < GDP_SIZE; ++i)
        state[i] = final[i] = ((i * 11) % 29 - 14) / 128.f;
    for (int i = 0; i < CHUNK; i += WINDOW) {
        prompt_recurrent<<<dim3(8, 24), 64>>>(p->gdp + i * 24, p->rows.v + i * V,
                                              p->coeff + i * 24, final, expected + i * 1536, WINDOW);
        if (i + WINDOW < CHUNK)
            assert(!cudaMemcpyAsync(mid + i / WINDOW * GDP_SIZE, final, GDP_SIZE * sizeof(float),
                                    cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    }
    assert(!cudaDeviceSynchronize());
    assert(memcmp(mid, final, GDP_SIZE * sizeof(float)));
    GdpStream gdp;
    assert(!gdp.open());
    if constexpr (CHUNK > PAIR_ROWS) {
        for (bool cut : {false, true}) {
            Midpoints<float> points{cut ? saved : nullptr};
            cudaGraph_t graph;
            assert(!cudaStreamBeginCapture(gdp.stream, cudaStreamCaptureModeThreadLocal));
            assert(!gdp.enqueue(p->gdp, p->rows.v, p->coeff, state, p->rows.mixed, PAIR_ROWS,
                                points, true));
            assert(!cudaStreamEndCapture(gdp.stream, &graph));
            size_t nodes = 0;
            assert(!cudaGraphGetNodes(graph, nullptr, &nodes));
            assert(!cudaGraphDestroy(graph));
            assert(nodes == 1);
            assert(!cudaMemset(saved, 255, GDP_SIZE * sizeof(float)));
            assert(!gdp.start(p->gdp, p->rows.v, p->coeff, state, p->rows.mixed, PAIR_ROWS,
                              points, true));
            assert(!gdp.join());
            assert(!cudaDeviceSynchronize());
            assert(!memcmp(expected, p->rows.mixed, PAIR_ROWS * 1536 * sizeof(float)));
            assert(!memcmp(state, mid + GDP_SIZE, GDP_SIZE * sizeof(float)));
            if (cut)
                assert(!memcmp(saved, mid, GDP_SIZE * sizeof(float)));
            for (int i = 0; i < GDP_SIZE; ++i)
                state[i] = ((i * 11) % 29 - 14) / 128.f;
        }
    }
    constexpr int cuts = CHUNK / WINDOW - 1;
    for (int mask = 0; mask < (1 << cuts); ++mask) {
        Midpoints<float> points{};
        for (int j = 0; j < cuts; ++j)
            if (mask & (1 << j))
                points[j] = saved + j * GDP_SIZE;
        if constexpr (CHUNK > PAIR_ROWS) {
            // Ordinary rows split at snapshots. The side stream can also
            // save its own intermediate states in one launch.
            cudaGraph_t graph;
            assert(!cudaStreamBeginCapture(gdp.stream, cudaStreamCaptureModeThreadLocal));
            assert(!prefill_recurrence(p->gdp, p->rows.v, p->coeff, state, p->rows.mixed, CHUNK,
                                       points, gdp.stream));
            assert(!cudaStreamEndCapture(gdp.stream, &graph));
            size_t nodes = 0;
            assert(!cudaGraphGetNodes(graph, nullptr, &nodes));
            assert(!cudaGraphDestroy(graph));
            assert(nodes == size_t(1 + 2 * __builtin_popcount(mask)));
            assert(!cudaStreamBeginCapture(gdp.stream, cudaStreamCaptureModeThreadLocal));
            assert(!gdp.enqueue(p->gdp, p->rows.v, p->coeff, state, p->rows.mixed, CHUNK, points));
            assert(!cudaStreamEndCapture(gdp.stream, &graph));
            assert(!cudaGraphGetNodes(graph, nullptr, &nodes));
            assert(!cudaGraphDestroy(graph));
            assert(nodes == 1);
        }
        for (int i = 0; i < GDP_SIZE; ++i)
            state[i] = ((i * 11) % 29 - 14) / 128.f;
        assert(!cudaMemset(saved, 255, cuts * GDP_SIZE * sizeof(float)));
        assert(!cudaMemset(p->rows.mixed, 255, CHUNK * 1536 * sizeof(float)));
        assert(!gdp.start(p->gdp, p->rows.v, p->coeff, state, p->rows.mixed, CHUNK, points));
        assert(!gdp.join());
        assert(!cudaDeviceSynchronize());
        assert(!memcmp(expected, p->rows.mixed, CHUNK * 1536 * sizeof(float)));
        assert(!memcmp(state, final, GDP_SIZE * sizeof(float)));
        for (int j = 0; j < cuts; ++j) {
            if (points[j])
                assert(!memcmp(points[j], mid + j * GDP_SIZE, GDP_SIZE * sizeof(float)));
            else {
                auto *bytes = reinterpret_cast<unsigned char *>(saved + j * GDP_SIZE);
                assert(std::all_of(bytes, bytes + GDP_SIZE * sizeof(float),
                                   [](unsigned char b) { return b == 255; }));
            }
        }
    }
    // Paired storage needs a pass that uses the wide kernels.
    assert(gdp.enqueue(p->gdp, p->rows.v, p->coeff, state, p->rows.mixed, COLD_ROWS - 1, {}, false,
                       GdpValues::Pairs) == cudaErrorInvalidValue);
    assert(prefill_recurrence(p->gdp, p->rows.v, p->coeff, state, p->rows.mixed, COLD_ROWS - 2, {},
                              cudaStreamPerThread, GdpValues::Pairs) == cudaErrorInvalidValue);
    if constexpr (CHUNK > PAIR_ROWS) {
        // Pack independently of cold_value_pairs. Every input is exactly BF16.
        for (int t = 0; t < CHUNK; t += 2) {
            for (int c = 0; c < V; ++c) {
                BF pair[] = {BF(p->rows.v[t * V + c]), BF(p->rows.v[(t + 1) * V + c])};
                memcpy(p->rows.v + t / 2 * V + c, pair, sizeof(pair));
            }
        }
        for (int n : {PAIR_ROWS, CHUNK}) {
            const float *end = n == CHUNK ? final : mid + GDP_SIZE;
            for (int mask = 0; mask < (1 << (n / WINDOW - 1)); ++mask) {
                Midpoints<float> points{};
                for (int j = 0; j < cuts; ++j)
                    if (mask & (1 << j))
                        points[j] = saved + j * GDP_SIZE;
                for (bool overlap : {false, true}) {
                    for (int i = 0; i < GDP_SIZE; ++i)
                        state[i] = ((i * 11) % 29 - 14) / 128.f;
                    assert(!cudaMemset(saved, 255, cuts * GDP_SIZE * sizeof(float)));
                    assert(!cudaMemset(p->rows.mixed, 255, n * 1536 * sizeof(float)));
                    if (overlap) {
                        assert(!gdp.start(p->gdp, p->rows.v, p->coeff, state, p->rows.mixed, n,
                                          points, n == PAIR_ROWS, GdpValues::Pairs));
                        assert(!gdp.join());
                    } else {
                        assert(!prefill_recurrence(p->gdp, p->rows.v, p->coeff, state,
                                                   p->rows.mixed, n, points, cudaStreamPerThread,
                                                   GdpValues::Pairs));
                    }
                    assert(!cudaDeviceSynchronize());
                    assert(!memcmp(expected, p->rows.mixed, n * 1536 * sizeof(float)));
                    assert(!memcmp(state, end, GDP_SIZE * sizeof(float)));
                    for (int j = 0; j < cuts; ++j) {
                        auto *bytes = reinterpret_cast<unsigned char *>(saved + j * GDP_SIZE);
                        if (points[j])
                            assert(!memcmp(bytes, mid + j * GDP_SIZE, GDP_SIZE * sizeof(float)));
                        else
                            assert(std::all_of(bytes, bytes + GDP_SIZE * sizeof(float),
                                               [](unsigned char b) { return b == 255; }));
                    }
                }
            }
        }
    }
    for (float *x : {state, mid, final, expected, saved})
        assert(!cudaFree(x));

    auto *history = allocate<float>(TAPS);
    int offset = 0;
    for (int width : {Q, K, V}) {
        BF *last = p->result + (WINDOW - 3) * width;
        for (int i = 0; i < 3 * width; ++i)
            last[i] = BF(((offset * 13 + i) % 997 - 498) / 64.f);
        save_taps<<<dim3(width / 256, 3), 256>>>(p->result, history + offset, width);
        assert(!cudaDeviceSynchronize());
        offset += width;
    }
    for (int i = 0; i < 3; ++i) {
        offset = 0;
        for (int width : {Q, K, V}) {
            for (int j = 0; j < width; ++j)
                assert(history[i * CONV + offset + j] ==
                       float(BF(((offset * 13 + i * width + j) % 997 - 498) / 64.f)));
            offset += width;
        }
    }
    assert(!cudaFree(history));
}

void check_attention(Prompt *p) {
    auto *kv = allocate<BF>(CHUNK * 512), *expected = allocate<BF>(CHUNK * 4096);
    auto *ids = allocate<int>((CHUNK - WINDOW) * WINDOW);
    cublasHandle_t handle;
    assert(!cublasCreate(&handle));
    for (int i = 0; i < CHUNK * 4096; ++i)
        p->result[i] = BF(((i * 7 + i / 57) % 601 - 300) / 256.f);
    for (int i = 0; i < CHUNK * 512; ++i)
        kv[i] = BF(((i * 19 + i / 43) % 457 - 228) / 256.f);
    for (int i = 0; i < CHUNK - WINDOW; ++i)
        for (int j = 0; j < WINDOW; ++j)
            ids[i * WINDOW + j] = j + (i + 1) * (j + 1) / WINDOW;
    constexpr size_t half = WINDOW * 4096 * sizeof(BF);
    Gemm g{handle, p, WINDOW};
    g.attend(p->result, kv, p->input);
    assert(!g.status);
    assert(!cudaMemcpy(expected, p->input, half, cudaMemcpyDeviceToDevice));
    for (int i = WINDOW; i < CHUNK; i += WINDOW) {
        assert(!cudaMemcpy(p->result, p->result + i * 4096, half, cudaMemcpyDeviceToDevice));
        fast_attend(g, kv, ids + (i - WINDOW) * WINDOW);
        assert(!cudaMemcpy(expected + i * 4096, p->input, half, cudaMemcpyDeviceToDevice));
    }
    assert(!cudaDeviceSynchronize());
    for (int i = 0; i < WINDOW * 4096; ++i)
        p->result[i] = BF(((i * 7 + i / 57) % 601 - 300) / 256.f);
    for (int mode : {0, 1, 2}) {
        g.n = CHUNK;
        assert(!cudaMemset(p->input, 255, CHUNK / WINDOW * half));
        first_pair_attention(g, kv, ids, mode != 0, mode == 2);
        assert(!g.status && g.n == CHUNK);
        assert(!cudaDeviceSynchronize());
        assert(!memcmp(p->input, expected, CHUNK / WINDOW * half));
    }
    if constexpr (CHUNK > PAIR_ROWS) {
        g.n = PAIR_ROWS;
        g.cold_pair = true;
        assert(!cudaMemset(p->input, 255, 2 * half));
        first_pair_attention(g, kv, ids, true, true);
        assert(!g.status && g.n == PAIR_ROWS);
        assert(!cudaDeviceSynchronize());
        assert(!memcmp(p->input, expected, 2 * half));
    }
    // The dense prefix shares the scale table with all sparse rows. Resumed
    // pairs and profiles with no cold passes still need the complete BF16 input.
    auto *packed = allocate<uint8_t>(fp4_bytes(CHUNK, 4096));
    for (int n : {PAIR_ROWS, CHUNK}) {
        g.n = n;
        size_t bytes = fp4_bytes(n, 4096);
        packing::launch<2, true, false>(expected, packed, n, 4096);
        for (bool pair : {false, true}) {
            if (pair && n != PAIR_ROWS)
                continue;
            g.cold_pair = pair;
            assert(!cudaMemset(p->input, 255, n * 4096 * sizeof(BF)));
            assert(!cudaMemset(p->low, 255, bytes + 256));
            auto low = first_pair_attention(g, kv, ids, true, true, AttentionOutput::Projection);
            assert(!g.status && g.n == n && !cudaDeviceSynchronize());
            if (cold_pass(n, pair)) {
                assert(low.values == p->low && low.scales == p->low + n * 2048);
                assert(!memcmp(low.values, packed, bytes));
                assert(!memcmp(p->input, expected, half));
                assert(std::all_of(p->low + bytes, p->low + bytes + 256,
                                   [](uint8_t b) { return b == 255; }));
            } else {
                assert(!low.values && !low.scales);
                assert(!memcmp(p->input, expected, n * 4096 * sizeof(BF)));
            }
        }
    }
    assert(!cudaFree(packed));
    assert(!cublasDestroy(handle));
    assert(!cudaFree(kv));
    assert(!cudaFree(ids));
    assert(!cudaFree(expected));
}
} // namespace

int main() {
    // Keep dense cuBLAS destinations at their original offsets modulo 256.
    static_assert(offsetof(Prompt, scores) % 256 == 136);
    static_assert(offsetof(Prompt, probabilities) % 256 == 136);
    static_assert(offsetof(Prompt, coeff) % 256 == 132);
    static_assert(offsetof(Prompt, gdp) % 256 == (CHUNK > PAIR_ROWS ? 0 : 136));
    static_assert(CHUNK == PAIR_ROWS ||
                  offsetof(Prompt, gdp) + sizeof(Prompt::gdp) == offsetof(Prompt, low));
    static_assert(!cold_pass(COLD_ROWS - 1));
    static_assert(cold_pass(COLD_ROWS) == (CONTEXT == 270336));
    static_assert(cold_pass(WINDOW) == (CONTEXT == 270336));
    static_assert(cold_pass(PAIR_ROWS - 1) == (CONTEXT == 270336));
    static_assert(cold_pass(PAIR_ROWS, true) == (CONTEXT == 270336));
    static_assert(cold_pass(CHUNK, false) == (CONTEXT == 270336));
    static_assert(CHUNK == (CONTEXT == 270336 ? 4 : 2) * WINDOW);
    static_assert(valid_prefill_end(0, 8192, 4096, false));
    static_assert(!valid_prefill_end(0, 8192, 8192, false, false));
    static_assert(!valid_prefill_end(4096, 12288, 12288, false, false));
    static_assert(valid_prefill_end(4096, 12288, 12288, false) == (CHUNK == 8192));
    static_assert(!valid_prefill_end(4096, 12288, 12288, true));
    static_assert(!valid_prefill_end(4096, 12287, 12288, false));
    static_assert(!valid_prefill_end(0, 10240, 8192, false));
    static_assert(valid_prefill_end(0, CHUNK, CHUNK, false));
    static_assert(valid_prefill_end(0, CHUNK, WINDOW, false));
    static_assert(!valid_prefill_end(0, CHUNK, CHUNK, true));
    static_assert(!valid_prefill_end(0, CHUNK - 1, CHUNK, false));
    // The last pass may end with a partial window, but only from a boundary.
    static_assert(valid_prefill_end(0, CHUNK - 1, CHUNK - 1, false) == (CHUNK == 8192));
    static_assert(valid_prefill_end(WINDOW, 3 * WINDOW - 5, 3 * WINDOW - 5, false) == (CHUNK == 8192));
    static_assert(!valid_prefill_end(WINDOW, 3 * WINDOW - 5, 3 * WINDOW - 5, false, false));
    static_assert(!valid_prefill_end(WINDOW, 3 * WINDOW - 5, 3 * WINDOW - 5, true));
    static_assert(!valid_prefill_end(WINDOW + 1, 3 * WINDOW - 5, 3 * WINDOW - 5, false));
    static_assert(!valid_prefill_end(WINDOW, 4 * WINDOW, 3 * WINDOW - 5, false));
    static_assert(!valid_prefill_end(0, 3 * WINDOW, CHUNK, false));
    static_assert(valid_prefill_end(WINDOW, 4 * WINDOW, 4 * WINDOW, false) == (CHUNK == 8192));
    static_assert(valid_prefill_end(0, CHUNK + 1, CHUNK, false));
    // A resumed partial window joins the last windows of a sparse prefix.
    static_assert(prefill_lead(PAIR_ROWS + 5, WINDOW) == WINDOW - 5);
    static_assert(prefill_lead(PAIR_ROWS + 5, WINDOW - 5) == 0);
    static_assert(prefill_lead(PAIR_ROWS, WINDOW) == 0);
    static_assert(window_edge(0, 1) == PAIR_ROWS && window_edge(100, 1) == WINDOW + 100);
    constexpr int resumed = PAIR_ROWS + 5, wide = CHUNK == 8192;
    static_assert(valid_prefill_end(resumed, 7000, 7000, false) == wide);
    static_assert(valid_prefill_end(resumed, 6 * WINDOW, 6 * WINDOW, false) == wide);
    static_assert(!valid_prefill_end(resumed, 6 * WINDOW + 1, 6 * WINDOW + 1, false));
    static_assert(!valid_prefill_end(resumed, 7001, 7000, false));
    static_assert(!valid_prefill_end(resumed, 7000, 7000, true));
    static_assert(!valid_prefill_end(resumed, 7000, 7000, false, false));
    static_assert(!valid_prefill_end(PAIR_ROWS - 5, 7000, 7000, false));
    static_assert(!valid_prefill_end(3 * WINDOW - 7, 7000, 7000, false));
    static_assert(valid_prefill_end(0, 8 * CHUNK, CHUNK, false));
    auto *p = allocate<Prompt>(1);
    check_recurrence(p);
    check_attention(p);
    assert(!cudaFree(p));
    printf("Joined prefill: both attention paths, %d rows, intermediate states, output and "
           "convolution history exact\n", CHUNK);
}
