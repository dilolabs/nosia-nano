#include "sparse.cuh"
#include "pack_lanes.cuh"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
template <class T> T *allocate(size_t count) {
    T *ptr;
    assert(!cudaMalloc(&ptr, count * sizeof(T)));
    return ptr;
}

__global__ void values(BF *x, unsigned seed) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    unsigned u = seed + i * 0x9e3779b9u;
    u ^= u >> 17;
    u *= 31727;
    x[i] = BF(ldexpf(float(int(u % 4095) - 2039), int(u >> 29) - 14));
}

// Each query sees a sorted subset of the keys up to its own position.
// The second distribution gives all queries a common prefix and recent tail.
__global__ void select_keys(int *ids, int start, int phase) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int j = i % WINDOW, row = i / WINDOW;
    int length = start + row + 1;
    int edge = phase ? 512 : 1;
    unsigned u = (j * 0x9e3779b9u) ^ (row * 48731u);
    u ^= u >> 13;
    if (j < edge)
        ids[i] = j;
    else if (j >= WINDOW - edge)
        ids[i] = length - WINDOW + j;
    else {
        int span = length - 2 * edge, bins = WINDOW - 2 * edge;
        int lo = (j - edge) * span / bins;
        int hi = (j - edge + 1) * span / bins;
        ids[i] = edge + lo + u % (hi - lo);
    }
}

__global__ void compare(const unsigned *expected, const unsigned *actual, int *bad, int n) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256)
        if (expected[i] != actual[i])
            atomicExch(bad, 1);
}

// Output parity alone cannot distinguish the softmax and PV paths.
void check_kernels(cudaGraph_t graph, int rows, bool projection = false) {
    int heads = rows * 16;
    // CUDA does not promise a topological ordering for the returned nodes.
    std::array<int, 193> fused_tiles{}, projection_tiles{};
    if (projection) {
        for (int i = 0; i < rows; i += 192) {
            int tile = std::min(192, rows - i);
            ++fused_tiles[tile];
            ++projection_tiles[tile];
        }
    }
    size_t count = 0;
    assert(!cudaGraphGetNodes(graph, nullptr, &count) && count);
    std::vector<cudaGraphNode_t> nodes(count);
    assert(!cudaGraphGetNodes(graph, nodes.data(), &count));
    for (auto node : nodes) {
        cudaKernelNodeParams params{};
        assert(!cudaGraphKernelNodeGetParams(node, &params));
        if (params.func == reinterpret_cast<void *>(prefill_pv::packed_product)) {
            assert(!projection);
            assert(params.blockDim.x == 64 && params.gridDim.x == 4);
            rows -= int(params.gridDim.y);
            assert(rows >= 0);
        }
        if (params.func == reinterpret_cast<void *>(prefill_pv::packed_projection<false>)) {
            assert(projection && params.blockDim.x == 64 && params.gridDim.x == 4);
            assert(params.gridDim.y <= 192 && --projection_tiles[params.gridDim.y] >= 0);
            rows -= int(params.gridDim.y);
            assert(rows >= 0);
        }
        assert(params.func != reinterpret_cast<void *>(prefill_qk::packed_score<16, true>));
        assert(params.func != reinterpret_cast<void *>(prefill_qk::packed_score<64, true>));
        assert(params.func != reinterpret_cast<void *>(paired_softmax));
        if (params.func == reinterpret_cast<void *>(prefill_qk::probabilities<false>)) {
            assert(projection && params.blockDim.x == 512 && params.gridDim.y == 1);
            assert(params.gridDim.x <= 192 && --fused_tiles[params.gridDim.x] >= 0);
            heads -= int(params.gridDim.x) * 16;
        }
        bool warped = params.func == reinterpret_cast<void *>(sparse_softmax<true>);
        if (warped || params.func == reinterpret_cast<void *>(sparse_softmax<false>)) {
            assert(!projection && !warped);
            assert(params.blockDim.x == 128 && params.gridDim.y == 1);
            heads -= int(params.gridDim.x);
            assert(heads >= 0);
        }
    }
    assert(rows == 0 && heads == 0);
    for (int count : fused_tiles)
        assert(count == 0);
    for (int count : projection_tiles)
        assert(count == 0);
}

void check_paired_scores(const float *expected, const float *last) {
    // Compare the final 64 rows against the unpermuted FP32 reference.
    constexpr int n = ATTN_TILE * 16 * WINDOW;
    std::vector<uint32_t> reference(n), pairs(n);
    assert(!cudaMemcpy(reference.data(), expected, n * sizeof(float), cudaMemcpyDeviceToHost));
    assert(!cudaMemcpy(pairs.data(), last, n * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        int head = i / WINDOW % 16;
        int j = i % WINDOW;
        int base = (i / (16 * WINDOW) * 8 + head % 8) * (2 * WINDOW);
        assert(reference[i] == pairs[base + (j / 2) * 4 + (head / 8) * 2 + j % 2]);
    }
}

void check(Gemm g, BF *kv, int *ids, int start, int phase, bool time, bool double_buffer = true) {
    auto *p = g.p;
    auto *expected = allocate<float>(g.n * 4096);
    auto *output = allocate<BF>(g.n * 4096);
    auto *scores = allocate<float>(ATTN_TILE * 16 * WINDOW);
    auto *bad = allocate<int>(1);
    values<<<g.n * 16, 256>>>(p->result, 2 + phase);
    values<<<(g.n + start) * 2, 256>>>(kv, 63 + phase);
    select_keys<<<g.n * 8, 256>>>(ids, start, phase);
    auto run = [&](bool packed) {
        fast_attend(g, kv, ids, double_buffer, packed, start);
        assert(!g.status && !cudaGetLastError());
    };
    // The value history follows the largest probability tile and key history.
    const int end = start + g.n;
    auto *last_value = p->rows.intermediate + 128 * 16 * WINDOW + (CONTEXT + end - 1) * 256;
    unsigned value[16], packed_value[16];
    assert(!cudaMemset(last_value, 255, sizeof(packed_value)));
    run(false);
    assert(!cudaMemcpy(packed_value, last_value, sizeof(packed_value), cudaMemcpyDeviceToHost));
    for (unsigned word : packed_value)
        assert(word == ~0u);
    assert(!cudaMemcpy(expected, p->rows.mixed, g.n * 4096 * sizeof(float), cudaMemcpyDeviceToDevice));
    assert(!cudaMemcpy(output, p->input, g.n * 4096 * sizeof(BF), cudaMemcpyDeviceToDevice));
    assert(!cudaMemset(p->input, 255, g.n * 4096 * sizeof(BF)));
    assert(!cudaMemcpy(scores, p->scores, sizeof(p->scores), cudaMemcpyDeviceToDevice));
    assert(!cudaMemset(p->rows.mixed, 255, sizeof(p->rows.mixed)));
    assert(!cudaMemset(p->scores, 255, sizeof(p->scores)));
    assert(!cudaMemset(p->rows.q, 255, 2 * sizeof(p->scores)));
    auto *query = p->result + CHUNK * 4096;
    assert(!cudaMemset(query, 255, g.n * 4096 * sizeof(BF)));
    const bool cold = cold_pass(g.n);
    const bool pack_v = cold && double_buffer;
    const bool pack_qk = cold && end >= 8192 && (double_buffer || end <= 65536);
    if (!time) {
        cudaGraph_t graph;
        assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        run(true);
        assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
        check_kernels(graph, pack_v ? g.n : 0);
        assert(!cudaGraphDestroy(graph));
    }
    run(true);
    auto equal = [&](const void *a, const void *b, int n) {
        assert(!cudaMemset(bad, 0, sizeof(int)));
        compare<<<1024, 256>>>(reinterpret_cast<const unsigned *>(a),
                               reinterpret_cast<const unsigned *>(b), bad, n);
        int result;
        assert(!cudaMemcpy(&result, bad, sizeof(int), cudaMemcpyDeviceToHost));
        return result == 0;
    };
    assert(equal(expected, p->rows.mixed, g.n * 4096));
    assert(equal(output, p->input, g.n * 4096 / 2));
    const bool enlarged = pack_qk && double_buffer && end >= 20480;
    const float *last = enlarged ? p->rows.q + ATTN_TILE * 16 * WINDOW : p->scores;
    assert(equal(scores, last, ATTN_TILE * 16 * WINDOW));
    // Detect both a disabled dispatch and packing beyond the scratch limit.
    unsigned original[16], reordered[16];
    assert(!cudaMemcpy(original, p->result, sizeof(original), cudaMemcpyDeviceToHost));
    assert(!cudaMemcpy(reordered, query, sizeof(reordered), cudaMemcpyDeviceToHost));
    assert(!cudaMemcpy(value, kv + (end - 1) * 512 + 256, sizeof(value), cudaMemcpyDeviceToHost));
    assert(!cudaMemcpy(packed_value, last_value, sizeof(packed_value), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 16; ++i) {
        assert(packed_value[i / 4 + 4 * (i % 4)] == (pack_v ? value[i] : ~0u));
        if (pack_qk)
            assert(reordered[i / 4 + 4 * (i % 4)] == original[i]);
        else
            assert(reordered[i] == ~0u);
    }
    assert(!cudaMemset(expected, 255, sizeof(float)));
    assert(!equal(expected, p->rows.mixed, g.n * 4096));
    if (!time) {
        size_t size = fp4_bytes(g.n, 4096);
        auto *packed = allocate<uint8_t>(size);
        packing::launch<2, true, false>(output, packed, g.n, 4096);
        auto project = [&] {
            return fast_attend(g, kv, ids, double_buffer, true, start, 0,
                               AttentionOutput::Projection);
        };
        cudaGraph_t graph;
        assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        project();
        assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
        check_kernels(graph, pack_v ? g.n : 0, pack_v);
        assert(!cudaGraphDestroy(graph));
        assert(!cudaMemset(p->input, 255, g.n * 4096 * sizeof(BF)));
        assert(!cudaMemset(p->low, 255, size));
        assert(!cudaMemset(p->rows.q, 255, 3 * sizeof(p->scores)));
        auto low = project();
        assert(!g.status && !cudaGetLastError());
        if (pack_v) {
            assert(low.values == p->low && low.scales == p->low + g.n * 2048);
            assert(equal(packed, low.values, size / 4));
            auto *tail = p->rows.q + ATTN_TILE * 16 * WINDOW;
            // The fused path must leave the entire FP32 score tile untouched.
            assert(!cudaMemset(expected, 255, 3 * sizeof(p->scores)));
            assert(equal(expected, p->rows.q, 3 * ATTN_TILE * 16 * WINDOW));
            // Expose the last 64 rows for a bitwise check against the
            // original QK scores and the actual projection probabilities.
            int begin = g.n - ATTN_TILE;
            auto *keys = end > prefill_qk::key_limit ? p->rows.intermediate + 192 * 16 * WINDOW
                                                     : query + CHUNK * 4096;
            prefill_qk::probabilities<true><<<ATTN_TILE, 512>>>(
                reinterpret_cast<const uint4 *>(query + begin * 4096),
                reinterpret_cast<const uint4 *>(keys), ids + begin * WINDOW, tail, p->probabilities);
            assert(!cudaGetLastError());
            check_paired_scores(scores, tail);
            int last_rows = (g.n - 1) % 192 + 1;
            auto *last_probabilities = p->rows.intermediate + (last_rows - ATTN_TILE) * 16 * WINDOW;
            assert(equal(p->probabilities, last_probabilities, ATTN_TILE * 16 * WINDOW / 2));
        } else {
            assert(!low.values && !low.scales);
            assert(equal(output, p->input, g.n * 4096 / 2));
        }
        assert(!cudaFree(packed));
    }
    if (time) {
        cudaEvent_t a, b;
        assert(!cudaEventCreate(&a));
        assert(!cudaEventCreate(&b));
        for (int r = -1; r < 12; ++r)
            for (int m = 0; m < 2; ++m) {
                bool packed = (m + r + 2) % 2;
                assert(!cudaEventRecord(a, cudaStreamPerThread));
                run(packed);
                assert(!cudaEventRecord(b, cudaStreamPerThread));
                assert(!cudaEventSynchronize(b));
                float ms;
                assert(!cudaEventElapsedTime(&ms, a, b));
                if (r >= 0)
                    printf("start=%d rows=%d phase=%d run=%d packed=%d ms=%.4f\n", start, g.n,
                           phase, r, int(packed), ms);
            }
        assert(!cudaEventDestroy(a));
        assert(!cudaEventDestroy(b));
    }
    assert(!cudaFree(bad));
    assert(!cudaFree(scores));
    assert(!cudaFree(output));
    assert(!cudaFree(expected));
}

void check_probabilities(Prompt *p) {
    // Include repeated maxima, very small exponentials, and a flat row.
    constexpr int heads = 64;
    auto *scores = allocate<float>(heads * WINDOW);
    auto *expected = allocate<BF>(heads * WINDOW);
    auto *bad = allocate<int>(1);
    std::vector<float> data(heads * WINDOW);
    for (int i = 0; i < heads * WINDOW; ++i) {
        int row = i / WINDOW;
        int x = (i * 13 + i / 3) % 317;
        data[i] = row ? ldexpf(float(x - 100), row % 20 - 14) : 0.f;
    }
    assert(!cudaMemcpy(scores, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice));
    causal_softmax<<<heads, 256>>>(scores, expected, WINDOW, WINDOW);
    assert(!cudaMemset(p->probabilities, 255, heads * WINDOW * sizeof(BF) + 4));
    sparse_softmax<false><<<heads, 128>>>(scores, p->probabilities);
    unsigned guard;
    assert(!cudaMemcpy(&guard, p->probabilities + heads * WINDOW, sizeof(guard),
                       cudaMemcpyDeviceToHost));
    assert(guard == ~0u);
    assert(!cudaMemset(bad, 0, sizeof(int)));
    compare<<<128, 256>>>(reinterpret_cast<unsigned *>(expected),
                          reinterpret_cast<unsigned *>(p->probabilities), bad, heads * WINDOW / 2);
    int mismatch;
    assert(!cudaMemcpy(&mismatch, bad, sizeof(int), cudaMemcpyDeviceToHost));
    assert(!mismatch);

    // Read each physical MMA fragment in register order. For one group of 16
    // keys the warp needs both halves of the heads, then the next eight keys.
    auto *packed = p->rows.intermediate;
    constexpr int bytes = heads * WINDOW * sizeof(BF);
    std::vector<uint16_t> reference(heads * WINDOW), actual(heads * WINDOW);
    assert(!cudaMemcpy(reference.data(), expected, bytes, cudaMemcpyDeviceToHost));
    auto verify = [&] {
        assert(!cudaMemcpy(actual.data(), packed, bytes, cudaMemcpyDeviceToHost));
        assert(!cudaMemcpy(&guard, packed + heads * WINDOW, sizeof(guard), cudaMemcpyDeviceToHost));
        assert(guard == ~0u);
        int i = 0;
        for (int row = 0; row < heads / 16; ++row)
            for (int k = 0; k < WINDOW; k += 16)
                for (int lane = 0; lane < 32; ++lane)
                    for (int reg = 0; reg < 4; ++reg) {
                        int h = row * 16 + lane / 4 + 8 * (reg % 2);
                        int j = k + 2 * (lane % 4) + 8 * (reg / 2);
                        for (int b = 0; b < 2; ++b)
                            assert(actual[i++] == reference[h * WINDOW + j + b]);
                    }
        assert(i == heads * WINDOW);
    };
    assert(!cudaMemset(packed, 255, bytes + 4));
    sparse_softmax<true><<<heads, 128>>>(scores, packed);
    verify();

    std::vector<float> pairs;
    pairs.reserve(data.size());
    for (int row = 0; row < heads; row += 16)
        for (int h = 0; h < 8; ++h)
            for (int j = 0; j < WINDOW; j += 2)
                for (int half : {0, 8})
                    for (int b : {0, 1})
                        pairs.push_back(data[(row + h + half) * WINDOW + j + b]);
    assert(pairs.size() == heads * WINDOW);
    assert(!cudaMemcpy(scores, pairs.data(), pairs.size() * sizeof(float), cudaMemcpyHostToDevice));
    assert(!cudaMemset(packed, 255, bytes + 4));
    paired_softmax<<<heads / 2, 128>>>(scores, packed);
    verify();
    assert(!cudaFree(scores) && !cudaFree(expected) && !cudaFree(bad));
}
} // namespace

int main() {
    static_assert(CHUNK == 8192);
    static_assert(!prefill_qk::use_packed(false, CHUNK, CHUNK));
    static_assert(prefill_qk::use_packed(true, WINDOW, 32768));
    static_assert(prefill_qk::use_packed(true, 512, 32768));
    static_assert(!prefill_qk::use_packed(true, 511, 32768));
    static_assert(!prefill_qk::use_packed(true, COLD_ROWS - 1, CHUNK));
    static_assert(!prefill_qk::use_packed(true, PAIR_ROWS, 4096, true));
    static_assert(!prefill_qk::use_packed(true, PAIR_ROWS, 6144, true));
    static_assert(prefill_qk::use_packed(true, PAIR_ROWS, 8192, true));
    static_assert(prefill_qk::use_packed(true, PAIR_ROWS, 65536, true));
    static_assert(!prefill_qk::use_packed(true, PAIR_ROWS, 65537, true));
    static_assert(!prefill_qk::use_packed(false, PAIR_ROWS, 32768, true));
    static_assert(prefill_qk::use_packed(true, CHUNK, CHUNK));
    static_assert(prefill_qk::use_packed(true, CHUNK, 65536));
    static_assert(!prefill_qk::use_packed(true, CHUNK, 65537));
    static_assert(prefill_qk::use_packed(true, CHUNK, CONTEXT, false, true));
    static_assert(prefill_qk::use_packed(true, PAIR_ROWS, 65537, true, true));
    static_assert(prefill_qk::use_packed(true, PAIR_ROWS, 65537, false, true));
    static_assert(!prefill_qk::use_packed(false, CHUNK, 65537, false, true));
    static_assert(!prefill_qk::use_packed(true, CHUNK, CONTEXT + 1, false, true));
    bool time = std::getenv("NANO_BENCH_QK");
    auto *p = allocate<Prompt>(1);
    auto *ids = allocate<int>(CHUNK * WINDOW);
    auto *kv = allocate<BF>(CONTEXT * 512);
    check_probabilities(p);
    for (int start : {4096, 12288, 20480, 24576, 57344, 61440, 118784, CONTEXT - CHUNK}) {
        if (!time && start == 24576)
            continue;
        for (int phase : {0, 1})
            check({nullptr, p, CHUNK}, kv, ids, start, phase, time);
    }
    // At 6,144 keys the BF16 path packs only V. A resumed pair packs neither projection.
    Gemm pair{nullptr, p, PAIR_ROWS};
    pair.cold_pair = true;
    for (int start : {2048, 4096, 12288, 16384, 28672, 61440, 61441})
        for (int phase : {0, 1})
            check(pair, kv, ids, start, phase, false);
    check({nullptr, p, PAIR_ROWS}, kv, ids, 28672, 0, false);
    // Packed scores without double-buffered PV still use the 64-row scratch.
    check(pair, kv, ids, 20480 - PAIR_ROWS, 1, false, false);
    check({nullptr, p, CHUNK}, kv, ids, 20480 - CHUNK, 1, false, false);
    // Check the switch to W1 scratch, including an odd key count and fallback.
    check({nullptr, p, CHUNK}, kv, ids, 57345, 0, false);
    check({nullptr, p, CHUNK}, kv, ids, 57345, 0, false, false);
    check(pair, kv, ids, CONTEXT - PAIR_ROWS, 1, false);
    assert(!cudaFree(kv));
    assert(!cudaFree(ids));
    assert(!cudaFree(p));
    puts("Sparse attention: packed queries, final scores and all FP32 outputs exact");
    return 0;
}
