// Standalone GB10 test, no weights required. Add -DNANO_LONG_CONTEXT for 512K.
// nvcc -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17
//      --default-stream=per-thread cuda/test_cache.cu -lcublas -lcublasLt -o target/cache-test
#include "engine.cu"
#include <cassert>
#include <vector>

static void check_byte(const void *p, unsigned char expected) {
    unsigned char b;
    assert(!cudaMemcpy(&b, p, 1, cudaMemcpyDeviceToHost));
    assert(b == expected);
}

// Compare the entire checkpoint and all populated target and draft rows.
static void check_prompt_end(Engine *e, int prefix, int n, bool fork) {
    std::vector<uint32_t> ids(n);
    for (int i = 0; i < n; ++i)
        ids[i] = 40000 + i % 7;
    auto run = [&](int slot, int start, int length) {
        int out = -1;
        for (int at = start; at < length;) {
            int end = at + prefill_span(at, length - at);
            auto *error = nc_part(e, slot, ids.data(), length, 0, at, at && at == start, nullptr,
                                  &out, 0, 0, VOCAB, 1, end);
            if (error)
                fprintf(stderr, "%d..%d: %s\n", at, end, error);
            assert(!error);
            at = end;
        }
        assert(out >= 0);
        return out;
    };
    int slot = fork ? 1 : 0;
    run(0, 0, prefix);
    auto &source = e->sessions[0];
    int out;
    assert(nc_part(e, 0, ids.data(), n, 0, prefix, false, nullptr, &out, 0, 0, VOCAB, 1, n));
    assert(nc_clone_prefix(e, 0, 1, prefix - 1, n));
    int end = prefix + prefill_span(prefix, n - prefix);
    ids[0]++;
    assert(nc_part(e, 0, ids.data(), n, 0, prefix, true, nullptr, &out, 0, 0, VOCAB, 1, end));
    ids[0]--;
    if (end != n)
        assert(nc_part(e, 0, ids.data(), n, 0, prefix, true, nullptr, &out, 0, 0, VOCAB, 1, n));
    // As after decoding, the live workspace and the final MTP pair are stale.
    assert(!cudaMemset(source.ws, 0xff, sizeof(Workspace)));
    assert(!cudaMemset(source.data + kv_offset(8, source.capacity, prefix - 1), 0xff,
                       512 * sizeof(BF)));
    assert(!cudaMemset(source.keys() + (8 * source.capacity + prefix - 1) * 128, 0xff,
                       128 * sizeof(BF)));
    assert(!cudaMemset(e->dsa->selected, 0xff, sizeof(e->dsa->selected)));
    if (fork)
        assert(!nc_clone_prefix(e, 0, 1, prefix, n));
    int resumed = run(slot, prefix, n);
    // The test prompts have at most one sparse window. Its selection rows
    // are scratch, indexed from the first new sparse query in each pass.
    int skip = std::max(0, prefix - WINDOW);
    std::vector<int> selected(std::max(0, n - WINDOW - skip) * WINDOW);
    if (!selected.empty()) {
        assert(!cudaMemcpy(selected.data(), e->dsa->selected, selected.size() * sizeof(int),
                           cudaMemcpyDeviceToHost));
        assert(selected.front() >= 0);
    }
    int cold = run(1 - slot, 0, n);
    assert(resumed == cold);
    if (!selected.empty()) {
        std::vector<int> expected(selected.size());
        assert(!cudaMemcpy(expected.data(), e->dsa->selected + skip * WINDOW,
                           expected.size() * sizeof(int), cudaMemcpyDeviceToHost));
        assert(selected == expected);
    }
    bool same = true;
    auto compare = [&](const char *name, const void *a, const void *b, size_t bytes) {
        std::vector<unsigned char> x(bytes), y(bytes);
        assert(!cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
        assert(!cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost));
        auto diff = std::mismatch(x.begin(), x.end(), y.begin());
        if (diff.first != x.end()) {
            fprintf(stderr, "%d -> %d fork=%d: %s differs at byte %zu (%x vs %x)\n", prefix, n,
                    fork, name, size_t(diff.first - x.begin()), *diff.first, *diff.second);
            same = false;
        }
    };
    auto &a = e->sessions[slot], &b = e->sessions[1 - slot];
    assert(a.ready && a.exact == n && a.bank(prefix) < 0);
    auto &x = a.saved[a.bank(n)], &y = b.saved[b.bank(n)];
    compare("recurrent", x.state, y.state, sizeof(x.state));
    compare("history", x.history, y.history, sizeof(x.history));
    compare("last", x.last, y.last, sizeof(x.last));
    compare("logits", x.logits, y.logits, sizeof(x.logits));
    for (int layer : {0, 8}) {
        int rows = n - (layer == 8);
        compare(layer ? "draft KV" : "target KV",
                a.data + kv_offset(layer, a.capacity), b.data + kv_offset(layer, b.capacity),
                rows * 512 * sizeof(BF));
        compare(layer ? "draft DSA" : "target DSA",
                a.keys() + layer * a.capacity * 128, b.keys() + layer * b.capacity * 128,
                rows * 128 * sizeof(BF));
    }
    assert(same);
}

static void check_resume() {
    auto *e = new Engine{};
#ifdef NANO_PAGED_CONTEXT
    for (int i = 0; i < 2; ++i)
        assert(!init_pages(e->sessions[i]));
#endif
    constexpr size_t bytes = size_t(VOCAB) * D * sizeof(BF);
    constexpr size_t norm = 12288 * D * sizeof(BF), fusion = norm + D * sizeof(BF);
    constexpr size_t kv = fusion + 2 * D * D * sizeof(BF);
    assert(!cudaMalloc(&e->base, bytes));
    assert(!cudaMemset(e->base, 0, bytes));
    assert(!cudaMalloc(&e->prompt, sizeof(Prompt)));
    assert(!cudaMalloc(&e->dsa, sizeof(IndexBuffers)));
    assert(!cublasCreate(&e->handle));
    assert(!cublasLtCreate(&e->lt));
    assert(!cublasSetStream(e->handle, cudaStreamPerThread));
    std::array<BF, D> patch;
    patch.fill(BF(1.f));
    assert(!cudaMemcpy(e->weight(norm), patch.data(), sizeof(patch), cudaMemcpyHostToDevice));
    auto diagonal = [&](size_t offset, int width, int rows) {
        assert(!cudaMemcpy2D(e->weight(offset), (width + 1) * sizeof(BF), patch.data(), sizeof(BF),
                             sizeof(BF), rows, cudaMemcpyHostToDevice));
    };
    diagonal(fusion, 2 * D, D);
    diagonal(kv, D, 256);
    e->top[4] = e->top[5] = e->layer[72].w[1] = norm;
    e->top[6] = fusion;
    e->layer[72].w[5] = e->layer[72].w[6] = kv;
    for (int i = 0; i < 72; ++i)
        e->layer[i].kind = '-';

    // Make the draft K/V depend only on the next embedding. Dense target layers
    // share a zero matrix; MTP fusion and K/V projections read identity columns.
    constexpr int n = WINDOW + 2;
    uint32_t ids[n]{}, pos = WINDOW;
    ids[pos] = 10;
    ids[pos + 1] = 13;
    auto prefill = [&](int slot, int start, bool resume, int end) {
        int out;
        assert(!nc_part(e, slot, ids, n, 0, start, resume, nullptr, &out, 0, 0, VOCAB, 1, end,
                        &pos, reinterpret_cast<const uint16_t *>(patch.data()), 1));
    };
    auto boundary = [&](int slot) {
        auto &seq = e->sessions[slot];
        auto *row = seq.data + kv_offset(8, seq.capacity) + (WINDOW - 1) * 512;
        std::array<BF, 512> data;
        assert(!cudaMemcpy(data.data(), row, sizeof(data), cudaMemcpyDeviceToHost));
        return data;
    };
    prefill(0, 0, false, WINDOW); // patch is the lookahead
    prefill(0, WINDOW, false, n);
    auto cold = boundary(0);
    assert(float(cold[0]) > 0.9f);
    // The stub target layers write no K/V, but a clone copies every layer.
    auto &from = e->sessions[0];
    for (int i = 0; i < 8; ++i) {
        assert(!cudaMemset(from.data + kv_offset(i, from.capacity), 0, n * 512 * sizeof(BF)));
        assert(!cudaMemset(from.keys() + i * from.capacity * 128, 0, n * 128 * sizeof(BF)));
    }
    assert(!nc_clone_prefix(e, 0, 1, WINDOW, n));
    prefill(1, WINDOW, true, n);
    auto fork = boundary(1);
    assert(!std::memcmp(cold.data(), fork.data(), sizeof(cold)));
    patch.fill(BF(-1.f)); // same markers, different image at the first uncached token
    prefill(0, WINDOW, true, n);
    auto changed = boundary(0);
    for (size_t i = 0; i < cold.size(); ++i)
        assert(float(changed[i]) == -float(cold[i]));

    // Give one mixer and one attention layer nonzero weights. Use different
    // embeddings across the cut so missing taps or a suffix-only mask show up.
    assert(!cudaMalloc(&e->scratch, SCRATCH_BYTES));
    patch.fill(BF(1.f));
    diagonal(kv, D, D);
    diagonal(fusion + D * sizeof(BF), 2 * D, D);
    constexpr size_t mix = kv + K * D * sizeof(BF), attn = mix + D * 1536 * sizeof(BF);
    diagonal(mix, 1536, 1536);
    diagonal(attn, 4096, D);
    constexpr size_t taps = attn + D * 4096 * sizeof(BF);
    for (int i = 0; i < 4 * K; i += D)
        assert(!cudaMemcpy(e->weight(taps) + i, patch.data(), sizeof(patch), cudaMemcpyHostToDevice));
    e->top[2] = norm;
    auto &m = e->layer[0], &a = e->layer[1];
    m.kind = 'M';
    m.w[1] = m.w[16] = norm;
    m.w[4] = m.w[5] = m.w[6] = m.w[15] = kv;
    m.w[7] = mix;
    m.w[8] = m.w[9] = m.w[10] = taps;
    a.kind = '*';
    a.w[1] = a.w[13] = a.w[15] = e->layer[72].w[13] = norm;
    a.w[4] = a.w[5] = a.w[6] = a.w[12] = a.w[17] = a.w[19] = e->layer[72].w[12] = kv;
    a.w[7] = attn;
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < D; ++j)
            patch[j] = BF(((i * 3 + j) % 11 - 5) * 0.125f);
        assert(!cudaMemcpy(e->weight(0) + (40000 + i) * D, patch.data(), sizeof(patch),
                           cudaMemcpyHostToDevice));
    }
    // Use the server's FP4 projections. Share the zero FFN matrices across
    // the remaining layers so the fixture fits alongside a loaded model.
    constexpr size_t storage = 8 * fp4_bytes(12288, D);
    assert(!cudaMalloc(&e->low, storage));
    size_t bytes_used = 0;
    auto pack = [&](int i, int j, int rows, int cols) {
        assert(bytes_used + fp4_bytes(rows, cols) <= storage);
        e->dense[i][j] = pack_fp4<64>(e->weight(e->layer[i].w[j]), e->low + bytes_used, rows, cols);
        bytes_used += fp4_bytes(rows, cols);
    };
    pack(0, 4, Q, D);
    pack(0, 5, K, D);
    pack(0, 6, V, D);
    pack(0, 7, D, 1536);
    pack(0, 15, 1536, D);
    pack(1, 4, 4096, D);
    pack(1, 7, D, 4096);
    pack(2, 4, 12288, D);
    pack(2, 5, D, 12288);
    for (int i = 3; i < 72; ++i) {
        e->dense[i][4] = e->dense[2][4];
        e->dense[i][5] = e->dense[2][5];
    }
    check_prompt_end(e, 883, 886, false);
    check_prompt_end(e, 883, 886, true);
    check_prompt_end(e, 1, 2, true);
    check_prompt_end(e, WINDOW - 1, WINDOW + 2, true);
    check_prompt_end(e, WINDOW + 2, WINDOW + 3, false);
    nc_close(e);
}

int main() {
    size_t plan[SNAPSHOTS]{};
    assert(plan_checkpoints(plan, SNAPSHOTS, 0, 500000, 2));
    assert(plan[0] == 500000 && plan[1] == 499712);
    for (int i = 2; i < SNAPSHOTS; ++i)
        assert(!plan[i]);
    assert(plan_checkpoints(plan, SNAPSHOTS, 499712, 501760, 2));
    assert(plan[0] == 0 && plan[1] == 501760);
    for (bool tail : {false, true}) {
        for (int banks : {2, SNAPSHOTS}) {
            assert(plan_checkpoints(plan, SNAPSHOTS, 0, 883, banks, tail));
            assert(!plan_checkpoints(plan, SNAPSHOTS, 882, 886, banks, tail));
            assert(plan_checkpoints(plan, SNAPSHOTS, 883, 886, banks, tail));
            assert(plan[0] == 886 && !plan[1]);
            assert(plan_checkpoints(plan, SNAPSHOTS, 886, 500000, banks, tail));
            assert(plan[0] == 500000 && *std::max_element(plan + 1, plan + banks) == 499712);
        }
    }
    assert(plan_checkpoints(plan, SNAPSHOTS, 0, 500000, 6));
    assert(std::count_if(plan, plan + SNAPSHOTS, [](size_t v) { return v > 0; }) == 6);
    auto *e = new Engine;
    Session &src = e->sessions[0], &dst = e->sessions[1];
#ifdef NANO_PAGED_CONTEXT
    constexpr int n = 5 * WINDOW + 5;
    assert(!cudaSetDevice(0));
    assert(!cudaFree(nullptr));
    for (bool accelerated : {false, true}) {
        auto *error = nc_open(nullptr, 0, nullptr, nullptr, CONTEXT, 3, 6, false, false, false, false,
                              false, false, false, accelerated, accelerated, accelerated, false, 15, false,
                              0, false);
        assert(error && !std::strcmp(error, "invalid cache configuration"));
    }
    assert(e->session_limit == 2);
    static_assert(SELECT_BYTES < (1200ULL << 20));
    static_assert(cache_bytes(CONTEXT) == PagedCache::bytes);
    size_t full[SNAPSHOTS]{};
    assert(nc_plan_checkpoints(full, SNAPSHOTS, 0, CONTEXT - 1, false));
    assert(full[0] == CONTEXT - 1);
    assert(*std::max_element(full + 1, full + SNAPSHOTS) == CONTEXT - WINDOW);
    for (auto *s : {&src, &dst}) {
        assert(!init_pages(*s));
        assert(!reserve(*s, n, 0));
        assert(s->capacity == CONTEXT && s->pages.mapped() == 2 * s->pages.tile());
        assert(s->pages.mapped() < CONTEXT);
        for (int i = 0; i < 9; ++i) {
            assert(!cudaMemset(s->data + kv_offset(i, CONTEXT), 22, (n + 1) * 512 * sizeof(BF)));
            assert(!cudaMemset(s->keys() + i * CONTEXT * 128, 22, (n + 1) * 128 * sizeof(BF)));
        }
    }
#else
    constexpr int n = 3 * WINDOW + 5;
    src.capacity = 6 * WINDOW;
    dst.capacity = 5 * WINDOW;
    for (auto *s : {&src, &dst}) {
        assert(!cudaMalloc(&s->data, cache_bytes(s->capacity)));
        assert(!reserve(*s, n, 0));
        assert(!cudaMemset(s->data, 22, cache_bytes(s->capacity)));
    }
#endif
    for (int layer = 0; layer < 9; ++layer) {
        assert(!cudaMemset(src.data + kv_offset(layer, src.capacity), 1 + layer,
                           (n + 1) * 512 * sizeof(BF)));
        assert(!cudaMemset(src.keys() + layer * src.capacity * 128, 11 + layer,
                           (n + 1) * 128 * sizeof(BF)));
    }
    // Leave the live state and generated suffix different from the immutable prompt.
    uint32_t ids[n]{};
    assert(!cudaMemset(src.ws, 33, sizeof(Workspace)));
    std::memcpy(src.ids.get(), ids, sizeof(ids));
    src.exact = n;
    src.pos = n + 4;
    assert(nc_plan_checkpoints(src.lengths, SNAPSHOTS, 0, n, false));
    for (int i = 0; i < SNAPSHOTS; ++i)
        assert(!cudaMemset(src.saved + i, 1 + i, sizeof(Snapshot)));
    assert(nc_clone_prefix(e, 0, 1, n, n)); // unfinished
    src.ready = true;
    assert(nc_clone_prefix(e, 0, 1, 2 * WINDOW, n)); // skipped by prefill_span
    float ms = -1;
    assert(!nc_clone_prefix(e, 0, 1, n, n, &ms));
    assert(ms >= 0);
    assert(!dst.ready);
    size_t saved[SNAPSHOTS];
    assert(nc_checkpoints(e, 1, saved, SNAPSHOTS));
    for (int layer = 0; layer < 9; ++layer) {
        int kept = n - (layer == 8); // last draft pair depends on the next token
        auto *kv = dst.data + kv_offset(layer, dst.capacity);
        auto *keys = dst.keys() + layer * dst.capacity * 128;
        check_byte(kv + kept * 512 - 1, 1 + layer);
        check_byte(kv + kept * 512, 22);
        check_byte(keys + kept * 128 - 1, 11 + layer);
        check_byte(keys + kept * 128, 22);
    }
    // Exact replay takes the normal first-token path, without any weight access.
    int out;
    // No invalid cold-pair hint may reach forward or retire a live prefix.
    auto reject_pair = [&](size_t start, size_t stop, bool resume, float *scores, size_t patches) {
        auto *error = nc_part(e, 1, ids, n, 0, start, resume, scores, &out, 0, 0, VOCAB, 1,
                              stop, nullptr, nullptr, patches, true);
        assert(error && !std::strcmp(error, "invalid cold prefill pair"));
        assert(!dst.ready && dst.cloned == n);
    };
    e->gb10_fusion = false;
    reject_pair(WINDOW, 3 * WINDOW, false, nullptr, 0);
    e->gb10_fusion = true;
    float score = 0;
    reject_pair(0, WINDOW, false, nullptr, 0);
    reject_pair(WINDOW, 3 * WINDOW, true, nullptr, 0);
    reject_pair(WINDOW, 3 * WINDOW, false, &score, 0);
    reject_pair(WINDOW, 3 * WINDOW, false, nullptr, 1);
    dst.resumed = true;
    reject_pair(WINDOW, 3 * WINDOW, false, nullptr, 0);
    dst.resumed = false;
    if constexpr (CONTEXT != 270336)
        reject_pair(WINDOW, 3 * WINDOW, false, nullptr, 0);
    e->gb10_fusion = false;
    ids[3] = 9;
    assert(nc_part(e, 1, ids, n, 0, n, 1, nullptr, &out, 0, 0, VOCAB, 1, n));
    ids[3] = 0;
    for (size_t stop : {size_t(0), size_t(n - 1), size_t(n + 1)}) {
        auto *error = nc_part(e, 1, ids, n, 0, n, 1, nullptr, &out, 0, 0, VOCAB, 1, stop);
        assert(error && !std::strcmp(error, "invalid prefix boundary"));
    }
    assert(!nc_part(e, 1, ids, n, 0, n, 1, nullptr, &out, 0, 0, VOCAB, 1, n));
    assert(out == 0 && dst.ready && dst.pos == n);
    assert(!nc_checkpoints(e, 1, saved, SNAPSHOTS));
    assert(!std::memcmp(src.lengths, saved, sizeof(saved)));
    int tag = 1 + src.bank(n);
    check_byte(dst.ws->recurrent_state, tag);
    check_byte(dst.ws->history, tag);
    check_byte(dst.ws->last, tag);
    check_byte(dst.ws->logits, tag);
    check_byte(src.ws->recurrent_state, 33);
    assert(src.ready && src.pos == n + 4);
    // A shorter fork must discard stale exact and aligned snapshots.
    assert(!nc_clone_prefix(e, 0, 1, WINDOW, n));
    assert(dst.bank(n) < 0 && dst.bank(3 * WINDOW) < 0);
    assert(!snapshot(dst, WINDOW, true, false));
    check_byte(dst.ws->last, 1 + src.bank(WINDOW));
#ifdef NANO_PAGED_CONTEXT
    assert(nc_clone_prefix(e, 0, 2, n, n));
    assert(nc_part(e, 2, ids, n, 0, n, 1, nullptr, &out, 0, 0, VOCAB, 1, n));
    auto *old = src.data;
    assert(!reserve(src, 2 * src.pages.tile() + 1, n));
    assert(src.data == old && src.pages.mapped() == 3 * src.pages.tile());
    assert(!nc_reclaim(e, 0, true));
    assert(src.pages.mapped() == 2 * src.pages.tile() && src.ready);
    assert(!nc_part(e, 0, ids, n, 0, n, 1, nullptr, &out, 0, 0, VOCAB, 1, n));
    assert(out == 0 && src.pos == n);
    uint32_t invalid = VOCAB;
    assert(nc_part(e, 0, &invalid, 1, 0, 0, 0, nullptr, &out, 0, 0, VOCAB, 1, 1));
    assert(!nc_checkpoints(e, 0, saved, SNAPSHOTS));
    assert(src.ready && src.pages.mapped() == 2 * src.pages.tile());
#ifdef NANO_PAGE_TEST
    src.pages.fail_unmap_at = 34;
    assert(nc_part(e, 0, ids, 1, 0, 0, 0, nullptr, &out, 0, 0, VOCAB, 1, 1));
    assert(!src.ready && nc_checkpoints(e, 0, saved, SNAPSHOTS));
    assert(nc_clone_prefix(e, 0, 1, n, n));
    // Even stale native metadata must not permit reading a partial mapping.
    src.ready = true;
    assert(nc_checkpoints(e, 0, saved, SNAPSHOTS));
    assert(nc_clone_prefix(e, 0, 1, n, n));
#endif
    assert(!nc_reclaim(e, 0, false));
    assert(!src.pages.mapped() && !src.ready && src.data == old);
    assert(nc_clone_prefix(e, 0, 1, n, n));
    assert(nc_part(e, 0, ids, n, 0, n, 1, nullptr, &out, 0, 0, VOCAB, 1, n));
    assert(!reserve(src, 1, 0) && src.data == old);
    assert(nc_paged_bytes() == cache_bytes(src.pages.tile() + dst.pages.tile()));
    assert(!reserve(dst, 2 * dst.pages.tile(), 0));
    assert(!reserve(dst, 1, 0)); // evict previous large prompt before generation
    assert(nc_paged_bytes() == cache_bytes(src.pages.tile() + dst.pages.tile()));
#ifdef NANO_PAGE_TEST
    dst.pages.fail_unmap_at = 18 + 24;
    dst.pages.fail_create_at = 18 + 25;
    assert(dst.pages.grow(3 * dst.pages.tile()));
    assert(nc_paged_bytes() ==
           cache_bytes(3 * dst.pages.tile()) + size_t(7) * dst.pages.tile() * 512 * sizeof(BF));
    assert(!nc_reclaim(e, 1, false));
    assert(nc_paged_bytes() == cache_bytes(src.pages.tile()));
#endif
    printf("1M: scratch %zu, workspace %zu, prompt %zu, snapshots %zu, index %zu bytes\n",
           SCRATCH_BYTES, sizeof(Workspace), sizeof(Prompt), SNAPSHOTS * sizeof(Snapshot),
           sizeof(IndexBuffers));
#endif
    nc_close(e);
    check_resume();
#ifdef NANO_PAGED_CONTEXT
    assert(nc_paged_bytes() == 0);
#endif
    puts("Prefix copies, exact replay, image and prompt-end resume passed");
}
