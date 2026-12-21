// Standalone GB10 test, no weights required. Add -DNANO_LONG_CONTEXT for 512K.
// nvcc -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17
//      --default-stream=per-thread cuda/test_cache.cu -lcublas -lcublasLt -o target/cache-test
#include "engine.cu"
#include <cassert>

static void check_byte(const void *p, unsigned char expected) {
    unsigned char b;
    assert(!cudaMemcpy(&b, p, 1, cudaMemcpyDeviceToHost));
    assert(b == expected);
}

// Make the draft K/V depend only on the next embedding. Dense target layers
// share a zero matrix; MTP fusion and K/V projections read identity columns.
static void check_image_resume() {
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
    assert(!nc_clone_prefix(e, 0, 1, WINDOW, n));
    prefill(1, WINDOW, true, n);
    auto fork = boundary(1);
    assert(!std::memcmp(cold.data(), fork.data(), sizeof(cold)));
    patch.fill(BF(-1.f)); // same markers, different image at the first uncached token
    prefill(0, WINDOW, true, n);
    auto changed = boundary(0);
    for (size_t i = 0; i < cold.size(); ++i)
        assert(float(changed[i]) == -float(cold[i]));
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
                              false, false, false, accelerated, accelerated, accelerated);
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
    check_image_resume();
#ifdef NANO_PAGED_CONTEXT
    assert(nc_paged_bytes() == 0);
#endif
    puts("Prefix copies, exact replay and image resume passed");
}
