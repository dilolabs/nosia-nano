// Standalone GB10 test, no weights required. Add -DNANO_LONG_CONTEXT for 512K.
// nvcc -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17
//      --default-stream=per-thread cuda/test_cache.cu -lcublas -lcublasLt -o target/cache-test
#include "engine.cu"
#include "test_kv_nvfp4.cuh"
#include <cassert>
#include <vector>

static void check_byte(const void *p, unsigned char expected) {
    unsigned char b;
    assert(!cudaMemcpy(&b, p, 1, cudaMemcpyDeviceToHost));
    assert(b == expected);
}

static void test_nvfp4_writers() {
    constexpr int cap = 64, n = 3;
    std::vector<float> kh(n * 256), vh(n * 256);
    for (int i = 0; i < n * 256; i++) {
        kh[i] = ((i * 17 % 97) - 48) * 0.03125f;
        vh[i] = ((i * 23 % 101) - 50) * 0.015625f;
    }
    float *kd = nullptr, *vd = nullptr;
    assert(!cudaMalloc(&kd, kh.size() * sizeof(float)));
    assert(!cudaMalloc(&vd, vh.size() * sizeof(float)));
    assert(!cudaMemcpy(kd, kh.data(), kh.size() * sizeof(float), cudaMemcpyHostToDevice));
    assert(!cudaMemcpy(vd, vh.data(), vh.size() * sizeof(float), cudaMemcpyHostToDevice));
    size_t total = cache_bytes(cap, true);
    uint8_t *cache = nullptr;
    assert(!cudaMalloc(&cache, total));
    auto verify_kv = [&](int layer, int row, int source_row) {
        std::vector<uint8_t> got(288);
        assert(!cudaMemcpy(got.data(),
                           cache + (size_t(layer) * cap + row) * ::nvfp4::KV_ROW_BYTES,
                           got.size(), cudaMemcpyDeviceToHost));
        for (int b = 0; b < ::nvfp4::KV_ROW_BLOCKS; ++b) {
            float x[::nvfp4::QK];
            for (int j = 0; j < ::nvfp4::QK; ++j)
                x[j] = b < ::nvfp4::KV_BLOCKS
                           ? kh[source_row * 256 + b * ::nvfp4::QK + j]
                           : vh[source_row * 256 + (b - ::nvfp4::KV_BLOCKS) * ::nvfp4::QK + j];
            ::nvfp4::Block ref;
            ::nvfp4::quantize_block(x, &ref);
            assert(!memcmp(&ref, got.data() + b * ::nvfp4::BLOCK_BYTES,
                           ::nvfp4::BLOCK_BYTES));
        }
    };
    auto check_byte_at = [&](int layer, int row, uint8_t expected) {
        unsigned char b = 0;
        assert(!cudaMemcpy(&b,
                           cache + (size_t(layer) * cap + row) * ::nvfp4::KV_ROW_BYTES, 1,
                           cudaMemcpyDeviceToHost));
        assert(b == expected);
    };
    // Position from the start argument.
    assert(!cudaMemset(cache, 0xa5, total));
    write_cache_rows_nvfp4(kd, vd, cache + size_t(3) * cap * ::nvfp4::KV_ROW_BYTES, n, 5,
                           nullptr, nullptr, 3);
    assert(!cudaDeviceSynchronize());
    for (int r = 0; r < n; ++r)
        verify_kv(3, 5 + r, r);
    check_byte_at(3, 4, 0xa5);
    check_byte_at(3, 8, 0xa5);
    // Device-side position pointer.
    int *pos = nullptr;
    assert(!cudaMalloc(&pos, sizeof(int)));
    int start = 9;
    assert(!cudaMemcpy(pos, &start, sizeof(int), cudaMemcpyHostToDevice));
    assert(!cudaMemset(cache, 0xa5, total));
    write_cache_rows_nvfp4(kd, vd, cache + size_t(3) * cap * ::nvfp4::KV_ROW_BYTES, n, 0, pos,
                           nullptr, 3);
    assert(!cudaDeviceSynchronize());
    for (int r = 0; r < n; ++r)
        verify_kv(3, 9 + r, r);
    check_byte_at(3, 8, 0xa5);
    check_byte_at(3, 12, 0xa5);
    // Lane path with the layer-8 draft row adjustment.
    Lane lanes[2]{};
    for (int i = 0; i < 2; ++i) {
        lanes[i].kv = reinterpret_cast<BF *>(cache);
        lanes[i].capacity = cap;
        lanes[i].position = i ? 18 : 15;
        lanes[i].nvfp4 = 1;
    }
    Lane *dlanes = nullptr;
    assert(!cudaMalloc(&dlanes, sizeof(lanes)));
    assert(!cudaMemcpy(dlanes, lanes, sizeof(lanes), cudaMemcpyHostToDevice));
    assert(!cudaMemset(cache, 0xa5, total));
    write_cache_rows_nvfp4(kd, vd, nullptr, 2, 0, nullptr, dlanes, 8);
    assert(!cudaDeviceSynchronize());
    verify_kv(8, 14, 0);
    verify_kv(8, 17, 1);
    check_byte_at(8, 15, 0xa5);
    // CUDA graph replay with a changing device position.
    int *gpos = nullptr;
    assert(!cudaMalloc(&gpos, sizeof(int)));
    start = 20;
    assert(!cudaMemcpy(gpos, &start, sizeof(int), cudaMemcpyHostToDevice));
    assert(!cudaMemset(cache, 0xa5, total));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    write_cache_rows_nvfp4(kd, vd, cache + size_t(3) * cap * ::nvfp4::KV_ROW_BYTES, n, 0, gpos,
                           nullptr, 3);
    assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
    assert(!cudaGraphInstantiate(&exec, graph, 0));
    assert(!cudaGraphDestroy(graph));
    start = 25;
    assert(!cudaMemcpy(gpos, &start, sizeof(int), cudaMemcpyHostToDevice));
    assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
    assert(!cudaDeviceSynchronize());
    for (int r = 0; r < n; ++r)
        verify_kv(3, 25 + r, r);
    assert(!cudaGraphExecDestroy(exec));

    // DSA key writer: two blocks in 72 bytes with eight zero padding bytes.
    size_t key_total = size_t(9) * cap * ::nvfp4::KEY_STRIDE;
    uint8_t *keys = nullptr;
    assert(!cudaMalloc(&keys, key_total));
    std::vector<BF> bfh(n * 128);
    std::vector<float> ffh(n * 128);
    for (int i = 0; i < n * 128; i++) {
        float value = ((i % 17) - 8) * 0.25f;
        bfh[i] = BF(value);
        ffh[i] = value;
    }
    BF *bd = nullptr;
    float *fd = nullptr;
    assert(!cudaMalloc(&bd, bfh.size() * sizeof(BF)));
    assert(!cudaMalloc(&fd, ffh.size() * sizeof(float)));
    assert(!cudaMemcpy(bd, bfh.data(), bfh.size() * sizeof(BF), cudaMemcpyHostToDevice));
    assert(!cudaMemcpy(fd, ffh.data(), ffh.size() * sizeof(float), cudaMemcpyHostToDevice));
    auto verify_key = [&](int layer, int row, int source_row, const std::vector<float> &src) {
        std::vector<uint8_t> got(::nvfp4::KEY_STRIDE);
        assert(!cudaMemcpy(got.data(),
                           keys + (size_t(layer) * cap + row) * ::nvfp4::KEY_STRIDE,
                           got.size(), cudaMemcpyDeviceToHost));
        for (int part = 0; part < ::nvfp4::KEY_BLOCKS; ++part) {
            float x[::nvfp4::QK];
            for (int j = 0; j < ::nvfp4::QK; ++j)
                x[j] = src[source_row * 128 + part * ::nvfp4::QK + j];
            ::nvfp4::Block ref;
            ::nvfp4::quantize_block(x, &ref);
            assert(!memcmp(&ref, got.data() + part * ::nvfp4::BLOCK_BYTES,
                           ::nvfp4::BLOCK_BYTES));
        }
        for (int j = ::nvfp4::KEY_ROW_BYTES; j < ::nvfp4::KEY_STRIDE; ++j)
            assert(got[j] == 0);
    };
    assert(!cudaMemset(keys, 0xa5, key_total));
    write_index_nvfp4(bd, keys + size_t(2) * cap * ::nvfp4::KEY_STRIDE, 2, 3, nullptr, nullptr,
                      2);
    assert(!cudaDeviceSynchronize());
    verify_key(2, 3, 0, ffh);
    verify_key(2, 4, 1, ffh);
    unsigned char guard = 0;
    assert(!cudaMemcpy(&guard, keys + (size_t(2) * cap + 2) * ::nvfp4::KEY_STRIDE, 1,
                       cudaMemcpyDeviceToHost));
    assert(guard == 0xa5);
    assert(!cudaMemset(keys, 0xa5, key_total));
    start = 7;
    assert(!cudaMemcpy(pos, &start, sizeof(int), cudaMemcpyHostToDevice));
    write_index_nvfp4(fd, keys + size_t(2) * cap * ::nvfp4::KEY_STRIDE, n, 0, pos, nullptr, 2);
    assert(!cudaDeviceSynchronize());
    for (int r = 0; r < n; ++r)
        verify_key(2, 7 + r, r, ffh);
    Lane klanes[2]{};
    for (int i = 0; i < 2; ++i) {
        klanes[i].keys = reinterpret_cast<BF *>(keys);
        klanes[i].capacity = cap;
        klanes[i].position = i ? 12 : 10;
        klanes[i].nvfp4 = 1;
    }
    assert(!cudaMemcpy(dlanes, klanes, sizeof(klanes), cudaMemcpyHostToDevice));
    assert(!cudaMemset(keys, 0xa5, key_total));
    write_index_nvfp4(bd, nullptr, 2, 0, nullptr, dlanes, 8);
    assert(!cudaDeviceSynchronize());
    verify_key(8, 9, 0, ffh);
    verify_key(8, 11, 1, ffh);
    assert(!cudaMemset(keys, 0xa5, key_total));
    start = 14;
    assert(!cudaMemcpy(gpos, &start, sizeof(int), cudaMemcpyHostToDevice));
    cudaGraph_t kgraph;
    cudaGraphExec_t kexec;
    assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    write_index_nvfp4(fd, keys + size_t(2) * cap * ::nvfp4::KEY_STRIDE, n, 0, gpos, nullptr, 2);
    assert(!cudaStreamEndCapture(cudaStreamPerThread, &kgraph));
    assert(!cudaGraphInstantiate(&kexec, kgraph, 0));
    assert(!cudaGraphDestroy(kgraph));
    start = 19;
    assert(!cudaMemcpy(gpos, &start, sizeof(int), cudaMemcpyHostToDevice));
    assert(!cudaGraphLaunch(kexec, cudaStreamPerThread));
    assert(!cudaDeviceSynchronize());
    for (int r = 0; r < n; ++r)
        verify_key(2, 19 + r, r, ffh);
    assert(!cudaGraphExecDestroy(kexec));
    assert(!cudaFree(gpos));
    assert(!cudaFree(dlanes));
    assert(!cudaFree(fd));
    assert(!cudaFree(bd));
    assert(!cudaFree(keys));
    assert(!cudaFree(cache));
    assert(!cudaFree(pos));
    assert(!cudaFree(vd));
    assert(!cudaFree(kd));
}

static void test_nvfp4_cache() {
    auto *e = new Engine;
    e->nvfp4 = true;
    Session &src = e->sessions[0], &dst = e->sessions[1];
    constexpr int n = 5 * WINDOW + 5;
#ifdef NANO_PAGED_CONTEXT
    assert(!cudaSetDevice(0));
    assert(!cudaFree(nullptr));
    for (auto *s : {&src, &dst}) {
        assert(!init_pages(*s, true));
        assert(!reserve(*s, n, 0));
        assert(s->capacity == CONTEXT && s->nvfp4);
        assert(s->pages.mapped() == s->pages.tile());
    }
    assert(nc_paged_bytes() ==
           size_t(2) * src.pages.tile() *
               (9 * ::nvfp4::KV_ROW_BYTES + 9 * ::nvfp4::KEY_STRIDE));
#else
    src.capacity = 6 * WINDOW;
    dst.capacity = 5 * WINDOW;
    for (auto *s : {&src, &dst}) {
        s->nvfp4 = true;
        assert(!cudaMalloc(&s->data, cache_bytes(s->capacity, true)));
        assert(!reserve(*s, n, 0));
    }
#endif
    for (auto *s : {&src, &dst}) {
        auto *base = reinterpret_cast<uint8_t *>(s->data);
        auto *keys = reinterpret_cast<uint8_t *>(s->keys());
        for (int layer = 0; layer < 9; ++layer) {
            assert(!cudaMemset(base + size_t(layer) * s->capacity * ::nvfp4::KV_ROW_BYTES,
                               22, size_t(n + 1) * ::nvfp4::KV_ROW_BYTES));
            assert(!cudaMemset(keys + size_t(layer) * s->capacity * ::nvfp4::KEY_STRIDE, 22,
                               size_t(n + 1) * ::nvfp4::KEY_STRIDE));
        }
    }
    auto *src_base = reinterpret_cast<uint8_t *>(src.data);
    auto *src_keys = reinterpret_cast<uint8_t *>(src.keys());
    for (int layer = 0; layer < 9; ++layer) {
        assert(!cudaMemset(src_base + size_t(layer) * src.capacity * ::nvfp4::KV_ROW_BYTES,
                           1 + layer, size_t(n + 1) * ::nvfp4::KV_ROW_BYTES));
        assert(!cudaMemset(src_keys + size_t(layer) * src.capacity * ::nvfp4::KEY_STRIDE,
                           11 + layer, size_t(n + 1) * ::nvfp4::KEY_STRIDE));
    }
    std::vector<uint32_t> ids(n);
    src.ids.reset(new uint32_t[CONTEXT]{});
    assert(!cudaMemset(src.ws, 33, sizeof(Workspace)));
    std::memcpy(src.ids.get(), ids.data(), ids.size() * sizeof(uint32_t));
    src.exact = n;
    src.pos = n + 4;
    assert(nc_plan_checkpoints(src.lengths, SNAPSHOTS, 0, n, false));
    for (int i = 0; i < SNAPSHOTS; ++i)
        assert(!cudaMemset(src.saved + i, 1 + i, sizeof(Snapshot)));
    src.ready = true;
    float ms = -1;
    assert(!nc_clone_prefix(e, 0, 1, n, n, &ms));
    assert(ms >= 0 && !dst.ready);
    auto *dst_base = reinterpret_cast<uint8_t *>(dst.data);
    auto *dst_keys = reinterpret_cast<uint8_t *>(dst.keys());
    std::vector<uint8_t> a, b;
    for (int layer = 0; layer < 9; ++layer) {
        int kept = n - (layer == 8);
        for (int region = 0; region < 2; ++region) {
            size_t width = region ? ::nvfp4::KEY_STRIDE : ::nvfp4::KV_ROW_BYTES;
            const uint8_t *sp = region
                                    ? src_keys + size_t(layer) * src.capacity * width
                                    : src_base + size_t(layer) * src.capacity * width;
            const uint8_t *dp = region
                                    ? dst_keys + size_t(layer) * dst.capacity * width
                                    : dst_base + size_t(layer) * dst.capacity * width;
            a.resize(size_t(kept) * width);
            b.resize(size_t(kept) * width);
            assert(!cudaMemcpy(a.data(), sp, a.size(), cudaMemcpyDeviceToHost));
            assert(!cudaMemcpy(b.data(), dp, b.size(), cudaMemcpyDeviceToHost));
            assert(a == b);
            unsigned char sentinel = 0;
            assert(!cudaMemcpy(&sentinel, dp + size_t(kept) * width, 1,
                               cudaMemcpyDeviceToHost));
            assert(sentinel == 22);
        }
    }
    nc_close(e);
#ifdef NANO_PAGED_CONTEXT
    assert(nc_paged_bytes() == 0);
#endif
#ifndef NANO_PAGED_CONTEXT
    auto *g = new Engine;
    Session &s = g->sessions[0];
    s.nvfp4 = true;
    s.capacity = 4096;
    assert(!cudaMalloc(&s.data, cache_bytes(s.capacity, true)));
    auto *base = reinterpret_cast<uint8_t *>(s.data);
    for (int layer = 0; layer < 9; ++layer) {
        assert(!cudaMemset(base + size_t(layer) * s.capacity * ::nvfp4::KV_ROW_BYTES,
                           30 + layer, 100 * ::nvfp4::KV_ROW_BYTES));
        assert(!cudaMemset(reinterpret_cast<uint8_t *>(s.keys()) +
                               size_t(layer) * s.capacity * ::nvfp4::KEY_STRIDE,
                           50 + layer, 100 * ::nvfp4::KEY_STRIDE));
    }
    assert(!reserve(s, 8192, 100));
    assert(s.capacity >= 8192);
    base = reinterpret_cast<uint8_t *>(s.data);
    for (int layer = 0; layer < 9; ++layer) {
        std::vector<uint8_t> kv(100 * ::nvfp4::KV_ROW_BYTES),
            key(100 * ::nvfp4::KEY_STRIDE);
        assert(!cudaMemcpy(kv.data(),
                           base + size_t(layer) * s.capacity * ::nvfp4::KV_ROW_BYTES,
                           kv.size(), cudaMemcpyDeviceToHost));
        assert(!cudaMemcpy(key.data(),
                           reinterpret_cast<uint8_t *>(s.keys()) +
                               size_t(layer) * s.capacity * ::nvfp4::KEY_STRIDE,
                           key.size(), cudaMemcpyDeviceToHost));
        for (auto v : kv)
            assert(v == uint8_t(30 + layer));
        for (auto v : key)
            assert(v == uint8_t(50 + layer));
    }
    nc_close(g);
#endif
}

static void check_nvfp4_copy_rows(Session &dst, size_t kept, size_t length) {
    auto *kv = reinterpret_cast<uint8_t *>(dst.data);
    auto *keys = reinterpret_cast<uint8_t *>(dst.keys());
    for (int layer = 0; layer < 9; ++layer) {
        size_t copy = kept - (layer == 8); // the last draft pair depends on the next token
        size_t kv_off = size_t(layer) * dst.capacity * ::nvfp4::KV_ROW_BYTES;
        size_t key_off = size_t(layer) * dst.capacity * ::nvfp4::KEY_STRIDE;
        check_byte(kv + kv_off, 1 + layer);
        check_byte(kv + kv_off + (copy - 1) * ::nvfp4::KV_ROW_BYTES +
                       ::nvfp4::KV_ROW_BYTES - 1,
                   1 + layer);
        check_byte(kv + kv_off + copy * ::nvfp4::KV_ROW_BYTES, 22);
        check_byte(keys + key_off, 11 + layer);
        check_byte(keys + key_off + (copy - 1) * ::nvfp4::KEY_STRIDE + ::nvfp4::KEY_STRIDE - 1,
                   11 + layer);
        check_byte(keys + key_off + copy * ::nvfp4::KEY_STRIDE, 22);
    }
    (void)length;
}

static void fill_unaligned_cache(Session &s, size_t length, uint8_t kv_tag, uint8_t key_tag,
                                 int add) {
    auto *kv = reinterpret_cast<uint8_t *>(s.data);
    auto *keys = reinterpret_cast<uint8_t *>(s.keys());
    for (int layer = 0; layer < 9; ++layer) {
        assert(!cudaMemset(kv + size_t(layer) * s.capacity * ::nvfp4::KV_ROW_BYTES,
                           uint8_t(kv_tag + add * layer),
                           (length + 1) * ::nvfp4::KV_ROW_BYTES));
        assert(!cudaMemset(keys + size_t(layer) * s.capacity * ::nvfp4::KEY_STRIDE,
                           uint8_t(key_tag + add * layer),
                           (length + 1) * ::nvfp4::KEY_STRIDE));
    }
}

// Model-free unaligned prompt-end checkpoint contract: planning, NVFP4 clone
// row copies, snapshot byte lengths, unaligned exact replay and fail-closed
// guards. The full-model next-token/logit parity test lives in src/gpu_tests.rs.
static void test_unaligned_checkpoints() {
    constexpr size_t length = 883, extended = length + 3;
    size_t plan[SNAPSHOTS]{};
    assert(!plan_checkpoints(plan, SNAPSHOTS, length, extended, SNAPSHOTS));
    assert(plan_checkpoints(plan, SNAPSHOTS, 0, length, SNAPSHOTS));
    assert(plan[0] == length);
    for (int i = 1; i < SNAPSHOTS; ++i)
        assert(!plan[i]);
    assert(plan_checkpoints(plan, SNAPSHOTS, length, extended, SNAPSHOTS));
    assert(plan[0] == extended);
    for (int i = 1; i < SNAPSHOTS; ++i)
        assert(!plan[i]);

    // A shifted long suffix retains no invented shifted-grid intermediates.
    size_t shifted[SNAPSHOTS]{};
    assert(plan_checkpoints(shifted, SNAPSHOTS, 0, length, SNAPSHOTS));
    assert(plan_checkpoints(shifted, SNAPSHOTS, length, 4096, SNAPSHOTS));
    assert(shifted[0] == 0 && shifted[1] == 4096);
    for (int i = 2; i < SNAPSHOTS; ++i)
        assert(!shifted[i]);

    // Two-bank policy keeps the original aligned window and prompt end.
    size_t two[SNAPSHOTS]{};
    assert(plan_checkpoints(two, SNAPSHOTS, 0, 5000, 2));
    assert(two[0] == 5000 && two[1] == 4096);
    for (int i = 2; i < SNAPSHOTS; ++i)
        assert(!two[i]);
    assert(plan_checkpoints(two, SNAPSHOTS, 5000, 5003, 2));
    assert(two[0] == 5003 && two[1] == 4096);
    for (int i = 2; i < SNAPSHOTS; ++i)
        assert(!two[i]);

    auto *e = new Engine;
    e->nvfp4 = true;
    Session &src = e->sessions[0], &dst = e->sessions[1];
#ifdef NANO_PAGED_CONTEXT
    assert(!cudaSetDevice(0));
    assert(!cudaFree(nullptr));
    for (auto *s : {&src, &dst}) {
        assert(!init_pages(*s, true));
        assert(!reserve(*s, extended, 0));
    }
    assert(src.pages.mapped() == src.pages.tile());
#else
    for (auto *s : {&src, &dst}) {
        s->nvfp4 = true;
        s->capacity = 4096;
        assert(!cudaMalloc(&s->data, cache_bytes(s->capacity, true)));
        assert(!reserve(*s, extended, 0));
    }
#endif
    std::vector<uint32_t> ids(extended);
    for (size_t i = 0; i < ids.size(); ++i)
        ids[i] = uint32_t((i * 17 + 3) % VOCAB);
    std::memset(src.lengths, 0, sizeof(src.lengths));
    assert(plan_checkpoints(src.lengths, SNAPSHOTS, 0, length, SNAPSHOTS));
    size_t source_plan[SNAPSHOTS];
    std::copy_n(src.lengths, SNAPSHOTS, source_plan);
    for (int i = 0; i < SNAPSHOTS; ++i)
        assert(!cudaMemset(src.saved + i, 1 + i, sizeof(Snapshot)));
    assert(!cudaMemset(dst.saved, 0xee, sizeof(Snapshot) * SNAPSHOTS));
    assert(!cudaMemset(src.ws, 33, sizeof(Workspace)));
    assert(!cudaMemset(dst.ws, 9, sizeof(Workspace)));
    std::copy_n(ids.data(), length, src.ids.get());
    src.exact = int(length);
    src.prompt_length = int(length);
    src.pos = int(length);
    src.ready = true;
    fill_unaligned_cache(src, length, 1, 11, 1);
    fill_unaligned_cache(dst, length, 22, 22, 0);

    float ms = -1;
    assert(!nc_clone_prefix(e, 0, 1, length, extended, &ms));
    assert(ms >= 0);
    assert(!dst.ready && dst.cloned == int(length) && dst.exact == int(length));
    assert(std::memcmp(dst.lengths, source_plan, sizeof(source_plan)) == 0);
    assert(src.ready && src.pos == int(length) && src.exact == int(length));
    check_byte(src.ws->recurrent_state, 33);
    check_byte(src.saved, 1);
    check_byte(reinterpret_cast<uint8_t *>(dst.saved) + sizeof(Snapshot) - 1, 1);
    assert(!cudaDeviceSynchronize());
    check_nvfp4_copy_rows(dst, length, extended);

    // The unaligned prompt-end bank restores all saved fields at seq.exact.
    assert(!snapshot(dst, int(length), true, true));
    assert(!cudaDeviceSynchronize());
    check_byte(dst.ws->recurrent_state, 1);
    check_byte(reinterpret_cast<uint8_t *>(dst.ws->recurrent_state + GDP_BANK) - 1, 1);
    check_byte(dst.ws->history, 1);
    check_byte(reinterpret_cast<uint8_t *>(dst.ws->history + TAP_BANK) - 1, 1);
    check_byte(dst.ws->last, 1);
    check_byte(reinterpret_cast<uint8_t *>(dst.ws->last + D) - 1, 1);
    check_byte(dst.ws->logits, 1);
    check_byte(reinterpret_cast<uint8_t *>(dst.ws->logits + VOCAB) - 1, 1);
    check_byte(src.ws->recurrent_state, 33);

    // Unaligned exact replay restores the logits row and does not re-save.
    int out = -1;
    assert(!nc_part(e, 1, ids.data(), length, 0, length, 1, nullptr, &out, 0, 0, VOCAB, 1,
                    length));
    assert(out == 0 && dst.ready && dst.pos == int(length) && dst.exact == int(length));
    assert(std::memcmp(dst.lengths, source_plan, sizeof(source_plan)) == 0);
    check_byte(dst.saved, 1);
    check_byte(reinterpret_cast<uint8_t *>(dst.saved) + sizeof(Snapshot) - 1, 1);

    // Failure paths stay cold: wrong prefix IDs, missing bank, scores and
    // image patches never restore a checkpoint or publish a clone.
    assert(!nc_clone_prefix(e, 0, 1, length, extended));
    assert(!dst.ready && dst.cloned == int(length));
    std::vector<uint32_t> bad(ids.begin(), ids.begin() + length);
    bad[17] ^= 1;
    auto *error = nc_part(e, 1, bad.data(), length, 0, length, 1, nullptr, &out, 0, 0, VOCAB, 1,
                          length);
    assert(error && !std::strcmp(error, "unavailable prefix checkpoint"));
    dst.lengths[0] = 0;
    error = nc_part(e, 1, ids.data(), length, 0, length, 1, nullptr, &out, 0, 0, VOCAB, 1,
                    length);
    assert(error && !std::strcmp(error, "unavailable prefix checkpoint"));
    dst.lengths[0] = length;
    float scores[1] = {0};
    error = nc_part(e, 1, ids.data(), length, 0, length, 1, scores, &out, 0, 0, VOCAB, 1,
                    length);
    assert(error && !std::strcmp(error, "invalid prefix segment"));
    uint32_t position = 0;
    uint16_t visual = 0;
    error = nc_part(e, 1, ids.data(), extended, 0, length, 1, nullptr, &out, 0, 0, VOCAB, 1,
                    extended, &position, &visual, 1);
    assert(error && !std::strcmp(error, "invalid image block"));
    error = nc_part(e, 1, ids.data(), extended, 0, length, 0, nullptr, &out, 0, 0, VOCAB, 1,
                    extended);
    assert(error && !std::strcmp(error, "invalid prefix continuation"));

    // Clone validation and copy failures clear the destination state.
    src.lengths[0] = 0;
    error = nc_clone_prefix(e, 0, 1, length, extended);
    assert(error && !std::strcmp(error, "unavailable source checkpoint"));
    assert(!dst.ready && dst.cloned == 0 && dst.exact == 0);
    for (int i = 0; i < SNAPSHOTS; ++i)
        assert(!dst.lengths[i]);
    src.lengths[0] = length;
    src.exact = int(length - 1);
    error = nc_clone_prefix(e, 0, 1, length, extended);
    assert(error && !std::strcmp(error, "unavailable source checkpoint"));
    assert(!dst.ready && dst.cloned == 0);
    src.exact = int(length);
    assert(!nc_clone_prefix(e, 0, 1, length, extended));
    assert(dst.cloned == int(length));

#ifdef NANO_PAGE_TEST
    assert(!dst.pages.trim(0));
    dst.pages.fail_create_at = 0;
    error = nc_clone_prefix(e, 0, 1, length, extended);
    assert(error);
    assert(!dst.ready && dst.cloned == 0 && dst.exact == 0 && dst.pages.mapped() == 0);
    for (int i = 0; i < SNAPSHOTS; ++i)
        assert(!dst.lengths[i]);
    assert(!nc_clone_prefix(e, 0, 1, length, extended));
    assert(dst.cloned == int(length));
#endif
#ifdef NANO_PAGED_CONTEXT
    assert(!src.pages.trim(0));
    error = nc_clone_prefix(e, 0, 1, length, extended);
    assert(error && !std::strcmp(error, "unmapped source checkpoint"));
    assert(!dst.ready && dst.cloned == 0);
#endif
    nc_close(e);
#ifdef NANO_PAGED_CONTEXT
    assert(nc_paged_bytes() == 0);
#endif
    puts("Unaligned prompt-end plan, clone, exact replay and failures passed");
}

#ifdef NANO_PAGED_CONTEXT
// Unaligned NVFP4 row copies and reserve grow/trim across a VMM tile boundary.
static void test_unaligned_tile_checkpoints() {
    assert(!cudaSetDevice(0));
    assert(!cudaFree(nullptr));
    auto *e = new Engine;
    e->nvfp4 = true;
    Session &src = e->sessions[0], &dst = e->sessions[1];
    assert(!init_pages(src, true));
    assert(!init_pages(dst, true));
    const size_t tile = src.pages.tile();
    assert(tile > WINDOW && CONTEXT % tile == 0);
    const size_t length = tile + 3, extended = length + 3;
    assert(length < size_t(CONTEXT) && extended < size_t(CONTEXT));
    assert(!reserve(src, 883, 0));
    assert(src.pages.mapped() == tile);
    auto *src_kv = reinterpret_cast<uint8_t *>(src.data);
    auto *src_keys = reinterpret_cast<uint8_t *>(src.keys());
    assert(!cudaMemset(src_kv, 0x55, 16));
    assert(!cudaMemset(src_keys, 0x66, 16));
    assert(!reserve(src, length, 0));
    assert(src.pages.mapped() == 2 * tile);
    check_byte(src_kv, 0x55);
    check_byte(src_keys, 0x66);
    assert(!reserve(src, 883, 0));
    assert(src.pages.mapped() == tile);
    check_byte(src_kv, 0x55);
    check_byte(src_keys, 0x66);
    assert(!reserve(src, length, 0));
    assert(src.pages.mapped() == 2 * tile);
    assert(!reserve(dst, length, 0));
    assert(dst.pages.mapped() == 2 * tile);

    std::vector<uint32_t> ids(extended);
    for (size_t i = 0; i < ids.size(); ++i)
        ids[i] = uint32_t((i * 19 + 5) % VOCAB);
    std::memset(src.lengths, 0, sizeof(src.lengths));
    assert(plan_checkpoints(src.lengths, SNAPSHOTS, 0, length, SNAPSHOTS));
    assert(src.lengths[0] == length);
    assert(src.lengths[SNAPSHOTS - 1] == tile);
    bool partial_bank = false;
    for (int i = 0; i < SNAPSHOTS; ++i)
        if (src.lengths[i] && src.lengths[i] < length)
            partial_bank = true;
    assert(partial_bank);
    size_t source_plan[SNAPSHOTS];
    std::copy_n(src.lengths, SNAPSHOTS, source_plan);
    for (int i = 0; i < SNAPSHOTS; ++i)
        assert(!cudaMemset(src.saved + i, 1 + i, sizeof(Snapshot)));
    assert(!cudaMemset(dst.saved, 0xee, sizeof(Snapshot) * SNAPSHOTS));
    assert(!cudaMemset(src.ws, 33, sizeof(Workspace)));
    assert(!cudaMemset(dst.ws, 9, sizeof(Workspace)));
    std::copy_n(ids.data(), length, src.ids.get());
    src.exact = int(length);
    src.prompt_length = int(length);
    src.pos = int(length);
    src.ready = true;
    fill_unaligned_cache(src, length, 1, 11, 1);
    fill_unaligned_cache(dst, length, 22, 22, 0);

    float ms = -1;
    assert(!nc_clone_prefix(e, 0, 1, length, extended, &ms));
    assert(ms >= 0 && !dst.ready && dst.cloned == int(length) && dst.exact == int(length));
    assert(std::memcmp(dst.lengths, source_plan, sizeof(source_plan)) == 0);
    assert(src.pages.mapped() == 2 * tile && dst.pages.mapped() == 2 * tile);
    assert(!cudaDeviceSynchronize());
    for (int i = 0; i < SNAPSHOTS; ++i) {
        size_t at = src.lengths[i];
        if (!at)
            continue;
        auto *saved = reinterpret_cast<uint8_t *>(dst.saved + i);
        check_byte(saved, 1 + i);
        if (at == length)
            check_byte(saved + sizeof(Snapshot) - 1, 1 + i);
        else {
            check_byte(saved + offsetof(Snapshot, logits), 0xee);
            check_byte(saved + sizeof(Snapshot) - 1, 0xee);
        }
    }
    for (int layer = 0; layer < 9; ++layer) {
        size_t copy = length - (layer == 8);
        auto *kv = reinterpret_cast<uint8_t *>(dst.data) +
                   size_t(layer) * dst.capacity * ::nvfp4::KV_ROW_BYTES;
        auto *keys = reinterpret_cast<uint8_t *>(dst.keys()) +
                     size_t(layer) * dst.capacity * ::nvfp4::KEY_STRIDE;
        check_byte(kv, 1 + layer);
        check_byte(kv + (tile - 1) * ::nvfp4::KV_ROW_BYTES + ::nvfp4::KV_ROW_BYTES - 1,
                   1 + layer);
        check_byte(kv + tile * ::nvfp4::KV_ROW_BYTES, 1 + layer);
        check_byte(kv + (copy - 1) * ::nvfp4::KV_ROW_BYTES + ::nvfp4::KV_ROW_BYTES - 1,
                   1 + layer);
        check_byte(kv + copy * ::nvfp4::KV_ROW_BYTES, 22);
        check_byte(keys, 11 + layer);
        check_byte(keys + (tile - 1) * ::nvfp4::KEY_STRIDE + ::nvfp4::KEY_STRIDE - 1,
                   11 + layer);
        check_byte(keys + tile * ::nvfp4::KEY_STRIDE, 11 + layer);
        check_byte(keys + (copy - 1) * ::nvfp4::KEY_STRIDE + ::nvfp4::KEY_STRIDE - 1,
                   11 + layer);
        check_byte(keys + copy * ::nvfp4::KEY_STRIDE, 22);
    }
    check_byte(src.ws->recurrent_state, 33);
    // Trim back to one tile around the unaligned start keeps the first tile.
    assert(!reserve(dst, 883, 0));
    assert(dst.pages.mapped() == tile);
    check_byte(reinterpret_cast<uint8_t *>(dst.data), 1);
    nc_close(e);
    assert(nc_paged_bytes() == 0);
    puts("Unaligned NVFP4 tile-boundary clone and reserve grow/trim passed");
}
#endif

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
        auto *error = nc_open(nullptr, 0, nullptr, nullptr, CONTEXT, 3, 6, false, false, false,
                              false, false, false, false, accelerated, accelerated, accelerated,
                              false, false, false, false, false);
        assert(error && !std::strcmp(error, "invalid cache configuration"));
    }
    assert(e->session_limit == 2);
    static_assert(SELECT_BYTES < (1200ULL << 20));
    static_assert(cache_bytes(CONTEXT, false) == PagedCache::bytes_for(false));
    static_assert(cache_bytes(CONTEXT, true) == PagedCache::bytes_for(true));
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
#ifdef NANO_PAGED_CONTEXT
    assert(nc_paged_bytes() == 0);
#endif
    puts("Prefix copies and exact replay passed");
    test_nvfp4_writers();
    test_unaligned_checkpoints();
    test_nvfp4_cache();
#ifdef NANO_PAGED_CONTEXT
    test_unaligned_tile_checkpoints();
#endif
    puts("NVFP4 cache writers, prefix copies, layer-8 rule and reserve growth passed");
}
