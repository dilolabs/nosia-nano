// Standalone VMM test on GB10; the largest allocation here covers three tiles.
#include "ops.cuh"
#include "pages.cuh"
#include <cassert>
#include <cstdio>

static void check(const char *error) {
    if (error) {
        fprintf(stderr, "%s\n", error);
        std::abort();
    }
}

__global__ void store_last(BF *input, int row, uint16_t tag) {
    int layer = threadIdx.x;
    reinterpret_cast<uint16_t *>(input)[kv_offset(layer, CONTEXT, row) + 511] = tag + layer;
    auto *keys = input + kv_offset(9, CONTEXT);
    reinterpret_cast<uint16_t *>(keys)[(size_t(layer) * CONTEXT + row) * 128 + 127] =
        tag + 10 + layer;
}

__global__ void store_last_nvfp4(uint8_t *base, int row, uint16_t tag) {
    int layer = threadIdx.x;
    size_t kv = (size_t(layer) * ::nvfp4::KV_ROW_BYTES) * CONTEXT +
                size_t(row) * ::nvfp4::KV_ROW_BYTES + ::nvfp4::KV_ROW_BYTES - 2;
    size_t key = (size_t(9) * ::nvfp4::KV_ROW_BYTES +
                  size_t(layer) * ::nvfp4::KEY_STRIDE) *
                     CONTEXT +
                 size_t(row) * ::nvfp4::KEY_STRIDE + ::nvfp4::KEY_STRIDE - 2;
    uint16_t a = tag + layer, b = tag + 10 + layer;
    memcpy(base + kv, &a, sizeof(a));
    memcpy(base + key, &b, sizeof(b));
}

static void verify_nvfp4(uint8_t *base, int row, uint16_t tag) {
    for (int layer = 0; layer < 9; ++layer) {
        uint16_t value = 0;
        size_t kv = (size_t(layer) * ::nvfp4::KV_ROW_BYTES) * CONTEXT +
                    size_t(row) * ::nvfp4::KV_ROW_BYTES + ::nvfp4::KV_ROW_BYTES - 2;
        size_t key = (size_t(9) * ::nvfp4::KV_ROW_BYTES +
                      size_t(layer) * ::nvfp4::KEY_STRIDE) *
                         CONTEXT +
                     size_t(row) * ::nvfp4::KEY_STRIDE + ::nvfp4::KEY_STRIDE - 2;
        assert(!cudaMemcpy(&value, base + kv, sizeof(value), cudaMemcpyDeviceToHost));
        assert(value == tag + layer);
        assert(!cudaMemcpy(&value, base + key, sizeof(value), cudaMemcpyDeviceToHost));
        assert(value == tag + 10 + layer);
    }
}

static void verify(BF *base, int row, uint16_t tag) {
    BF *keys = base + kv_offset(9, CONTEXT);
    for (int layer = 0; layer < 9; ++layer) {
        uint16_t value = 0;
        assert(!cudaMemcpy(&value, base + kv_offset(layer, CONTEXT, row) + 511, sizeof(value),
                           cudaMemcpyDeviceToHost));
        assert(value == tag + layer);
        auto *key = keys + (size_t(layer) * CONTEXT + row) * 128;
        assert(!cudaMemcpy(&value, key + 127, sizeof(value), cudaMemcpyDeviceToHost));
        assert(value == tag + 10 + layer);
    }
}

int main() {
    static_assert(CONTEXT == 1048576);
    static_assert(kv_offset(8, CONTEXT) == (1ULL << 32));
    static_assert(PagedCache::bytes_for(false) == 12079595520ULL);
    static_assert(PagedCache::bytes_for(true) == 3472883712ULL);
    assert(!cudaSetDevice(0));
    assert(!cudaFree(nullptr));
    PagedCache a, b;
    check(a.open());
    check(b.open());
    auto *base = a.data();
    const int tile = a.tile();
    assert(base && base != b.data() && CONTEXT % tile == 0);
    assert(a.mapped() == 0 && a.grow(CONTEXT + 1) && a.grow(-1));
    check(a.grow(1));
    check(b.grow(tile));
    assert(a.mapped() == tile && b.mapped() == tile);
    store_last<<<1, 9>>>(base, tile - 1, 51);
    store_last<<<1, 9>>>(b.data(), tile - 1, 99);
    verify(base, tile - 1, 51);
    verify(b.data(), tile - 1, 99);
    // Fail after one completely new tile and seven individual planes.
    a.fail_create_at = 18 + 25;
    assert(a.grow(2 * tile + 1));
    assert(a.data() == base && a.mapped() == tile);
    verify(base, tile - 1, 51);
    check(a.grow(2 * tile + 1));
    assert(a.data() == base && a.mapped() == 3 * tile);
    verify(base, tile - 1, 51);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    store_last<<<1, 9>>>(base, 2 * tile, 42);
    assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
    assert(!cudaGraphInstantiate(&exec, graph, 0));
    assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
    verify(base, 2 * tile, 42);
    check(a.trim(1));
    assert(a.mapped() == tile && a.data() == base);
    check(a.grow(3 * tile));
    assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
    verify(base, 2 * tile, 42);
    assert(!cudaGraphExecDestroy(exec));
    assert(!cudaGraphDestroy(graph));
    check(a.trim(0));
    assert(a.data() == base && !a.mapped());
    // Exercise the final row of every plane without committing the middle 11 GiB.
    check(a.test_tail(true));
    store_last<<<1, 9>>>(base, CONTEXT - 1, 125);
    verify(base, CONTEXT - 1, 125);
    check(a.test_tail(false));
    check(a.grow(1));
    store_last<<<1, 9>>>(base, 0, 7);
    verify(base, 0, 7);
    verify(b.data(), tile - 1, 99);
    check(a.trim(0));
    check(b.trim(0));
    // Both the access grant and the rollback fail. The new plane still
    // owns memory until a full reset retries the unmap.
    check(a.grow(1));
    const size_t tile_bytes = size_t(tile) * 9 * 640 * sizeof(BF);
    a.fail_access = true;
    a.fail_unmap_at = 18;
    assert(a.grow(2 * tile));
    assert(a.mapped_bytes() == tile_bytes + size_t(tile) * 512 * sizeof(BF));
    assert(a.grow(1));
    check(a.trim(0));
    assert(!a.mapped_bytes());
    check(a.grow(2 * tile));
    a.fail_unmap_at = 34;
    assert(a.trim(tile));
    assert(a.mapped_bytes() == 2 * tile_bytes - size_t(tile) * 128 * sizeof(BF));
    assert(a.grow(tile));
    check(a.trim(0));
    check(a.grow(1));
    assert(a.data() == base && a.mapped_bytes() == tile_bytes);
    check(a.trim(0));
    check(b.trim(0));
    printf("VMM: %d rows per tile, %zu bytes virtual per session; rollback, isolation, "
           "graph replay, trim and position %d OK\n",
           tile, a.bytes(), CONTEXT - 1);
    PagedCache c, d;
    check(c.open(true));
    check(d.open(true));
    auto *nv_base = c.raw();
    const int nv_tile = c.tile();
    assert(c.kv_stride() == ::nvfp4::KV_ROW_BYTES && c.key_stride() == ::nvfp4::KEY_STRIDE);
    assert(c.bytes() == PagedCache::bytes_for(true));
    assert(nv_base && nv_base != d.raw() && CONTEXT % nv_tile == 0);
    assert(c.mapped() == 0 && c.grow(CONTEXT + 1) && c.grow(-1));
    check(c.grow(1));
    check(d.grow(nv_tile));
    assert(c.mapped() == nv_tile && d.mapped() == nv_tile);
    store_last_nvfp4<<<1, 9>>>(nv_base, nv_tile - 1, 51);
    store_last_nvfp4<<<1, 9>>>(d.raw(), nv_tile - 1, 99);
    verify_nvfp4(nv_base, nv_tile - 1, 51);
    verify_nvfp4(d.raw(), nv_tile - 1, 99);
    c.fail_create_at = 18 + 25;
    assert(c.grow(2 * nv_tile + 1));
    assert(c.raw() == nv_base && c.mapped() == nv_tile);
    verify_nvfp4(nv_base, nv_tile - 1, 51);
    check(c.grow(2 * nv_tile + 1));
    assert(c.raw() == nv_base && c.mapped() == 3 * nv_tile);
    verify_nvfp4(nv_base, nv_tile - 1, 51);
    cudaGraph_t nv_graph;
    cudaGraphExec_t nv_exec;
    assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    store_last_nvfp4<<<1, 9>>>(nv_base, 2 * nv_tile, 42);
    assert(!cudaStreamEndCapture(cudaStreamPerThread, &nv_graph));
    assert(!cudaGraphInstantiate(&nv_exec, nv_graph, 0));
    assert(!cudaGraphLaunch(nv_exec, cudaStreamPerThread));
    verify_nvfp4(nv_base, 2 * nv_tile, 42);
    check(c.trim(1));
    assert(c.mapped() == nv_tile && c.raw() == nv_base);
    check(c.grow(3 * nv_tile));
    assert(!cudaGraphLaunch(nv_exec, cudaStreamPerThread));
    verify_nvfp4(nv_base, 2 * nv_tile, 42);
    assert(!cudaGraphExecDestroy(nv_exec));
    assert(!cudaGraphDestroy(nv_graph));
    check(c.trim(0));
    assert(c.raw() == nv_base && !c.mapped());
    check(c.test_tail(true));
    store_last_nvfp4<<<1, 9>>>(nv_base, CONTEXT - 1, 125);
    verify_nvfp4(nv_base, CONTEXT - 1, 125);
    check(c.test_tail(false));
    check(c.grow(1));
    store_last_nvfp4<<<1, 9>>>(nv_base, 0, 7);
    verify_nvfp4(nv_base, 0, 7);
    verify_nvfp4(d.raw(), nv_tile - 1, 99);
    check(c.trim(0));
    check(d.trim(0));
    check(c.grow(1));
    const size_t nv_tile_bytes = size_t(nv_tile) * 9 * ::nvfp4::KV_ROW_BYTES +
                                 size_t(nv_tile) * 9 * ::nvfp4::KEY_STRIDE;
    c.fail_access = true;
    c.fail_unmap_at = 18;
    assert(c.grow(2 * nv_tile));
    assert(c.mapped_bytes() == nv_tile_bytes + size_t(nv_tile) * ::nvfp4::KV_ROW_BYTES);
    assert(c.grow(1));
    check(c.trim(0));
    assert(!c.mapped_bytes());
    check(c.grow(2 * nv_tile));
    c.fail_unmap_at = 34;
    assert(c.trim(nv_tile));
    assert(c.mapped_bytes() ==
           2 * nv_tile_bytes - size_t(nv_tile) * ::nvfp4::KEY_STRIDE);
    assert(c.grow(nv_tile));
    check(c.trim(0));
    check(c.grow(1));
    assert(c.raw() == nv_base && c.mapped_bytes() == nv_tile_bytes);
    check(c.trim(0));
    printf("VMM NVFP4: %d rows per tile, %zu bytes virtual per session; layout, rollback, "
           "isolation, graph replay, trim and position %d OK\n",
           nv_tile, c.bytes(), CONTEXT - 1);
}
