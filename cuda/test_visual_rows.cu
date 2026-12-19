#include "mtp.cuh"
#include <cassert>
#include <cstdio>

template <typename T> T *alloc(size_t count) {
    T *p;
    assert(cudaMallocManaged(&p, sizeof(T) * count) == cudaSuccess);
    return p;
}

int main() {
    // Text, patch, break, patch. The final patch is MTP's lookahead only.
    auto ids = alloc<uint32_t>(4);
    auto table = alloc<BF>(13 * D);
    auto pixels = alloc<BF>(2 * D);
    auto overrides = alloc<const BF *>(4);
    auto streams = alloc<BF>(9 * D);
    auto hidden = alloc<float>(3 * D);
    auto pair = alloc<float>(6 * D);
    auto w = alloc<BF>(D);
    for (int i = 0; i < D; ++i) {
        w[i] = BF(1.f);
        pixels[i] = BF(-2.f);
        pixels[D + i] = BF(i % 2 ? 3.f : -3.f);
        for (int row = 0; row < 13; ++row)
            table[row * D + i] = BF(float(row));
        for (int row = 0; row < 3; ++row)
            hidden[row * D + i] = 4.f;
    }
    ids[0] = 1; ids[1] = 10; ids[2] = 12; ids[3] = 10;
    overrides[0] = overrides[2] = nullptr;
    overrides[1] = pixels; overrides[3] = pixels + D;
    embed<true><<<dim3(D / 256, 3), 256>>>(table, streams, ids, overrides);
    join_draft<true><<<6, 256>>>(table, ids + 1, hidden, w, w, pair, overrides + 1);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < 3 * D; ++i) {
        assert(float(streams[i]) == 1.f);
        assert(float(streams[i + 3 * D]) == -2.f);
        assert(float(streams[i + 6 * D]) == 12.f);
    }
    for (int i = 0; i < D; ++i) {
        assert(pair[i] == -1.f && pair[2 * D + i] == 1.f);
        assert(pair[4 * D + i] == (i % 2 ? 1.f : -1.f));
        for (int row = 1; row < 6; row += 2)
            assert(pair[row * D + i] == 1.f);
    }
    cudaFree(ids); cudaFree(table); cudaFree(pixels); cudaFree(overrides);
    cudaFree(streams); cudaFree(hidden); cudaFree(pair); cudaFree(w);
    puts("Visual target streams, separators and shifted MTP rows verified.");
}
