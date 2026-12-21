#include "long.cuh"
#include <cassert>
#include <cstdio>

template <typename T> T *alloc(size_t count) {
    T *p;
    assert(!cudaMallocManaged(&p, sizeof(T) * count));
    return p;
}

__global__ void randomize(BF *p, unsigned seed) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned x = i ^ seed;
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    p[i] = BF(ldexpf(float(int(x % 255) - 127), int(x >> 29) - 13));
}

int main() {
    static_assert(sizeof(Prompt) <= 2ULL << 30, "bound prompt memory including wide prefill");
    printf("capacity=%d prompt_bytes=%zu index_bytes=%zu\n", CHUNK, sizeof(Prompt),
           sizeof(IndexBuffers));
    auto *p = alloc<Prompt>(1);
    auto *w = alloc<BF>(12288 * D);
    auto *weight = alloc<uint8_t>(fp4_bytes(12288, D));
    auto *expected = alloc<float>(CHUNK * 12288), *actual = alloc<float>(CHUNK * 12288);
    randomize<<<CHUNK * 12288 / 256, 256>>>(p->input, 73);
    randomize<<<12288 * D / 256, 256>>>(w, 58);
    cublasHandle_t handle;
    cublasLtHandle_t lt;
    assert(!cublasCreate(&handle));
    assert(!cublasLtCreate(&lt));
    bool exact = true;
    auto check = [&](int m, int k, bool fp4, bool full = false, int count = CHUNK, int split = 0) {
        Nvfp4 packed = fp4 ? pack_fp4<64>(w, weight, m, k) : Nvfp4{};
        auto run = [&](float *out, int n) {
            for (int i = 0; i < count; i += n) {
                Gemm gemm{handle, p, std::min(n, count - i)};
                gemm.lt = lt;
                if (fp4) {
                    gemm.low_input = pack_fp4<4>(p->input + i * k, p->low, gemm.n, k);
                    gemm.low_project(packed, out + i * m, m, k, p->result);
                } else {
                    gemm.project(w, out + i * m, m, k, full, nullptr, p->input + i * k);
                }
                assert(!gemm.status);
            }
        };
        run(expected, split ? split : count == CHUNK ? WINDOW : PAIR_ROWS);
        run(actual, count);
        assert(!cudaDeviceSynchronize());
        int diff = 0;
        if (memcmp(expected, actual, sizeof(float) * count * m)) {
            exact = false;
            for (int i = 0; i < count * m; i++)
                diff += expected[i] != actual[i];
        }
        printf("%d rows %s %d x %d : %d differences\n", count,
               fp4 ? "fp4" : full ? "router" : "bf16", m, k, diff);
    };
    for (int m : {4, 24, 72, 128, 256, 512, 768, 1536, 3072, 4096})
        check(m, D, false);
    check(512, D, false, true);
    check(D, 768, false);
    check(D, D * 2, false);
    for (int m : {1536, 3072, 4096, 4608, 9216, 12288})
        check(m, D, true);
    for (int k : {1536, 4096, 12288})
        check(D, k, true);
    // The same rows must project identically at a prompt endpoint, in a
    // short resumed suffix, and in a single cold pass.
    for (int m : {4, 24, 72, 128, 256, 512, 768})
        check(m, D, false, false, 886, 883);
    check(512, D, false, true, 886, 883);
    check(D, 2 * D, false, false, 883, 882);
    check(D, 12288, true, false, WINDOW, 883);
    if (CHUNK > PAIR_ROWS) {
        // The first window has no sparse queries. The last row has no MTP pair.
        check(512, D, false, false, CHUNK - WINDOW);
        check(D, 2 * D, false, false, CHUNK - 1);
        for (int m : {128, 256})
            check(m, D, false, false, CHUNK - 1);
    }
    assert(!cublasDestroy(handle));
    assert(!cublasLtDestroy(lt));
    assert(!cudaFree(w));
    assert(!cudaFree(weight));
    assert(!cudaFree(expected));
    assert(!cudaFree(actual));
    assert(!cudaFree(p));
    return !exact;
}
