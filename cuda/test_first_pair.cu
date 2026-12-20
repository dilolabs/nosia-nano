#include "sparse.cuh"
#include "test_kv_nvfp4.cuh"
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

void check_nvfp4_attention(Prompt *p, cublasHandle_t handle);

void check_recurrence(Prompt *p) {
    auto *state = allocate<float>(GDP_SIZE), *mid = allocate<float>(GDP_SIZE);
    auto *final = allocate<float>(GDP_SIZE), *expected = allocate<float>(CHUNK * 1536);
    auto *saved = allocate<float>(GDP_SIZE);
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
    prompt_recurrent<<<dim3(8, 24), 64>>>(p->gdp, p->rows.v, p->coeff, final, expected, WINDOW);
    assert(!cudaMemcpyAsync(mid, final, GDP_SIZE * sizeof(float), cudaMemcpyDeviceToDevice,
                            cudaStreamPerThread));
    prompt_recurrent<<<dim3(8, 24), 64>>>(p->gdp + WINDOW * 24, p->rows.v + WINDOW * V,
                                          p->coeff + WINDOW * 24, final, expected + WINDOW * 1536,
                                          WINDOW);
    assert(!cudaDeviceSynchronize());
    assert(memcmp(mid, final, GDP_SIZE * sizeof(float)));
    GdpStream gdp;
    assert(!gdp.open());
    assert(!gdp.start(p->gdp, p->rows.v, p->coeff, state, p->rows.mixed, CHUNK, saved));
    assert(!gdp.join());
    assert(!cudaDeviceSynchronize());
    assert(!memcmp(expected, p->rows.mixed, CHUNK * 1536 * sizeof(float)));
    assert(!memcmp(state, final, GDP_SIZE * sizeof(float)));
    assert(!memcmp(saved, mid, GDP_SIZE * sizeof(float)));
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
    auto *ids = allocate<int>(WINDOW * WINDOW);
    cublasHandle_t handle;
    assert(!cublasCreate(&handle));
    for (int i = 0; i < CHUNK * 4096; ++i)
        p->result[i] = BF(((i * 7 + i / 57) % 601 - 300) / 256.f);
    for (int i = 0; i < CHUNK * 512; ++i)
        kv[i] = BF(((i * 19 + i / 43) % 457 - 228) / 256.f);
    for (int i = 0; i < WINDOW; ++i)
        for (int j = 0; j < WINDOW; ++j)
            ids[i * WINDOW + j] = j + (i + 1) * (j + 1) / WINDOW;
    constexpr size_t half = WINDOW * 4096 * sizeof(BF);
    Gemm g{handle, p, WINDOW};
    g.attend(p->result, kv, p->input);
    assert(!g.status);
    assert(!cudaMemcpy(expected, p->input, half, cudaMemcpyDeviceToDevice));
    assert(!cudaMemcpy(p->result, p->result + WINDOW * 4096, half, cudaMemcpyDeviceToDevice));
    fast_attend(g, kv, ids);
    assert(!cudaMemcpy(expected + WINDOW * 4096, p->input, half, cudaMemcpyDeviceToDevice));
    assert(!cudaDeviceSynchronize());
    for (int i = 0; i < WINDOW * 4096; ++i)
        p->result[i] = BF(((i * 7 + i / 57) % 601 - 300) / 256.f);
    for (bool optimized : {false, true}) {
        g.n = CHUNK;
        assert(!cudaMemset(p->input, 255, 2 * half));
        first_pair_attention(g, kv, ids, optimized, optimized);
        assert(!g.status && g.n == CHUNK);
        assert(!cudaDeviceSynchronize());
        assert(!memcmp(p->input, expected, 2 * half));
    }
    check_nvfp4_attention(p, handle);
    assert(!cublasDestroy(handle));
    assert(!cudaFree(kv));
    assert(!cudaFree(ids));
    assert(!cudaFree(expected));
}
void check_nvfp4_attention(Prompt *p, cublasHandle_t handle) {
    auto *kv = allocate<BF>(CHUNK * 512);
    auto *oracle = allocate<BF>(CHUNK * 512);
    auto *nv = allocate<uint8_t>(CHUNK * ::nvfp4::KV_ROW_BYTES);
    auto *ids = allocate<int>(WINDOW * WINDOW);
    auto *ref = allocate<BF>(2 * WINDOW * 4096);
    auto *actual = allocate<BF>(2 * WINDOW * 4096);
    for (int i = 0; i < CHUNK * 4096; ++i)
        p->result[i] = BF(((i * 11 + i / 29) % 317 - 158) / 128.f);
    for (int i = 0; i < CHUNK * 512; ++i)
        kv[i] = BF(((i * 17 + i / 41) % 289 - 144) / 96.f);
    for (int i = 0; i < WINDOW; ++i)
        for (int j = 0; j < WINDOW; ++j)
            ids[i * WINDOW + j] = (j * 37 + i * 59 + j / 7) % CHUNK;
    quantize_contiguous_rows(kv, nv, CHUNK);
    int count = CHUNK * 512;
    dequantize_kv_nvfp4<<<(count + 255) / 256, 256>>>(nv, oracle, count);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    Gemm legacy{handle, p, CHUNK};
    first_pair_attention(legacy, oracle, ids, true, true);
    assert(legacy.status == CUBLAS_STATUS_SUCCESS);
    assert(cudaMemcpy(ref, p->input, 2 * WINDOW * 4096 * sizeof(BF),
                      cudaMemcpyDeviceToDevice) == cudaSuccess);
    Gemm packed{handle, p, CHUNK};
    first_pair_attention<true>(packed, nv, ids, true, true);
    assert(packed.status == CUBLAS_STATUS_SUCCESS);
    assert(cudaMemcpy(actual, p->input, 2 * WINDOW * 4096 * sizeof(BF),
                      cudaMemcpyDeviceToDevice) == cudaSuccess);
    assert(!memcmp(ref, actual, 2 * WINDOW * 4096 * sizeof(BF)));
    assert(cudaFree(actual) == cudaSuccess);
    assert(cudaFree(ref) == cudaSuccess);
    assert(cudaFree(ids) == cudaSuccess);
    assert(cudaFree(nv) == cudaSuccess);
    assert(cudaFree(oracle) == cudaSuccess);
    assert(cudaFree(kv) == cudaSuccess);
}

void check_cross_window_prefix(Prompt *p) {
    constexpr int prefix = 883, total = 2100, n = total - prefix;
    constexpr int dense = WINDOW - prefix, sparse = n - dense;
    static_assert(dense == 1165 && sparse == 52 && total <= CHUNK && n <= CHUNK);
    auto *kv = allocate<BF>(total * 512);
    auto *oracle = allocate<BF>(total * 512);
    auto *nv = allocate<uint8_t>(total * ::nvfp4::KV_ROW_BYTES);
    auto *ids = allocate<int>(sparse * WINDOW);
    auto *expected_bf = allocate<BF>(n * 4096);
    auto *expected_nv = allocate<BF>(n * 4096);
    auto *actual_nv = allocate<BF>(n * 4096);
    cublasHandle_t handle;
    assert(!cublasCreate(&handle));
    for (int i = 0; i < n * 4096; ++i)
        p->result[i] = BF(((i * 7 + i / 57) % 601 - 300) / 256.f);
    for (int i = 0; i < total * 512; ++i)
        kv[i] = BF(((i * 19 + i / 43) % 457 - 228) / 256.f);
    for (int i = 0; i < sparse; ++i)
        for (int j = 0; j < WINDOW; ++j)
            ids[i * WINDOW + j] = (j * 37 + i * 59 + j / 7) % total;
    quantize_contiguous_rows(kv, nv, total);
    int count = total * 512;
    dequantize_kv_nvfp4<<<(count + 255) / 256, 256>>>(nv, oracle, count);
    assert(!cudaDeviceSynchronize());
    constexpr size_t dense_bytes = size_t(dense) * 4096 * sizeof(BF);
    constexpr size_t sparse_bytes = size_t(sparse) * 4096 * sizeof(BF);
    constexpr size_t all_bytes = size_t(n) * 4096 * sizeof(BF);

    // BF reference: separate dense prefix attend + sparse suffix fast_attend.
    Gemm g{handle, p, dense};
    g.attend(p->result, oracle, p->input, prefix);
    assert(!g.status);
    assert(!cudaMemcpy(expected_bf, p->input, dense_bytes, cudaMemcpyDeviceToDevice));
    g.n = sparse;
    fast_attend(g, oracle, ids, true, true, dense);
    assert(!g.status);
    assert(!cudaMemcpy(expected_bf + size_t(dense) * 4096, p->input + size_t(dense) * 4096,
                       sparse_bytes, cudaMemcpyDeviceToDevice));
    assert(!cudaMemset(p->input, 0xff, all_bytes));
    g.n = n;
    first_pair_attention(g, oracle, ids, true, true, prefix);
    assert(!g.status && g.n == n);
    assert(!cudaDeviceSynchronize());
    assert(!memcmp(p->input, expected_bf, all_bytes));

    // NVFP4 reference: separate dense prefix attend + sparse suffix fast_attend.
    g.n = dense;
    g.attend(p->result, nv, p->input, prefix);
    assert(!g.status);
    assert(!cudaMemcpy(expected_nv, p->input, dense_bytes, cudaMemcpyDeviceToDevice));
    g.n = sparse;
    fast_attend<true>(g, nv, ids, true, true, dense);
    assert(!g.status);
    assert(!cudaMemcpy(expected_nv + size_t(dense) * 4096, p->input + size_t(dense) * 4096,
                       sparse_bytes, cudaMemcpyDeviceToDevice));
    assert(!cudaMemset(p->input, 0xff, all_bytes));
    g.n = n;
    first_pair_attention<true>(g, nv, ids, true, true, prefix);
    assert(!g.status && g.n == n);
    assert(!cudaMemcpy(actual_nv, p->input, all_bytes, cudaMemcpyDeviceToDevice));
    assert(!cudaDeviceSynchronize());
    assert(!memcmp(actual_nv, expected_nv, all_bytes));
    assert(!memcmp(actual_nv, expected_bf, all_bytes));

    assert(!cublasDestroy(handle));
    for (auto *ptr : {kv, oracle, expected_bf, expected_nv, actual_nv})
        assert(!cudaFree(ptr));
    assert(!cudaFree(ids));
    assert(!cudaFree(nv));
    printf("Cross-WINDOW prefix attention OK: prefix=%d dense=%d sparse=%d (BF and NVFP4)\n",
           prefix, dense, sparse);
}
} // namespace

int main() {
    static_assert(CHUNK == 2 * WINDOW);
    static_assert(valid_prefill_end(0, CHUNK, CHUNK, false));
    static_assert(valid_prefill_end(0, CHUNK, WINDOW, false));
    static_assert(!valid_prefill_end(0, CHUNK, CHUNK, true));
    static_assert(!valid_prefill_end(0, CHUNK - 1, CHUNK, false));
    static_assert(!valid_prefill_end(0, 3 * WINDOW, CHUNK, false));
    static_assert(!valid_prefill_end(WINDOW, 4 * WINDOW, CHUNK, false));
    static_assert(valid_prefill_end(0, CHUNK + 1, CHUNK, false));
    static_assert(valid_prefill_end(0, 8 * CHUNK, CHUNK, false));
    auto *p = allocate<Prompt>(1);
    check_recurrence(p);
    check_attention(p);
    check_cross_window_prefix(p);
    assert(!cudaFree(p));
    puts("First pair: both attention paths, 4096 rows, midpoint state, output and convolution "
         "history exact");
}
