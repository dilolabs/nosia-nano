#include "prefill.cuh"
#define CHECK_SPARSE_REFERENCE
#include "long.cuh"
#include "sparse.cuh"
#include "test_kv_nvfp4.cuh"
#include <cassert>
#include <cstdio>

template <typename T> T *allocate(size_t count) {
    T *p;
    assert(cudaMallocManaged(&p, sizeof(T) * count) == cudaSuccess);
    assert(cudaMemset(p, 0, sizeof(T) * count) == cudaSuccess);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    return p;
}

int main() {
    // The first window has values of 1, the selected window only values of 3.
    constexpr int n = 65;
    auto kv = allocate<float>(2 * WINDOW * 512);
    auto indices = allocate<int>(n * WINDOW);
    auto p = allocate<Prompt>(1);
    for (int i = 0; i < n * WINDOW; i++)
        indices[i] = WINDOW + i % WINDOW;
    for (int i = 0; i < 2 * WINDOW; i++)
        std::fill_n(kv + i * 512 + 256, 256, i < WINDOW ? 1.f : 3.f);
    cublasHandle_t handle;
    assert(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS);
    Gemm g{handle, p, n};
    auto tmp = allocate<BF>(ATTN_TILE * WINDOW * 512);
    auto compact = allocate<BF>(2 * WINDOW * 512);
    cast_rows<<<4 * WINDOW, 256>>>(kv, compact, 2 * WINDOW * 512);
    fast_attend(g, compact, indices);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(g.status == CUBLAS_STATUS_SUCCESS);
    for (int i = 0; i < 4096 * n; i++)
        assert(float(p->input[i]) == 3.f);
    attention<<<dim3(16, n), 256>>>(p->rows.q, compact, p->rows.mixed, 2 * WINDOW - n + 1, nullptr,
                                    indices);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < 4096 * n; i++)
        assert(p->rows.mixed[i] == 3.f);
    // Cross a tile boundary with irregular keys and nonzero heads. Compare
    // to gathered cuBLAS and the same stable BF16 softmax.
    for (int i = 0; i < 2 * WINDOW * 512; ++i)
        kv[i] = float(BF(((i * 13 + i / 31) % 97 - 48) * 0.03125f));
    for (int i = 0; i < n * 4096; ++i)
        p->result[i] = BF(((i * 23 + i / 71) % 73 - 36) * 0.03125f);
    for (int i = 0; i < n * WINDOW; ++i)
        indices[i] = (i * 73 + i / WINDOW * 59) % (2 * WINDOW);
    cast_rows<<<4 * WINDOW, 256>>>(kv, compact, 2 * WINDOW * 512);
    sparse_attend(g, kv, indices, tmp);
    assert(g.status == CUBLAS_STATUS_SUCCESS);
    auto ref = allocate<BF>(4096 * n);
    assert(cudaMemcpy(ref, p->input, sizeof(BF) * 4096 * n, cudaMemcpyDeviceToDevice) ==
           cudaSuccess);
    fast_attend(g, compact, indices);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    float worst = 0;
    for (int i = 0; i < n * 4096; i++) {
        assert(isfinite(float(p->input[i])));
        worst = fmaxf(worst, fabsf(float(p->input[i]) - float(ref[i])));
    }
    printf("Sparse attention vs cuBLAS: max error %g\n", worst);
    assert(worst <= .001f);
    // Both paths must agree exactly including the 65th row, which starts a new tile.
    size_t bytes = sizeof(BF) * 4096 * n;
    assert(cudaMemcpy(ref, p->input, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess);
    assert(cudaMemset(p->input, 0xff, bytes) == cudaSuccess);
    assert(cudaMemset(p->rows.mixed, 0xff, 4096 * n * sizeof(float)) == cudaSuccess);
    fast_attend(g, compact, indices, true);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(g.status == CUBLAS_STATUS_SUCCESS);
    assert(!memcmp(ref, p->input, bytes));
    puts("Sparse attention: 65 rows identical with double buffering");
    static_assert(!stage_queries(false, 4096));
    static_assert(stage_queries(true, 4096));
    static_assert(!stage_queries(true, 4097));
    static_assert(!stage_queries(true, WINDOW));
    for (bool pv : {false, true}) {
        assert(cudaMemset(p->input, 0xff, bytes) == cudaSuccess);
        assert(cudaMemset(p->rows.mixed, 0xff, 4096 * n * sizeof(float)) == cudaSuccess);
        fast_attend(g, compact, indices, pv, true);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(g.status == CUBLAS_STATUS_SUCCESS);
        assert(!memcmp(ref, p->input, bytes));
    }
    puts("Sparse attention: staged queries exact on both PV paths");
    auto *nv = allocate<uint8_t>(2 * WINDOW * ::nvfp4::KV_ROW_BYTES);
    auto *oracle = allocate<BF>(2 * WINDOW * 512);
    auto *ref_nv = allocate<BF>(4096 * n);
    auto *actual_nv = allocate<BF>(4096 * n);
    quantize_contiguous_rows(compact, nv, 2 * WINDOW);
    int count = 2 * WINDOW * 512;
    dequantize_kv_nvfp4<<<(count + 255) / 256, 256>>>(nv, oracle, count);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < n * 4096; ++i)
        p->result[i] = BF(((i * 23 + i / 71) % 73 - 36) * 0.03125f);
    for (bool buffered : {false, true}) {
        for (bool staged : {false, true}) {
            g.n = n;
            g.status = CUBLAS_STATUS_SUCCESS;
            fast_attend(g, oracle, indices, buffered, staged);
            assert(g.status == CUBLAS_STATUS_SUCCESS);
            assert(cudaMemcpy(ref_nv, p->input, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess);
            g.status = CUBLAS_STATUS_SUCCESS;
            fast_attend<true>(g, nv, indices, buffered, staged);
            assert(g.status == CUBLAS_STATUS_SUCCESS);
            assert(cudaMemcpy(actual_nv, p->input, bytes, cudaMemcpyDeviceToDevice) ==
                   cudaSuccess);
            assert(!memcmp(ref_nv, actual_nv, bytes));
        }
    }
    puts("Sparse attention NVFP4: sparse and staged queries exact on both PV paths");
    cudaFree(actual_nv);
    cudaFree(ref_nv);
    cudaFree(oracle);
    cudaFree(nv);
    cudaFree(ref);
    cudaFree(compact);
    auto logit = allocate<float>(n * VOCAB);
    auto lp = allocate<float>(n);
    for (int i = 0; i < n; ++i) {
        p->ids[i] = VOCAB - 1 - i;
        logit[i * VOCAB + p->ids[i]] = 10.f * i;
    }
    prompt_logprob<<<n, 512>>>(logit, p->ids, lp);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < n; ++i)
        assert(fabs(lp[i] + log1p((VOCAB - 1) * exp(-10. * i))) < 0.00001);
    cudaFree(lp);
    cudaFree(logit);
    cudaFree(tmp);
    cublasDestroy(handle);
    cudaFree(p);
    cudaFree(indices);
    cudaFree(kv);
    puts("Long OK: sparse MQA and next-token log probabilities");
}
