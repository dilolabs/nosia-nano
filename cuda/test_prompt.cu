#include "prefill.cuh"
#include "test_kv_nvfp4.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

template <class T> T *allocate(size_t count) {
    T *ptr;
    assert(cudaMallocManaged(&ptr, count * sizeof(T)) == cudaSuccess);
    assert(cudaMemset(ptr, 0, count * sizeof(T)) == cudaSuccess);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    return ptr;
}

void check_fp4(int n) {
    constexpr int m = 256, k = 768;
    auto weights = allocate<BF>(m * k);
    auto inputs = allocate<BF>(n * k);
    auto output = allocate<BF>(n * m);
    auto data = allocate<uint8_t>(fp4_bytes(m, k) + fp4_bytes(n, k));
    auto tmp = allocate<uint8_t>(LT_WORKSPACE);
    // Exactly representable scales and products, including different scales
    // on either side of all 16-element, 64-element and 128-row boundaries.
    for (int i = 0; i < m; i++) {
        int c = (i * 43) % k;
        weights[i * k + c] = BF((i % 2 ? -6 : 6) * ldexpf(1.f, i % 7 - 8));
    }
    for (int t = 0; t < n; t++)
        for (int c = 0; c < k; c++)
            inputs[t * k + c] =
                BF((c % 16 == 0 ? 6 : (c % 7 - 3)) * ldexpf(1.f, (t * 13 + c / 16) % 8 - 3));
    auto a = pack_fp4<64>(weights, data, m, k);
    auto b = pack_fp4<4>(inputs, data + fp4_bytes(m, k), n, k);
    cublasLtHandle_t handle;
    assert(cublasLtCreate(&handle) == CUBLAS_STATUS_SUCCESS);
    assert(fp4_gemm(handle, tmp, a, b, output, m, n, k) == CUBLAS_STATUS_SUCCESS);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < m; i++) {
        int c = (i * 43) % k;
        for (int t = 0; t < n; t++)
            assert(float(output[t * m + i]) ==
                   float(weights[i * k + c]) * float(inputs[t * k + c]));
    }
    assert(cublasLtDestroy(handle) == CUBLAS_STATUS_SUCCESS);
    for (auto ptr : {weights, inputs, output})
        cudaFree(ptr);
    cudaFree(data);
    cudaFree(tmp);
}

template <bool Activate> void check_packing(int n, int k) {
    auto x = allocate<BF>(n * k), tmp = allocate<BF>(n * k);
    auto ref = allocate<uint8_t>(fp4_bytes(n, k));
    auto dst = allocate<uint8_t>(fp4_bytes(n, k));
    for (int i = 0; i < n * k; ++i) {
        int exponent = (i / 16 * 11 + i / 1024) % 18 - 14;
        x[i] = BF(i / 32 % 9 ? ldexpf(float((i * 13 + i / 11) % 127 - 63), exponent) : 0.f);
    }
    if constexpr (Activate)
        prompt_activation<<<n * k / 128, 128>>>(x, tmp);
    else {
        auto f = allocate<float>(n * k);
        cast_rows<<<n * k / 256, 256>>>(x, f, n * k);
        dynamic_mx<<<n * k / 128, 128>>>(f);
        cast_rows<<<n * k / 256, 256>>>(f, tmp, n * k);
        cudaFree(f);
    }
    pack_fp4<4>(tmp, ref, n, k);
    pack_fp4<4, true, Activate>(x, dst, n, k);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(!memcmp(ref, dst, fp4_bytes(n, k)));
    cudaFree(x);
    cudaFree(tmp);
    cudaFree(ref);
    cudaFree(dst);
}

void check_attention(int n) {
    auto kv = allocate<float>(n * 512), q = allocate<float>(n * 4096);
    auto ref = allocate<float>(n * 4096), actual = allocate<float>(n * 4096);
    auto p = allocate<Prompt>(1);
    for (int i = 0; i < n * 512; i++)
        kv[i] = float(BF(((i * 13 + i / 31) % 97 - 48) * 0.03125f));
    for (int i = 0; i < n * 4096; i++)
        q[i] = float(BF(((i * 23 + i / 71) % 73 - 36) * 0.03125f));
    attention<4><<<dim3(4, n), 256>>>(q, kv, ref, 1);
    cublasHandle_t handle;
    assert(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS);
    Gemm gemm{handle, p, n};
    auto run = [&] {
        auto *query = p->result;
        cast_rows<<<n * 16, 256>>>(q, query, n * 4096);
        gemm.attend(query, kv, p->input);
        cast_rows<<<n * 16, 256>>>(p->input, actual, n * 4096);
    };
    run();
    assert(gemm.status == CUBLAS_STATUS_SUCCESS);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < n * 4096; i++)
        assert(fabsf(actual[i] - ref[i]) <= 0.01f);
    // Future values must have no effect, even inside a score tile.
    int start = n / 2;
    for (int i = start * 512; i < n * 512; i++)
        kv[i] = 128.f;
    memcpy(ref, actual, sizeof(float) * 4096 * start);
    assert(cudaMemset(p->input, 0xff, sizeof(BF) * 4096 * n) == cudaSuccess);
    run();
    assert(gemm.status == CUBLAS_STATUS_SUCCESS);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(!memcmp(ref, actual, sizeof(float) * 4096 * start));
    // NVFP4 cache: both scalar attention and dense cuBLAS scratch paths.
    for (int i = 0; i < n * 512; i++)
        kv[i] = float(BF(((i * 13 + i / 31) % 97 - 48) * 0.03125f));
    auto *nv = allocate<uint8_t>(size_t(n) * ::nvfp4::KV_ROW_BYTES);
    auto *oracle = allocate<BF>(size_t(n) * 512);
    quantize_contiguous_rows(kv, nv, n);
    int count = n * 512;
    dequantize_kv_nvfp4<<<(count + 255) / 256, 256>>>(nv, oracle, count);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    attention<4><<<dim3(4, n), 256>>>(q, oracle, ref, 1);
    attention_nvfp4<4><<<dim3(4, n), 256>>>(q, nv, actual, 1);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(!memcmp(ref, actual, sizeof(float) * n * 4096));
    cast_rows<<<n * 16, 256>>>(q, p->result, n * 4096);
    gemm.attend(p->result, oracle, p->input);
    cast_rows<<<n * 16, 256>>>(p->input, ref, n * 4096);
    gemm.attend(p->result, nv, p->input);
    cast_rows<<<n * 16, 256>>>(p->input, actual, n * 4096);
    assert(gemm.status == CUBLAS_STATUS_SUCCESS);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(!memcmp(ref, actual, sizeof(float) * n * 4096));
    assert(cudaFree(oracle) == cudaSuccess);
    assert(cudaFree(nv) == cudaSuccess);
    assert(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS);
    for (auto ptr : {kv, q, ref, actual})
        cudaFree(ptr);
    cudaFree(p);
}

void check_attention_prefix(int prefix, int suffix) {
    int total = prefix + suffix;
    assert(prefix > 0 && suffix >= 2 && total <= WINDOW);
    auto kv = allocate<float>(size_t(total) * 512);
    auto q = allocate<float>(size_t(total) * 4096);
    auto ref = allocate<float>(size_t(suffix) * 4096);
    auto actual = allocate<float>(size_t(suffix) * 4096);
    auto full = allocate<float>(size_t(total) * 4096);
    auto p = allocate<Prompt>(1);
    for (int i = 0; i < total * 512; i++)
        kv[i] = float(BF(((i * 13 + i / 31) % 97 - 48) * 0.03125f));
    for (int i = 0; i < total * 4096; i++)
        q[i] = float(BF(((i * 23 + i / 71) % 73 - 36) * 0.03125f));
    attention<4><<<dim3(4, suffix), 256>>>(q + size_t(prefix) * 4096, kv, ref, prefix + 1);
    cublasHandle_t handle;
    assert(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS);
    // Compare resumed dense-prefix attention against scalar reference.
    Gemm gemm{handle, p, suffix};
    auto run_suffix = [&] {
        cast_rows<<<suffix * 16, 256>>>(q + size_t(prefix) * 4096, p->result, suffix * 4096);
        gemm.attend(p->result, kv, p->input, prefix);
        cast_rows<<<suffix * 16, 256>>>(p->input, actual, suffix * 4096);
    };
    run_suffix();
    assert(gemm.status == CUBLAS_STATUS_SUCCESS);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < suffix * 4096; i++)
        assert(fabsf(actual[i] - ref[i]) <= 0.01f);
    // Compare against one-shot cold dense attention sliced at the prefix.
    Gemm cold{handle, p, total};
    cast_rows<<<total * 16, 256>>>(q, p->result, total * 4096);
    cold.attend(p->result, kv, p->input, 0);
    cast_rows<<<total * 16, 256>>>(p->input, full, total * 4096);
    assert(cold.status == CUBLAS_STATUS_SUCCESS);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < suffix * 4096; i++)
        assert(fabsf(actual[i] - full[size_t(prefix) * 4096 + i]) <= 0.01f);
    // Future rows past the query position must have no effect on earlier outputs.
    int cut = suffix / 2;
    for (int i = (prefix + cut) * 512; i < total * 512; i++)
        kv[i] = 128.f;
    memcpy(ref, actual, sizeof(float) * 4096 * cut);
    assert(cudaMemset(p->input, 0xff, sizeof(BF) * 4096 * suffix) == cudaSuccess);
    run_suffix();
    assert(gemm.status == CUBLAS_STATUS_SUCCESS);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(!memcmp(ref, actual, sizeof(float) * 4096 * cut));
    // NVFP4 cache: bitwise parity against a dequantized BF16 oracle.
    for (int i = 0; i < total * 512; i++)
        kv[i] = float(BF(((i * 13 + i / 31) % 97 - 48) * 0.03125f));
    auto *nv = allocate<uint8_t>(size_t(total) * ::nvfp4::KV_ROW_BYTES);
    auto *oracle = allocate<BF>(size_t(total) * 512);
    quantize_contiguous_rows(kv, nv, total);
    int count = total * 512;
    dequantize_kv_nvfp4<<<(count + 255) / 256, 256>>>(nv, oracle, count);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    attention<4><<<dim3(4, suffix), 256>>>(q + size_t(prefix) * 4096, oracle, ref, prefix + 1);
    attention_nvfp4<4><<<dim3(4, suffix), 256>>>(q + size_t(prefix) * 4096, nv, actual, prefix + 1);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(!memcmp(ref, actual, sizeof(float) * suffix * 4096));
    cast_rows<<<suffix * 16, 256>>>(q + size_t(prefix) * 4096, p->result, suffix * 4096);
    gemm.attend(p->result, oracle, p->input, prefix);
    cast_rows<<<suffix * 16, 256>>>(p->input, ref, suffix * 4096);
    gemm.attend(p->result, nv, p->input, prefix);
    cast_rows<<<suffix * 16, 256>>>(p->input, actual, suffix * 4096);
    assert(gemm.status == CUBLAS_STATUS_SUCCESS);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(!memcmp(ref, actual, sizeof(float) * suffix * 4096));
    assert(cudaFree(oracle) == cudaSuccess);
    assert(cudaFree(nv) == cudaSuccess);
    assert(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS);
    for (auto ptr : {kv, q, ref, actual, full})
        cudaFree(ptr);
    cudaFree(p);
    printf("Dense prefix attention OK: prefix=%d suffix=%d (BF and NVFP4)\n", prefix, suffix);
}

// Compare all scale selectors, adjacent nibbles and odd-sized groups against
// the original BF16 products on exactly representable inputs.
template <bool Second> void check_mxfp4() {
    constexpr int n = 21, rows = 128, cols = Second ? 4096 : 768;
    constexpr int inputs = Second ? 10 * n : n;
    auto routes = allocate<Route>(n);
    auto groups = allocate<Groups>(1);
    auto x = allocate<BF>(inputs * cols);
    auto data = allocate<uint8_t>(inputs * expert_pitch(cols));
    auto w = allocate<uint8_t>(10 * rows * cols / 2);
    auto scales = allocate<uint8_t>(10 * rows * cols / 32);
    auto expected = allocate<BF>(10 * n * rows);
    for (int i = 0; i < 10 * n; i++)
        routes[i / 10].id[i % 10] = (i + i / 10) % 10;
    for (int i = 0; i < inputs * cols; i++) {
        float factor = ldexpf(1, (i / 32 + i / cols) % 4 - 5);
        x[i] = BF((i % 32 == 0 ? 6 : (i * 13 + i / 11) % 7 - 3) * factor);
    }
    for (int i = 0; i < 10 * rows * cols / 2; i++)
        w[i] = uint8_t(i * 177 + i / 13);
    for (int i = 0; i < 10 * rows * cols / 32; i++)
        scales[i] = 119 + (i + i / 7) % 4;
    pack_experts<cols><<<10 * rows / 8, 256>>>(w, scales);
    group_routes<<<1, 512>>>(routes, groups, n);
    grouped_mv<Second>
        <<<dim3(2, group_limit(n)), 128>>>(w, scales, x, groups, expected, rows, cols);
    quant_expert<cols><<<inputs * cols / 256, 128>>>(x, data);
    if constexpr (Second) {
        auto compact = allocate<BF>(10 * n * rows);
        grouped_fp4<true>
            <<<dim3(2, group_limit(n)), 128>>>(w, scales, data, groups, compact, rows, cols);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(!memcmp(compact, expected, 10 * n * rows * sizeof(BF)));
        sparse_w2::pack<<<dim3(10 * rows / 64, cols / 128), 256>>>(w);
        for (bool mx : {false, true}) {
            assert(!cudaMemset(compact, 255, 10 * n * rows * sizeof(BF)));
            if (mx)
                grouped_fp4<true, false, 16, false, false, true>
                    <<<dim3(2, group_limit(n)), 128>>>(w, scales, data, groups, compact, rows, cols);
            else
                grouped_mv<true, true>
                    <<<dim3(2, group_limit(n)), 128>>>(w, scales, x, groups, compact, rows, cols);
            assert(!cudaDeviceSynchronize());
            assert(!memcmp(compact, expected, 10 * n * rows * sizeof(BF)));
        }
        puts("In-place W2: BF16 and MXFP4 prefill bitwise equal");
    } else {
        auto ref = allocate<uint8_t>(10 * n * expert_pitch(rows));
        auto packed = allocate<uint8_t>(10 * n * expert_pitch(rows));
        quant_expert<rows><<<10 * n * rows / 256, 128>>>(expected, ref);
        grouped_fp4<false>
            <<<dim3(1, group_limit(n), 2), 128>>>(w, scales, data, groups, packed, rows, cols);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(!memcmp(packed, ref, 10 * n * expert_pitch(rows)));
    }
}

__global__ void init_streams(BF *streams, BF *update, BF *extra, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned bits = (i * 2654435761u) ^ (i >> 7);
    // Include a zero MX group in every row, with both signs of zero.
    bool zero = i % D < 32;
    BF v = BF(zero ? (i & 1 ? -0.f : 0.f)
                   : ldexpf(float(int(bits >> 24) - 128), i / 32 % 13 - 12));
    streams[i] = streams[3 * size + i] = v;
    if (i < size) {
        update[i] = zero ? v : BF((int(bits >> 16 & 255) - 128) * 0.016f);
        extra[i] = zero ? v : BF((int(bits >> 8 & 255) - 128) * 0.003f);
    }
}

template <class Launch> void bench_stream(int n, char next, bool route, Launch launch) {
    const char *enabled = std::getenv("NANO_BENCH_PREFILL");
    if (!enabled || std::strcmp(enabled, "1"))
        return;
    constexpr int repeats = 5;
    float ms[2][repeats];
    cudaEvent_t start, end;
    assert(!cudaEventCreate(&start));
    assert(!cudaEventCreate(&end));
    // Both streams have had one warmup. Advance them in lockstep and
    // alternate launch order. Include the pack, excluding the token check.
    for (int i = 0; i < repeats; ++i)
        for (int j = 0; j < 2; ++j) {
            int fused = (i + j) % 2;
            assert(!cudaEventRecord(start));
            launch(fused);
            assert(!cudaEventRecord(end));
            assert(!cudaEventSynchronize(end));
            assert(!cudaEventElapsedTime(&ms[fused][i], start, end));
        }
    for (auto &row : ms)
        std::sort(row, row + repeats);
    printf("prompt_stream + NVFP4 context=%d n=%d D=%d next=%c route=%d, %d runs min/median/max "
           "ms: base %.3f/%.3f/%.3f fused %.3f/%.3f/%.3f\n",
           CONTEXT, n, D, next, route, repeats, ms[0][0], ms[0][repeats / 2], ms[0][repeats - 1],
           ms[1][0], ms[1][repeats / 2], ms[1][repeats - 1]);
    assert(!cudaEventDestroy(start));
    assert(!cudaEventDestroy(end));
}

void check_stream(int n, bool extra, char next, bool route, bool enabled = true) {
    bool last = !next;
    int size = n * D;
    auto streams = allocate<BF>(6 * size);
    auto update = allocate<BF>(size), add = allocate<BF>(size);
    auto input = allocate<BF>(2 * size), shortcut = allocate<BF>(2 * size);
    auto weight = allocate<BF>(2 * D), gates = allocate<BF>(12);
    size_t bytes = fp4_bytes(n, D);
    auto low = allocate<uint8_t>(2 * bytes);
    // Use the ordinary final normalization and BF16 matvec with a small
    // synthetic vocabulary, so the test stays independent of the model.
    constexpr int tokens = 256;
    auto head = allocate<BF>(tokens * D);
    auto hidden = allocate<float>(D), logits = allocate<float>(2 * tokens);
    for (int i = 0; i < tokens * D; ++i)
        head[i] = BF(((i * 23 + i / 31) % 193 - 96) * 0.003f);
    for (int i = 0; i < 2 * D; ++i)
        weight[i] = BF(((i * 13 + i / 43) % 101 - 50) * 0.037f);
    for (int i = 0; i < 12; ++i)
        gates[i] = BF(((i * 7 + n) % 19 - 9) * 0.37f);
    if (n == 31) {
        gates[0] = BF(-96.f);
        gates[4] = BF(96.f);
    }
    assert(!cudaMemset(low, 0xa5, 2 * bytes));
    init_streams<<<3 * size / 256, 256>>>(streams, update, add, size);
    auto launch = [&](int fused) {
        if (!fused) {
            prompt_stream<<<n, 256>>>(streams, gates, gates + 3, update, extra ? add : nullptr,
                                      last ? nullptr : gates + 6, last ? nullptr : weight, input,
                                      next != 'M', route ? gates + 9 : nullptr,
                                      route ? weight + D : nullptr, shortcut);
            if (!last)
                pack_fp4<4>(input, low, n, D);
            return;
        }
        auto out = prepare_prompt_stream(
            n, streams + 3 * size, gates, gates + 3, update, extra ? add : nullptr,
            last ? nullptr : gates + 6, last ? nullptr : weight, input + size, next,
            route ? gates + 9 : nullptr, route ? weight + D : nullptr, shortcut + size,
            enabled ? low + bytes : nullptr);
        if (enabled && !last) {
            assert(out.values == low + bytes);
            assert(out.scales == out.values + (n + 127) / 128 * 128 * (D / 2));
        } else {
            assert(!out.values && !out.scales);
            if (!last)
                pack_fp4<4>(input + size, low + bytes, n, D);
        }
    };
    launch(0);
    launch(1);
    if (n == WINDOW || n == CHUNK)
        bench_stream(n, next, route, launch);
    for (int fused : {0, 1}) {
        norm<D><<<1, 256>>>(streams + fused * 3 * size + (n - 1) * 3 * D, gates + 6, weight,
                            hidden);
        matvec<true><<<tokens / 8, 256>>>(head, hidden, logits + fused * tokens, tokens, D);
    }
    assert(!cudaDeviceSynchronize());
    assert(!memcmp(streams, streams + 3 * size, 3 * size * sizeof(BF)));
    assert(!memcmp(shortcut, shortcut + size, size * sizeof(BF)));
    assert(!memcmp(low, low + bytes, bytes));
    if (enabled && (next == 'E' || next == '-'))
        assert(std::all_of(input + size, input + 2 * size, [](BF v) { return float(v) == 0; }));
    else
        assert(!memcmp(input, input + size, size * sizeof(BF)));
    assert(!memcmp(logits, logits + tokens, tokens * sizeof(float)));
    auto token = [](float *p) { return std::max_element(p, p + tokens) - p; };
    assert(std::all_of(logits, logits + tokens, [](float v) { return std::isfinite(v); }));
    assert(logits[token(logits)] > 0);
    assert(token(logits) == token(logits + tokens));
    void *buffers[] = {streams, update, add, input, shortcut, weight, gates, low, head, hidden,
                       logits};
    for (auto ptr : buffers)
        assert(!cudaFree(ptr));
}

int main(int argc, char **argv) {
    for (int n : {1, 31, 127, 128, 129, WINDOW - 1, WINDOW, CHUNK}) {
        check_stream(n, true, 'M', true);   // expert to mixer, with routing shortcut
        check_stream(n, false, 'E', false); // mixer to expert, MXFP8 activation
    }
    check_stream(2016, true, '*', true); // expert to attention
    check_stream(17, false, 'M', false);
    check_stream(63, false, '-', false);
    check_stream(33, false, 0, false); // final residual only
    check_stream(129, false, 'E', false, false); // disabled: BF16 then standalone pack
    puts("prompt_stream OK: exact residuals, normalization, shortcuts, NVFP4 bytes and synthetic IDs");
    for (int n : {1, 129, 2016, 2047}) {
        check_packing<true>(n, 4096);
        check_packing<true>(n, 12288);
        check_packing<false>(n, 4096);
    }
    check_mxfp4<false>();
    check_mxfp4<true>();
    for (int n : {1, 31, 129, 2016, 2047})
        check_fp4(n);
    // The attention fixture alone allocates a complete Prompt (>1 GiB).
    if (!(argc == 2 && !std::strcmp(argv[1], "--fp4"))) {
        for (int n : {1, 133, 2047})
            check_attention(n);
        check_attention_prefix(883, 3);
        check_attention_prefix(133, 75);
    }
    puts("Prompt OK: NVFP4 scales and cuBLASLt");
}
