#include "mtp.cuh"
#include "prefill.cuh"
#include <cassert>
#include <cstdio>

template <class T> T *zero(int n) {
    T *p;
    assert(cudaMallocManaged(&p, sizeof(T) * n) == cudaSuccess);
    assert(cudaMemset(p, 0, sizeof(T) * n) == cudaSuccess);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    return p;
}

__global__ void pair_table(unsigned *out) {
    uint8_t byte = threadIdx.x;
    for (int i = 0; i < 3; i++)
        out[256 * i + byte] = expert_pair(&byte, 0, ue8m0(116 + i));
}

void check_pairs() {
    auto bits = zero<unsigned>(256 * 3);
    pair_table<<<1, 256>>>(bits);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    const float lut[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 512; j++) {
            int code = (j / 2) >> (4 * (j % 2));
            BF value;
            memcpy(&value, reinterpret_cast<uint8_t *>(bits) + i * 1024 + j * 2, 2);
            assert(float(value) == ldexpf((code & 8 ? -1 : 1) * lut[code & 7], i - 11));
        }
    }
}

void check_streams() {
    constexpr int n = 7;
    auto ids = zero<uint32_t>(n);
    auto table = zero<BF>(n * D), w = zero<BF>(D);
    auto ref = zero<float>(n * 3 * D), normalized = zero<float>(n * D);
    auto fused = zero<float>(n * D);
    auto compact = zero<BF>(n * 3 * D), direct = zero<BF>(n * D);
    auto fused_stream = zero<BF>(n * 3 * D), packed = zero<BF>(n * D);
    auto u = zero<BF>(n * D), e = zero<BF>(n * D);
    auto shortcut = zero<BF>(n * D), expected = zero<BF>(n * D);
    auto update = zero<float>(n * D), extra = zero<float>(n * D);
    for (int i = 0; i < n; i++)
        ids[i] = n - i - 1;
    for (int i = 0; i < n * D; i++) {
        table[i] = BF((i % 79 - 39) * 0.21f);
        update[i] = float(u[i] = BF((i % 149 - 74) * 0.056f));
        extra[i] = float(e[i] = BF((i % 239 - 119) * 0.001f));
        w[i % D] = BF((i % 43 - 21) * 0.042f);
    }
    embed<<<dim3(D / 256, n), 256>>>(table, ref, ids);
    embed<<<dim3(D / 256, n), 256>>>(table, compact, ids);
    embed<<<dim3(D / 256, n), 256>>>(table, fused_stream, ids);
    for (int j = 0; j < 3; j++) {
        write_stream<<<dim3(D / 256, 3, n), 256>>>(ref, w, w + 3, update, j ? extra : nullptr);
        write_stream<<<dim3(D / 256, 3, n), 256>>>(compact, w, w + 3, update, j ? extra : nullptr);
        const BF *read = j == 2 ? nullptr : w + 6;
        prompt_stream<<<n, 256>>>(fused_stream, w, w + 3, u, j ? e : nullptr, read, w, packed,
                                  j != 0, read ? w + 9 : nullptr, w, shortcut);
        norm<D><<<n, 256>>>(compact, w + 9, w, expected);
        norm<D><<<n, 256>>>(ref, read, w, normalized);
        if (j) {
            dynamic_mx<<<n * D / 128, 128>>>(normalized);
            norm<D, true><<<n, 256>>>(compact, read, w, direct);
            norm<D, true><<<n, 256>>>(ref, read, w, fused);
        } else {
            norm<D><<<n, 256>>>(compact, read, w, direct);
        }
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(!memcmp(fused_stream, compact, sizeof(BF) * n * 3 * D));
        if (read) {
            assert(!memcmp(packed, direct, sizeof(BF) * n * D));
            assert(!memcmp(shortcut, expected, sizeof(BF) * n * D));
        }
        if (j)
            assert(!memcmp(fused, normalized, n * D * sizeof(float)));
        for (int i = 0; i < n * 3 * D; i++)
            assert(float(compact[i]) == ref[i]);
        for (int i = 0; i < n * D; i++)
            assert(float(direct[i]) == normalized[i]);
    }
}

void check_recurrence(int n) {
    // Nonzero initial state, all three updates and the softplus fast path.
    constexpr int size = 24 * 64 * 128;
    auto q = zero<float>(n * Q), k = zero<float>(n * K), v = zero<float>(n * V);
    auto dt = zero<float>(n * 24), beta = zero<float>(n * 72);
    auto a = zero<BF>(24), bias = zero<BF>(24);
    auto state = zero<float>(size), serial = zero<float>(size);
    auto out = zero<float>(n * 1536), expected = zero<float>(n * 1536);
    auto coeff = zero<GdpCoefficients>(n * 24);
    auto packed = zero<GdpInput>(n * 24);
    auto fill = [](float *x, int count, int period) {
        for (int i = 0; i < count; i++)
            x[i] = float(BF(((i * 13) % period - period / 2) * 0.03125f));
    };
    fill(q, n * Q, 97);
    fill(k, n * K, 101);
    fill(v, n * V, 73);
    fill(dt, n * 24, 125);
    fill(beta, n * 72, 83);
    fill(state, size, 47);
    memcpy(serial, state, size * sizeof(float));
    for (int i = 0; i < 24; i++) {
        a[i] = BF(-i * 0.125f);
        bias[i] = BF(i == 13 ? 22.f : i / 32.f);
    }
    auto qp = zero<BF>(n * Q), kp = zero<BF>(n * K);
    for (int i = 0; i < n * Q; i++)
        qp[i] = BF(q[i]);
    for (int i = 0; i < n * K; i++)
        kp[i] = BF(k[i]);
    auto w = zero<BF>(K * 4);
    auto taps = zero<float>(3 * CONV);
    auto prev = zero<float>(3 * CONV);
    for (int i = 0; i < K * 4; i++)
        w[i] = BF((i % 23 - 11) * 0.125f);
    prompt_conv<<<dim3(Q / 256, n), 256>>>(qp, q, prev, w, n, Q);
    prompt_conv<<<dim3(K / 256, n), 256>>>(kp, k, prev + Q, w, n, K);
    recurrent<<<dim3(8, 24), 256>>>(q, k, v, dt, beta, a, bias, serial, expected, n);
    gdp_conv<true><<<3 * n, 256>>>(qp, taps, w, n, dt, a, bias, coeff, packed);
    gdp_conv<false><<<9 * n, 256>>>(kp, taps + Q, w, n, beta, nullptr, nullptr, coeff, packed);
    // The main stream produces all inputs and consumes the finished output.
    // Repeat across two uses of the same events, changing both state and input.
    GdpStream side;
    assert(side.open() == cudaSuccess);
    auto copy = zero<float>(n * 1536);
    for (int rep = 0; rep < 2; rep++) {
        if (rep) {
            assert(cudaMemsetAsync(state, 0, sizeof(float) * size, cudaStreamPerThread) ==
                   cudaSuccess);
            assert(cudaMemsetAsync(serial, 0, sizeof(float) * size, cudaStreamPerThread) ==
                   cudaSuccess);
            assert(cudaMemsetAsync(v, 0, sizeof(float) * n * V, cudaStreamPerThread) ==
                   cudaSuccess);
            recurrent<<<dim3(8, 24), 256>>>(q, k, v, dt, beta, a, bias, serial, expected, n);
        }
        assert(side.start(packed, v, coeff, state, out, n) == cudaSuccess);
        assert(side.join() == cudaSuccess);
        assert(cudaMemcpyAsync(copy, out, sizeof(float) * n * 1536, cudaMemcpyDeviceToDevice,
                               cudaStreamPerThread) == cudaSuccess);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(!memcmp(expected, copy, sizeof(float) * n * 1536));
        assert(!memcmp(serial, state, sizeof(float) * size));
    }
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(!memcmp(prev, taps, 3 * CONV * sizeof(float)));
}

void check_prompt_conv(int n) {
    constexpr int width = 256;
    auto projected = zero<BF>(n * width), weight = zero<BF>(4 * width);
    auto reference = zero<float>(n * width), actual = zero<float>(n * width);
    auto history = zero<float>(3 * CONV), taps = zero<float>(3 * CONV);
    for (int i = 0; i < n * width; i++)
        reference[i] = float(projected[i] = BF((i % 79 - 39) * 0.057f));
    for (int i = 0; i < 4 * width; i++)
        weight[i] = BF((i % 19 - 9) * 0.173f);
    auto prior = zero<float>(3 * CONV);
    for (int i = 0; i < 3 * CONV; i++)
        history[i] = prior[i] = taps[i] = (i % 7 - 3) * .125f;
    conv<<<1, 256>>>(reference, history + Q, weight, CONV, n, width);
    prompt_conv<<<dim3(1, n), 256>>>(projected, actual, taps + Q, weight, n, width, prior + Q);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(!memcmp(reference, actual, sizeof(float) * n * width));
    assert(!memcmp(history, taps, sizeof(float) * 3 * CONV));
}

__global__ void init_cold(BF *projected) {
    int i = blockIdx.x * 256 + threadIdx.x;
    projected[i] = BF(((i * 13 + i / K) % 79 - 39) * 0.057f);
}

void check_cold_convolution(int n) {
    auto projected = zero<BF>(n * K), weight = zero<BF>(4 * K);
    auto reference = zero<float>(n * V), actual = zero<float>(n * V);
    auto history = zero<float>(TAPS), taps = zero<float>(TAPS), prior = zero<float>(TAPS);
    auto packed = zero<GdpInput>(n * 24), other = zero<GdpInput>(n * 24);
    auto coeff = zero<GdpCoefficients>(n * 24), gains = zero<GdpCoefficients>(n * 24);
    auto gates = zero<float>(n * 72);
    for (int i = 0; i < n * 72; ++i)
        gates[i] = (i % 31 - 15) * 0.2f;
    for (int i = 0; i < 4 * K; ++i)
        weight[i] = BF((i % 19 - 9) * 0.173f);
    for (int i = 0; i < TAPS; ++i)
        prior[i] = (i % 7 - 3) * .125f;
    init_cold<<<n * K / 256, 256>>>(projected);
    for (bool initial : {true, false}) {
        const float *q = initial ? nullptr : prior;
        const float *k = initial ? nullptr : prior + Q;
        const float *v = initial ? nullptr : prior + Q + K;
        assert(!cudaMemset(actual, 255, n * V * sizeof(float)));
        assert(!cudaMemset(taps, 255, TAPS * sizeof(float)));
        assert(!cudaMemset(other, 255, n * 24 * sizeof(*other)));
        assert(!cudaMemset(gains, 255, n * 24 * sizeof(*gains)));
        gdp_conv<true><<<3 * n, 256>>>(projected, history, weight, n, gates, weight, weight + 24,
                                       coeff, packed, q);
        gdp_conv<false><<<9 * n, 256>>>(projected, history + Q, weight, n, gates, nullptr, nullptr,
                                        coeff, packed, k);
        prompt_conv<<<dim3(V / 256, n), 256>>>(projected, reference, history + Q + K, weight, n, V, v);
        gdp_conv<true, true><<<3 * n, 256>>>(projected, taps, weight, n, gates, weight, weight + 24,
                                             gains, other, q);
        gdp_conv<false, true><<<9 * n, 256>>>(projected, taps + Q, weight, n, gates, nullptr, nullptr,
                                              gains, other, k);
        cold_values<<<dim3(V / 256, n / 2), 256>>>(projected, actual, taps + Q + K, weight, n, v);
        assert(!cudaDeviceSynchronize());
        assert(!memcmp(packed, other, n * 24 * sizeof(*packed)));
        assert(!memcmp(coeff, gains, n * 24 * sizeof(*coeff)));
        assert(!memcmp(reference, actual, n * V * sizeof(float)));
        assert(!memcmp(history, taps, TAPS * sizeof(float)));

        assert(!cudaMemset(actual, 0xa5, n * V * sizeof(float)));
        for (int j = 0; j < 3; ++j)
            assert(!cudaMemset(taps + j * CONV + Q + K, 255, V * sizeof(float)));
        cold_value_pairs<<<dim3(V / 256, n / 2), 256>>>(projected, actual, taps + Q + K, weight,
                                                        n, v);
        assert(!cudaDeviceSynchronize());
        assert(!memcmp(history, taps, TAPS * sizeof(float)));
        for (int t = 0; t < n; t += 2) {
            for (int c = 0; c < V; ++c) {
                unsigned bits;
                memcpy(&bits, actual + t / 2 * V + c, sizeof(bits));
                unsigned lo = bits << 16, hi = bits & 0xffff0000u;
                assert(!memcmp(&lo, reference + t * V + c, sizeof(lo)));
                assert(!memcmp(&hi, reference + (t + 1) * V + c, sizeof(hi)));
            }
        }
        auto *tail = reinterpret_cast<unsigned char *>(actual + n / 2 * V);
        assert(std::all_of(tail, tail + n / 2 * V * sizeof(float),
                           [](unsigned char b) { return b == 0xa5; }));
    }
    for (auto *x : {reference, actual, history, taps, prior, gates})
        assert(!cudaFree(x));
    assert(!cudaFree(packed) && !cudaFree(other) && !cudaFree(coeff) && !cudaFree(gains));
    assert(!cudaFree(projected) && !cudaFree(weight));
}

void check_suffix() {
    auto list = zero<DraftList>(1);
    auto prefix = zero<uint32_t>(8);
    auto scores = zero<float>(COMMON + GATHER);
    auto index = zero<int>(1);
    uint32_t seq[] = {7, 8, COMMON + 1, 7, 8, 9, 7, 8};
    memcpy(prefix, seq, sizeof(seq));
    add_candidates<<<1, 256>>>(list, prefix, 7, 0);
    // Two matches of length two: choose the most recent continuation.
    *index = 6;
    suffix_bonus<<<1, 256>>>(scores, list, prefix + 7, index);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(scores[9] == 1.2f && scores[COMMON + 2] == 0.f);
    // After rollback ignore the discarded suffix; address a gathered ID.
    *index = 3;
    suffix_bonus<<<1, 256>>>(scores, list, prefix + 4, index);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(scores[9] == 1.2f && scores[COMMON + 2] == 1.2f);
    // No earlier occurrence of the last token.
    *index = 0;
    suffix_bonus<<<1, 256>>>(scores, list, prefix + 1, index);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < COMMON + GATHER; i++)
        assert(scores[i] == (i == 9 || i == COMMON + 2 ? 1.2f : 0.f));
    // The full history must not alias either the candidate IDs or the mask.
    assert(sizeof(list->prefix) == sizeof(uint32_t) * CONTEXT);
    add_candidates<<<1, 256>>>(list, prefix, 8, CONTEXT - 8);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(!memcmp(list->prefix + CONTEXT - 8, seq, sizeof(seq)));
    assert(list->ids[2] == COMMON + 1);
}

void check_prompt_activation() {
    constexpr int n = 4 * 12288;
    auto projected = zero<BF>(n), packed = zero<BF>(n);
    auto reference = zero<float>(n);
    for (int i = 32; i < n; i++)
        reference[i] = float(projected[i] = BF((i % 1237 - 618) * 0.045f));
    relu2<false><<<n / 256, 256>>>(reference);
    dynamic_mx<<<n / 128, 128>>>(reference);
    prompt_activation<<<n / 128, 128>>>(projected, packed);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < n; i++)
        assert(float(packed[i]) == reference[i]);
}

void check_prompt_gate() {
    constexpr int n = 5 * 1536;
    auto mixed = zero<float>(n), gate = zero<float>(n);
    auto g = zero<BF>(n), w = zero<BF>(1536), y = zero<BF>(n);
    for (int i = 0; i < n; i++) {
        mixed[i] = float(BF((i % 173 - 86) * 0.075f));
        gate[i] = float(g[i] = BF((i % 137 - 68) * 0.035f));
        w[i % 1536] = BF((i % 97 - 48) * 0.01f);
    }
    prompt_gate<<<n / 64, 64>>>(mixed, g, w, y);
    gate_norm<<<n / 64, 64>>>(mixed, gate, w);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < n; i++)
        assert(mixed[i] == float(y[i]));
}

int main() {
    check_prompt_gate();
    if constexpr (CHUNK > PAIR_ROWS) {
        check_cold_convolution(PAIR_ROWS);
        check_cold_convolution(CHUNK);
    }
    check_streams();
    check_recurrence(1);
    check_recurrence(289);
    check_pairs();
    check_suffix();
    check_prompt_activation();
    for (int length : {1, 2, 3, 23, 513, WINDOW - 1})
        check_prompt_conv(length);
    uint32_t ids[] = {50, 51, 52, 53};
    int predicted[] = {51, 52, 53, 54};
    assert(accepted_rows(ids, predicted, 4) == 4);
    for (int j = 0; j < 3; j++) {
        predicted[j]++;
        assert(accepted_rows(ids, predicted, 4) == j + 1);
        predicted[j]--;
    }
    ids[2] = predicted[1] = 2;
    assert(accepted_rows(ids, predicted, 4) == 2);
    auto list = zero<DraftList>(1);
    auto prompt = zero<uint32_t>(4);
    prompt[0] = 4;
    prompt[1] = prompt[2] = VOCAB - 1;
    prompt[3] = COMMON;
    add_candidates<<<1, 256>>>(list, prompt, 4, 0);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(!list->ids[0] && list->ids[1] + list->ids[2] == VOCAB - 1 && list->ids[3] == COMMON);
    auto scores = zero<float>(4 * VOCAB);
    std::fill_n(scores, VOCAB, -100.f);
    scores[COMMON + 1] = scores[COMMON + 2] = 3;
    scores[VOCAB - 1] = 1;
    shortlist<<<BUCKETS, 256>>>(scores, list, nullptr);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(list->ids[WINDOW + COMMON / 256] == COMMON + 1);
    assert(!list->ids[WINDOW + BUCKETS - 1]);
    // On rejection, ignore the logits from all discarded rows.
    auto committed = zero<int>(1);
    *committed = 2;
    scores[VOCAB + COMMON + 3] = 4;
    scores[2 * VOCAB + COMMON + 4] = 5;
    scores[3 * VOCAB + COMMON + 5] = 6;
    shortlist<<<BUCKETS, 256>>>(scores, list, committed);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(list->ids[WINDOW + COMMON / 256] == COMMON + 3);
    std::fill_n(scores, VOCAB, -100.f);
    scores[3] = 0;
    // Padded history has arbitrarily high scores but contributes no mass.
    for (int i = 0; i < WINDOW; i++)
        scores[COMMON + i] = list->ids[i] == 0 ? 10.f : 0.f;
    list->maximum = 0;
    confidence<<<1, 256>>>(scores, list);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(fabsf(list->probability - 1.f / 3) < 1e-6f);
    auto invalid = zero<int>(1);
    *invalid = 1;
    confidence<<<1, 256>>>(scores, list, invalid);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(list->probability == 0.f);
    constexpr int n = 23;
    auto x = zero<float>(n * Q), history = zero<float>(3 * CONV);
    auto w = zero<BF>(4 * Q);
    w[0] = 1;
    w[3] = 2;
    for (int i = 0; i < n; i++)
        x[i * Q] = i + 1;
    conv<<<Q / 256, 256>>>(x, history, w, CONV, n, Q);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(history[0] == n - 2 && history[2 * CONV] == n && x[10 * Q] == 30);
    auto q = zero<float>(n * Q), k = zero<float>(n * K), v = zero<float>(n * V);
    auto dt = zero<float>(n * 24), beta = zero<float>(n * 72);
    auto a = zero<BF>(24), b = zero<BF>(24);
    auto state = zero<float>(24 * 64 * 128), out = zero<float>(n * 1536);
    for (int i = 0; i < n; i++) {
        q[i * Q] = k[i * K] = 1;
        v[i * V] = i + 1;
    }
    recurrent<<<dim3(8, 24), 256>>>(q, k, v, dt, beta, a, b, state, out, n);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    float target = 0;
    for (int i = 0; i < n; i++) {
        target = target * 0.25f + (i + 1) * 0.5f;
        assert(out[i * 1536] == float(BF(target / sqrtf(128.f))));
    }
    assert(fabsf(state[0] - target) < 0.0001f);
    // A rejection can select any of the first three intermediate states.
    constexpr int size = 24 * 64 * 128;
    auto states = zero<float>(3 * size), taps = zero<float>(3 * 3 * CONV);
    auto scalar = zero<float>(size), serial = zero<float>(3 * CONV);
    auto raw = zero<float>(4 * Q);
    for (int i = 0; i < 4 * Q; i++)
        x[i] = raw[i] = (i % 19) * 0.01f;
    assert(cudaMemset(state, 0, size * sizeof(float)) == cudaSuccess);
    assert(cudaMemset(history, 0, 3 * CONV * sizeof(float)) == cudaSuccess);
    conv<<<Q / 256, 256>>>(x, history, w, CONV, 4, Q, taps, 3 * CONV);
    recurrent<<<dim3(8, 24), 256>>>(q, k, v, dt, beta, a, b, state, out, 4, states, size);
    for (int t = 0; t < 4; t++) {
        conv<<<Q / 256, 256>>>(raw + t * Q, serial, w, CONV);
        recurrent<<<dim3(8, 24), 256>>>(q + t * Q, k + t * K, v + t * V, dt + t * 24, beta + t * 72,
                                        a, b, scalar, out);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(!memcmp(scalar, t == 3 ? state : states + t * size, size * sizeof(float)));
        assert(!memcmp(serial, t == 3 ? history : taps + t * 3 * CONV, 3 * CONV * sizeof(float)));
    }
    auto kv = zero<float>(WINDOW * 512), att = zero<float>(n * 4096), query = zero<float>(n * 4096);
    for (int i = 0; i < n + 2; i++)
        kv[i * 512 + 256] = i;
    attention<<<dim3(16, n), 256>>>(query, kv, att, 3);
    auto shared = zero<float>(n * 4096);
    attention<4><<<dim3(4, n), 256>>>(query, kv, shared, 3);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(!memcmp(att, shared, n * 4096 * sizeof(float)));
    for (int i = 0; i < n; i++)
        assert(att[i * 4096 + 256] == (i + 2) / 2.f);
    // Nonuniform scores and distinct heads up to the last legal K/V row.
    for (int i = 0; i < WINDOW * 512; i++)
        kv[i] = (i % 151 - 75) * 0.015625f;
    for (int i = 0; i < n * 4096; i++)
        query[i] = (i % 79 - 39) * 0.03125f;
    auto pos = zero<int>(1);
    *pos = WINDOW - n;
    attention<<<dim3(16, n), 256>>>(query, kv, att, 0, pos);
    attention<4><<<dim3(4, n), 256>>>(query, kv, shared, WINDOW - n + 1);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(!memcmp(att, shared, n * 4096 * sizeof(float)));

    // Sharing, >16 tokens on one expert, and a partially filled final group.
    auto routes = zero<Route>(n);
    auto groups = zero<Groups>(1);
    auto bank = zero<BF>(n * 10 * 768);
    auto features = zero<BF>(n * 10 * 4096);
    auto weights = zero<uint8_t>(12 * 768 * 2048), scales = zero<uint8_t>(12 * 768 * 128);
    for (int e = 0; e < 12; e++) {
        weights[e * 768 * 2048 + (e + 2) * 2048 + 18] = 0xb7;
        scales[e * 768 * 128 + (e + 2) * 128 + 1] = 126;
    }
    pack_experts<4096><<<12 * 768 / 8, 256>>>(weights, scales);
    for (int i = 0; i < n * 10; i++) {
        routes[i / 10].id[i % 10] = (i % 10 + i / 10 % 3) % 12;
        features[i * 4096 + 36] = BF(i + 1);
        features[i * 4096 + 37] = BF(4);
    }
    group_routes<<<1, 512>>>(routes, groups, n);
    grouped_mv<true><<<dim3(768 / 64, group_limit(n)), 128>>>(weights, scales, features, groups,
                                                              bank, 768, 4096);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < n * 10; i++) {
        int e = routes[i / 10].id[i % 10];
        for (int j = 0; j < 768; j++)
            assert(float(bank[i * 768 + j]) == (j == e + 2 ? float(BF(3 * i)) : 0));
    }
    // W1: each slot reads its token's latent row. With one nonzero product
    // per output both reduction orders must give the same fused activation.
    auto latent = zero<BF>(n * 768);
    auto inputs = zero<float>(n * 768), separate = zero<float>(n * 10 * 4096);
    for (int i = 0; i < n; i++)
        inputs[i * 768 + 767] = float(latent[i * 768 + 767] = BF(i - 4));
    std::fill_n(weights, 12 * 4096 * 384, 0);
    std::fill_n(scales, 12 * 4096 * 24, 126);
    for (int e = 0; e < 12; e++)
        weights[(e * 4096 + 4095 - e) * 384 + 383] = 0x20;
    pack_experts<768><<<12 * 4096 / 8, 256>>>(weights, scales);
    grouped_mv<false><<<dim3(1, group_limit(n), 64), 128>>>(weights, scales, latent, groups,
                                                            features, 4096, 768);
    expert_mv<false>
        <<<dim3(32, 10 * n, 16), 256>>>(weights, scales, inputs, routes, separate, 4096, 768);
    relu2<true><<<160 * n, 256>>>(separate);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < n * 10 * 4096; i++)
        assert(float(features[i]) == separate[i]);
    assert(separate[(n * 10 - 1) * 4096 + 4095 - routes[n - 1].id[9]] > 0);

    // At full capacity every assignment must be represented exactly once
    // even when one expert is used at every position.
    routes = zero<Route>(CHUNK);
    for (int i = 0; i < CHUNK; i++) {
        routes[i].id[0] = 0;
        for (int j = 1; j < 10; j++)
            routes[i].id[j] = 1 + (i * 9 + j) % 511;
    }
    group_routes<<<1, 512>>>(routes, groups, CHUNK);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    bool seen[CHUNK * 10] = {};
    assert(groups->size <= group_limit(CHUNK));
    for (int i = 0; i < groups->size; i++) {
        Group g = groups->tiles[i];
        assert(g.count > 0 && g.count <= 16);
        for (int j = 0; j < g.count; j++) {
            int slot = groups->slots[g.begin + j];
            assert(slot >= 0 && slot < CHUNK * 10 && !seen[slot]);
            assert(routes[slot / 10].id[slot % 10] == g.expert);
            seen[slot] = true;
        }
    }
    for (bool present : seen)
        assert(present);
    puts("Block OK: causal convolution, recurrent GDP, offset MQA, grouped MXFP4");
}
