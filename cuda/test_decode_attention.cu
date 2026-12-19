#include "ops.cuh"
#include "test_kv_nvfp4.cuh"
#include <cassert>
#include <cstdio>

static_assert(kv_offset(8, 524288) == (size_t(1) << 31));
static_assert(kv_offset(8, 524288, 524287) + 512 == 9ULL * 524288 * 512);

template <class T> T *alloc(size_t count) {
    T *ptr;
    assert(!cudaMallocManaged(&ptr, count * sizeof(T)));
    return ptr;
}

template <class Fn> double time_us(Fn launch) {
    cudaEvent_t a, b;
    assert(!cudaEventCreate(&a));
    assert(!cudaEventCreate(&b));
    launch();
    assert(!cudaEventRecord(a));
    for (int i = 0; i < 100; i++)
        launch();
    assert(!cudaEventRecord(b));
    assert(!cudaEventSynchronize(b));
    float ms;
    assert(!cudaEventElapsedTime(&ms, a, b));
    assert(!cudaEventDestroy(a));
    assert(!cudaEventDestroy(b));
    return ms * 10;
}

void test_nvfp4_attention(const float *q, const int *idx, float *scores, float *ref, float *got) {
    constexpr int n = SLOTS, length = 16384;
    auto *ksrc = alloc<float>(size_t(length) * 256);
    auto *vsrc = alloc<float>(size_t(length) * 256);
    auto *nv = alloc<uint8_t>(size_t(n) * length * ::nvfp4::KV_ROW_BYTES);
    auto *oracle = alloc<BF>(size_t(n) * length * 512);
    auto *lanes_nv = alloc<Lane>(n);
    auto *lanes_bf = alloc<Lane>(n);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < length * 256; j++) {
            ksrc[j] = float(BF(((j * 19 + i * 131 + j / 31) % 239 - 119) * 0.0071f));
            vsrc[j] = float(BF(((j * 23 + i * 257 + j / 37) % 311 - 155) * 0.0053f));
        }
        assert(!cudaDeviceSynchronize());
        write_cache_rows_nvfp4(ksrc, vsrc, nv + size_t(i) * length * ::nvfp4::KV_ROW_BYTES,
                               length, 0, nullptr, nullptr, 0);
        int count = length * 512;
        dequantize_kv_nvfp4<<<(count + 255) / 256, 256>>>(
            nv + size_t(i) * length * ::nvfp4::KV_ROW_BYTES, oracle + size_t(i) * length * 512,
            count);
        assert(!cudaStreamSynchronize(cudaStreamPerThread));
        lanes_nv[i] = {nullptr,
                       nullptr,
                       reinterpret_cast<BF *>(nv + size_t(i) * length * ::nvfp4::KV_ROW_BYTES),
                       nullptr,
                       nullptr,
                       length,
                       length - 1,
                       0,
                       1};
        lanes_bf[i] = {nullptr, nullptr, oracle + size_t(i) * length * 512, nullptr, nullptr,
                       length, length - 1, 0, 0};
    }
    for (int width : {1, 2, 4, 8}) {
        attention_nvfp4<<<dim3(16, width), 256>>>(q, nv, got, 1, nullptr, idx, lanes_nv);
        attention<<<dim3(16, width), 256>>>(q, oracle, ref, 1, nullptr, idx, lanes_bf);
        assert(!cudaDeviceSynchronize());
        assert(!memcmp(ref, got, width * 4096 * sizeof(float)));
        decode_attention_nvfp4(q, nv, got, scores, width, 1, nullptr, idx, lanes_nv);
        decode_attention(q, oracle, ref, scores, width, 1, nullptr, idx, lanes_bf);
        assert(!cudaDeviceSynchronize());
        assert(!memcmp(ref, got, width * 4096 * sizeof(float)));
    }
    auto *position = alloc<int>(1);
    for (int pos : {0, 29, 249, WINDOW - 3, length - n}) {
        *position = pos;
        assert(!cudaDeviceSynchronize());
        attention_nvfp4<<<dim3(16, n), 256>>>(q, nv, got, 1, position, idx);
        attention<<<dim3(16, n), 256>>>(q, oracle, ref, 1, position, idx);
        assert(!cudaDeviceSynchronize());
        assert(!memcmp(ref, got, n * 4096 * sizeof(float)));
        decode_attention_nvfp4(q, nv, got, scores, n, 1, position, idx);
        decode_attention(q, oracle, ref, scores, n, 1, position, idx);
        assert(!cudaDeviceSynchronize());
        assert(!memcmp(ref, got, n * 4096 * sizeof(float)));
    }
    int positions[n] = {0, 255, 256, WINDOW - 2, WINDOW - 1, WINDOW, length - 1, 31};
    for (int i = 0; i < n; i++) {
        lanes_nv[i].position = positions[i];
        lanes_bf[i].position = positions[i];
    }
    attention_nvfp4<<<dim3(16, n), 256>>>(q, nv, got, 1, nullptr, idx, lanes_nv);
    attention<<<dim3(16, n), 256>>>(q, oracle, ref, 1, nullptr, idx, lanes_bf);
    assert(!cudaDeviceSynchronize());
    assert(!memcmp(ref, got, n * 4096 * sizeof(float)));
    decode_attention_nvfp4(q, nv, got, scores, n, 1, nullptr, idx, lanes_nv);
    decode_attention(q, oracle, ref, scores, n, 1, nullptr, idx, lanes_bf);
    assert(!cudaDeviceSynchronize());
    assert(!memcmp(ref, got, n * 4096 * sizeof(float)));
    assert(!cudaFree(position));
    assert(!cudaFree(lanes_nv));
    assert(!cudaFree(lanes_bf));
    assert(!cudaFree(oracle));
    assert(!cudaFree(nv));
    assert(!cudaFree(vsrc));
    assert(!cudaFree(ksrc));
}

int main() {
    constexpr int n = SLOTS, length = 16384;
    auto *kv = alloc<BF>(n * length * 512);
    auto *q = alloc<float>(n * 4096);
    auto *ref = alloc<float>(n * 4096), *got = alloc<float>(n * 4096);
    auto *idx = alloc<int>(n * WINDOW), *position = alloc<int>(1);
    auto *scores = alloc<float>(n * 16 * WINDOW);
    auto *lanes = alloc<Lane>(n);
    for (int i = 0; i < n * length * 512; i++)
        kv[i] = BF(((i * 19 + i / 31) % 239 - 119) * 0.0071f);
    for (int i = 0; i < n * WINDOW; i++)
        idx[i] = (i % WINDOW) * 8 + (i / 53 + i / WINDOW) % 8;
    for (int i = 0; i < n * 4096; i++)
        q[i] = float(BF(((i * 17 + i / 23) % 79 - 39) * 0.0167f));
    for (int i = 0; i < n; i++)
        lanes[i] = {nullptr,    nullptr, kv + i * length * 512, nullptr, nullptr, length,
                    length - 1, 0};
    for (int width : {1, 2, 4, 8}) {
        auto base = time_us(
            [&] { attention<<<dim3(16, width), 256>>>(q, kv, ref, 1, nullptr, idx, lanes); });
        auto next =
            time_us([&] { decode_attention(q, kv, got, scores, width, 1, nullptr, idx, lanes); });
        assert(!memcmp(ref, got, width * 4096 * sizeof(float)));
        printf("width %d bitwise equal: v7 %.1f us vs %.1f us\n", width, base, next);
    }
    // The device-side position changes during speculation. Include steps
    // crossing the dense/sparse boundary and independent ragged sessions.
    for (int pos : {0, 29, 249, WINDOW - 3, length - n}) {
        *position = pos;
        attention<<<dim3(16, n), 256>>>(q, kv, ref, 1, position, idx);
        decode_attention(q, kv, got, scores, n, 1, position, idx);
        assert(!cudaDeviceSynchronize());
        assert(!memcmp(ref, got, n * 4096 * sizeof(float)));
    }
    int positions[n] = {0, 255, 256, WINDOW - 2, WINDOW - 1, WINDOW, length - 1, 31};
    for (int i = 0; i < n; i++) {
        lanes[i].position = positions[i];
        if (positions[i] == WINDOW)
            for (int j = 0; j < WINDOW; j++)
                idx[i * WINDOW + j] = j + 1;
    }
    attention<<<dim3(16, n), 256>>>(q, kv, ref, 1, nullptr, idx, lanes);
    decode_attention(q, kv, got, scores, n, 1, nullptr, idx, lanes);
    assert(!cudaDeviceSynchronize());
    assert(!memcmp(ref, got, n * 4096 * sizeof(float)));
    test_nvfp4_attention(q, idx, scores, ref, got);
    assert(!cudaFree(scores));
    assert(!cudaFree(q));
    assert(!cudaFree(kv));
    assert(!cudaFree(idx));
    assert(!cudaFree(position));
    assert(!cudaFree(ref));
    assert(!cudaFree(got));
    assert(!cudaFree(lanes));
}
