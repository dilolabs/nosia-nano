#include "ops.cuh"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
template <class T> T *allocate(size_t count) {
    T *p;
    assert(!cudaMalloc(&p, sizeof(T) * count));
    return p;
}

__global__ void values(float2 *out) {
    int byte = threadIdx.x;
    out[byte] = __bfloat1622float2(fp4_pair(byte));
    out[byte + 256] = native_pair(byte);
}

__global__ void fill(uint8_t *w, uint8_t *s, float *x, Route *r, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    uint32_t v = (i * 1299827u) ^ (i + 48373u);
    v ^= v >> 13;
    w[i] = v;
    if (i < count / 16)
        s[i] = 116 + v % 9;
    if (i < 8 * 768)
        x[i] = bf((int(v % 255) - 128) / 96.f);
    if (i < 80)
        r[i / 10].id[i % 10] = (i * 13 + i / 10 * 7) % 31;
}

struct Test {
    static constexpr int weights = 32 * 768 * 4096 / 2;
    uint8_t *w = allocate<uint8_t>(2 * weights), *s = allocate<uint8_t>(2 * weights / 16);
    float *x = allocate<float>(8 * 768);
    Route *r = allocate<Route>(8);
    float *y = allocate<float>(8 * 10 * (4096 + 768));

    Test() {
        fill<<<2 * weights / 256, 256>>>(w, s, x, r, 2 * weights);
        assert(!cudaDeviceSynchronize());
    }

    void routes(int shared) {
        Route routes[8]{};
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 10; ++j)
                routes[i].id[j] = (i / 2 * 7 + (i % 2 ? 19 - shared - j : j)) % 32;
        assert(!cudaMemcpy(r, routes, sizeof(routes), cudaMemcpyHostToDevice));
    }

    void run(int batch, bool native, bool draft = false, bool reuse = false) {
        assert(!draft || batch == 1);
        dim3 up = draft ? dim3(512, 10) : dim3(32, 10 * batch, 16);
        dim3 down = draft ? dim3(96, 10) : dim3(4, 10 * batch, 24);
        auto *z = y + batch * 10 * 4096;
        if (reuse) {
            expert_mv<false, true, true><<<up, 256>>>(w, s, x, r, y, 4096, 768);
            expert_mv<true, true, true><<<down, 256>>>(w + weights, s + weights / 16, y, r, z,
                                                       768, 4096);
        } else if (native) {
            expert_mv<false, true><<<up, 256>>>(w, s, x, r, y, 4096, 768);
            expert_mv<true, true><<<down, 256>>>(w + weights, s + weights / 16, y, r, z, 768, 4096);
        } else {
            expert_mv<false><<<up, 256>>>(w, s, x, r, y, 4096, 768);
            relu2<true><<<160 * batch, 256>>>(y);
            expert_mv<true><<<down, 256>>>(w + weights, s + weights / 16, y, r, z, 768, 4096);
        }
    }

    void compare(int batch) {
        size_t bytes = sizeof(float) * batch * 10 * (4096 + 768);
        std::vector<uint8_t> expected(bytes), actual(bytes);
        run(batch, false);
        assert(!cudaMemcpy(expected.data(), y, bytes, cudaMemcpyDeviceToHost));
        for (bool draft : {false, true}) {
            if (draft && batch != 1)
                continue;
            assert(!cudaMemset(y, 255, bytes));
            run(batch, true, draft);
            assert(!cudaMemcpy(actual.data(), y, bytes, cudaMemcpyDeviceToHost));
            assert(expected == actual);
        }
        assert(!cudaMemset(y, 255, bytes));
        run(batch, true, false, true);
        assert(!cudaMemcpy(actual.data(), y, bytes, cudaMemcpyDeviceToHost));
        assert(expected == actual);
    }

    float time(int batch, bool native, bool reuse = false) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        run(batch, native, false, reuse);
        assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
        assert(!cudaGraphInstantiate(&exec, graph, 0));
        cudaEvent_t a, b;
        assert(!cudaEventCreate(&a));
        assert(!cudaEventCreate(&b));
        assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
        assert(!cudaEventRecord(a, cudaStreamPerThread));
        constexpr int rounds = 40;
        for (int i = 0; i < rounds; i++)
            assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
        assert(!cudaEventRecord(b, cudaStreamPerThread));
        assert(!cudaEventSynchronize(b));
        float ms;
        assert(!cudaEventElapsedTime(&ms, a, b));
        assert(!cudaGraphExecDestroy(exec));
        assert(!cudaGraphDestroy(graph));
        assert(!cudaEventDestroy(a));
        assert(!cudaEventDestroy(b));
        return ms * 1000 / rounds;
    }

    ~Test() {
        cudaFree(w);
        cudaFree(s);
        cudaFree(x);
        cudaFree(r);
        cudaFree(y);
    }
};
} // namespace

int main() {
    float2 table[512], *d = allocate<float2>(512);
    values<<<1, 256>>>(d);
    assert(!cudaMemcpy(table, d, sizeof(table), cudaMemcpyDeviceToHost));
    assert(!memcmp(table, table + 256, 256 * sizeof(float2)));
    cudaFree(d);
    Test t;
    for (int batch = 1; batch <= 8; batch++)
        t.compare(batch);
    puts("Expert decode: E2M1 pairs, activation and W2 bitwise equal for rows 1..8 and MTP draft");
    if (std::getenv("NANO_BENCH_EXPERT"))
        for (int batch : {1, 2, 3, 4, 6, 8})
            for (int i = 0; i < 7; i++) {
                float us[2];
                for (int j : {i % 2, 1 - i % 2})
                    us[j] = t.time(batch, j);
                printf("rows=%d run=%d reference_us=%.3f native_us=%.3f\n", batch, i, us[0], us[1]);
            }
    for (int shared : {0, 1, 5, 10}) {
        t.routes(shared);
        for (int batch = 2; batch <= 8; ++batch)
            t.compare(batch);
        if (std::getenv("NANO_BENCH_EXPERT"))
            for (int batch : {2, 3, 4, 6})
                for (int i = 0; i < 5; ++i) {
                    float us[2];
                    for (int j : {i % 2, 1 - i % 2})
                        us[j] = t.time(batch, true, j);
                    printf("rows=%d shared=%d run=%d native_us=%.3f reuse_us=%.3f\n",
                           batch, shared, i, us[0], us[1]);
                }
    }
    puts("Expert reuse: disjoint, partial and reversed routes bitwise equal for rows 2..8");
}
