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
    static constexpr int weights = 80 * 768 * 4096 / 2;
    uint8_t *w = allocate<uint8_t>(2 * weights), *s = allocate<uint8_t>(2 * weights / 16);
    float *x = allocate<float>(8 * 768);
    Route *r = allocate<Route>(8);
    static constexpr size_t outputs = 8 * 10 * (4096 + 768), GUARD = 64;
    float *y = allocate<float>(outputs + GUARD);
    uint8_t *columns = allocate<uint8_t>(80 * sparse_w2::stride);

    Test() {
        fill<<<2 * weights / 256, 256>>>(w, s, x, r, 2 * weights);
        sparse_w2::pack<<<dim3(64, 80), 256>>>(w + weights, s + weights / 16, columns);
        assert(!cudaDeviceSynchronize());
    }

    void routes(int shared) {
        Route host[8]{};
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 10; ++j) {
                int k = (j + i * 7) % 10;
                host[i].id[j] = k < shared ? k : i * 10 + k;
            }
        assert(!cudaMemcpy(r, host, sizeof(host), cudaMemcpyHostToDevice));
    }

    // W2 from the column-major copy, on the activations that W1 left in y.
    void compare_sparse(int batch) {
        size_t bytes = sizeof(float) * batch * 10 * 768;
        std::vector<uint8_t> expected(bytes), actual(bytes);
        auto *z = y + batch * 10 * 4096;
        run(batch, 1);
        assert(!cudaMemcpy(expected.data(), z, bytes, cudaMemcpyDeviceToHost));
        assert(!cudaMemset(z, 255, bytes));
        sparse_w2::project<4><<<dim3(3, 10 * batch), 256>>>(columns, y, r, z);
        assert(!cudaMemcpy(actual.data(), z, bytes, cudaMemcpyDeviceToHost));
        assert(expected == actual);
    }

    // Modes: 0 is the reference, 1 and 2 are one row per warp, 3 is the launches
    // of expert_pair in engine.cu.
    void run(int batch, int mode, bool draft = false) {
        assert(!draft || batch == 1);
        dim3 up = draft ? dim3(512, 10) : dim3(32, 10 * batch, 16);
        dim3 down = draft ? dim3(96, 10) : dim3(4, 10 * batch, 24);
        auto *z = y + batch * 10 * 4096;
        if (mode == 2) {
            if (batch == 1) {
                up = dim3(512, 10);
                down = dim3(96, 10);
            } else if (batch == 8)
                down = dim3(8, 80, 12);
        }
        if (mode) {
            if (mode == 3 && batch >= 2 && !draft) {
                up.x /= 2;
                expert_mv<false, true, 2><<<up, 256>>>(w, s, x, r, y, 4096, 768);
            } else {
                expert_mv<false, true><<<up, 256>>>(w, s, x, r, y, 4096, 768);
            }
            expert_mv<true, true><<<down, 256>>>(w + weights, s + weights / 16, y, r, z, 768, 4096);
        } else {
            expert_mv<false><<<up, 256>>>(w, s, x, r, y, 4096, 768);
            relu2<true><<<160 * batch, 256>>>(y);
            expert_mv<true><<<down, 256>>>(w + weights, s + weights / 16, y, r, z, 768, 4096);
        }
    }

    void compare(int batch, int modes = 2) {
        size_t bytes = sizeof(float) * batch * 10 * (4096 + 768);
        std::vector<uint8_t> expected(bytes), actual(bytes);
        run(batch, false);
        assert(!cudaMemcpy(expected.data(), y, bytes, cudaMemcpyDeviceToHost));
        for (int mode = 1; mode < modes; ++mode) {
            for (bool draft : {false, true}) {
                if (draft && batch != 1)
                    continue;
                assert(!cudaMemset(y, 255, sizeof(float) * (outputs + GUARD)));
                run(batch, mode, draft);
                assert(!cudaMemcpy(actual.data(), y, bytes, cudaMemcpyDeviceToHost));
                assert(expected == actual);
                actual.back() ^= 1;
                assert(expected != actual);
                uint8_t guard[GUARD];
                assert(!cudaMemcpy(guard, reinterpret_cast<uint8_t *>(y) + bytes, GUARD,
                                   cudaMemcpyDeviceToHost));
                for (uint8_t byte : guard)
                    assert(byte == 255);
            }
        }
    }

    float time(int batch, int mode) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        run(batch, mode);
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
        cudaFree(columns);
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
    constexpr int modes = 4;
    for (int shared : {0, 3, 6, 10}) {
        t.routes(shared);
        for (int batch = 1; batch <= 8; batch++)
            t.compare(batch, modes), t.compare_sparse(batch);
        if (std::getenv("NANO_BENCH_TILES"))
            for (int batch : {1, 8})
                for (int i = 0; i < 16; i++)
                    for (int mode : {1 + i % 2, 2 - i % 2}) {
                        printf("shared=%d rows=%d run=%d mode=%d us=%.3f\n",
                               shared, batch, i, mode, t.time(batch, mode));
                    }
    }
    fill<<<2 * t.weights / 256, 256>>>(t.w, t.s, t.x, t.r, 2 * t.weights);
    puts("Expert decode: E2M1 pairs, activation and W2 bitwise equal for rows 1..8 and MTP draft, "
         "also with two W1 rows per warp");
    if (std::getenv("NANO_BENCH_EXPERT"))
        for (int batch : {1, 2, 3, 4, 6, 8})
            for (int i = 0; i < 7; i++) {
                float us[2];
                for (int j : {i % 2, 1 - i % 2})
                    us[j] = t.time(batch, j);
                printf("rows=%d run=%d reference_us=%.3f native_us=%.3f\n", batch, i, us[0], us[1]);
            }
}
