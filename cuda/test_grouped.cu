// Real projection dimensions. Compare every W1 packed byte (including scales)
// and every W2 BF16 value for all ten routed experts.
#include "prefill.cuh"
#include "route_tiles.cuh"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef NDEBUG
#error "compile this test with assertions enabled"
#endif

namespace {
template <class T> T *allocate(size_t count) {
    T *p;
    assert(!cudaMalloc(&p, count * sizeof(T)));
    return p;
}

// W1 rounds the accumulator before the activation. Exercise the entire
// resulting BF16 domain, including the boundary of each UE8M0 bin.
__global__ void check_rounding(uint8_t *flags) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = __uint_as_float(i << 16);
    bool same = __bfloat16_as_ushort(cold_experts::activate(x)) ==
                __bfloat16_as_ushort(expert_output<false>(x));
    bool scale = i < 0x7f80 &&
                 cold_experts::exponent(x) == ((__float_as_uint(x / 6.f) + 0x7fffffU) >> 23);
    flags[i] = unsigned(same) + 2 * unsigned(scale);
}

void compare_rounding() {
    uint8_t flags[65536];
    auto *device = allocate<uint8_t>(sizeof(flags));
    assert(!cudaMemset(device, 0, sizeof(flags)));
    check_rounding<<<256, 256>>>(device);
    assert(!cudaGetLastError());
    assert(!cudaMemcpy(flags, device, sizeof(flags), cudaMemcpyDeviceToHost));
    assert(!cudaFree(device));
    for (unsigned i = 0; i < sizeof(flags); ++i) {
        if (flags[i] != (i < 0x7f80 ? 3 : 1)) {
            std::fprintf(stderr, "MXFP4 rounding mismatch at BF16 0x%04x\n", i);
            std::abort();
        }
    }
    puts("Cold MXFP4: exact activation=65536 scales=32640");
}

__global__ void init(uint8_t *weights, uint8_t *scales, int count, uint8_t *input, Route *routes,
                     int n, int experts) {
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        unsigned value = (i * 19778339u) ^ (i + 93221u);
        value ^= value >> 13;
        weights[i] = value;
        if (i < count / 16)
            scales[i] = 118 + value % 9;
        if (i < n * expert_pitch(768))
            input[i] = i % expert_pitch(768) < 384 ? value : 119 + value % 8;
        if (i < n * 10)
            routes[i / 10].id[i % 10] = (i % 10 * 11 + i / 10 * 13 + i / 170) % experts;
    }
}

// Give each expert one assignment, then add 16 at a time to 32 experts.
// Each token still routes to ten distinct experts. Every last tile has one row.
__global__ void limit_routes(Route *routes) {
    int i = blockIdx.x * 512 + threadIdx.x;
    int first = (int(blockIdx.x) - 1) * 32;
    routes[i / 10].id[i % 10] = i < 512 ? i : (first + i % 32) % 512;
}

// With 16 rows, split one expert into two for an odd total of 11 tiles.
// With 33 rows, each expert starts on the opposite parity from its predecessor.
__global__ void fixed_routes(Route *routes, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n * 10)
        routes[i / 10].id[i % 10] = i % 10 + (n == 16 && i > 0);
}

__global__ void untouched(const uint8_t *data, int bytes, int *bad) {
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < bytes; i += blockDim.x * gridDim.x)
        if (data[i] != 255)
            atomicExch(bad, 1);
}

__global__ void mismatch(const unsigned *a, const unsigned *b, int size, int *bad,
                         const Groups *order, int assignments) {
    constexpr int words = expert_pitch(4096) / 4;
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        int ref = i;
        if (order && i < assignments * words) {
            int slot = order->slots[i / words];
            assert(slot >= 0 && slot < assignments);
            ref = slot * words + i % words;
        }
        if (a[ref] != b[i])
            atomicExch(bad, 1);
    }
}

// Restore the ordinary expert-major intermediate, including the 128 UE8M0
// bytes per assignment. A partial tile contributes only its live assignments.
__global__ void unpack_panels(const Groups *groups, const unsigned *src, unsigned *dst) {
    if (blockIdx.x >= groups->size)
        return;
    Group g = groups->tiles[blockIdx.x];
    for (int i = threadIdx.x; i < g.count * 544; i += blockDim.x) {
        int slot = i / 544, word = i % 544;
        int stripe = word < 512 ? word / 16 : word - 512;
        int offset = word < 512 ? slot * 16 + word % 16 : 256 + slot;
        dst[(g.begin + slot) * 544 + word] = src[(blockIdx.x * 32 + stripe) * 272 + offset];
    }
}

__global__ void latent_rows(BF *x) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned value = (i * 19778339u) ^ (i + 93221u);
    value ^= value >> 13;
    // Vary the magnitude by group and include all-zero groups.
    int e = i / 32 % 11;
    x[i] = BF(e == 10 ? 0.f : ldexpf(int(value % 2001) - 1000, -12 - e % 5));
}

// Compare the values that the panel stands for with the BF16 reference. The panel supplies
// its codes and scales, but the reference picks its own scale from its own peak. Also write
// the reference as MXFP4 values, the W2 input that the panel should hold.
// Counts: values, values off the reference's own rounding, values beyond the FP4 step.
__global__ void compare_precise(const Groups *groups, const BF *ref, const uint8_t *panel,
                                BF *rounded, int *counts) {
    if (blockIdx.x >= groups->size)
        return;
    Group g = groups->tiles[blockIdx.x];
    int total = 0, moved = 0, wrong = 0;
    for (int i = threadIdx.x; i < g.count * 128; i += blockDim.x) {
        int assign = i / 128, block = i % 128, stripe = block / 4, warp = block % 4;
        int offset = groups->slots[g.begin + assign] * 4096 + block * 32;
        auto *x = ref + offset;
        auto *base = panel + (blockIdx.x * 32 + stripe) * expert_stripe;
        float peak = 0;
        for (int j = 0; j < 32; j++)
            peak = fmaxf(peak, float(x[j]));
        // The smallest power of two that keeps the peak within the largest code, 6.
        float unit = 0;
        if (peak > 0)
            for (unit = 0x1p-126f; 6 * unit < peak;)
                unit *= 2;
        float scale = ue8m0(base[1024 + 4 * assign + warp]);
        for (int j = 0; j < 32; j++) {
            uint8_t code = base[assign * 64 + 16 * (j / 8) + 4 * warp + j % 8 / 2];
            float2 pair = native_pair(code);
            float got = (j % 2 ? pair.y : pair.x) * scale;
            float value = float(x[j]), v = unit ? value / unit : 0.f;
            float want = static_cast<float2>(__nv_fp4x2_e2m1(make_float2(v, 0.f))).x * unit;
            rounded[offset + j] = BF(want);
            // Half the distance between codes, and the BF16 rounding of the reference.
            float step = v > 4 ? 1.f : v > 2 ? 0.5f : 0.25f;
            ++total;
            moved += got != want;
            wrong += !(fabsf(got - value) <= step * unit + peak / 128);
        }
    }
    atomicAdd(counts, total);
    atomicAdd(counts + 1, moved);
    atomicAdd(counts + 2, wrong);
}

// W2 of the panel against the BF16 kernel on the rounded reference.
__global__ void compare_down(const BF *ref, const BF *out, int assignments, int *counts) {
    int row = blockIdx.x;
    if (row >= assignments)
        return;
    __shared__ float peaks[256];
    float peak = 0;
    for (int i = threadIdx.x; i < 768; i += 256)
        peak = fmaxf(peak, fabsf(float(ref[row * 768 + i])));
    peaks[threadIdx.x] = peak;
    __syncthreads();
    for (int i = 0; i < 256; i++)
        peak = fmaxf(peak, peaks[i]);
    int total = 0, moved = 0, wrong = 0;
    for (int i = threadIdx.x; i < 768; i += 256) {
        float a = float(ref[row * 768 + i]), b = float(out[row * 768 + i]);
        ++total;
        moved += a != b;
        // One BF16 step, and the order of the sums where they cancel.
        wrong += !(fabsf(a - b) <= fabsf(a) / 64 + peak / 4096);
    }
    atomicAdd(counts, total);
    atomicAdd(counts + 1, moved);
    atomicAdd(counts + 2, wrong);
}

// A kernel that is off by one scale step everywhere: consistent codes, doubled values.
__global__ void double_scales(const Groups *groups, uint8_t *panel) {
    int stripe = blockIdx.x;
    if (stripe / 32 >= groups->size)
        return;
    int assign = threadIdx.x / 4;
    if (assign < groups->tiles[stripe / 32].count)
        panel[stripe * expert_stripe + 1024 + threadIdx.x]++;
}

struct Test {
    size_t bytes;
    uint8_t *w, *s;
    uint8_t *x = allocate<uint8_t>(CHUNK * expert_pitch(768));
    Route *routes = allocate<Route>(CHUNK);
    Groups *groups = allocate<Groups>(1);
    static constexpr int up = 10 * expert_pitch(4096);
    static constexpr int down = 10 * 768 * sizeof(BF);
    static constexpr int span = CHUNK * (up + down);
    uint8_t *ref = allocate<uint8_t>(span), *dst = allocate<uint8_t>(span + down);
    int *bad = allocate<int>(1);

    Test(int experts)
        : bytes(size_t(experts) * 4096 * 768 / 2), w(allocate<uint8_t>(2 * bytes)),
          s(allocate<uint8_t>(bytes / 8)) {
        init<<<4096, 256>>>(w, s, int(2 * bytes), x, routes, CHUNK, experts);
        assert(!cudaGetLastError());
        assert(!cudaDeviceSynchronize());
    }
    static constexpr int variants = std::size(prefill_trial::grid);

    void launch(int n, uint8_t *y, int v, bool parallel = false, int offset = 0, int total = 0) {
        assert(offset + n <= CHUNK);
        auto *input = x + offset * expert_pitch(768);
        auto *route = routes + offset;
        auto *mid = y + offset * up;
        auto *out = reinterpret_cast<BF *>(y + (total ? total : n) * up + offset * down);
        if (parallel)
            route_tiles::launch(route_tiles::mode(n), n, route, groups,
                                reinterpret_cast<int *>(mid));
        else if (prefill_trial::width(v) == 16)
            group_routes<16><<<1, 512>>>(route, groups, n);
        else
            group_routes<32><<<1, 512>>>(route, groups, n);
        assert(!cudaGetLastError());
        prefill_trial::project(v, n, w, s, w + bytes, s + bytes / 16, input, groups, mid, out);
        assert(!cudaGetLastError());
    }

    void split(uint8_t *y, int v) {
        for (int offset = 0; offset < CHUNK; offset += PAIR_ROWS)
            launch(PAIR_ROWS, y, v, true, offset, CHUNK);
    }

    void compare_panels(int n, bool limit = false, bool fixed = false) {
        int size = n * (up + down);
        int capacity = group_limit(n) * expert_panel;
        assert(capacity <= span);
        auto *storage = allocate<uint8_t>(capacity + 2 * expert_panel);
        auto *panel = storage + expert_panel;
        if (limit) {
            assert((10 * n) % 512 == 0 && bytes == size_t(512) * 4096 * 768 / 2);
            limit_routes<<<10 * n / 512, 512>>>(routes);
        }
        if (fixed)
            fixed_routes<<<(10 * n + 255) / 256, 256>>>(routes, n);
        route_tiles::launch(2, n, routes, groups, reinterpret_cast<int *>(dst));
        int tiles;
        assert(!cudaMemcpy(&tiles, &groups->size, sizeof(int), cudaMemcpyDeviceToHost));
        assert(tiles > 0 && tiles <= group_limit(n));
        if (fixed && n == 16) {
            // The final even tile is full. A stale descriptor for the same
            // expert must not cause W2 to write into the trailing guard.
            assert(tiles == 11);
            int slot = n * 10;
            Group last, extra{10, slot, 1};
            assert(!cudaMemcpy(&last, groups->tiles + tiles - 1, sizeof(last),
                               cudaMemcpyDeviceToHost));
            assert(last.expert == extra.expert && last.begin == slot - 16 && last.count == 16);
            assert(!cudaMemcpy(groups->tiles + tiles, &extra, sizeof(extra),
                               cudaMemcpyHostToDevice));
            assert(!cudaMemcpy(groups->slots + slot, &slot, sizeof(slot), cudaMemcpyHostToDevice));
        } else if (fixed)
            assert(tiles == 10 * ((n + 15) / 16));
        if (limit) {
            Group last;
            assert(tiles == group_limit(n));
            assert(!cudaMemcpy(&last, groups->tiles + tiles - 1, sizeof(last),
                               cudaMemcpyDeviceToHost));
            assert(last.expert == 511 && last.count == 1 && last.begin == 10 * n - 1);
        }
        assert(!cudaMemset(ref, 0, capacity));
        assert(!cudaMemset(dst, 255, size + down));
        assert(!cudaMemset(storage, 255, capacity + 2 * expert_panel));
        assert(!cudaMemset(bad, 0, sizeof(int)));
        // Compare the entire panel against the shared-memory transpose, including
        // the unused assignments. Keep the same atomic routing ranks throughout.
        grouped_fp4<false, true, 16, true, false, true>
            <<<dim3(8, group_limit(n), 4), 256>>>(w, s, x, groups, ref, 4096, 768);
        cudaGraph_t graph;
        assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        prefill_trial::panels(n, w, s, w + bytes, s + bytes / 16, x, groups, panel,
                              reinterpret_cast<BF *>(dst + n * up));
        assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
        size_t count = 0;
        assert(!cudaGraphGetNodes(graph, nullptr, &count) && count == 2);
        cudaGraphNode_t nodes[2];
        assert(!cudaGraphGetNodes(graph, nodes, &count));
        int projections = 0;
        for (auto node : nodes) {
            cudaKernelNodeParams params{};
            assert(!cudaGraphKernelNodeGetParams(node, &params));
            assert(params.blockDim.x == 128 && params.gridDim.y == group_limit(n));
            assert(params.blockDim.y == 1 && params.blockDim.z == 1 && !params.sharedMemBytes);
            if (params.gridDim.x == 1 && params.gridDim.z == 32) {
                assert(params.func == reinterpret_cast<void *>(cold_experts::up<false>));
                projections |= 1;
            }
            if (params.gridDim.x == 6 && params.gridDim.z == 1) {
                assert(params.func == reinterpret_cast<void *>(cold_experts::down));
                projections |= 2;
            }
        }
        cudaGraphExec_t exec;
        assert(projections == 3 && !cudaGraphInstantiate(&exec, graph, 0));
        assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
        // Check both sides of each output before unpacking W1 into the W2 prefix.
        int used = tiles * expert_panel;
        untouched<<<1024, 256>>>(storage, expert_panel, bad);
        untouched<<<1024, 256>>>(panel + used, capacity - used + expert_panel, bad);
        untouched<<<1024, 256>>>(dst, n * up, bad);
        untouched<<<1024, 256>>>(dst + size, down, bad);
        mismatch<<<1024, 256>>>(reinterpret_cast<unsigned *>(ref),
                                reinterpret_cast<unsigned *>(panel), used / 4, bad, nullptr, 0);
        // Isolate W2 using exactly the same panel, then check the whole pair
        // against the ordinary expert-major layout.
        assert(!cudaMemset(ref, 0, size));
        grouped_fp4<true, true, 16, true, true, true><<<dim3(12, group_limit(n)), 128>>>(
            w + bytes, s + bytes / 16, panel, groups, reinterpret_cast<BF *>(ref + n * up), 768,
            4096);
        mismatch<<<1024, 256>>>(reinterpret_cast<unsigned *>(ref + n * up),
                                reinterpret_cast<unsigned *>(dst + n * up), n * down / 4, bad,
                                nullptr, 0);
        assert(!cudaMemset(ref, 0, size));
        prefill_trial::project(9, n, w, s, w + bytes, s + bytes / 16, x, groups, ref,
                                reinterpret_cast<BF *>(ref + n * up));
        unpack_panels<<<group_limit(n), 256>>>(groups, reinterpret_cast<unsigned *>(panel),
                                                reinterpret_cast<unsigned *>(dst));
        mismatch<<<1024, 256>>>(reinterpret_cast<unsigned *>(ref),
                                reinterpret_cast<unsigned *>(dst), size / 4, bad, nullptr, 0);
        int result;
        assert(!cudaGetLastError());
        assert(!cudaMemcpy(&result, bad, sizeof(result), cudaMemcpyDeviceToHost));
        assert(!result);
        assert(!cudaGraphExecDestroy(exec) && !cudaGraphDestroy(graph));
        assert(!cudaFree(storage));
        if (limit)
            printf("%d: %d panels, last expert 511\n", n, tiles);
    }

    struct Counts {
        int total, moved, wrong;
    };
    template <class F> Counts count(F &&launch) {
        auto *device = allocate<int>(3);
        Counts result;
        assert(!cudaMemset(device, 0, sizeof(Counts)));
        launch(device);
        assert(!cudaGetLastError());
        assert(!cudaMemcpy(&result, device, sizeof(result), cudaMemcpyDeviceToHost));
        assert(!cudaFree(device));
        return result;
    }

    void compare_fp8(int n) {
        const int slots = n * 10, tiles = group_limit(n);
        auto *latent = allocate<BF>(n * 768), *mid = allocate<BF>(size_t(slots) * 4096);
        auto *rounded = allocate<BF>(size_t(slots) * 4096);
        auto *expected = allocate<BF>(slots * 768), *out = allocate<BF>(slots * 768);
        auto *packed = allocate<uint8_t>(n * precise_pitch);
        auto *panel = allocate<uint8_t>(tiles * expert_panel);
        group_routes<16><<<1, 512>>>(routes, groups, n);
        latent_rows<<<n * 3, 256>>>(latent);
        quant_precise<<<(n * 3 + 1) / 2, 128>>>(latent, packed, n);
        cold_experts::up<true><<<dim3(1, tiles, 32), 128>>>(w, s, packed, groups, panel);
        prompt_mx<<<n * 6, 128>>>(latent);
        grouped_mv<false><<<dim3(1, tiles, 64), 128>>>(w, s, latent, groups, mid, 4096, 768);
        auto first = [&] {
            return count([&](int *counts) {
                compare_precise<<<tiles, 256>>>(groups, mid, panel, rounded, counts);
            });
        };
        auto second = [&] {
            return count([&](int *counts) {
                cold_experts::down<<<dim3(6, tiles), 128>>>(w + bytes, s + bytes / 16, panel, groups,
                                                            out);
                compare_down<<<slots, 256>>>(expected, out, slots, counts);
            });
        };
        const auto up = first();
        grouped_mv<true><<<dim3(1, tiles, 12), 128>>>(w + bytes, s + bytes / 16, rounded, groups,
                                                      expected, 768, 4096);
        const auto down = second();
        printf("FP8 rows=%d: W1 values=%d moved=%d wrong=%d, W2 values=%d moved=%d wrong=%d\n", n,
               up.total, up.moved, up.wrong, down.total, down.moved, down.wrong);
        assert(up.total == slots * 4096 && !up.wrong && up.moved < up.total / 1000);
        assert(down.total == slots * 768 && !down.wrong);
        // Negative control: one scale step too many must fail in both projections.
        double_scales<<<tiles * 32, 64>>>(groups, panel);
        const auto up_off = first(), down_off = second();
        printf("FP8 rows=%d, scales off by one step: W1 wrong=%d, W2 wrong=%d\n", n, up_off.wrong,
               down_off.wrong);
        assert(up_off.wrong > up.total / 10 && down_off.wrong > down.total / 4);
        for (void *p : {(void *)latent, (void *)mid, (void *)rounded, (void *)expected, (void *)out,
                        (void *)packed, (void *)panel})
            assert(!cudaFree(p));
    }

    void compare(int n) {
        int size = n * (up + down);
        assert(!cudaMemset(ref, 0, size));
        if (n > PAIR_ROWS)
            split(ref, 0);
        else
            launch(n, ref, 0);
        if (route_tiles::mode(n)) {
            assert(size >= int(route_tiles::words * sizeof(int)));
            assert(!cudaMemset(dst, 255, size));
            launch(n, dst, 0, true);
            assert(!cudaMemset(bad, 0, sizeof(int)));
            mismatch<<<1024, 256>>>(reinterpret_cast<unsigned *>(ref),
                                    reinterpret_cast<unsigned *>(dst), size / 4, bad, nullptr,
                                    n * 10);
            int different;
            assert(!cudaMemcpy(&different, bad, sizeof(int), cudaMemcpyDeviceToHost));
            assert(!different);
        }
        for (int v = 1; v < variants; v++) {
            assert(!cudaMemset(dst, 255, size));
            launch(n, dst, v, route_tiles::mode(n) && prefill_trial::width(v) == 16);
            auto differs = [&]() {
                assert(!cudaMemset(bad, 0, sizeof(int)));
                mismatch<<<1024, 256>>>(reinterpret_cast<unsigned *>(ref),
                                        reinterpret_cast<unsigned *>(dst), size / 4, bad,
                                        prefill_trial::linear(v) ? groups : nullptr, n * 10);
                assert(!cudaGetLastError());
                int result;
                assert(!cudaMemcpy(&result, bad, sizeof(int), cudaMemcpyDeviceToHost));
                return result;
            };
            assert(!differs());
            if (n == 1) {
                // Negative controls for both the reordered intermediate and the final output.
                for (int offset : {up - 1, size - 1}) {
                    uint8_t byte;
                    assert(!cudaMemcpy(&byte, dst + offset, 1, cudaMemcpyDeviceToHost));
                    assert(!cudaMemset(dst + offset, byte ^ 1, 1));
                    assert(differs() == 1);
                    assert(!cudaMemset(dst + offset, byte, 1));
                }
                assert(!differs());
            }
        }
    }

    float time(int n, int v, bool wide_trial = false) {
        cudaEvent_t a, b;
        assert(!cudaEventCreate(&a));
        assert(!cudaEventCreate(&b));
        assert(!cudaEventRecord(a, cudaStreamPerThread));
        if (wide_trial && n == PAIR_ROWS)
            split(dst, v);
        else
            launch(n, dst, v, wide_trial);
        assert(!cudaEventRecord(b, cudaStreamPerThread));
        assert(!cudaEventSynchronize(b));
        float ms;
        assert(!cudaEventElapsedTime(&ms, a, b));
        assert(!cudaEventDestroy(a));
        assert(!cudaEventDestroy(b));
        return ms;
    }

    ~Test() {
        for (auto *p : {x, w, s, dst, ref})
            cudaFree(p);
        cudaFree(routes);
        cudaFree(groups);
        cudaFree(bad);
    }
};
} // namespace

int main(int argc, char **argv) {
    bool bench = std::getenv("NANO_BENCH_GROUPS");
    bool wide = std::getenv("NANO_BENCH_WIDE");
    bool limit = argc == 2 && !std::strcmp(argv[1], "--limit");
    bool sample = argc == 2 && !std::strcmp(argv[1], "--sample");
    if (!bench && !wide) {
        compare_rounding();
        if (!limit && (sample || CHUNK > PAIR_ROWS)) {
            Test fixed(11);
            for (int n : {16, 17, 32, 33})
                fixed.compare_panels(n, false, true);
            puts("Cold MXFP4: exact groups of 16, 17, 32 and 33 assignments");
        }
    }
    Test t(bench || wide || limit ? 512 : 32);
    if (limit) {
        t.compare_panels(PAIR_ROWS, true);
        if (CHUNK > PAIR_ROWS)
            t.compare_panels(CHUNK, true);
        return 0;
    }
    if (!bench && !wide)
        for (int n : {1, 17, 257, WINDOW})
            t.compare_fp8(n);
    if (sample) {
        t.compare_panels(17);
        t.compare_panels(257);
        puts("MXFP4 sample OK");
        return 0;
    }
    assert(argc == 1);
    if (CHUNK > PAIR_ROWS) {
        for (int n : {17, 257, PAIR_ROWS, CHUNK})
            t.compare_panels(n);
        t.compare(CHUNK);
        if (wide) {
            t.compare(PAIR_ROWS);
            // Same 8192 inputs for each measurement. Alternate widths within
            // each grid and rotate the grid order to separate their effects.
            for (int i = 0; i < 20; ++i)
                for (int j = 0; j < Test::variants; ++j) {
                    int v = (i + j) % Test::variants;
                    if (prefill_trial::width(v) != 16)
                        continue;
                    for (int k = 0; k < 2; ++k) {
                        int n = (i + k) % 2 ? CHUNK : PAIR_ROWS;
                        printf("rows=%d passes=%d run=%d variant=%d ms=%.4f\n", n, CHUNK / n, i,
                               v, t.time(n, v, true));
                    }
                }
            puts("Parallel MXFP4: exact packed W1, scales and W2 on 4096 and 8192 rows");
            return 0;
        }
    }
    for (int n : {1, 17, 33, 255, 512, 1024, WINDOW, PAIR_ROWS}) {
        t.compare(n);
        if (bench && n >= 255)
            for (int i = 0; i < 10; i++)
                for (int j = 0; j < Test::variants; j++) {
                    int v = (i + j) % Test::variants;
                    printf(
                        "rows=%d run=%d variant=%d width=%d grid=%d linear=%d vector=%d ms=%.4f\n",
                        n, i, v, prefill_trial::width(v), prefill_trial::grid[v],
                        prefill_trial::linear(v), prefill_trial::vector(v), t.time(n, v));
                }
    }
    puts("MXFP4 prefill: exact W1 bytes, scales and W2 outputs on full and partial tiles");
    puts("Parallel route grouping: identical W1 and W2 at 1024, 2048 and 4096 rows");
    return 0;
}
