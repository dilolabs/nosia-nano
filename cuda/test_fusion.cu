#include "route_tiles.cuh"
#include "gate_packing.cuh"
#include <cassert>
#include <cstdio>
#include <type_traits>

#ifdef NDEBUG
#error "requires assertions"
#endif

static_assert(route_tiles::mode(1023) == 0 && route_tiles::mode(1024) == 1);
static_assert(route_tiles::mode(2047) == 1 && route_tiles::mode(2048) == 2);
static_assert(route_tiles::mode(4096) == 2);
static_assert(gate_packing::mode(255) == 0 && gate_packing::mode(256) == 3);
static_assert(gate_packing::mode(1024) == 4);
static_assert(gate_packing::mode(2048) == 3 && gate_packing::mode(4096) == 2);

// norm_row in its previous order of operations: one column at a time, the gates
// recomputed for every column and each weight loaded after the reduction.
template <int N, bool MX, class In, class Out>
__global__ void norm_ref(const In *src, const BF *read, const BF *weight, Out *dst) {
    src += blockIdx.x * (read ? 3 * N : N);
    dst += blockIdx.x * N;
    float x[N / 256], sum = 0;
#pragma unroll
    for (int j = 0; j < N / 256; j++) {
        int i = threadIdx.x + 256 * j;
        float v = float(src[i]);
        if (read) {
            v = 0;
#pragma unroll
            for (int s = 0; s < 3; s++)
                v = fmaf(bf(sigmoid(float(read[s]))), float(src[s * N + i]), v);
        }
        x[j] = bf(v);
        sum = fmaf(x[j], x[j], sum);
    }
    float inv = rsqrtf(reduce(sum) / N + 1.e-5f);
#pragma unroll
    for (int j = 0; j < N / 256; j++) {
        int i = threadIdx.x + 256 * j;
        float result = bf(x[j] * inv * float(weight[i]));
        dst[i] = Out(MX ? warp_mx(result) : result);
    }
}

template <typename T> T *allocate(int count) {
    T *d;
    assert(!cudaMallocManaged(&d, sizeof(T) * count));
    return d;
}

// Every <N, MX, In, Out> the engine launches, with mixed and with routed input.
template <int N, bool MX, class In, class Out> void check_norm() {
    constexpr int rows = 5, size = rows * N, guard = 256;
    auto *src = allocate<In>(3 * size);
    auto *weight = allocate<BF>(N);
    auto *read = allocate<BF>(3);
    auto *ref = allocate<Out>(size + guard), *out = allocate<Out>(size + guard);
    for (int pass = 0; pass < 4; ++pass) {
        auto random = [pass](int i) {
            unsigned word = (i + 977u * pass) * 2654435761u;
            word ^= word >> 13;
            return BF(ldexpf((int(word % 7103) - 3551) / 123.f, int(word >> 16) % 9 - 4));
        };
        for (int i = 0; i < 3 * size; ++i)
            src[i] = In(float(random(i)));
        for (int i = 0; i < N; ++i)
            weight[i] = random(3 * size + i);
        for (int s = 0; s < 3; ++s)
            read[s] = random(3 * size + N + s);
        for (const BF *gates : {(const BF *)read, (const BF *)nullptr}) {
            assert(!cudaMemset(ref, 0xa5, (size + guard) * sizeof(Out)));
            assert(!cudaMemset(out, 0xa5, (size + guard) * sizeof(Out)));
            norm_ref<N, MX><<<rows, 256>>>(src, gates, weight, ref);
            norm<N, MX><<<rows, 256>>>(src, gates, weight, out);
            assert(!cudaDeviceSynchronize());
            assert(!memcmp(ref, out, (size + guard) * sizeof(Out)));
            // The engine also normalizes routed 768-wide float latents in place.
            if constexpr (N == 768 && std::is_same_v<Out, float>)
                if (!gates) {
                    assert(!cudaMemcpy(out, src, size * sizeof(float), cudaMemcpyDefault));
                    norm<N, MX><<<rows, 256>>>(out, gates, weight, out);
                    assert(!cudaDeviceSynchronize());
                    assert(!memcmp(ref, out, (size + guard) * sizeof(Out)));
                }
        }
    }
    assert(!cudaFree(src));
    assert(!cudaFree(weight));
    assert(!cudaFree(read));
    assert(!cudaFree(ref));
    assert(!cudaFree(out));
}

int main() {
    check_norm<D, false, float, float>();
    check_norm<D, false, BF, float>();
    check_norm<D, false, BF, BF>();
    check_norm<D, true, float, float>();
    check_norm<D, true, BF, BF>();
    check_norm<768, false, float, float>();
    check_norm<768, false, float, BF>();
    auto *streams = allocate<float>(8 * 3 * D);
    auto *ref = allocate<float>(8 * 2 * D);
    auto *out = allocate<float>(8 * 2 * D);
    auto *old = allocate<float>(8 * 2 * D);
    auto *weights = allocate<BF>(2 * D + 6);
    auto *read = weights + 2 * D;
    for (int i = 0; i < 2 * D + 6; ++i)
        weights[i] = BF((i % 73 - 36) * 0.071f);
    for (int n = 1; n <= 8; ++n) {
        for (bool mx : {false, true}) {
            cudaGraph_t graph;
            cudaGraphExec_t replay;
            assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            norm_pair<<<dim3(n, 2), 256>>>(streams, read, weights, out, mx, read + 3, weights + D,
                                           out + n * D);
            assert(!cudaGetLastError());
            assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
            assert(!cudaGraphInstantiate(&replay, graph, 0));
            assert(!cudaGraphDestroy(graph));
            for (int pass = 0; pass < 3; ++pass) {
                for (int i = 0; i < 3 * n * D; ++i) {
                    unsigned word = (i + 731u * pass) * 2654435761u;
                    word ^= word >> 13;
                    float x = pass ? (int(word % 7103) - 3551) / 123.f : (i % 2 ? 0.f : -0.f);
                    if (pass == 2)
                        x = ldexpf(x, i / 32 % 31 - 15);
                    streams[i] = float(BF(x));
                }
                assert(!cudaMemset(ref, 0xa5, 16 * D * sizeof(float)));
                assert(!cudaMemset(out, 0xa5, 16 * D * sizeof(float)));
                if (mx)
                    norm<D, true><<<n, 256>>>(streams, read, weights, ref);
                else
                    norm<D><<<n, 256>>>(streams, read, weights, ref);
                norm<D><<<n, 256>>>(streams, read + 3, weights + D, ref + n * D);
                // The pair shares norm_row with norm, so also check both sides
                // against the previous order of operations.
                assert(!cudaMemset(old, 0xa5, 16 * D * sizeof(float)));
                if (mx)
                    norm_ref<D, true><<<n, 256>>>(streams, read, weights, old);
                else
                    norm_ref<D, false><<<n, 256>>>(streams, read, weights, old);
                norm_ref<D, false><<<n, 256>>>(streams, read + 3, weights + D, old + n * D);
                assert(!cudaGraphLaunch(replay, cudaStreamPerThread));
                assert(!cudaDeviceSynchronize());
                assert(!memcmp(ref, out, 16 * D * sizeof(float)));
                assert(!memcmp(old, out, 16 * D * sizeof(float)));
            }
            assert(!cudaGraphExecDestroy(replay));
        }
    }
    assert(!cudaFree(ref));
    assert(!cudaFree(old));
    assert(!cudaFree(out));
    assert(!cudaFree(weights));
    assert(!cudaFree(streams));
    puts("Dual normalization: 48 graph replays exact including BF16 shortcut and guards; "
         "norm and norm_pair match the previous norm_row bit for bit");
}
