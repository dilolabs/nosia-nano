#include "route_tiles.cuh"
#include "gate_packing.cuh"
#include "q8.cuh"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

static_assert(route_tiles::mode(1023) == 0 && route_tiles::mode(1024) == 1);
static_assert(route_tiles::mode(2047) == 1 && route_tiles::mode(2048) == 2);
static_assert(route_tiles::mode(4096) == 2);
static_assert(gate_packing::mode(255) == 0 && gate_packing::mode(256) == 3);
static_assert(gate_packing::mode(1024) == 4);
static_assert(gate_packing::mode(2048) == 3 && gate_packing::mode(4096) == 2);

template <typename T> T *allocate(int count) {
    T *d;
    assert(!cudaMallocManaged(&d, sizeof(T) * count));
    return d;
}

int main() {
    auto *streams = allocate<float>(8 * 3 * D);
    auto *ref = allocate<float>(8 * 2 * D);
    auto *out = allocate<float>(8 * 2 * D);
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
                assert(!cudaGraphLaunch(replay, cudaStreamPerThread));
                assert(!cudaDeviceSynchronize());
                assert(!memcmp(ref, out, 16 * D * sizeof(float)));
            }
            assert(!cudaGraphExecDestroy(replay));
        }
    }
    assert(!cudaFree(ref));
    assert(!cudaFree(out));
    assert(!cudaFree(weights));
    assert(!cudaFree(streams));
    puts("Dual normalization: 48 graph replays exact including BF16 shortcut and guards");

    // Verify fused decode_stream_norm against write_stream + norm/norm_pair + quant_q8.
    auto *s_init = allocate<float>(8 * 3 * D);
    auto *s_ref = allocate<float>(8 * 3 * D);
    auto *s_opt = allocate<float>(8 * 3 * D);
    auto *upd = allocate<float>(8 * D);
    auto *ext = allocate<float>(8 * D);
    auto *x_ref = allocate<float>(8 * D), *x_opt = allocate<float>(8 * D);
    auto *raw_ref = allocate<float>(8 * D), *raw_opt = allocate<float>(8 * D);
    auto *sc_ref = allocate<float>(8 * D), *sc_opt = allocate<float>(8 * D);
    auto *q_ref = allocate<int8_t>(8 * D), *q_opt = allocate<int8_t>(8 * D);
    auto *qs_ref = allocate<float>(8 * (D / 64)), *qs_opt = allocate<float>(8 * (D / 64));
    auto *w = allocate<BF>(2 * D + 12);
    auto *r_w = w + 2 * D;
    for (int i = 0; i < 2 * D + 12; ++i)
        w[i] = BF((i % 73 - 36) * 0.071f);
    for (int i = 0; i < 8 * 3 * D; ++i) {
        unsigned word = (i + 1337u) * 2654435761u;
        word ^= word >> 13;
        s_init[i] = float(BF((int(word % 4099) - 2049) / 257.f));
    }
    for (int i = 0; i < 8 * D; ++i) {
        unsigned word = (i + 9973u) * 2654435761u;
        word ^= word >> 13;
        upd[i] = float(BF((int(word % 2053) - 1026) / 311.f));
        ext[i] = float(BF((int((word >> 7) % 2053) - 1026) / 317.f));
    }
    int cases = 0;
    for (int n : {1, 4, 8}) {
        for (bool do_write : {false, true}) {
            for (bool has_extra : {false, true}) {
                if (!do_write && has_extra)
                    continue;
                for (bool has_shortcut : {false, true}) {
                    for (bool mx : {false, true}) {
                        for (bool do_q8 : {false, true}) {
                            for (bool write_raw : {false, true}) {
                                memcpy(s_ref, s_init, size_t(n) * 3 * D * sizeof(float));
                                memcpy(s_opt, s_init, size_t(n) * 3 * D * sizeof(float));
                                memset(x_ref, 0xa5, 8 * D * sizeof(float));
                                memset(x_opt, 0xa5, 8 * D * sizeof(float));
                                memset(raw_ref, 0xa5, 8 * D * sizeof(float));
                                memset(raw_opt, 0xa5, 8 * D * sizeof(float));
                                memset(sc_ref, 0xa5, 8 * D * sizeof(float));
                                memset(sc_opt, 0xa5, 8 * D * sizeof(float));
                                memset(q_ref, 0x5a, 8 * D);
                                memset(q_opt, 0x5a, 8 * D);
                                memset(qs_ref, 0xa5, 8 * (D / 64) * sizeof(float));
                                memset(qs_opt, 0xa5, 8 * (D / 64) * sizeof(float));
                                if (do_write)
                                    write_stream<<<dim3(D / 256, 3, n), 256>>>(
                                        s_ref, r_w + 6, r_w + 9, upd, has_extra ? ext : nullptr);
                                if (mx)
                                    norm<D, true><<<n, 256>>>(s_ref, r_w, w, x_ref);
                                else
                                    norm<D><<<n, 256>>>(s_ref, r_w, w, x_ref);
                                if (write_raw)
                                    norm<D><<<n, 256>>>(s_ref, r_w, w, raw_ref);
                                if (has_shortcut)
                                    norm<D><<<n, 256>>>(s_ref, r_w + 3, w + D, sc_ref);
                                if (do_q8)
                                    quant_q8(x_ref, q_ref, qs_ref, n * D, cudaStreamPerThread);

                                bool write_x = !do_q8 || !mx;
                                if (!do_write)
                                    launch_decode_stream_norm<false, false>(
                                        n, s_opt, nullptr, nullptr, nullptr, nullptr, r_w, w,
                                        x_opt, write_raw ? raw_opt : nullptr,
                                        has_shortcut ? r_w + 3 : nullptr,
                                        has_shortcut ? w + D : nullptr, sc_opt, q_opt, qs_opt, mx,
                                        do_q8, write_x);
                                else if (has_extra)
                                    launch_decode_stream_norm<true, true>(
                                        n, s_opt, r_w + 6, r_w + 9, upd, ext, r_w, w, x_opt,
                                        write_raw ? raw_opt : nullptr,
                                        has_shortcut ? r_w + 3 : nullptr,
                                        has_shortcut ? w + D : nullptr, sc_opt, q_opt, qs_opt, mx,
                                        do_q8, write_x);
                                else
                                    launch_decode_stream_norm<true, false>(
                                        n, s_opt, r_w + 6, r_w + 9, upd, nullptr, r_w, w, x_opt,
                                        write_raw ? raw_opt : nullptr,
                                        has_shortcut ? r_w + 3 : nullptr,
                                        has_shortcut ? w + D : nullptr, sc_opt, q_opt, qs_opt, mx,
                                        do_q8, write_x);
                                assert(!cudaDeviceSynchronize());
                                assert(!memcmp(s_ref, s_opt, size_t(n) * 3 * D * sizeof(float)));
                                if (write_x)
                                    assert(!memcmp(x_ref, x_opt, size_t(n) * D * sizeof(float)));
                                if (write_raw)
                                    assert(!memcmp(raw_ref, raw_opt, size_t(n) * D * sizeof(float)));
                                if (has_shortcut)
                                    assert(!memcmp(sc_ref, sc_opt, size_t(n) * D * sizeof(float)));
                                if (do_q8) {
                                    assert(!memcmp(q_ref, q_opt, size_t(n) * D));
                                    assert(
                                        !memcmp(qs_ref, qs_opt, size_t(n) * (D / 64) * sizeof(float)));
                                }
                                ++cases;
                            }
                        }
                    }
                }
            }
        }
    }
    for (void *p : std::vector<void *>{s_init, s_ref, s_opt, upd, ext, x_ref, x_opt, raw_ref,
                                       raw_opt, sc_ref, sc_opt, q_ref, q_opt, qs_ref, qs_opt, w})
        assert(!cudaFree(p));
    printf("Fused decode_stream_norm: %d configurations bitwise exact\n", cases);
}
