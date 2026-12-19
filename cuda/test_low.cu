#include "low.cuh"
#include "q8.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <type_traits>

static_assert(std::is_trivially_copyable_v<low::Matrix>);
static_assert(low::bytes(VOCAB, D) == size_t(VOCAB) * D / 32 * 18);
static_assert(low::bytes(0, D) == 0 && low::bytes(1, 64) % 16 == 0);
static_assert(low::bytes(1 << 20, 4096) == size_t(9) << 28);

namespace {
constexpr int inputs = 8, guard = 32;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template <class T> T *buffer(size_t n, bool managed = true) {
    T *p;
    check(managed ? cudaMallocManaged(&p, n * sizeof(T)) : cudaMalloc(&p, n * sizeof(T)));
    return p;
}

void expect(const char *what, int i, double value, double ref, double tolerance = 0) {
    if (!(std::abs(value - ref) <= tolerance)) {
        fprintf(stderr, "%s[%d]: %.12g vs %.12g (tolerance %.3g)\n", what, i, value, ref,
                tolerance);
        std::exit(1);
    }
}

// Independent scalar decoder. Each byte pairs columns j and j+4 of an octet.
int code(low::Matrix w, int i) {
    int byte = w.data[(i / 8) * 4 + i % 4];
    return (((byte >> (i & 4)) & 15) ^ 8) - 8;
}

void check_weights(const BF *src, low::Matrix w, int count, bool report) {
    double error = 0, power = 0, naive_error = 0;
    for (int i = 0; i < count; i += 32) {
        float s = float(w.scales[i / 32]) * 16;
        float peak = 0;
        for (int j = i; j < i + 32; ++j)
            peak = std::max(peak, std::abs(float(src[j])));
        if (!peak)
            expect("zero scale", i, s, 0);
        double fitted = 0, baseline = 0;
        float naive = float(BF(peak / 112.f)) * 16;
        for (int j = i; j < i + 32; ++j) {
            float v = float(src[j]);
            int q = code(w, j);
            expect("signed nibble", j, q,
                   s ? std::clamp(std::nearbyint(v / s), -8.f, 7.f) : 0);
            double delta = v - double(q) * s;
            double simple = v - (naive ? std::nearbyint(v / naive) * double(naive) : 0);
            fitted += delta * delta;
            baseline += simple * simple;
            power += double(v) * v;
        }
        // The fit must at least match ordinary nearest rounding with peak / 7.
        if (fitted > baseline)
            expect("group SSE", i, fitted, baseline, 2e-6 * baseline);
        error += fitted;
        naive_error += baseline;
    }
    if (!(error <= 0.012 * power)) {
        fprintf(stderr, "weight relative RMSE %.6g\n", std::sqrt(error / power));
        std::exit(1);
    }
    if (report)
        printf("Weight relative RMSE: Q4 %.5f, peak/7 %.5f\n", std::sqrt(error / power),
               std::sqrt(naive_error / power));
}

template <int Batch>
void check_batch(low::Matrix w, const int8_t *x, const float *xs, const float *singles,
                 float *out, int rows, int cols) {
    for (bool full : {false, true}) {
        std::fill_n(out - guard, inputs * rows + 2 * guard, -1234567.f);
        if (full)
            low::gemv<true, Batch>(w, x, xs, out, rows, cols);
        else
            low::gemv<false, Batch>(w, x, xs, out, rows, cols);
        check(cudaStreamSynchronize(cudaStreamPerThread));
        for (int i = -guard; i < inputs * rows + guard; ++i) {
            if (i < 0 || i >= Batch * rows) {
                expect("output guard", i, out[i], -1234567.f);
                continue;
            }
            float ref = full ? singles[i] : float(BF(singles[i]));
            if (std::memcmp(&ref, out + i, sizeof(float))) {
                fprintf(stderr, "width %d batch %d input %d row %d full %d: %a vs %a\n",
                        cols, Batch, i / rows, i % rows, full, out[i], ref);
                std::exit(1);
            }
        }
    }
    if constexpr (Batch < inputs)
        check_batch<Batch + 1>(w, x, xs, singles, out, rows, cols);
}

void test(int rows, int cols) {
    const int n = rows * cols;
    auto src = buffer<BF>(n);
    auto raw = buffer<uint8_t>(low::bytes(rows, cols) + 2 * guard);
    auto activations = buffer<float>(inputs * cols);
    auto x = buffer<int8_t>(inputs * cols);
    auto xs = buffer<float>(inputs * cols / 64);
    auto singles = buffer<float>(inputs * rows);
    auto output = buffer<float>(inputs * rows + 2 * guard);
    std::fill_n(raw, low::bytes(rows, cols) + 2 * guard, 0xa5);
    std::mt19937 rng(17);
    std::normal_distribution<float> sample;
    for (int i = 0; i < n; ++i)
        src[i] = BF(i < cols || i / 32 % 17 == 0 ? 0.f : sample(rng) * (1 + i / 32 % 5));
    if (rows > 1) {
        // Both signs of the extremum, all 16 codes and the 32/64 boundary.
        for (int i = 0; i < 64; ++i)
            src[cols + i] = BF((i % 16 - 8) * (i < 32 ? 0.125f : -2.f));
    }
    if (rows > 2) {
        // A sparse, exactly representable group need not use the outermost codes.
        std::fill_n(src + 2 * cols, 32, BF(0.f));
        src[2 * cols] = BF(-6.f);
        src[2 * cols + 31] = BF(1.f);
    }
    for (int i = 0; i < inputs * cols; ++i)
        activations[i] = i < cols || i / 64 % 19 == 0 ? 0.f : sample(rng) * (1 << (i / cols));
    std::fill_n(activations + cols, 32, -127.f);
    std::fill_n(activations + cols + 32, 32, 127.f);

    cudaGraph_t graph;
    cudaGraphExec_t exec;
    auto stream = cudaStreamPerThread;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    low::Matrix w{};
    w = low::pack(src, raw + guard, rows, cols);
    quant_q8(activations, x, xs, inputs * cols, stream);
    for (int b = 0; b < inputs; ++b)
        low::gemv<true, 1>(w, x + b * cols, xs + b * cols / 64, singles + b * rows, rows, cols);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphLaunch(exec, stream));
    check(cudaStreamSynchronize(stream));
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    for (int i = 0; i < guard; ++i) {
        expect("prefix", i, raw[i], 0xa5);
        expect("suffix", i, raw[guard + low::bytes(rows, cols) + i], 0xa5);
    }
    check_weights(src, w, n, cols == D);
    if (rows > 2) {
        for (int i = cols; i < cols + 64; ++i)
            expect("dense exact", i, code(w, i) * 16.f * float(w.scales[i / 32]), float(src[i]));
        for (int i = 2 * cols; i < 2 * cols + 32; ++i)
            expect("sparse exact", i, code(w, i) * 16.f * float(w.scales[i / 32]), float(src[i]));
    }
    // Measure both kernels against the same unquantized reference. Q8 requires
    // whole CTAs of rows, unlike the odd sizes used by the guard tests.
    if (cols == D) {
        auto q = buffer<int8_t>(n);
        auto peaks = buffer<BF>(n / 64);
        pack_q8(src, q, peaks, n, stream);
        gemv_q8<true, inputs>(q, peaks, x, xs, output, rows, cols, stream);
        check(cudaStreamSynchronize(stream));
        check(cudaFree(q));
        check(cudaFree(peaks));
    }
    double power = 0, q4_error = 0, q8_error = 0;
    for (int b = 0; b < inputs; ++b) {
        for (int r = 0; r < rows; ++r) {
            double ref = 0, magnitude = 0, original = 0;
            for (int c = 0; c < cols; ++c) {
                int i = r * cols + c, j = b * cols + c;
                double weight = code(w, i) * 16. * float(w.scales[i / 32]);
                double term = weight * x[j] * xs[j / 64];
                ref += term;
                magnitude += std::abs(term);
                original += double(float(src[i])) * activations[j];
            }
            int index = b * rows + r;
            expect("CPU FP64 dot", index, singles[index], ref, 1e-6 * magnitude);
            if (cols == D) {
                power += original * original;
                q4_error += std::pow(original - singles[index], 2);
                q8_error += std::pow(original - output[index], 2);
            }
        }
    }
    if (cols == D) {
        printf("Synthetic %dx%d FP32 outputs vs BF16 weights x FP32 inputs, relative RMSE: "
               "Q4 %.5f, Q8 %.5f\n", rows, cols, std::sqrt(q4_error / power),
               std::sqrt(q8_error / power));
        expect("Q4 relative RMSE", cols, std::sqrt(q4_error / power), 0, .10);
        expect("Q8 relative RMSE", cols, std::sqrt(q8_error / power), 0, .02);
    }
    check_batch<1>(w, x, xs, singles, output + guard, rows, cols);
    if (cols == D) {
        // Poison the inputs so a missing dependency cannot reuse the reference activations.
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        check(cudaMemsetAsync(x, 0, inputs * cols, stream));
        check(cudaMemsetAsync(xs, 0, inputs * cols / 64 * sizeof(float), stream));
        quant_q8(activations, x, xs, inputs * cols, stream);
        low::gemv<false, inputs>(w, x, xs, output, rows, cols, true);
        check(cudaStreamEndCapture(stream, &graph));
        expect("INT4 PDL edges", cols, nano_pdl_edges(graph), 1);
        check(cudaGraphInstantiate(&exec, graph, 0));
        for (int repeat = 0; repeat < 8; ++repeat) {
            check(cudaGraphLaunch(exec, stream));
            check(cudaStreamSynchronize(stream));
            for (int i = 0; i < inputs * rows; ++i) {
                float ref = float(BF(singles[i]));
                if (std::memcmp(&ref, output + i, sizeof(float))) {
                    fprintf(stderr, "INT4 PDL replay %d output %d: %a vs %a\n", repeat, i,
                            output[i], ref);
                    std::exit(1);
                }
            }
        }
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    }
    void *buffers[] = {src, raw, activations, x, xs, singles, output};
    for (void *p : buffers)
        check(cudaFree(p));
}

// Use different matrices on successive launches to avoid timing cached weights.
__global__ void init(BF *w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned v = (i * 2654435761u) ^ (i >> 7);
        w[i] = BF(float(int(v >> 16) - 32768) / 32768.f);
    }
}

template <class F> float time_us(int copies, F launch) {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    float samples[3];
    launch(0);
    for (float &sample : samples) {
        check(cudaEventRecord(start, cudaStreamPerThread));
        for (int i = 0; i < copies; ++i)
            launch(i);
        check(cudaEventRecord(end, cudaStreamPerThread));
        check(cudaEventSynchronize(end));
        check(cudaEventElapsedTime(&sample, start, end));
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    std::sort(samples, samples + 3);
    return 1000.f * samples[1] / copies;
}

template <int Batch>
void compare(int rows, int cols, int copies, low::Matrix w, const int8_t *q, const BF *peaks,
             const int8_t *x, const float *xs, float *out) {
    int n = rows * cols;
    float q8 = time_us(copies, [&](int i) {
        if (rows == VOCAB)
            gemv_q8<true, Batch>(q + i * n, peaks + i * n / 64, x, xs, out, rows, cols,
                                 cudaStreamPerThread);
        else
            gemv_q8<false, Batch>(q + i * n, peaks + i * n / 64, x, xs, out, rows, cols,
                                  cudaStreamPerThread);
    });
    float q4 = time_us(copies, [&](int i) {
        low::Matrix a{w.data + i * n / 2, w.scales + i * n / 32};
        if (rows == VOCAB)
            low::gemv<true, Batch>(a, x, xs, out, rows, cols);
        else
            low::gemv<false, Batch>(a, x, xs, out, rows, cols);
    });
    printf("%6d %5d %d %8.2f %8.2f %5.2fx\n", rows, cols, Batch, q8, q4, q8 / q4);
    if constexpr (Batch < inputs)
        compare<Batch + 1>(rows, cols, copies, w, q, peaks, x, xs, out);
}

void bench(int rows, int cols) {
    int copies = 1 + ((128 << 20) - 1) / (rows * cols), n = rows * cols * copies;
    auto src = buffer<BF>(n, false);
    auto raw = buffer<uint8_t>(low::bytes(rows * copies, cols), false);
    auto q = buffer<int8_t>(n, false);
    auto peaks = buffer<BF>(n / 64, false);
    auto in = buffer<float>(inputs * cols);
    auto x = buffer<int8_t>(inputs * cols, false);
    auto xs = buffer<float>(inputs * cols / 64, false);
    auto out = buffer<float>(inputs * rows, false);
    for (int i = 0; i < inputs * cols; ++i)
        in[i] = (i % 251 - 125) * .01f;
    init<<<(n + 255) / 256, 256, 0, cudaStreamPerThread>>>(src, n);
    cudaEvent_t start, mid, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&mid));
    check(cudaEventCreate(&end));
    check(cudaEventRecord(start, cudaStreamPerThread));
    pack_q8(src, q, peaks, n, cudaStreamPerThread);
    check(cudaEventRecord(mid, cudaStreamPerThread));
    auto w = low::pack(src, raw, rows * copies, cols);
    check(cudaEventRecord(end, cudaStreamPerThread));
    quant_q8(in, x, xs, inputs * cols, cudaStreamPerThread);
    check(cudaStreamSynchronize(cudaStreamPerThread));
    if (rows == VOCAB) {
        float q8_ms, q4_ms;
        check(cudaEventElapsedTime(&q8_ms, start, mid));
        check(cudaEventElapsedTime(&q4_ms, mid, end));
        printf("Head pack: Q8 %.2f ms, Q4 %.2f ms\n", q8_ms, q4_ms);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(mid));
    check(cudaEventDestroy(end));
    check(cudaFree(src));
    compare<1>(rows, cols, copies, w, q, peaks, x, xs, out);
    void *buffers[] = {raw, q, peaks, in, x, xs, out};
    for (void *p : buffers)
        check(cudaFree(p));
}
} // namespace

int main(int argc, char **argv) {
    test(1, 64);
    test(7, 192);
    test(513, 128);
    test(8193, 64);
    for (int cols : {768, 1536, D, 4096, 6144, 12288})
        test(cols == D ? 1024 : 23, cols);
    puts("INT4 OK: CPU decode, FP64 dots, BF16, guards, CUDA graph, bitwise batches 1..8");
    if (argc == 2 && !std::strcmp(argv[1], "--bench")) {
        puts("  rows  cols B    Q8_us    Q4_us speedup");
        for (int rows : {VOCAB, Q, K, V, 1536, 4096, 12288})
            bench(rows, D);
        for (int cols : {768, 1536, 4096, 6144, 12288})
            bench(D, cols);
    }
}
