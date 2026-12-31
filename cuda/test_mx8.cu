// Native MXFP8 operands: lossless packing, and products against the BF16 path.
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
#include "mx8.cuh"

template <class T> static T *device(size_t n) {
    void *p;
    assert(!cudaMalloc(&p, n * sizeof(T)));
    return static_cast<T *>(p);
}
template <class T> static std::vector<T> host(const T *p, size_t n) {
    std::vector<T> v(n);
    assert(!cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
// Undo the layout: values are row-major, scales are in 128 x 4 tiles.
__global__ void unpack(Nvfp4 in, float *out, int k) {
    int row = blockIdx.x, col = blockIdx.y * 256 + threadIdx.x;
    if (col >= k)
        return;
    __nv_fp8_e4m3 v;
    v.__x = in.values[size_t(row) * k + col];
    unsigned e = in.scales[mx8::scale_index(row, col / 32, k)];
    out[size_t(row) * k + col] = e ? float(v) * __uint_as_float(e << 23) : 0.f;
}
// The rounding that the BF16 path applies to the same rows.
template <bool Activate> __global__ void reference(const BF *x, BF *out, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = BF(warp_mx(Activate ? activation<false>(float(x[i])) : float(x[i])));
}
static std::vector<float> values(Nvfp4 in, int rows, int k) {
    auto *out = device<float>(size_t(rows) * k);
    unpack<<<dim3(rows, (k + 255) / 256), 256>>>(in, out, k);
    auto v = host(out, size_t(rows) * k);
    cudaFree(out);
    return v;
}

template <bool Activate> static void check_inputs(int rows, int k) {
    std::mt19937 random(rows + k);
    std::normal_distribution<float> normal;
    std::vector<BF> x(size_t(rows) * k);
    for (size_t i = 0; i < x.size(); ++i) { // zero blocks, and blocks of very different size
        int block = int(i / 32 % 11);
        x[i] = BF(block ? std::ldexp(normal(random), 4 * block - 24) : 0.f);
    }
    auto *in = device<BF>(x.size()), *rounded = device<BF>(x.size());
    auto *packed = device<uint8_t>(mx8::bytes(rows, k));
    assert(!cudaMemcpy(in, x.data(), x.size() * sizeof(BF), cudaMemcpyHostToDevice));
    auto out = mx8::launch<Activate>(in, packed, rows, k);
    reference<Activate><<<(x.size() + 255) / 256, 256>>>(in, rounded, x.size());
    auto got = values(out, rows, k);
    auto want = host(rounded, x.size());
    for (size_t i = 0; i < x.size(); ++i)
        assert(got[i] == float(want[i]));
    cudaFree(in), cudaFree(rounded), cudaFree(packed);
}

static void check_product(int m, int n, int k) {
    std::mt19937 random(m + n + k);
    std::normal_distribution<float> normal;
    std::vector<float> scale(size_t(m) * k / 32);
    std::vector<BF> w(size_t(m) * k), x(size_t(n) * k);
    for (size_t i = 0; i < w.size(); ++i) {
        auto &s = scale[i / 32];
        if (i % 32 == 0)
            s = std::ldexp(1.f, int(random() % 9) - 14);
        w[i] = BF(float(__nv_fp8_e4m3(normal(random) * 40)) * s);
    }
    for (auto &v : x)
        v = BF(normal(random));
    auto *dw = device<BF>(w.size()), *dx = device<BF>(x.size()), *rounded = device<BF>(x.size());
    auto *ds = device<float>(scale.size());
    auto *y = device<BF>(size_t(m) * n);
    auto *lost = device<int>(1);
    auto *pw = device<uint8_t>(mx8::bytes(m, k)), *px = device<uint8_t>(mx8::bytes(n, k));
    assert(!cudaMemcpy(dw, w.data(), w.size() * sizeof(BF), cudaMemcpyHostToDevice));
    assert(!cudaMemcpy(dx, x.data(), x.size() * sizeof(BF), cudaMemcpyHostToDevice));
    assert(!cudaMemcpy(ds, scale.data(), scale.size() * sizeof(float), cudaMemcpyHostToDevice));
    assert(!cudaMemset(lost, 0, sizeof(int)));
    auto weights = mx8::layout(pw, m, k);
    int blocks = m * (k / 32);
    mx8::pack_weight<<<(blocks + 63) / 64, 256>>>(dw, ds, weights, k, blocks, lost);
    assert(host(lost, 1)[0] == 0);
    auto stored = values(weights, m, k);
    for (size_t i = 0; i < w.size(); ++i)
        assert(stored[i] == float(w[i]));
    auto inputs = mx8::launch(dx, px, n, k);
    reference<false><<<(x.size() + 255) / 256, 256>>>(dx, rounded, x.size());
    cublasLtHandle_t handle;
    assert(cublasLtCreate(&handle) == CUBLAS_STATUS_SUCCESS);
    assert(mx8::gemm(handle, weights, inputs, y, m, n, k) == CUBLAS_STATUS_SUCCESS);
    auto out = host(y, size_t(m) * n), in = host(rounded, x.size());
    for (int j = 0; j < n; j += std::max(1, n / 16))
        for (int i = 0; i < m; i += std::max(1, m / 64)) {
            double sum = 0, size = 0;
            for (int l = 0; l < k; ++l) {
                double p = double(float(w[size_t(i) * k + l])) * float(in[size_t(j) * k + l]);
                sum += p, size += std::fabs(p);
            }
            // Half a BF16 step for the output, and FP32 accumulation.
            assert(std::fabs(float(out[size_t(j) * m + i]) - sum) <=
                   std::fabs(sum) / 256 + size * k * 0x1p-24 + 1e-30);
        }
    // A value between two codes and a scale that is no power of two are reported.
    w[5 * 32 + 3] = BF(1.0625f * scale[5]), w[5 * 32 + 4] = BF(1.0703125f * scale[5]);
    scale[9] *= 1.5f;
    assert(!cudaMemcpy(dw, w.data(), w.size() * sizeof(BF), cudaMemcpyHostToDevice));
    assert(!cudaMemcpy(ds, scale.data(), scale.size() * sizeof(float), cudaMemcpyHostToDevice));
    mx8::pack_weight<<<(blocks + 63) / 64, 256>>>(dw, ds, weights, k, blocks, lost);
    assert(host(lost, 1)[0] > 1);
    cublasLtDestroy(handle);
    for (void *p : {(void *)dw, (void *)dx, (void *)rounded, (void *)ds, (void *)y, (void *)lost,
                    (void *)pw, (void *)px})
        cudaFree(p);
}

int main() {
    for (int k : {3072, 4096, 12288})
        for (int rows : {1, 31, 129, 2048}) {
            check_inputs<false>(rows, k);
            check_inputs<true>(rows, k);
        }
    puts("MXFP8 inputs: every value equals the BF16 path's rounding");
    for (int n : {8, 129, 2048}) {
        check_product(4096, n, 3072);
        check_product(3072, n, 4096);
        check_product(12288, n, 3072);
        check_product(3072, n, 12288);
    }
    assert(!cudaGetLastError());
    puts("MXFP8 weights: lossless, unrepresentable blocks reported, products OK");
}
