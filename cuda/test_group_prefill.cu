// Compare the segmented cold path to independent prompts, including cache guards.
#include "long.cuh"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
template <class T> T *alloc(size_t count) {
    T *ptr;
    assert(!cudaMallocManaged(&ptr, count * sizeof(T)));
    return ptr;
}

template <class T> void compare(const T *a, const T *b, size_t count) {
    assert(!cudaDeviceSynchronize());
    assert(!std::memcmp(a, b, count * sizeof(T)));
}

// Exercise different E4M3 exponents. Uniform scales can hide a change
// in the cuBLASLt reduction order when a second prompt changes N.
__global__ void varied(BF *p, int seed, float scale) {
    int i = blockIdx.x * 256 + threadIdx.x;
    unsigned x = (i + seed) * 2654435761u;
    x ^= x >> 15;
    x *= 2246822519u;
    x ^= x >> 13;
    int power = ((i / 16) * 317u + (x >> 27)) % 16;
    p[i] = BF((int(x & 8191) - 4096) * scale * (1 << power));
}

void check_down(cublasLtHandle_t lt, Prompt *p, int k, const std::vector<int> &lengths) {
    ShortBatch group{};
    int rows = 0;
    for (int n : lengths) {
        group.push({}, n);
        rows += n;
    }
    assert(rows <= WINDOW);
    auto *data = alloc<uint8_t>(fp4_bytes(D, k));
    varied<<<D * k / 256, 256>>>(p->result, 1907, 0x1p-28f);
    auto matrix = pack_fp4<64>(p->result, data, D, k);
    varied<<<rows * k / 256, 256>>>(p->input, 7081, 0x1p-21f);
    Gemm g{nullptr, p, rows};
    g.lt = lt;
    g.group = &group;
    g.quantize(k);
    g.low_project(matrix, nullptr, D, k, p->update);
    assert(g.status == CUBLAS_STATUS_SUCCESS);
    group.each([&](Lane, int base, int n) {
        Gemm part{nullptr, p, n};
        part.lt = lt;
        part.low_input = pack_fp4<4>(p->input + base * k, p->low, n, k);
        part.low_project(matrix, nullptr, D, k, p->result + base * D);
        assert(part.status == CUBLAS_STATUS_SUCCESS);
    });
    compare(p->update, p->result, rows * D);
    assert(!cudaFree(data));
    printf("%d rows: identical NVFP4 down projection with K=%d\n", rows, k);
}

void check(cublasHandle_t handle, cublasLtHandle_t lt, Prompt *p, const std::vector<int> &lengths) {
    ShortBatch group{};
    constexpr int layer = 1;
    int rows = 0;
    for (int n : lengths) {
        Lane lane{};
        lane.capacity = n + 3;
        lane.kv = alloc<BF>(2 * lane.capacity * 512);
        lane.keys = alloc<BF>(2 * lane.capacity * 128);
        lane.state = alloc<float>(2 * GDP_SIZE);
        lane.history = alloc<float>(2 * TAPS);
        group.push(lane, n);
        rows += n;
    }
    Gemm g{handle, p, rows};
    g.lt = lt;
    g.group = &group;
    auto *w = alloc<BF>(Q * D);
    auto *src = alloc<BF>(rows * D);
    auto *ref = alloc<BF>(rows * Q);
    auto *actual = alloc<BF>(rows * Q);
    auto *x = alloc<float>(rows * V);
    auto *h = alloc<float>(SLOTS * TAPS);
    auto *state = alloc<float>(SLOTS * GDP_SIZE);
    auto *indices = alloc<BF>(rows * 128);
    auto *kv = alloc<BF>(rows * 512);
    auto *keys = alloc<BF>(rows * 128);
    auto *mix = alloc<BF>(rows * 4096);
    auto *q = alloc<BF>(rows * 4096);
    auto *recur = alloc<float>(rows * 1536);
    for (int i = 0; i < Q * D; ++i)
        w[i] = BF((i % 157 - 78) * .0031f);
    for (int i = 0; i < rows * D; ++i)
        src[i] = BF((i % 41 - 20) * .0017f);
    for (int i = 0; i < rows * 128; ++i)
        indices[i] = BF((i % 37 - 18) * .012f);
    for (int i = 0; i < rows * 4096; ++i)
        q[i] = BF((i % 53 - 26) * .001f);
    auto *r = &p->rows;
    assert(!cudaMemset(h, 0, sizeof(float) * SLOTS * TAPS));
    assert(!cudaMemset(state, 0, sizeof(float) * SLOTS * GDP_SIZE));
    assert(!cudaMemset(r->dt, 0, rows * 24 * sizeof(float)));
    assert(!cudaMemset(r->beta, 0, rows * 72 * sizeof(float)));
    for (int i = 0; i < rows * 256; ++i) {
        r->k[i] = (i % 151 - 75) * .03f;
        r->v[i] = (i % 201 - 100) * .02f;
    }
    for (int i = 0; i < group.count; ++i) {
        auto l = group.lanes[i];
        assert(!cudaMemset(l.state, 0, 2 * GDP_SIZE * sizeof(float)));
        assert(!cudaMemset(l.history, 0, 2 * TAPS * sizeof(float)));
        assert(!cudaMemset(l.kv, 0x55, 2 * l.capacity * 512 * sizeof(BF)));
        assert(!cudaMemset(l.keys, 0x55, 2 * l.capacity * 128 * sizeof(BF)));
    }
    g.project(w, nullptr, Q, D, false, actual, src);
    assert(g.status == CUBLAS_STATUS_SUCCESS);
    group.store_keys(indices, layer);
    group.store_kv(r->k, r->v, layer);
    group.attend(g, q, p->input, layer);
    assert(g.status == CUBLAS_STATUS_SUCCESS);
    int start = 0;
    for (int i = 0; i < group.count; ++i) {
        int n = lengths[i];
        Gemm part{handle, p, n};
        part.lt = lt;
        part.project(w, nullptr, Q, D, false, ref + start * Q, src + start * D);
        index_fp8<<<n, 128>>>(indices + start * 128, keys + start * 128, 0, nullptr);
        cache_rows<<<dim3(4, n), 128>>>(r->k + start * 256, r->v + start * 256,
                                         kv + start * 512, 0, nullptr);
        part.attend(q + start * 4096, kv + start * 512, mix + start * 4096);
        assert(part.status == CUBLAS_STATUS_SUCCESS);
        auto l = group.lanes[i];
        compare(keys + start * 128, l.keys + l.capacity * 128, n * 128);
        compare(kv + start * 512, l.kv + l.capacity * 512, n * 512);
        for (auto width : {128, 512}) {
            auto *ptr = reinterpret_cast<unsigned short *>(width == 128 ? l.keys : l.kv);
            assert(ptr[l.capacity * width - 1] == 0x5555);
            assert(ptr[(l.capacity + n) * width] == 0x5555);
        }
        start += n;
    }
    compare(actual, ref, rows * Q);
    compare(mix, p->input, rows * 4096);
    // Repack each segment independently for the reference, including its
    // padded E4M3 scale tiles and its own cuBLASLt algorithm selection.
    auto *data = alloc<uint8_t>(fp4_bytes(Q, D));
    auto matrix = pack_fp4<64>(w, data, Q, D);
    g.low_input = pack_fp4<4>(src, p->low, rows, D);
    g.low_project(matrix, nullptr, Q, D, actual);
    assert(g.status == CUBLAS_STATUS_SUCCESS);
    group.each([&](Lane, int base, int n) {
        Gemm part{handle, p, n};
        part.lt = lt;
        part.low_input = pack_fp4<4>(src + base * D, p->low, n, D);
        part.low_project(matrix, nullptr, Q, D, ref + base * Q);
        assert(part.status == CUBLAS_STATUS_SUCCESS);
    });
    compare(actual, ref, rows * Q);
    assert(!cudaFree(data));
    for (int i = 0; i < rows * K; ++i)
        p->result[i] = BF((i % 71 - 35) * .002f);
    for (int slot = 4; slot <= 6; ++slot) {
        int offset = slot == 4 ? 0 : slot == 5 ? Q : Q + K;
        int cols = slot == 4 ? Q : slot == 5 ? K : V;
        group.convolve(p, w, w, w, layer, slot, offset, cols);
        start = 0;
        for (int i = 0; i < group.count; ++i) {
            int n = lengths[i];
            auto *taps = h + i * TAPS + offset;
            auto *proj = p->result + start * cols;
            if (slot == 6)
                prompt_conv<<<dim3(V / 256, n), 256>>>(proj, x + start * V, taps, w, n, V);
            else if (slot == 4)
                gdp_conv<true><<<3 * n, 256>>>(proj, taps, w, n, r->dt + start * 24, w, w,
                                                p->coeff + (rows + start) * 24,
                                                p->gdp + (rows + start) * 24);
            else
                gdp_conv<false><<<9 * n, 256>>>(proj, taps, w, n, r->beta + start * 72, nullptr,
                                                 nullptr, p->coeff + (rows + start) * 24,
                                                 p->gdp + (rows + start) * 24);
            start += n;
        }
    }
    compare(r->v, x, rows * V);
    compare(p->gdp, p->gdp + rows * 24, rows * 24);
    compare(p->coeff, p->coeff + rows * 24, rows * 24);
    assert(!group.recur(p, layer));
    start = 0;
    for (int i = 0; i < group.count; ++i) {
        int n = lengths[i];
        assert(!prefill_recurrence(p->gdp + start * 24, x + start * V, p->coeff + start * 24,
                                    state + i * GDP_SIZE, recur + start * 1536, n, {},
                                    cudaStreamPerThread));
        auto l = group.lanes[i];
        compare(l.state + GDP_SIZE, state + i * GDP_SIZE, GDP_SIZE);
        compare(l.history + TAPS, h + i * TAPS, TAPS);
        for (auto ptr : {l.state, l.history}) assert(!cudaFree(ptr));
        for (auto ptr : {l.kv, l.keys}) assert(!cudaFree(ptr));
        start += n;
    }
    compare(recur, r->mixed, rows * 1536);
    for (auto ptr : {w, src, ref, actual, indices, kv, keys, mix, q}) assert(!cudaFree(ptr));
    for (auto ptr : {x, h, state, recur}) assert(!cudaFree(ptr));
    printf("%d segments / %d rows: identical BF16/FP4, K/V, keys, attention, taps and state\n",
           group.count, rows);
}
} // namespace

int main() {
    auto *p = alloc<Prompt>(1);
    cublasHandle_t handle;
    cublasLtHandle_t lt;
    assert(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS);
    assert(cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS);
    assert(cublasSetStream(handle, cudaStreamPerThread) == CUBLAS_STATUS_SUCCESS);
    check_down(lt, p, 1536, {1, 2, 3, 5, 65, 127, 132, 135});
    check_down(lt, p, 12288, {52, 56, 54, 52, 56, 54, 52, 56});
    check_down(lt, p, 4096, {127, 128, 129, 130, 131, 132, 133, 134});
    check_down(lt, p, 12288, {1, 2047});
    check(handle, lt, p, {1, 2, 3, 5, 65, 127, 132, 135});
    check(handle, lt, p, {52, 52, 52, 54, 54, 56, 56, 56});
    check(handle, lt, p, {256, 256, 256, 256, 256, 256, 256, 256});
    check(handle, lt, p, {65, 129});
    assert(cublasLtDestroy(lt) == CUBLAS_STATUS_SUCCESS);
    assert(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS);
    assert(!cudaFree(p));
}
