// Exercise the real GB10 DSA selector on an entire 1M plane. The first and last
// K/V tiles alone are readable: any spurious index in the middle must fault.
// The shorter cases also check the GB10 fast paths after mapping and trimming.
#include "pages.cuh"
#include "select.cuh"
#include "sparse.cuh"
#include "decode_heads.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
constexpr int clients = 2, queries = 17;
static_assert(CONTEXT == 1048576 && queries > 8 && WINDOW == 2048);

template <typename T> T *alloc(size_t count) {
    T *p;
    assert(!cudaMallocManaged(&p, sizeof(T) * count));
    return p;
}

// Supplement the candidate's last-tile test mapping with a complete DSA
// history and one early K/V tile per session. Release before closing it.
struct Extra {
    CUdeviceptr location;
    size_t bytes;
    void map_raw(void *p, size_t count_bytes) {
        location = reinterpret_cast<CUdeviceptr>(p);
        bytes = count_bytes;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        assert(!cuCtxGetDevice(&prop.location.id));
        CUmemGenericAllocationHandle handle;
        assert(!cuMemCreate(&handle, bytes, &prop, 0));
        assert(!cuMemMap(location, bytes, 0, handle, 0));
        assert(!cuMemRelease(handle));
        CUmemAccessDesc access{};
        access.location = prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        assert(!cuMemSetAccess(location, bytes, &access, 1));
        assert(!cudaMemset(p, 0, bytes));
    }
    void map(BF *p, size_t count) { map_raw(p, count * sizeof(BF)); }
    void release() { assert(!cuMemUnmap(location, bytes)); }
};

// Decode scores are uniform within each client and differ between clients.
// The prefill query is zero. Only the indexer's first component
// discriminates: score 2 for the recent suffix, 1 for tied old keys, and
// 8 beyond the causal boundary. Early ties must be resolved by ascending ID.
__global__ void prepare(BF *kv, BF *keys, int tile, int last, int recent, int client) {
    int row = blockIdx.x;
    int col = threadIdx.x;
    int late = CONTEXT - tile + row;
    if (!col) {
        keys[row * 128] = BF(row < WINDOW ? 1.f : 0.f);
        keys[late * 128] = BF(late > last ? 8.f : late >= recent ? 2.f : 0.f);
    }
    kv[row * 512 + col] = BF(col ? 0.f : 16.f * (client + 1));
    kv[late * 512 + col] = BF(col ? 0.f : 16.f * (client + 1));
    kv[row * 512 + 256 + col] = BF(1.f + client);
    kv[late * 512 + 256 + col] = BF(3.f + client);
}

// All old keys tie at one. Give the last 16..32 valid keys a better score,
// then make the first excluded key higher still to catch look-ahead.
__global__ void prefix_rows(BF *kv, BF *keys, int last, int recent, int client) {
    int row = blockIdx.x, col = threadIdx.x;
    if (col < 128)
        keys[row * 128 + col] = BF(col ? 0.f : row > last ? 8.f : row >= recent ? 2.f : 1.f);
    kv[row * 512 + col] = BF(0.f);
    kv[row * 512 + 256 + col] = BF((row >= recent ? 3.f : 1.f) + client);
}

void prefill(const BF *query, const BF *weights, const BF *qb, BF *keys, BF *kv, int *ids,
             void *scratch, float *scores, BF *probs, float *out, int start) {
    select_dsa(query, keys, weights, ids, scratch, queries, start, nullptr, nullptr, 0, true);
    assert(!cudaGetLastError());
    if (stage_queries(true, start + queries))
        prefill_qk::score<<<dim3(WINDOW / 32, queries), 128>>>(qb, kv, ids, scores);
    else
        sparse_qk<<<dim3(WINDOW / 32, queries), 128>>>(qb, kv, ids, scores);
    assert(!cudaGetLastError());
    causal_softmax<<<queries * 16, 256>>>(scores, probs, WINDOW, WINDOW);
    assert(!cudaGetLastError());
    prefill_pv::launch(4, queries, probs, kv, ids, out);
    assert(!cudaGetLastError());
}

void verify(const int *ids, const float *out, int last, int recent, int client, bool decode) {
    int tail = last + 1 - recent;
    int early = WINDOW - tail;
    assert(early > 0 && early < WINDOW);
    for (int j = 0; j < WINDOW; ++j) {
        int expected = j < early ? j : recent + j - early;
        if (ids[j] != expected) {
            fprintf(stderr, "client=%d last=%d j=%d expected=%d got=%d\n", client, last, j,
                    expected, ids[j]);
            std::abort();
        }
    }
    float mean = (1.f + client) + 2.f * tail / WINDOW;
    float expected = decode ? float(BF(mean)) : mean;
    for (int j = 0; j < 4096; ++j) {
        if (out[j] != expected) {
            fprintf(stderr, "client=%d last=%d j=%d expected=%g got=%g\n", client, last, j,
                    expected, out[j]);
            std::abort();
        }
    }
}
// NVFP4 rows with values chosen inside the exact E2M1 lattice.
__device__ inline void nv_kv_row(uint8_t *row, float kval, float vval) {
    memset(row, 0, ::nvfp4::KV_ROW_BYTES);
    if (kval > 0) {
        auto *b = reinterpret_cast<::nvfp4::Block *>(row);
        b->d[0] = ::nvfp4::fp32_to_ue4m3(kval / 6.f);
        b->qs[0] = 0x07; // element 0 is the maximum E2M1 code
    }
    if (vval > 0) {
        uint8_t s = ::nvfp4::fp32_to_ue4m3(vval / 6.f);
        for (int blk = 0; blk < ::nvfp4::KV_BLOCKS; ++blk) {
            auto *b = reinterpret_cast<::nvfp4::Block *>(
                row + (::nvfp4::KV_BLOCKS + blk) * ::nvfp4::BLOCK_BYTES);
            for (int j = 0; j < ::nvfp4::SUB_BLOCKS; ++j)
                b->d[j] = s;
            for (int j = 0; j < ::nvfp4::QK / 2; ++j)
                b->qs[j] = 0x77;
        }
    }
}

__device__ inline void nv_key_row(uint8_t *row, float score) {
    memset(row, 0, ::nvfp4::KEY_STRIDE);
    if (!(score > 0))
        return;
    auto *b = reinterpret_cast<::nvfp4::Block *>(row);
    b->d[0] = ::nvfp4::fp32_to_ue4m3(1.f); // sub-block max is the filler 6.0
    uint8_t code = score == 1.f ? 2 : score == 2.f ? 4 : score == 4.f ? 6 : 7;
    b->qs[0] = code;  // element 0, low nibble
    b->qs[7] = 0x70;  // element 15 filler = 6.0, high nibble
}

__global__ void prepare_nvfp4(uint8_t *kv_layer, uint8_t *key_layer, int tile, int last,
                              int recent, int client) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tile)
        return;
    int row = idx, late = CONTEXT - tile + idx;
    float kval = 6.f * (client + 1), vearly = 1.5f * (client + 1),
          vrecent = 3.f * (client + 1);
    nv_kv_row(kv_layer + size_t(row) * ::nvfp4::KV_ROW_BYTES, kval, vearly);
    nv_key_row(key_layer + size_t(row) * ::nvfp4::KEY_STRIDE, row < WINDOW ? 1.f : 0.f);
    float score = late > last ? 4.f : late >= recent ? 2.f : 0.f;
    nv_kv_row(kv_layer + size_t(late) * ::nvfp4::KV_ROW_BYTES, kval, vrecent);
    nv_key_row(key_layer + size_t(late) * ::nvfp4::KEY_STRIDE, score);
}

__global__ void prefix_rows_nvfp4(uint8_t *kv_layer, uint8_t *key_layer, int rows, int last,
                                  int recent, int client) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows)
        return;
    float v = (idx >= recent ? 3.f : 1.5f) * (client + 1);
    nv_kv_row(kv_layer + size_t(idx) * ::nvfp4::KV_ROW_BYTES, 0.f, v);
    float score = idx > last ? 4.f : idx >= recent ? 2.f : 1.f;
    nv_key_row(key_layer + size_t(idx) * ::nvfp4::KEY_STRIDE, score);
}

void prefill_nvfp4(const BF *query, const BF *weights, const BF *qb, uint8_t *keys,
                   uint8_t *kv, int *ids, void *scratch, float *scores, BF *probs, float *out,
                   int start) {
    select_dsa(query, keys, weights, ids, scratch, queries, start, nullptr, nullptr, 0, true,
               true);
    assert(!cudaGetLastError());
    if (stage_queries(true, start + queries))
        prefill_qk::score_nvfp4<<<dim3(WINDOW / 32, queries), 128>>>(qb, kv, ids, scores);
    else
        sparse_qk_nvfp4<<<dim3(WINDOW / 32, queries), 128>>>(qb, kv, ids, scores);
    assert(!cudaGetLastError());
    causal_softmax<<<queries * 16, 256>>>(scores, probs, WINDOW, WINDOW);
    assert(!cudaGetLastError());
    prefill_pv::launch_nvfp4(4, queries, probs, kv, ids, out);
    assert(!cudaGetLastError());
}

void verify_nv(const int *ids, const float *out, int last, int recent, int client, bool decode) {
    int tail = last + 1 - recent;
    int early = WINDOW - tail;
    assert(early > 0 && early < WINDOW);
    for (int j = 0; j < WINDOW; ++j) {
        int expected = j < early ? j : recent + j - early;
        if (ids[j] != expected) {
            fprintf(stderr, "nv client=%d last=%d j=%d expected=%d got=%d\n", client, last, j,
                    expected, ids[j]);
            std::abort();
        }
    }
    float early_v = 1.5f * (client + 1), late_v = 3.f * (client + 1);
    float mean = early_v + (late_v - early_v) * tail / WINDOW;
    float expected = decode ? float(BF(mean)) : mean;
    for (int j = 0; j < 4096; ++j) {
        if (fabsf(out[j] - expected) > 1e-5f) {
            fprintf(stderr, "nv client=%d last=%d j=%d expected=%g got=%g\n", client, last, j,
                    expected, out[j]);
            std::abort();
        }
    }
}
} // namespace

int main() {
    assert(!cudaSetDevice(0));
    assert(!cudaFree(nullptr));
    PagedCache cache[clients];
    Extra prefix[clients], history[clients];
    auto lanes = alloc<Lane>(clients);
    auto position = alloc<int>(clients);
    auto query = alloc<BF>(queries * 512);
    auto weights = alloc<BF>(queries * 4);
    auto q = alloc<float>(queries * 4096);
    auto qb = alloc<BF>(queries * 4096);
    auto ids = alloc<int>(queries * WINDOW);
    auto scores = alloc<float>(queries * WINDOW * 16);
    auto probs = alloc<BF>(queries * WINDOW * 16);
    auto out = alloc<float>(queries * 4096);
    auto tuned = alloc<float>(clients * 4096);
    auto tuned_scores = alloc<float>(clients * 16 * WINDOW);
    void *scratch;
    assert(!cudaMalloc(&scratch, SELECT_BYTES));
    for (int i = 0; i < queries * 512; ++i)
        query[i] = BF(i % 512 == 0 ? 1.f : 0.f);
    for (int i = 0; i < queries * 4; ++i)
        weights[i] = BF(i % 4 == 0 ? 1.f : 0.f);
    for (int i = 0; i < queries * 4096; ++i) {
        q[i] = i % 256 == 0 ? 1.f : 0.f;
        qb[i] = BF(0.f);
    }
    for (auto &session : cache)
        assert(!session.open());
    int tile = cache[0].tile();
    assert(tile == cache[1].tile() && tile >= 4096 && tile * 2 < CONTEXT);
    // Straddle all four register-cached threshold sizes, including the
    // transition to the normal threshold and the separate pruning path.
    constexpr int ends[] = {WINDOW + queries, 4096, 4097, 8192, 8193, 16384, 16385, 32768, 32769,
                            32768 + queries};
    for (int end : ends) {
        int start = end - queries;
        auto *kv = cache[0].data() + kv_offset(7, CONTEXT);
        auto *keys = cache[0].data() + kv_offset(9, CONTEXT) + 7ULL * CONTEXT * 128;
        cudaGraphExec_t replay;
        for (int pass = 0; pass < 2; ++pass) {
            assert(!cache[0].grow(end + 1));
            int recent = start - 15 - pass;
            prefix_rows<<<end + 1, 256>>>(kv, keys, end - 1, recent, pass);
            assert(!cudaGetLastError());
            assert(!cudaMemset(ids, 255, queries * WINDOW * sizeof(int)));
            assert(!cudaMemset(out, 255, queries * 4096 * sizeof(float)));
            if (!pass) {
                cudaGraph_t graph;
                assert(
                    !cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
                prefill(query, weights, qb, keys, kv, ids, scratch, scores, probs, out, start);
                assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
                assert(!cudaGraphInstantiate(&replay, graph, 0));
                assert(!cudaGraphDestroy(graph));
            }
            assert(!cudaGraphLaunch(replay, cudaStreamPerThread));
            assert(!cudaDeviceSynchronize());
            for (int r = 0; r < queries; ++r)
                verify(ids + r * WINDOW, out + r * 4096, start + r, recent, pass, false);
            assert(!cache[0].trim(0));
            assert(!PagedCache::total_bytes());
        }
        assert(!cudaGraphExecDestroy(replay));
    }
    for (int layer : {7, 8}) {
        cudaGraphExec_t exec{};
        BF *kv[clients], *keys[clients];
        int recent[clients], last[clients];
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < clients; ++i) {
                assert(!cache[i].test_tail(true));
                BF *base = cache[i].data();
                int pos = CONTEXT - 1 - 107 * i - 33 * pass;
                lanes[i] = {nullptr, nullptr, base, base + 9ULL * CONTEXT * 512,
                            nullptr, CONTEXT, pos,  0};
                last[i] = position[i] = pos - (layer == 8);
                recent[i] = last[i] - WINDOW + 1 + 127 + 353 * i + 257 * pass;
                kv[i] = base + size_t(layer) * CONTEXT * 512;
                keys[i] = lanes[i].keys + size_t(layer) * CONTEXT * 128;
                prefix[i].map(kv[i], tile * 512);
                history[i].map(keys[i], (CONTEXT - tile) * 128);
                assert(!cudaMemset(keys[i] + (CONTEXT - tile) * 128, 0, tile * 128 * sizeof(BF)));
                prepare<<<tile, 256>>>(kv[i], keys[i], tile, last[i], recent[i], i);
                assert(!cudaGetLastError());
            }
            assert(!cudaDeviceSynchronize());
            if (!pass) {
                cudaGraph_t graph;
                assert(
                    !cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
                if (layer == 7) {
                    // The target groups independent histories in a single launch.
                    select_dsa(query, nullptr, weights, ids, scratch, clients, 0, nullptr, lanes,
                               layer, true);
                    assert(!cudaGetLastError());
                    decode_attention(q, nullptr, out, scores, clients, 0, nullptr, ids, lanes,
                                     layer);
                    assert(!cudaGetLastError());
                    decode_heads::launch(decode_heads::mode(false, clients), false, q, nullptr,
                                         tuned, tuned_scores, clients, nullptr, ids, lanes, layer);
                    assert(!cudaGetLastError());
                } else {
                    // Proposals use each client's own device-side draft position.
                    for (int i = 0; i < clients; ++i) {
                        select_dsa(query, keys[i], weights, ids + i * WINDOW, scratch, 1, 0,
                                   position + i, nullptr, 0, true);
                        assert(!cudaGetLastError());
                        decode_attention(q, kv[i], out + i * 4096, scores + i * 16 * WINDOW, 1, 0,
                                         position + i, ids + i * WINDOW);
                        assert(!cudaGetLastError());
                        decode_heads::launch(decode_heads::mode(false, 1), false, q, kv[i],
                                             tuned + i * 4096, tuned_scores + i * 16 * WINDOW, 1,
                                             position + i, ids + i * WINDOW, nullptr, 0);
                        assert(!cudaGetLastError());
                    }
                }
                assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
                assert(!cudaGraphInstantiate(&exec, graph, 0));
                assert(!cudaGraphDestroy(graph));
            }
            auto reset = [&]() {
                assert(!cudaMemset(ids, 255, queries * WINDOW * sizeof(int)));
                assert(!cudaMemset(out, 255, queries * 4096 * sizeof(float)));
                assert(!cudaMemset(scores, 255, queries * WINDOW * 16 * sizeof(float)));
                assert(!cudaMemset(probs, 255, queries * WINDOW * 16 * sizeof(BF)));
            };
            reset();
            assert(!cudaMemset(tuned, 255, clients * 4096 * sizeof(float)));
            assert(!cudaMemset(tuned_scores, 255, clients * 16 * WINDOW * sizeof(float)));
            assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
            assert(!cudaDeviceSynchronize());
            for (int i = 0; i < clients; ++i) {
                verify(ids + i * WINDOW, out + i * 4096, last[i], recent[i], i, true);
                verify(ids + i * WINDOW, tuned + i * 4096, last[i], recent[i], i, true);
                for (int j = i * 16 * WINDOW; j < (i + 1) * 16 * WINDOW; ++j) {
                    assert(scores[j] == float(i + 1));
                    assert(tuned_scores[j] == scores[j]);
                }
            }
            if (layer == 7) {
                for (int i = 0; i < clients; ++i) {
                    reset();
                    int start = last[i] - queries + 1;
                    prefill(query, weights, qb, keys[i], kv[i], ids, scratch, scores, probs, out,
                            start);
                    assert(!cudaDeviceSynchronize());
                    for (int r = 0; r < queries; ++r)
                        verify(ids + r * WINDOW, out + r * 4096, start + r, recent[i], i, false);
                }
            }
            for (int i = 0; i < clients; ++i) {
                history[i].release();
                prefix[i].release();
                assert(!cache[i].test_tail(false));
            }
            assert(!PagedCache::total_bytes());
        }
        assert(!cudaGraphExecDestroy(exec));
    }
    {
        PagedCache nv_cache[clients];
        Extra nv_prefix[clients], nv_history[clients];
        for (auto &session : nv_cache)
            assert(!session.open(true));
        const int nv_tile = nv_cache[0].tile();
        assert(nv_cache[1].tile() == nv_tile && nv_tile == 131072);
        constexpr int nv_ends[] = {WINDOW + queries, 4096, 8192, 32768, 32768 + queries};
        for (int end : nv_ends) {
            int start = end - queries;
            uint8_t *base = nv_cache[0].raw();
            uint8_t *kv = base + size_t(7) * ::nvfp4::KV_ROW_BYTES * CONTEXT;
            uint8_t *keys = base + (size_t(9) * ::nvfp4::KV_ROW_BYTES +
                                    size_t(7) * ::nvfp4::KEY_STRIDE) *
                                       CONTEXT;
            cudaGraphExec_t replay{};
            for (int pass = 0; pass < 2; ++pass) {
                assert(!nv_cache[0].grow(end + 1));
                int recent = start - 15 - pass;
                prefix_rows_nvfp4<<<(end + 1 + 255) / 256, 256>>>(kv, keys, end + 1, end - 1,
                                                                  recent, pass);
                assert(!cudaGetLastError());
                if (!pass) {
                    cudaGraph_t graph;
                    assert(!cudaStreamBeginCapture(cudaStreamPerThread,
                                                   cudaStreamCaptureModeThreadLocal));
                    prefill_nvfp4(query, weights, qb, keys, kv, ids, scratch, scores, probs, out,
                                  start);
                    assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
                    assert(!cudaGraphInstantiate(&replay, graph, 0));
                    assert(!cudaGraphDestroy(graph));
                }
                assert(!cudaMemset(ids, 255, queries * WINDOW * sizeof(int)));
                assert(!cudaMemset(out, 255, queries * 4096 * sizeof(float)));
                assert(!cudaGraphLaunch(replay, cudaStreamPerThread));
                assert(!cudaDeviceSynchronize());
                for (int r = 0; r < queries; ++r)
                    verify_nv(ids + r * WINDOW, out + r * 4096, start + r, recent, pass, false);
                assert(!nv_cache[0].trim(0));
                assert(!PagedCache::total_bytes());
            }
            assert(!cudaGraphExecDestroy(replay));
        }
        for (int layer : {7, 8}) {
            cudaGraphExec_t exec{};
            uint8_t *kv_layer[clients], *key_layer[clients];
            int recent[clients], last[clients];
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i < clients; ++i) {
                    assert(!nv_cache[i].test_tail(true));
                    uint8_t *base = nv_cache[i].raw();
                    int pos = CONTEXT - 1 - 107 * i - 33 * pass;
                    lanes[i] = {nullptr,
                                nullptr,
                                reinterpret_cast<BF *>(base),
                                reinterpret_cast<BF *>(base + 9ULL * CONTEXT *
                                                                  ::nvfp4::KV_ROW_BYTES),
                                nullptr,
                                CONTEXT,
                                pos,
                                0,
                                1};
                    last[i] = position[i] = pos - (layer == 8);
                    recent[i] = last[i] - WINDOW + 1 + 127 + 353 * i + 257 * pass;
                    kv_layer[i] =
                        base + size_t(layer) * ::nvfp4::KV_ROW_BYTES * CONTEXT;
                    key_layer[i] = base + (size_t(9) * ::nvfp4::KV_ROW_BYTES +
                                           size_t(layer) * ::nvfp4::KEY_STRIDE) *
                                              CONTEXT;
                    nv_prefix[i].map_raw(kv_layer[i], size_t(nv_tile) * ::nvfp4::KV_ROW_BYTES);
                    nv_history[i].map_raw(key_layer[i],
                                          size_t(CONTEXT - nv_tile) * ::nvfp4::KEY_STRIDE);
                    assert(!cudaMemset(key_layer[i] +
                                           size_t(CONTEXT - nv_tile) * ::nvfp4::KEY_STRIDE,
                                       0, size_t(nv_tile) * ::nvfp4::KEY_STRIDE));
                    prepare_nvfp4<<<(nv_tile + 255) / 256, 256>>>(
                        kv_layer[i], key_layer[i], nv_tile, last[i], recent[i], i);
                    assert(!cudaGetLastError());
                }
                assert(!cudaDeviceSynchronize());
                if (!pass) {
                    cudaGraph_t graph;
                    assert(!cudaStreamBeginCapture(cudaStreamPerThread,
                                                   cudaStreamCaptureModeThreadLocal));
                    if (layer == 7) {
                        select_dsa(query, nullptr, weights, ids, scratch, clients, 0, nullptr,
                                   lanes, layer, true, true);
                        assert(!cudaGetLastError());
                        decode_attention_nvfp4(q, nullptr, out, scores, clients, 0, nullptr, ids,
                                               lanes, layer);
                        assert(!cudaGetLastError());
                        decode_heads::launch_nvfp4(decode_heads::mode(false, clients), false, q,
                                                   nullptr, tuned, tuned_scores, clients, nullptr,
                                                   ids, lanes, layer);
                        assert(!cudaGetLastError());
                    } else {
                        for (int i = 0; i < clients; ++i) {
                            select_dsa(query, key_layer[i], weights, ids + i * WINDOW, scratch, 1,
                                       0, position + i, nullptr, 0, true, true);
                            assert(!cudaGetLastError());
                            decode_attention_nvfp4(q, kv_layer[i], out + i * 4096,
                                                   scores + i * 16 * WINDOW, 1, 0, position + i,
                                                   ids + i * WINDOW);
                            assert(!cudaGetLastError());
                            decode_heads::launch_nvfp4(
                                decode_heads::mode(false, 1), false, q, kv_layer[i],
                                tuned + i * 4096, tuned_scores + i * 16 * WINDOW, 1, position + i,
                                ids + i * WINDOW, nullptr, 0);
                            assert(!cudaGetLastError());
                        }
                    }
                    assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
                    assert(!cudaGraphInstantiate(&exec, graph, 0));
                    assert(!cudaGraphDestroy(graph));
                }
                auto reset = [&]() {
                    assert(!cudaMemset(ids, 255, queries * WINDOW * sizeof(int)));
                    assert(!cudaMemset(out, 255, queries * 4096 * sizeof(float)));
                    assert(!cudaMemset(scores, 255, queries * WINDOW * 16 * sizeof(float)));
                    assert(!cudaMemset(probs, 255, queries * WINDOW * 16 * sizeof(BF)));
                };
                reset();
                assert(!cudaMemset(tuned, 255, clients * 4096 * sizeof(float)));
                assert(!cudaMemset(tuned_scores, 255, clients * 16 * WINDOW * sizeof(float)));
                assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
                assert(!cudaDeviceSynchronize());
                for (int i = 0; i < clients; ++i) {
                    verify_nv(ids + i * WINDOW, out + i * 4096, last[i], recent[i], i, true);
                    verify_nv(ids + i * WINDOW, tuned + i * 4096, last[i], recent[i], i, true);
                    float score = 0.375f * (i + 1);
                    for (int j = i * 16 * WINDOW; j < (i + 1) * 16 * WINDOW; ++j) {
                        assert(scores[j] == score);
                        assert(tuned_scores[j] == score);
                    }
                }
                if (layer == 7) {
                    for (int i = 0; i < clients; ++i) {
                        reset();
                        int start = last[i] - queries + 1;
                        prefill_nvfp4(query, weights, qb, key_layer[i], kv_layer[i], ids, scratch,
                                      scores, probs, out, start);
                        assert(!cudaDeviceSynchronize());
                        for (int r = 0; r < queries; ++r)
                            verify_nv(ids + r * WINDOW, out + r * 4096, start + r, recent[i], i,
                                      false);
                    }
                }
                for (int i = 0; i < clients; ++i) {
                    nv_history[i].release();
                    nv_prefix[i].release();
                    assert(!nv_cache[i].test_tail(false));
                }
                assert(!PagedCache::total_bytes());
            }
            assert(!cudaGraphExecDestroy(exec));
        }
    }
    void *buffers[] = {lanes,  position, query, weights, q,     qb,          ids,
                       scores, probs,    out,   scratch, tuned, tuned_scores};
    for (void *buf : buffers)
        assert(!cudaFree(buf));
    constexpr int rows = queries * (std::size(ends) * 2 + 4) + 8;
    printf("Tuned decode: %d scores and %d values exact at the 1M boundary\n", 8 * 16 * WINDOW,
           8 * 4096);
    printf("Paged DSA: %d rows, %d IDs and %d attention values exact; ties, causal bounds, "
           "remapping and graph replay through 1M OK\n",
           rows, rows * WINDOW, rows * 4096);
    printf("Paged DSA NVFP4: 1M boundary, sparse mappings, layer 7/8 and graph replay exact\n");
}
