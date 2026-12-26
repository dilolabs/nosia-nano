#include "mixer_decode.cuh"
#include "prefill.cuh"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
template <class T> T *allocate(size_t count) {
    T *p;
    assert(!cudaMalloc(&p, count * sizeof(T)));
    return p;
}

constexpr int N = 4096, ROUNDS = 8;
__host__ __device__ unsigned mix(unsigned x, unsigned add) {
    return (x ^ (x >> 13)) * 2654435761u + add;
}

// The delay makes a missing fork or join dependency read stale or poisoned words.
__global__ void step(const unsigned *src, unsigned *dst, unsigned add, int delay_us) {
    for (int i = 0; i < delay_us; ++i)
        __nanosleep(1000);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = mix(src[i], add);
}

__global__ void meet(const unsigned *a, const unsigned *b, unsigned *dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = a[i] * 3u + b[i];
}

void chains(BranchStream &side) {
    enum { In, Root, A1, A2, B1, B2, Out, Buffers };
    unsigned *p = allocate<unsigned>(Buffers * N + 4);
    auto at = [&](int b) { return p + b * N; };
    auto run = [&](int src, int dst, unsigned add, int delay, cudaStream_t stream) {
        step<<<N / 256, 256, 0, stream>>>(at(src), at(dst), add, delay);
    };
    const cudaError_t untouched = cudaErrorUnknown;
    cudaError_t error = untouched;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    run(In, Root, 1, 2000, cudaStreamPerThread);
    assert(side.at == cudaStreamPerThread && !side.pending);
    assert(!side.run(error, [&] {
        assert(side.at == side.stream && side.pending);
        run(Root, A1, 2, 3000, side.at);
        run(A1, A2, 3, 3000, side.at);
    }));
    assert(side.at == cudaStreamPerThread && side.pending);
    run(Root, B1, 4, 0, cudaStreamPerThread);
    run(B1, B2, 5, 0, cudaStreamPerThread);
    assert(!side.join(error));
    assert(!side.pending && error == untouched);
    meet<<<N / 256, 256>>>(at(A2), at(B2), at(Out));
    assert(!cudaGetLastError());
    assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));

    // Two chains beside each other: six dependencies. A serial capture has five.
    size_t nodes = 0, edges = 0;
    assert(!cudaGraphGetNodes(graph, nullptr, &nodes));
    assert(!cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &edges));
    assert(nodes == 6 && edges == 6);
    assert(!cudaGraphInstantiate(&exec, graph, 0));

    std::vector<unsigned> in(N), got(Buffers * N + 4);
    for (int round = 0; round < ROUNDS; ++round) {
        for (int i = 0; i < N; ++i)
            in[i] = i * 1299827u + round * 48373u;
        assert(!cudaMemset(p, 0xff, got.size() * sizeof(unsigned)));
        assert(!cudaMemcpy(at(In), in.data(), N * sizeof(unsigned), cudaMemcpyHostToDevice));
        assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
        assert(!cudaMemcpy(got.data(), p, got.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
        for (int i = 0; i < N; ++i) {
            unsigned root = mix(in[i], 1);
            unsigned a = mix(mix(root, 2), 3), b = mix(mix(root, 4), 5);
            assert(got[In * N + i] == in[i] && got[Root * N + i] == root);
            assert(got[A2 * N + i] == a && got[B2 * N + i] == b);
            assert(got[Out * N + i] == a * 3u + b);
        }
        for (int i = 0; i < 4; ++i)
            assert(got[Buffers * N + i] == 0xffffffffu);
    }
    assert(!cudaGraphExecDestroy(exec));
    assert(!cudaGraphDestroy(graph));
    assert(!cudaFree(p));
}

// Returns with the branch still pending, as a failed layer does.
void leave_early(BranchStream &side, unsigned *p) {
    BranchJoin join{side};
    cudaError_t error = cudaSuccess;
    assert(!side.run(error, [&] { step<<<N / 256, 256, 0, side.at>>>(p, p + N, 7, 1000); }));
    assert(side.pending);
}

void early_return(BranchStream &side) {
    unsigned *p = allocate<unsigned>(2 * N);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    leave_early(side, p);
    assert(!side.pending);
    // An unjoined side stream fails here with cudaErrorStreamCaptureUnjoined.
    assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
    assert(!cudaGraphInstantiate(&exec, graph, 0));
    assert(!cudaMemset(p, 0, 2 * N * sizeof(unsigned)));
    assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
    std::vector<unsigned> got(2 * N);
    assert(!cudaMemcpy(got.data(), p, got.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
    for (int i = 0; i < N; ++i)
        assert(got[N + i] == mix(0, 7));
    assert(!cudaGraphExecDestroy(exec));
    assert(!cudaGraphDestroy(graph));
    assert(!cudaFree(p));
}

// Ten experts, the MTP draft launch shape, and one layer of mixer matrices.
constexpr int HIDDEN = 4096, LATENT = 768, EXPERTS = 10;
constexpr int expert_bytes = EXPERTS * HIDDEN * LATENT / 2;
constexpr int channels = CONV + 1536, layer_words = channels * D;
constexpr int widths[] = {1, 2, 3, 4, 5, 6, 7, 8, DECODE_ROWS};
constexpr int width_sum = 36 + DECODE_ROWS;
static_assert(SLOTS == 8);

__global__ void fill(uint8_t *bytes, int count, int base, int span) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        unsigned v = (i * 1299827u) ^ (i + 48373u);
        v ^= v >> 13;
        bytes[i] = base + v % span;
    }
}
__global__ void fill_values(float *x, BF *b, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    float v = (int(i * 2654435761u % 255) - 128) / 96.f;
    if (x)
        x[i] = bf(v);
    if (b)
        b[i] = BF(v / 64.f);
}

struct Graphs {
    // Output layout, in floats. The last words are a guard.
    static constexpr int up = EXPERTS * HIDDEN, down = EXPERTS * LATENT;
    static constexpr int expert_out = 2 * (up + down);
    static constexpr int mixer_out = width_sum * channels;
    static constexpr int ordinary_out = HIDDEN + 72 + 24 + LATENT;
    static constexpr int outputs = expert_out + mixer_out + ordinary_out;

    uint8_t *w = allocate<uint8_t>(2 * expert_bytes), *s = allocate<uint8_t>(expert_bytes / 8);
    uint8_t *packed = allocate<uint8_t>(layer_words / 2);
    BF *scales = allocate<BF>(layer_words / 32), *coeff = allocate<BF>(96 * D);
    float *x = allocate<float>(EXPERTS * HIDDEN), *y = allocate<float>(outputs + 8);
    int8_t *q = allocate<int8_t>(DECODE_ROWS * D);
    float *xs = allocate<float>(DECODE_ROWS * D / 64);
    Route *route = allocate<Route>(1);

    Graphs() {
        fill<<<1024, 256>>>(w, 2 * expert_bytes, 0, 256);
        fill<<<1024, 256>>>(s, expert_bytes / 8, 116, 9);
        fill<<<1024, 256>>>(packed, layer_words / 2, 0, 256);
        fill<<<1024, 256>>>(reinterpret_cast<uint8_t *>(q), DECODE_ROWS * D, 0, 255);
        fill_values<<<EXPERTS * HIDDEN / 256, 256>>>(x, nullptr, EXPERTS * HIDDEN);
        fill_values<<<layer_words / 32 / 256, 256>>>(nullptr, scales, layer_words / 32);
        fill_values<<<96 * D / 256, 256>>>(nullptr, coeff, 96 * D);
        constexpr int count = DECODE_ROWS * D / 64; // 1.5 blocks in the long and paged profiles
        fill_values<<<(count + 255) / 256, 256>>>(xs, nullptr, count);
        Route host{};
        for (int j = 0; j < EXPERTS; ++j) {
            host.id[j] = (j * 3) % EXPERTS;
            host.weight[j] = (j + 1) / 55.f;
        }
        assert(!cudaMemcpy(route, &host, sizeof(host), cudaMemcpyHostToDevice));
        assert(!cudaDeviceSynchronize());
    }

    template <bool Native> void experts(float *out) {
        auto *z = out + up;
        auto *s2 = s + expert_bytes / 16;
        expert_mv<false, Native><<<dim3(512, EXPERTS), 256, 0, side->at>>>(w, s, x, route, out,
                                                                          HIDDEN, LATENT);
        if (!Native)
            relu2<true><<<up / 256, 256, 0, side->at>>>(out);
        expert_mv<true, Native><<<dim3(96, EXPERTS), 256, 0, side->at>>>(w + expert_bytes, s2, out,
                                                                        route, z, LATENT, HIDDEN);
    }

    template <int I = 0> void mixers(float *out) {
        constexpr int B = widths[I];
        low::Matrix whole{packed, scales};
        auto part = [&](int row) {
            return low::Matrix{packed + row * (D / 2), scales + row * (D / 32)};
        };
        mixer_decode::project<B><<<channels / 8, 256>>>(
            {whole, part(Q), part(Q + K), part(CONV)}, q, xs,
            {out, out + B * Q, out + B * (Q + K), out + B * CONV, nullptr, nullptr});
        if constexpr (I + 1 < int(std::size(widths)))
            mixers<I + 1>(out + B * channels);
    }

    BranchStream *side = nullptr;
    cudaGraph_t capture(BranchStream &branch) {
        side = &branch;
        cudaGraph_t graph;
        cudaError_t error = cudaSuccess;
        float *ordinary = y + expert_out + mixer_out;
        assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        // A node that is not a kernel: the helper must pass over it.
        assert(!cudaMemsetAsync(y, 0xff, (outputs + 8) * sizeof(float), cudaStreamPerThread));
        assert(!side->run(error, [&] {
            experts<false>(y);
            experts<true>(y + up + down);
        }));
        mixers(y + expert_out);
        low::gemv<false, 1>({packed, scales}, q, xs, ordinary, HIDDEN, D);
        mixer_decode::coefficients<<<dim3(12, 1), 256>>>(
            {coeff, coeff + 72 * D, nullptr, nullptr, nullptr}, x,
            {nullptr, nullptr, nullptr, nullptr, ordinary + HIDDEN, ordinary + HIDDEN + 72});
        assert(!side->join(error));
        combine<<<LATENT / 256, 256>>>(y + up + down + up, route, ordinary + HIDDEN + 96);
        assert(!cudaGetLastError());
        assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
        return graph;
    }

    std::vector<unsigned> launch(cudaGraphExec_t exec) {
        std::vector<unsigned> got(outputs + 8);
        assert(!cudaMemset(y, 0, got.size() * sizeof(float)));
        assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
        assert(!cudaMemcpy(got.data(), y, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < outputs; ++i)
            assert((got[i] & 0x7f800000u) != 0x7f800000u);
        for (int i = outputs; i < outputs + 8; ++i)
            assert(got[i] == 0xffffffffu);
        return got;
    }

    ~Graphs() {
        for (void *p : std::vector<void *>{w, s, packed, scales, coeff, x, y, q, xs, route})
            assert(!cudaFree(p));
    }
};

template <class F> const void *address(F *f) { return reinterpret_cast<const void *>(f); }

void priorities(BranchStream &side) {
    const std::vector<const void *> bulk = {
        address(&expert_mv<false, false>),     address(&expert_mv<true, false>),
        address(&expert_mv<false, true>),      address(&expert_mv<true, true>),
        address(&mixer_decode::project<1>),    address(&mixer_decode::project<2>),
        address(&mixer_decode::project<3>),    address(&mixer_decode::project<4>),
        address(&mixer_decode::project<5>),    address(&mixer_decode::project<6>),
        address(&mixer_decode::project<7>),    address(&mixer_decode::project<8>),
        address(&mixer_decode::project<DECODE_ROWS>)};
    assert(bulk_streamer(address(&::sparse_w2::project<4>),
                         std::make_integer_sequence<int, SLOTS + 1>{}));
    assert(bulk_streamer(address(&expert_mv<false, true, 2>),
                         std::make_integer_sequence<int, SLOTS + 1>{}));
    // DECODE_ROWS repeats width 8 in the profiles without the wide verifier.
    const int streamers = 4 + int(std::size(widths));
    // relu2, low::project, coefficients and combine.
    const int others = 4;

    int least = 0, greatest = 0;
    assert(!cudaDeviceGetStreamPriorityRange(&least, &greatest));
    assert(least != greatest);
    Graphs t;
    cudaGraph_t graph = t.capture(side);
    cudaGraphExec_t plain, prioritized;
    assert(!cudaGraphInstantiate(&plain, graph, 0));
    assert(!instantiate_prioritized(&prioritized, graph));

    size_t count = 0;
    assert(!cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    assert(!cudaGraphGetNodes(graph, nodes.data(), &count));
    int low_nodes = 0, high_nodes = 0;
    for (auto node : nodes) {
        cudaGraphNodeType type;
        assert(!cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel)
            continue;
        cudaKernelNodeParams params{};
        assert(!cudaGraphKernelNodeGetParams(node, &params));
        cudaKernelNodeAttrValue value{};
        assert(!cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributePriority, &value));
        bool streamer = std::find(bulk.begin(), bulk.end(), params.func) != bulk.end();
        assert(value.priority == (streamer ? least : greatest));
        ++(streamer ? low_nodes : high_nodes);
    }
    assert(low_nodes == streamers && high_nodes == others);

    auto expected = t.launch(plain);
    for (int round = 0; round < 3; ++round)
        assert(t.launch(prioritized) == expected);

    cudaGraphExecUpdateResultInfo info{};
    assert(!cudaGraphExecUpdate(prioritized, graph, &info)); // nothing changed yet
    // An executable that enforces priorities refuses a changed one; without
    // cudaGraphInstantiateFlagUseNodePriority it is ignored.
    for (auto node : nodes) {
        cudaGraphNodeType type;
        assert(!cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel)
            continue;
        cudaKernelNodeAttrValue value{};
        assert(!cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributePriority, &value));
        value.priority = value.priority == least ? greatest : least;
        assert(!cudaGraphKernelNodeSetAttribute(node, cudaKernelNodeAttributePriority, &value));
        break;
    }
    assert(!cudaGraphExecUpdate(plain, graph, &info));
    assert(cudaGraphExecUpdate(prioritized, graph, &info) == cudaErrorGraphExecUpdateFailure);
    assert(info.result == cudaGraphExecUpdateErrorAttributesChanged);
    cudaGetLastError(); // the refusal above
    assert(!cudaGraphExecDestroy(plain));
    assert(!cudaGraphExecDestroy(prioritized));
    assert(!cudaGraphDestroy(graph));
}
} // namespace

int main() {
    BranchStream side;
    assert(!side.open());
    chains(side);
    early_return(side);
    priorities(side);
    assert(!cudaDeviceSynchronize());
    puts("Decode branch: fork/join capture, early-return join and streamer priorities exact");
}
