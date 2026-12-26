// Model-free wide decode. Replay a synthetic target through the real batch
// entry point, draft shortlist, greedy decision, commit and rollback.
#include "engine.cu"
#include <algorithm>
#include <cassert>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

static_assert(CONTEXT == 270336 && SLOTS == 8);
static_assert(sizeof(Workspace::Result::token) == 16 * sizeof(int));
static_assert(sizeof(Workspace::Result::lengths) == 8 * sizeof(int));
static_assert(sizeof(Workspace::Step::lanes) == 16 * sizeof(Lane));
static_assert(sizeof(Workspace::Errors::target) == 16 * sizeof(int));
static_assert(sizeof(Workspace::Errors::draft) == 8 * sizeof(int));
static_assert(WIDE_PAIRS > DEFERRED + SLOTS / 2);
// 270K profile before widening, plus the rollback banks of copied draft rows 7 and 8.
constexpr size_t original_workspace =
    203725824 + (VERIFY - MTP_ROWS) * (GDP_BANK + TAP_BANK) * sizeof(float);
static_assert(sizeof(Workspace) * SLOTS < original_workspace * SLOTS + (115ULL << 20));
constexpr Lane edge{nullptr, nullptr, nullptr, nullptr, nullptr, WINDOW, WINDOW - 2, 0};
static_assert(edge.decode_length(8) == WINDOW - 2 && edge.decode_length(7) == WINDOW - 1);
constexpr uint32_t pair_ids[] = {7, 42}, eos_ids[] = {7, 2};
constexpr int accepted[] = {42, 2}, corrected[] = {17, -2}, stopped[] = {2, -2};
static_assert(accepted_rows(pair_ids, accepted, 2) == 2);
static_assert(accepted_rows(pair_ids, corrected, 2) == 1);
static_assert(accepted_rows(eos_ids, stopped, 2) == 1);

template <class T> T read_value(const T *p) {
    T value;
    assert(!cudaMemcpy(&value, p, sizeof(value), cudaMemcpyDeviceToHost));
    return value;
}

// Each lane's only matching suffix has a different continuation. The next
// (unwritten) draft K/V row is poisoned to make a one-row overread visible.
__global__ void seed_lane(Workspace *ws, BF *kv, int pos, int id, int next) {
    int t = threadIdx.x;
    if (!t) {
        ws->list.prefix[0] = id;
        ws->list.prefix[1] = next;
        ws->list.ids[1] = next >= COMMON ? next : 0;
        ws->history[0] = ws->recurrent_state[0] = 0;
        ws->history[TAP_BANK] = ws->recurrent_state[GDP_BANK] = 1;
    }
    // The tiny classifier lacks the full-vocabulary buckets from the last turn.
    for (int j = t; j < BUCKETS; j += blockDim.x)
        ws->list.ids[WINDOW + j] = 0;
    kv[(pos - 1) * 512 + 256 + t] = BF(float(pos));
    kv[pos * 512 + 256 + t] = BF(1024.f);
}

// Compare the wide projections bit for bit with two existing eight-row calls.
__global__ void projection_inputs(Workspace *s, Packed w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    s->input[i] = (i * 17 + 3) % 251 - 125;
    w.data[i] = (i * 23 + 1) % 241 - 120;
    if (i < 16 * D / 64)
        s->scales[i] = (1 + i % 7) / 37.f;
    if (i < 16 * D / 32)
        w.peaks[i] = BF((1 + i % 13) / 79.f);
}

static void check_projections(Workspace *s, Packed w) {
    projection_inputs<<<16 * D / 256, 256>>>(s, w);
    for (bool q8 : {false, true}) {
        auto run = [&](auto batch, int row, float *out) {
            constexpr int n = decltype(batch)::value;
            auto *x = s->input + row * D;
            auto *xs = s->scales + row * (D / 64);
            if (q8)
                gemv_q8<true, n>(w.data, w.peaks, x, xs, out, 16, D, cudaStreamPerThread);
            else
                low::gemv<true, n>({reinterpret_cast<uint8_t *>(w.data), w.peaks}, x, xs, out, 16, D);
        };
        auto *y = s->verify.ff;
        run(std::integral_constant<int, 16>{}, 0, y);
        for (int row : {0, 8})
            run(std::integral_constant<int, 8>{}, row, y + 256 + row * 16);
        float result[512];
        assert(!cudaMemcpy(result, y, sizeof(result), cudaMemcpyDeviceToHost));
        assert(!memcmp(result, result + 256, sizeof(result) / 2));
    }
}

// A distinct input coordinate, history index and winning token for each lane.
// Compare all common and gathered scores before the target reuses the buffer.
__global__ void classifier_lane(Workspace *s, Lane lane, Packed w, int i) {
    auto *ws = lane.workspace;
    s->step.lanes[2 * i] = lane;
    s->step.ids[2 * i] = 100 + i;
    s->input[i * D + i] = i + 1;
    s->scales[i * D / 64] = .125f;
    ws->list.ids[17 + i * 139] = COMMON + i;
    w.data[(32 + i) * D + i] = i % 2 ? 3 : 1;
    w.data[(COMMON + i) * D + i] = 2;
    w.peaks[(32 + i) * (D / 64)] = BF(127.f);
    w.peaks[(COMMON + i) * (D / 64)] = BF(127.f);
}

static void check_classifier(Engine *e) {
    auto *s = e->s;
    auto w = e->classifier;
    assert(!cudaMemset(s->input, 0, sizeof(s->input)));
    assert(!cudaMemset(s->scales, 0, sizeof(s->scales)));
    for (int i = 0; i < SLOTS; ++i)
        classifier_lane<<<1, 1>>>(s, e->sessions[SLOTS - 1 - i].lane(), w, i);
    prepare_wide<<<SLOTS, 256>>>(s);
    e->wide_proposals();
    constexpr int n = COMMON + GATHER, blocks = n / 1024;
    std::vector<float> wide(n * SLOTS), serial(n);
    assert(!cudaMemcpy2D(wide.data(), n * sizeof(float), s->logits, VOCAB * sizeof(float),
                         n * sizeof(float), SLOTS, cudaMemcpyDeviceToHost));
    for (int i = 0; i < SLOTS; ++i) {
        auto *ws = e->sessions[SLOTS - 1 - i].ws;
        auto *x = s->input + i * D;
        auto *xs = s->scales + i * (D / 64);
        auto expected = read_value(s->step.ids + 2 * i + 1);
        assert(expected == (i % 2 ? 32 : COMMON) + i);
        float probability = read_value(&ws->list.probability);
        gemv_q8<true>(w.data, w.peaks, x, xs, ws->logits, COMMON, D, cudaStreamPerThread);
        q8::gemv<true, D, 1, true><<<GATHER / 4, 128>>>(
            w.data, w.peaks, x, xs, ws->logits + COMMON, GATHER, D, ws->list.ids);
        argmax<false><<<blocks, 256>>>(ws);
        argmax<true><<<1, 256>>>(ws, blocks, &ws->proposal, ws->list.ids);
        confidence<<<1, 256>>>(ws->logits, &ws->list, ws->errors.draft);
        assert(!cudaMemcpy(serial.data(), ws->logits, n * sizeof(float), cudaMemcpyDeviceToHost));
        assert(!memcmp(wide.data() + n * i, serial.data(), n * sizeof(float)));
        assert(expected == read_value(&ws->proposal));
        assert(probability > 0 && probability == read_value(&ws->list.probability));
        assert(!cudaMemset(&ws->list, 0, sizeof(DraftList)));
    }
    puts("Wide classifier: 8 nonzero lanes match serial scores, IDs and probabilities");
}

__global__ void target(Workspace *s) {
    int pair = threadIdx.x, row = pair * 2;
    auto *ws = s->step.lanes[row].workspace;
    int token = s->step.ids[row], slot = token % 100;
    bool replay = token >= 200;
    int next = replay && !slot ? 2 : COMMON + slot;
    int first = replay && slot == 2 ? 300 : next;
    s->logits[row * VOCAB + first] = 5;
    if (slot == 1)
        s->logits[row * VOCAB + 2] = 10; // masked for this lane
    s->logits[(row + 1) * VOCAB + (replay && slot == 7 ? 2 : token + 100)] = 6;
    if (replay && slot == 2)
        s->errors.target[row + 1] = 1; // discarded row
    if (replay && slot == 3)
        s->errors.draft[pair] = 1;
    s->hidden[row * D] = ws->last[0] + 1;
    s->hidden[(row + 1) * D] = ws->last[0] + 2;
}

// The column copies of the real layout: one per expert layer, inside the allocation and
// after everything else. The packing kernels are only captured, so no memory is read.
static void check_column_layout(const Engine *layers) {
    auto *e = new Engine{};
    std::copy_n(layers->layer, 74, e->layer);
    const size_t dense = e->layout();
    e->sparse_w2 = true;
    const size_t total = e->layout();
    for (auto *columns : e->w2_columns)
        assert(!columns);
    e->base = layers->base;
    e->quantized = reinterpret_cast<int8_t *>(size_t(1) << 40);
    cudaGraph_t graph;
    assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    assert(e->layout() == total);
    assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
    assert(!cudaGraphDestroy(graph));
    size_t end = dense;
    for (int i = 0; i < 74; ++i) {
        assert(!e->w2_columns[i] == (e->layer[i].kind != 'E'));
        if (!e->w2_columns[i])
            continue;
        const size_t at = e->w2_columns[i] - reinterpret_cast<uint8_t *>(e->quantized);
        assert(at % 128 == 0 && at >= end && at < end + 128);
        end = at + 512 * ::sparse_w2::stride;
    }
    assert(end == total);
    delete e;
}

// The W1 launches of the real captures: only target batches may take two rows per warp.
// Nothing runs on the GPU, but the host still computes the launch arguments.
template <class F>
static void check_expert_launches(Engine *e, int draft_rows, int target_rows, F &&body) {
    cudaGraph_t graph;
    e->sampling_error = cudaSuccess;
    assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    body();
    assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph) && !e->sampling_error);
    size_t count = 0;
    assert(!cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    assert(!cudaGraphGetNodes(graph, nodes.data(), &count));
    int drafts = 0, targets = 0;
    // The address argument of a kernel launch, and the W2 launches per layer.
    auto address = [](const cudaKernelNodeParams &p) {
        return *static_cast<uint8_t *const *>(p.kernelParams[0]);
    };
    int launches[74]{};
    for (auto node : nodes) {
        cudaGraphNodeType type;
        assert(!cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel)
            continue;
        cudaKernelNodeParams p{};
        assert(!cudaGraphKernelNodeGetParams(node, &p));
        const bool one = p.func == reinterpret_cast<void *>(&expert_mv<false, true>);
        const bool two = p.func == reinterpret_cast<void *>(&expert_mv<false, true, 2>);
        const bool dense = p.func == reinterpret_cast<void *>(&expert_mv<true, true>);
        const bool sparse = p.func == reinterpret_cast<void *>(&::sparse_w2::project<4>);
        if (dense || sparse) {
            // W2 follows the W1 of its own layer, whose weights identify the layer.
            cudaGraphNode_t before;
            size_t links = 1;
            assert(!cudaGraphNodeGetDependencies(node, &before, nullptr, &links) && links == 1);
            cudaKernelNodeParams up{};
            assert(!cudaGraphKernelNodeGetParams(before, &up));
            int i = 0;
            while (i < 74 && (e->layer[i].kind != 'E' || address(up) != e->base + e->layer[i].w[15]))
                i++;
            assert(i < 74 && sparse == !!e->w2_columns[i]);
            assert(address(p) == (sparse ? e->w2_columns[i] : e->base + e->layer[i].w[17]));
            launches[i]++;
        }
        auto grid = [&](unsigned x, unsigned y, unsigned z) {
            return p.gridDim.x == x && p.gridDim.y == y && p.gridDim.z == z;
        };
        if (two) {
            assert(target_rows > 1 && grid(16, 10 * target_rows, 16));
            targets++;
        } else if (one && target_rows == 1) {
            assert(grid(32, 10, 16));
            targets++;
        } else if (one) {
            assert(draft_rows == 1 ? grid(512, 10, 1) : grid(32, 10 * draft_rows, 16));
            drafts++;
        }
    }
    assert(!cudaGraphDestroy(graph));
    assert(drafts == (draft_rows > 0) && targets == (target_rows ? 28 : 0));
    // Each layer of the draft and the target launches its own W2 once.
    for (int i = 0; i < 74; i++)
        assert(launches[i] == (e->layer[i].kind == 'E' && (i < 72 ? target_rows : draft_rows) > 0));
}

// Synthetic graphs for one session. The commit, copy search and rollback are the real ones.
__global__ void one_draft(Workspace *s, int i, uint32_t id, float probability) {
    if (!i)
        s->list.remember(s->step.ids[0], s->step.position);
    s->step.ids[i + 1] = id;
    s->list.probability = probability;
}
__global__ void solo_target(Workspace *s, int rows, int wrong) {
    for (int i = 0; i < rows; ++i) {
        s->result.token[i] = i == wrong || i + 1 == rows ? 9000 + i : int(s->step.ids[i + 1]);
        s->hidden[i * D] = 50 + i;
    }
}
__global__ void solo_state(Workspace *s, int pos, int period) {
    for (int i = 0; i < pos; ++i)
        s->list.prefix[i] = 100 + i % period;
    for (int i = 0; i < VERIFY; ++i)
        s->recurrent_state[i * GDP_BANK] = s->history[i * TAP_BANK] = i;
}

static void check_copied_drafts(Engine *e) {
    constexpr int pos = 200, period = 40;
    // A fresh slot, for initcheck: only begin_prefix has written the draft list. The synthetic
    // graphs do not fill the other fields, so clear those.
    auto &seq = e->sessions[0];
    std::vector<uint32_t> prompt(pos);
    for (int i = 0; i < pos; ++i)
        prompt[i] = 100 + i % period;
    seq.ids.reset(new uint32_t[CONTEXT]);
    assert(!cudaFree(seq.ws) && !cudaMalloc(&seq.ws, sizeof(Workspace)));
    constexpr size_t list = offsetof(Workspace, list), after = list + sizeof(DraftList);
    auto *bytes = reinterpret_cast<char *>(seq.ws);
    assert(!cudaMemset(bytes, 0, list));
    assert(!cudaMemset(bytes + after, 0, sizeof(Workspace) - after));
    assert(!begin_prefix(e, seq, prompt.data(), pos, 0, 0, false, false, nullptr));
    e->bind(seq, WINDOW);
    e->mode = Mtp;
    auto *s = e->s;
    auto text = [](int i) { return 100u + i % period; };
    auto capture = [&](int q, auto body) {
        cudaGraph_t graph;
        if (e->graph[q])
            assert(!cudaGraphExecDestroy(e->graph[q]));
        assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        body();
        assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
        assert(!cudaGraphInstantiate(&e->graph[q], graph, 0));
        assert(!cudaGraphDestroy(graph));
    };
    auto run = [&](float probability, bool agree, int rows, int wrong, int batch = VERIFY) {
        // Every draft graph that exists. A predicted run must not need another one.
        for (int i = 0; DRAFT_GRAPH + i < GRAPHS; ++i)
            capture(DRAFT_GRAPH + i, [&] {
                one_draft<<<1, 1>>>(s, i, agree ? text(pos + 1 + i) : 7000 + i, probability);
            });
        capture(rows, [&] {
            solo_target<<<1, 1>>>(s, rows, wrong);
            if (rows > 1)
                finish_verify<<<D / 256, 256>>>(s, rows);
        });
        solo_state<<<1, 1>>>(s, pos, period);
        e->position = pos;
        uint32_t out[VERIFY]{};
        int count = 0, proposed = -1;
        assert(!nc_verify(e, text(pos), batch, out, &count, &proposed));
        const int n = wrong < 0 ? rows : wrong + 1;
        assert(proposed == rows - 1 && count == n && e->position == pos + n);
        for (int i = 0; i < n; ++i)
            assert(out[i] == (i == wrong || i + 1 == rows ? 9000u + i
                              : agree                     ? text(pos + 1 + i)
                                                          : 7000u + i));
        // Bank n holds the state after n rows; a full batch is already in bank zero.
        const float bank = n < rows ? n : 0;
        assert(read_value(s->recurrent_state) == bank && read_value(s->history) == bank);
        if (rows > 1)
            assert(read_value(s->last) == 50 + n - 1);
        for (int i = 0; i < n; ++i)
            assert(read_value(s->list.prefix + pos + i) == (i ? out[i - 1] : text(pos)));
    };
    // Two rows leave nothing to copy, so nothing may read the unwritten count.
    run(.99f, true, 2, -1, 2);
    // Seven copied proposals: all accepted, or rejected at each row.
    for (int wrong = -1; wrong < VERIFY - 1; ++wrong)
        run(.99f, true, VERIFY, wrong);
    run(.01f, true, VERIFY, 5);  // an uncertain draft that agrees is still copied
    // Never past the caller's limit. Two rows leave nothing to copy and must ignore the last count.
    for (int batch = 2; batch < VERIFY; ++batch) {
        run(.99f, true, batch, -1, batch);
        run(.99f, true, VERIFY, -1);
    }
    run(0.f, true, 1, -1); // an invalid one is not
    run(NAN, true, 1, -1);
    run(.99f, false, MTP_ROWS, -1);
    run(.99f, false, MTP_ROWS, 3);
    puts("Copied drafts: seven proposals, late rejection, rollback and invalid drafts OK");
}

int main() {
    auto *e = new Engine{};
    size_t slots[SLOTS], remaining[SLOTS];
    uint32_t ids[SLOTS], out[17]{};
    int counts[SLOTS], proposed;
    for (int i = 0; i < SLOTS; ++i) {
        slots[i] = i;
        ids[i] = 100 + i;
        remaining[i] = 2;
    }
    auto decode = [&](size_t n = SLOTS, Staged *staged = nullptr, SparseDraft *draft = nullptr) {
        return nc_decode(e, n, slots, ids, remaining, out, counts, &proposed, staged, draft, true);
    };
    Staged staged{};
    SparseDraft draft{};
    assert(decode(7) && decode(8, &staged) && decode(8, nullptr, &draft));
    for (int i = 0; i < SLOTS; ++i) {
        auto &seq = e->sessions[i];
        seq.ready = true;
        seq.greedy = true;
        seq.banks = 2;
        seq.pos = 5 + i;
        seq.capacity = 16;
        seq.allow = i == 1 ? 16 : 0;
        assert(!cudaMalloc(&seq.data, cache_bytes(seq.capacity)));
        assert(!cudaMalloc(&seq.ws, sizeof(Workspace)));
        assert(!cudaMemset(seq.ws, 0, sizeof(Workspace)));
    }
    e->bind(e->sessions[0], WINDOW);
    auto *s = e->s;
    remaining[7] = 1;
    assert(decode());
    remaining[7] = 2;
    e->sessions[7].pos = WINDOW - 1;
    assert(decode());
    e->sessions[7].pos = 12;
    slots[7] = 0;
    assert(decode());
    slots[7] = 7;

    constexpr size_t bytes = (COMMON + SLOTS) * D;
    assert(!cudaMalloc(&e->quantized, bytes + bytes / 64 * sizeof(BF)));
    e->classifier = {e->quantized, reinterpret_cast<BF *>(e->quantized + bytes)};
    check_projections(s, e->classifier);
    assert(!cudaMemset(e->quantized, 0, bytes + bytes / 64 * sizeof(BF)));
    check_classifier(e);
    // Isolate suffix bonuses in the synthetic replay below.
    assert(!cudaMemset(e->quantized, 0, bytes + bytes / 64 * sizeof(BF)));
    cudaGraph_t graph;
    assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    prepare_wide<<<SLOTS, 256>>>(s);
    e->wide_proposals();
    assert(!cudaMemsetAsync(s->logits, 0, sizeof(s->logits), cudaStreamPerThread));
    target<<<1, SLOTS>>>(s);
    argmax<false, true><<<dim3(256, 16), 256>>>(s);
    argmax<true><<<dim3(1, 16), 256>>>(s);
    commit_pairs<false, true><<<1, SLOTS>>>(s);
    update_lanes<true><<<dim3(BUCKETS, SLOTS), 256>>>(s);
    assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
    assert(!cudaGraphInstantiate(&e->multi[e->graph_set()][WIDE_PAIRS], graph, 0));
    assert(!cudaGraphDestroy(graph));

    e->sessions[7].greedy = false; // unfiltered, but not greedy
    assert(decode() && e->sessions[0].pos == 5);
    e->sessions[7].greedy = true;

    for (int replay = 0; replay < 2; ++replay) {
        for (int i = 0; i < SLOTS; ++i) {
            int slot = slots[i] = replay ? i : 7 - i;
            auto &seq = e->sessions[slot];
            ids[i] = 100 + 100 * replay + slot;
            auto *kv = seq.data + kv_offset(8, seq.capacity);
            assert(!cudaMemset(kv, 0, seq.capacity * 512 * sizeof(BF)));
            seed_lane<<<1, 256>>>(seq.ws, kv, seq.pos, ids[i], replay && !slot ? 2 : COMMON + slot);
        }
        std::fill_n(out, 17, UINT32_MAX);
        assert(!decode() && proposed == 8);
        int cursor = 0;
        for (int i = 0; i < SLOTS; ++i) {
            int slot = slots[i], start = 5 + slot + replay * 2;
            auto &seq = e->sessions[slot];
            int next = replay && !slot ? 2 : COMMON + slot;
            int n = replay && (slot == 0 || slot == 2 || slot == 3) ? 1 : 2;
            assert(counts[i] == n && seq.pos == start + n);
            assert(read_value(s->step.ids + 2 * i + 1) == next);
            assert(out[cursor++] == (replay && slot == 2 ? 300 : next));
            if (n == 2)
                assert(out[cursor++] == (replay && slot == 7 ? 2 : ids[i] + 100));
            assert(read_value(seq.ws->last) == 2 * replay + n);
            assert(read_value(seq.ws->list.prefix + start) == ids[i]);
            assert(read_value(seq.ws->list.prefix + start + 1) == (n == 2 ? next : 0));
            assert(read_value(seq.ws->history) == (n == 1));
            assert(read_value(seq.ws->recurrent_state) == (n == 1));
        }
        assert(cursor == (replay ? 13 : 16) && out[cursor] == UINT32_MAX);

        // The commit converted paired_lanes to the proposed positions.
        // Restore the compact draft inputs before testing query lengths.
        prepare_wide<<<SLOTS, 256>>>(s);
        auto *r = &s->verify;
        for (bool tuned : {false, true}) {
            if (tuned)
                decode_heads::launch(1, true, r->q, nullptr, r->mixed, r->intermediate, SLOTS,
                                     nullptr, nullptr, s->paired_lanes, 8);
            else
                decode_attention(r->q, nullptr, r->mixed, r->intermediate, SLOTS, 1, nullptr,
                                 nullptr, s->paired_lanes, 8);
            for (int i = 0; i < SLOTS; ++i)
                assert(read_value(r->mixed + i * 4096) == 1.f);
        }
    }
    e->bind(e->sessions[0], WINDOW);
    // Backing storage for those arguments. nc_close frees it.
    assert(!cudaMalloc(&e->base, 256));
    assert(!cudaMallocManaged(&e->prompt, sizeof(Prompt)));
    assert(!cudaMallocManaged(&e->dsa, sizeof(IndexBuffers)));
    e->native_expert = true;
    for (int i = 0; i < 72; ++i) // 28 expert layers, each after its mixer
        e->layer[i].kind = i >= 56 ? '-' : i % 2 ? 'E' : 'M';
    e->layer[73].kind = 'E'; // the draft
    for (int i = 0; i < 74; ++i) { // never dereferenced, but different for each layer
        e->layer[i].w[15] = 1000 + i;
        e->layer[i].w[17] = 2000 + i;
    }
    check_column_layout(e);
    for (bool fork : {false, true}) {
        if (fork) { // the experts run beside the mixer, from another call site
            assert(!e->side.open());
            e->gb10_kernels = e->gb10_fusion = true;
        }
        for (bool columns : {false, true}) {
            for (int i = 0; i < 74; ++i)
                e->w2_columns[i] =
                    columns && e->layer[i].kind == 'E' ? e->base + 3000 + i : nullptr;
            check_expert_launches(e, 1, 0, [&] { e->propose(0); });
            check_expert_launches(e, 0, 1,
                                  [&] { e->forward(&s->row, 1, s->step.ids, true, true); });
            check_expert_launches(e, 0, 2, [&] { e->together<2>(); });
            check_expert_launches(e, 0, 4, [&] { e->pairs<2>(); });
            check_expert_launches(e, SLOTS, 2 * SLOTS, [&] { e->pairs<SLOTS>(); });
        }
    }
    puts("Expert launches: two W1 rows per warp only for target batches, on both paths");
    check_copied_drafts(e);
    nc_close(e);
    puts("Wide pairs: 16 outputs, draft history, attention, EOS, rejection and rollback OK");
}
