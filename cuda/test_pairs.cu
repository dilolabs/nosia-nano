// Verify deferred commit and rollback with synthetic rows, without a model.
#include "engine.cu"
#include <algorithm>
#include <array>
#include <cassert>
#include <utility>
#include <vector>

// Min-p through the real sampler, verifier and commit. Only the logits are synthetic, and
// the same in every row. LEAD and SECOND pass the cut. The tail holds nearly all of the
// mass, so a draw without min-p almost never leaves it. EOS leads when it is allowed.
constexpr uint32_t LEAD = 500, SECOND = 501, TAIL = 1234;
__global__ void min_p_logits(Workspace *s, int rows) {
    int row = blockIdx.y, id = blockIdx.x * 256 + threadIdx.x;
    s->logits[row * VOCAB + id] = id == 2        ? 12.f
                                  : id == LEAD   ? 10.f
                                  : id == SECOND ? 9.5f
                                                 : 4.2f;
    if (id < D)
        s->hidden[row * D + id] = 50 + row;
}
__global__ void min_p_draft(Workspace *s, uint32_t id) {
    s->list.remember(s->step.ids[0], s->step.position);
    s->step.ids[1] = s->proposal = id;
    s->list.probability = 1;
}

template <int Rows, bool Multi> static void min_p_target(Engine *e) {
    auto *s = e->s;
    min_p_logits<<<dim3(VOCAB / 256, Rows), 256>>>(s, Rows);
    argmax<false, Multi><<<dim3(256, Rows), 256>>>(s);
    argmax<true, Multi><<<dim3(1, Rows), 256>>>(s);
    e->sampling_error = sample<Rows, Multi>(s, e->scratch, e->filter);
}

template <class F> static void capture_min_p(cudaGraphExec_t &exec, F &&body) {
    cudaGraph_t graph;
    if (exec)
        assert(!cudaGraphExecDestroy(exec));
    assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    body();
    assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
    assert(!cudaGraphInstantiate(&exec, graph, 0));
    assert(!cudaGraphDestroy(graph));
}

struct MinPRow {
    sampling::Options options;
    bool mask_eos;
};

// Give a session its options, a rejected-row state of 1 and a live state of 2.
static void min_p_session(Engine *e, int slot, MinPRow row, int pos) {
    auto &seq = e->sessions[slot];
    seq.pos = pos;
    seq.allow = row.mask_eos ? CONTEXT : 0;
    seq.filter = filter_kind(row.options, true);
    float live = 2, saved = 1;
    assert(!cudaMemcpy(&seq.ws->sampling, &row.options, sizeof(row.options),
                       cudaMemcpyHostToDevice));
    assert(!cudaMemcpy(&seq.ws->allow_eos, &seq.allow, sizeof(int), cudaMemcpyHostToDevice));
    assert(!cudaMemset(&seq.ws->errors, 0, sizeof(seq.ws->errors)));
    for (auto [state, bank] : {std::pair{seq.ws->recurrent_state, GDP_BANK},
                               std::pair{seq.ws->history, TAP_BANK}}) {
        assert(!cudaMemcpy(state, &live, sizeof(float), cudaMemcpyHostToDevice));
        assert(!cudaMemcpy(state + bank, &saved, sizeof(float), cudaMemcpyHostToDevice));
    }
}

// The token that one target step draws at a position, without a draft.
static uint32_t min_p_single(Engine *e, int slot, MinPRow row, int pos) {
    min_p_session(e, slot, row, pos);
    e->bind(e->sessions[slot], WINDOW);
    assert(!cudaMemcpy(&e->s->step.position, &pos, sizeof(int), cudaMemcpyHostToDevice));
    min_p_target<1, false>(e);
    int token;
    assert(!e->sampling_error && !prediction(e, &token));
    const bool min_p = row.options.min_p > 0;
    assert(!min_p || token == LEAD || token == SECOND || (token == 2 && !row.mask_eos));
    return token;
}

// What the verifier must return for a draft, from two single steps.
static std::vector<uint32_t> min_p_expected(Engine *e, int slot, MinPRow row, int pos,
                                            uint32_t draft) {
    std::vector<uint32_t> out{min_p_single(e, slot, row, pos)};
    if (out[0] == draft && draft != 2)
        out.push_back(min_p_single(e, slot, row, pos + 1));
    return out;
}

static void check_min_p_state(Engine *e, int slot, int pos, int accepted, int row) {
    auto &seq = e->sessions[slot];
    float state, history, last;
    assert(!cudaMemcpy(&state, seq.ws->recurrent_state, sizeof(float), cudaMemcpyDeviceToHost));
    assert(!cudaMemcpy(&history, seq.ws->history, sizeof(float), cudaMemcpyDeviceToHost));
    assert(!cudaMemcpy(&last, seq.ws->last, sizeof(float), cudaMemcpyDeviceToHost));
    const float live = accepted == 1 ? 1 : 2; // a rejection restores the saved bank
    assert(seq.pos == pos + accepted && state == live && history == live);
    assert(last == 50 + row + accepted - 1);
}

// One session through nc_verify.
static void check_min_p_solo(Engine *e, int (&seen)[2]) {
    for (int k : {VOCAB, 40, 65})
        for (bool mask : {true, false})
            for (uint32_t draft : {LEAD, TAIL, 2u})
                for (int i = 0; i < 12; ++i) {
                    const int pos = 5 + i % 7;
                    MinPRow row{{uint64_t(1000 + i), 1.f, 3, k, 1, 0.005f}, mask};
                    auto expected = min_p_expected(e, 0, row, pos, draft);
                    min_p_session(e, 0, row, pos);
                    e->bind(e->sessions[0], WINDOW);
                    e->mode = Mtp1;
                    auto *s = e->s;
                    if (!i) {
                        capture_min_p(e->graph[DRAFT_GRAPH],
                                      [&] { min_p_draft<<<1, 1>>>(s, draft); });
                        capture_min_p(e->graph[2], [&] {
                            min_p_target<2, false>(e);
                            finish_verify<<<D / 256, 256>>>(s, 2);
                        });
                        assert(!e->sampling_error);
                    }
                    uint32_t out[2]{};
                    int count = 0, proposed = 0;
                    assert(!nc_verify(e, 77, 2, out, &count, &proposed));
                    e->sessions[0].pos = e->position;
                    assert(proposed == 1 && count == int(expected.size()));
                    assert(std::equal(expected.begin(), expected.end(), out));
                    assert(draft == LEAD || count == 1);
                    check_min_p_state(e, 0, pos, count, 0);
                    seen[count - 1]++;
                }
}

// Several sessions with different filters in one paired batch, through nc_decode.
template <int Pairs>
static void check_min_p_batch(Engine *e, std::array<MinPRow, Pairs> rows, int (&seen)[2]) {
    size_t slots[Pairs], remaining[Pairs];
    uint32_t tokens[Pairs];
    for (uint32_t draft : {LEAD, TAIL})
        for (int i = 0; i < 12; ++i) {
            std::array<std::vector<uint32_t>, Pairs> expected;
            int pos[Pairs];
            Filter filter = Filter::Off;
            for (int j = 0; j < Pairs; ++j) {
                rows[j].options.seed = 2000 + 16 * i + j;
                slots[j] = j;
                remaining[j] = 2;
                tokens[j] = 77 + j;
                pos[j] = 5 + (i + 3 * j) % 7;
                expected[j] = min_p_expected(e, j, rows[j], pos[j], draft);
            }
            for (int j = 0; j < Pairs; ++j) {
                min_p_session(e, j, rows[j], pos[j]);
                e->bind(e->sessions[j], WINDOW);
                filter = std::max(filter, e->filter);
                if (!i)
                    capture_min_p(e->graph[DRAFT_GRAPH],
                                  [&] { min_p_draft<<<1, 1>>>(e->s, draft); });
            }
            e->bind(e->sessions[0], WINDOW);
            e->filter = filter;
            if (!i) {
                capture_min_p(e->multi[e->graph_set()][SLOTS + Pairs], [&] {
                    gather_proposals<<<1, Pairs>>>(e->s);
                    min_p_target<2 * Pairs, true>(e);
                    commit_pairs<<<1, Pairs>>>(e->s);
                    update_lanes<true><<<dim3(BUCKETS, Pairs), 256>>>(e->s);
                });
                assert(!e->sampling_error);
            }
            uint32_t out[2 * Pairs]{};
            int counts[Pairs]{}, proposed = 0, cursor = 0;
            assert(!nc_decode(e, Pairs, slots, tokens, remaining, out, counts, &proposed, nullptr,
                              nullptr));
            assert(proposed == Pairs && e->filter == filter);
            for (int j = 0; j < Pairs; ++j) {
                assert(counts[j] == int(expected[j].size()));
                for (uint32_t token : expected[j])
                    assert(out[cursor++] == token);
                check_min_p_state(e, j, pos[j], counts[j], 2 * j);
                seen[counts[j] - 1]++;
            }
        }
}

static void check_min_p_verify() {
    auto *e = new Engine;
    constexpr int sessions = MAX_SESSIONS < 3 ? 2 : 3;
    assert(!cudaMalloc(&e->scratch, SCRATCH_BYTES));
    for (int i = 0; i < sessions; ++i) {
        auto &seq = e->sessions[i];
#ifdef NANO_PAGED_CONTEXT
        assert(!init_pages(seq) && !seq.pages.grow(16));
#else
        seq.capacity = 16;
        assert(!cudaMalloc(&seq.data, cache_bytes(seq.capacity)));
#endif
        assert(!cudaMalloc(&seq.ws, sizeof(Workspace)));
        assert(!cudaMemset(seq.ws, 0, sizeof(Workspace)));
        seq.ready = true;
    }
    int solo[2]{}, batch[2]{};
    check_min_p_solo(e, solo);
    assert(solo[0] && solo[1]);
    const MinPRow min_p{{0, 1.f, 3, VOCAB, 1, 0.005f}, true};
    const MinPRow open{{0, 1.f, 3, VOCAB, 1, 0.005f}, false}; // may draw EOS
    const MinPRow partial{{0, 1.f, 3, 40, 1, 0.005f}, true};
    const MinPRow full{{0, 1.f, 3, 65, 1, 0.005f}, true};
    const MinPRow greedy{{0, 0.f, 3}, true}, plain{{0, 1.f, 3}, true};
    for (auto &other : {open, partial, full, greedy, plain}) {
        check_min_p_batch<2>(e, {min_p, other}, batch);
        check_min_p_batch<2>(e, {other, min_p}, batch);
    }
    if constexpr (sessions == 3)
        check_min_p_batch<3>(e, {min_p, partial, full}, batch);
    assert(batch[0] && batch[1]);
    nc_close(e);
    printf("Min-p verification: %d drafts accepted, %d rejected, same tokens as single steps\n",
           solo[1] + batch[1], solo[0] + batch[0]);
}

int main() {
#ifdef NANO_PAGED_CONTEXT
    assert(!cudaSetDevice(0));
    assert(!cudaFree(nullptr));
#endif
    check_min_p_verify();
    auto *e = new Engine;
    sampling::Options ordinary{};
    sampling::Options small{7, 0.7f, 0, 40, 0.9};
    sampling::Options large{7, 0.7f, 0, 65, 0.9};
    sampling::Options min_p{7, 0.7f, 0, VOCAB, 1, 0.005f};
    sampling::Options both{7, 0.7f, 0, 40, 1, 0.005f};
    assert(filter_kind(ordinary, true) == Filter::Off);
    assert(filter_kind(min_p, true) == Filter::MinP && filter_kind(min_p, false) == Filter::MinP);
    assert(filter_kind(both, true) == Filter::Partial && filter_kind(both, false) == Filter::Full);
    assert(std::max(filter_kind(min_p, true), filter_kind(small, true)) == Filter::Partial);
    min_p.temperature = 0;
    assert(filter_kind(min_p, true) == Filter::Off);
    assert(filter_kind(small, false) == Filter::Full);
    assert(filter_kind(small, true) == Filter::Partial);
    assert(filter_kind(large, true) == Filter::Full);
    assert(std::max(filter_kind(ordinary, true), filter_kind(small, true)) == Filter::Partial);
    assert(std::max(filter_kind(small, true), filter_kind(large, true)) == Filter::Full);
    std::array<bool, GRAPH_SETS> visited{};
    for (auto kind : {Filter::Off, Filter::MinP, Filter::Partial, Filter::Full}) {
        e->filter = kind;
        for (auto dense : {false, true}) {
            e->dense_only = dense;
            int key = e->graph_set();
            assert(key >= 0 && key < GRAPH_SETS && !visited[key]);
            visited[key] = true;
        }
    }
    for (int i = 0; i < 2; ++i) {
        auto &seq = e->sessions[i];
#ifdef NANO_PAGED_CONTEXT
        assert(!cudaSetDevice(0));
        assert(!cudaFree(nullptr));
        assert(!init_pages(seq));
        assert(!seq.pages.grow(16));
#else
        seq.capacity = 16;
        assert(!cudaMalloc(&seq.data, cache_bytes(seq.capacity)));
#endif
        assert(!cudaMalloc(&seq.ws, sizeof(Workspace)));
        assert(!cudaMemset(seq.ws, 0, sizeof(Workspace)));
        seq.pos = 7 + i;
        seq.ready = true;
        assert(!cudaMemset(seq.ws->history + TAP_BANK, 1, TAP_BANK * sizeof(float)));
        assert(!cudaMemset(seq.ws->recurrent_state + GDP_BANK, 1, GDP_BANK * sizeof(float)));
    }
    auto *ws = e->s = e->sessions[0].ws;
    Workspace::Step step{};
    for (int i = 0; i < 4; ++i) {
        auto &seq = e->sessions[i / 2];
        step.lanes[i] = seq.lane();
        step.lanes[i].position += i % 2;
        step.ids[i] = 16000 + i;
        float flag = i + 1;
        assert(!cudaMemcpy(ws->hidden + i * D, &flag, sizeof(float), cudaMemcpyHostToDevice));
    }
    assert(!cudaMemcpy(&ws->step, &step, sizeof(step), cudaMemcpyHostToDevice));
    stage_pairs<<<2, 256>>>(ws);
    Workspace::Result provisional{};
    assert(!cudaMemcpy(&provisional, &ws->result, sizeof(provisional), cudaMemcpyDeviceToHost));
    assert(provisional.proposals[0] == 16001 && provisional.proposals[1] == 16003);
    size_t slots[] = {0, 1};
    e->pending = 2;
    e->pending_slots[1] = 1;
    int lengths[] = {1, 2};
    int bad[] = {2, 3};
    assert(nc_commit_pairs(e, 2, slots, bad));
    assert(e->sessions[0].pos == 7);
    assert(!nc_commit_pairs(e, 2, slots, lengths));
    assert(cudaStreamQuery(cudaStreamPerThread) == cudaSuccess);
    assert(nc_commit_pairs(e, 2, slots, lengths)); // a pair may only be committed once
    for (int i = 0; i < 2; ++i) {
        auto &seq = e->sessions[i];
        assert(seq.pos == 7 + i + lengths[i]);
        float last;
        assert(!cudaMemcpy(&last, seq.ws->last, sizeof(last), cudaMemcpyDeviceToHost));
        assert(last == (i ? 4 : 1));
        uint32_t ids[2];
        assert(!cudaMemcpy(ids, seq.ws->list.prefix + 7 + i, sizeof(ids), cudaMemcpyDeviceToHost));
        assert(ids[0] == step.ids[2 * i] && ids[1] == (i ? 16003 : 0));
        for (auto *state : {seq.ws->history, seq.ws->recurrent_state}) {
            unsigned char flag = 0;
            assert(!cudaMemcpy(&flag, state, 1, cudaMemcpyDeviceToHost));
            assert(flag == (i ? 0 : 1));
        }
    }
    nc_close(e);
    puts("Deferred pair proposals, independent commit lengths, recurrent rollback and history OK");
}
