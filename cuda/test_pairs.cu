// Verify deferred commit and rollback with synthetic rows, without a model.
#include "engine.cu"
#include <array>
#include <cassert>

int main() {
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
