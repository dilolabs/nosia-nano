// Standalone PDL edge-rewrite check for cuda/graph.cuh. No model or workspace.
// Mirrors the ds4 reference discipline (ds41_graph.cuh:82-130): empty or
// non-ready registries leave ordinary edges, a ready downstream kernel whose
// graph is captured registered becomes a programmatic launch-completion edge,
// and both paths execute with the expected memory visibility.
#include "graph.cuh"
#include <cassert>
#include <cstdio>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
__global__ void pdl_write(int *value) {
    if (threadIdx.x == 0)
        *value = 41;
}
__global__ void pdl_read(const int *value, int *out) {
    nano_pdl_wait();
    if (threadIdx.x == 0)
        *out = *value + 1;
}
__global__ void pdl_unused(int *value) {
    if (threadIdx.x == 0)
        *value = 0;
}

cudaGraph_t capture(int *value, int *out) {
    cudaGraph_t graph = nullptr;
    assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    assert(!cudaMemsetAsync(value, 0, sizeof(int), cudaStreamPerThread));
    pdl_write<<<1, 1>>>(value);
    pdl_read<<<1, 1>>>(value, out);
    assert(!cudaGetLastError());
    assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
    assert(graph);
    return graph;
}

int programmatic_edges(cudaGraph_t graph) {
    size_t ne = 0;
    assert(!cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &ne));
    if (!ne)
        return 0;
    cudaGraphNode_t *from = static_cast<cudaGraphNode_t *>(malloc(ne * sizeof(*from)));
    cudaGraphNode_t *to = static_cast<cudaGraphNode_t *>(malloc(ne * sizeof(*to)));
    cudaGraphEdgeData *ed = static_cast<cudaGraphEdgeData *>(malloc(ne * sizeof(*ed)));
    assert(from && to && ed);
    assert(!cudaGraphGetEdges(graph, from, to, ed, &ne));
    int n = 0;
    for (size_t i = 0; i < ne; ++i) {
        if (ed[i].type != cudaGraphDependencyTypeProgrammatic)
            continue;
        assert(ed[i].from_port == cudaGraphKernelNodePortLaunchCompletion);
        cudaKernelNodeParams upstream, downstream;
        assert(!cudaGraphKernelNodeGetParams(from[i], &upstream));
        assert(!cudaGraphKernelNodeGetParams(to[i], &downstream));
        assert(upstream.func == reinterpret_cast<void *>(pdl_write));
        assert(downstream.func == reinterpret_cast<void *>(pdl_read));
        ++n;
    }
    free(from);
    free(to);
    free(ed);
    return n;
}

void check_execution(cudaGraph_t graph, int *out) {
    cudaGraphExec_t exec = nullptr;
    assert(!cudaGraphInstantiate(&exec, graph, 0));
    const int zero = 0;
    assert(!cudaMemcpyAsync(out, &zero, sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
    int got = -1;
    assert(!cudaMemcpyAsync(&got, out, sizeof(int), cudaMemcpyDeviceToHost,
                            cudaStreamPerThread));
    assert(!cudaStreamSynchronize(cudaStreamPerThread));
    assert(got == 42);
    assert(!cudaGraphExecDestroy(exec));
}
} // namespace

int main() {
    int *value = nullptr, *out = nullptr;
    assert(!cudaMalloc(&value, sizeof(int)));
    assert(!cudaMalloc(&out, sizeof(int)));
    int major = 0;
    assert(!cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));

    // Empty registry: no graph is inspected or changed.
    cudaGraph_t graph = capture(value, out);
    assert(nano_pdl_edges(graph) == 0);
    assert(programmatic_edges(graph) == 0);
    check_execution(graph, out);
    assert(!cudaGraphDestroy(graph));

    // A non-empty registry whose downstream kernel is not registered keeps
    // the ordinary edge; on a device below compute capability 9 the whole
    // rewrite is skipped regardless of registry contents.
    nano_pdl_register(reinterpret_cast<const void *>(pdl_unused));
    graph = capture(value, out);
    assert(nano_pdl_edges(graph) == 0);
    assert(programmatic_edges(graph) == 0);
    check_execution(graph, out);
    assert(!cudaGraphDestroy(graph));

    // Registering the waiting kernel rewrites only its in-edge on sm_90+.
    nano_pdl_register(reinterpret_cast<const void *>(pdl_read));
    graph = capture(value, out);
    const int expected = major >= 9 ? 1 : 0;
    assert(nano_pdl_edges(graph) == expected);
    assert(programmatic_edges(graph) == expected);
    check_execution(graph, out);
    assert(!cudaGraphDestroy(graph));

    assert(!cudaFree(out));
    assert(!cudaFree(value));
    printf("PDL graph edge rewrite: %d programmatic edge on compute capability %d; "
           "execution and ordinary edges OK\n",
           expected, major);
}
