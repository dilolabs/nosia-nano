#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <cuda_runtime.h>

// Programmatic dependent launch primitives, ported from the ds4 reference in
// its cuda/ds41_primitives.cuh:68-91 (guarded wait helper and 64-function
// ready registry) and cuda/ds41_graph.cuh:76-130 (fail-closed graph edge
// rewrite). The reference compiles sm_121 only and writes the bare
// griddepcontrol instruction; it exists from sm_90, so the wait helper is
// guarded and compiles to nothing below sm_90, where no PDL graph can exist.
__device__ __forceinline__ static void nano_pdl_wait(void) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

#define NANO_PDL_MAX 64
static const void *g_nano_pdl_ready[NANO_PDL_MAX];
static int g_nano_pdl_n = 0;
// Launch side: declares that this kernel calls nano_pdl_wait before reading
// upstream output. Duplicate registration is harmless.
static void nano_pdl_register(const void *fn) {
    for (int i = 0; i < g_nano_pdl_n; i++)
        if (g_nano_pdl_ready[i] == fn)
            return;
    if (g_nano_pdl_n < NANO_PDL_MAX)
        g_nano_pdl_ready[g_nano_pdl_n++] = fn;
}
static int nano_pdl_is_ready(const void *fn) {
    for (int i = 0; i < g_nano_pdl_n; i++)
        if (g_nano_pdl_ready[i] == fn)
            return 1;
    return 0;
}

// A registered downstream kernel waits for its upstream completion and memory
// visibility before touching upstream outputs. When the kernel is not launched
// through PDL the wait returns immediately, so one kernel serves both paths.
//
// Edge rewrite discipline from ds41_graph.cuh:76-130, fail-closed: a library
// kernel whose params cannot be read keeps its ordinary edge;
// cudaErrorNotSupported removing or adding an edge restores or keeps the
// ordinary edge; any other failure discards the whole graph because a graph
// that instantiates without a required dependency is worse than a loud direct
// fallback. Below compute capability 9 the rewrite is skipped: the driver's
// error for a programmatic edge is not necessarily cudaErrorNotSupported, and
// PDL does not exist there.
static uint64_t g_nano_pdl_skipped = 0;
static int g_nano_pdl_arch_ok = -1;
static int nano_pdl_edges(cudaGraph_t graph) {
    if (g_nano_pdl_n == 0)
        return 0;
    if (g_nano_pdl_arch_ok < 0) {
        int major = 0;
        g_nano_pdl_arch_ok =
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess &&
                    major >= 9
                ? 1
                : 0;
        if (!g_nano_pdl_arch_ok) {
            (void)cudaGetLastError();
            fprintf(stderr,
                    "nosia: [graph] PDL edge rewrite skipped (device below compute capability 9)\n");
        }
    }
    if (!g_nano_pdl_arch_ok)
        return 0;
    size_t ne = 0;
    if (cudaGraphGetEdges(graph, NULL, NULL, NULL, &ne) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (ne == 0)
        return 0;
    cudaGraphNode_t *from = (cudaGraphNode_t *)malloc(ne * sizeof *from);
    cudaGraphNode_t *to = (cudaGraphNode_t *)malloc(ne * sizeof *to);
    cudaGraphEdgeData *ed = (cudaGraphEdgeData *)malloc(ne * sizeof *ed);
    int n = 0, bad = 0, skipped = 0;
    if (!from || !to || !ed || cudaGraphGetEdges(graph, from, to, ed, &ne) != cudaSuccess)
        bad = 1;
    for (size_t i = 0; !bad && i < ne; i++) {
        if (ed[i].type != cudaGraphDependencyTypeDefault ||
            ed[i].from_port != cudaGraphKernelNodePortDefault)
            continue;
        cudaGraphNodeType tf, tt;
        if (cudaGraphNodeGetType(from[i], &tf) != cudaSuccess ||
            cudaGraphNodeGetType(to[i], &tt) != cudaSuccess) {
            bad = 1;
            break;
        }
        if (tf != cudaGraphNodeTypeKernel || tt != cudaGraphNodeTypeKernel)
            continue;
        cudaKernelNodeParams kp;
        memset(&kp, 0, sizeof kp);
        // A node whose params cannot be read is a library kernel such as
        // cuBLAS and cannot be in the ready registry: keep its ordinary edge.
        if (cudaGraphKernelNodeGetParams(to[i], &kp) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        if (!nano_pdl_is_ready(kp.func))
            continue;
        cudaGraphEdgeData pe;
        memset(&pe, 0, sizeof pe);
        pe.from_port = cudaGraphKernelNodePortLaunchCompletion;
        pe.type = cudaGraphDependencyTypeProgrammatic;
        cudaError_t er = cudaGraphRemoveDependencies(graph, &from[i], &to[i], &ed[i], 1);
        if (er == cudaErrorNotSupported) {
            (void)cudaGetLastError();
            skipped++;
            continue;
        }
        if (er != cudaSuccess) {
            bad = 1;
            break;
        }
        const cudaError_t ea = cudaGraphAddDependencies(graph, &from[i], &to[i], &pe, 1);
        if (ea == cudaErrorNotSupported) {
            (void)cudaGetLastError();
            if (cudaGraphAddDependencies(graph, &from[i], &to[i], &ed[i], 1) != cudaSuccess) {
                bad = 1;
                break;
            }
            skipped++;
            continue;
        }
        if (ea != cudaSuccess) {
            bad = 1;
            break;
        }
        n++;
    }
    free(from);
    free(to);
    free(ed);
    if (bad) {
        fprintf(stderr, "nosia: [graph] PDL edge rewrite failed: %s\n",
                cudaGetErrorString(cudaGetLastError()));
        return -1;
    }
    if (skipped)
        g_nano_pdl_skipped += skipped;
    return n;
}
