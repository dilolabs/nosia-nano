# Nosia Nano GB10 CUDA + Rust Wave 4 optimization record, December 21, 2026

Measured on one NVIDIA DGX Spark GB10 (`sm_121a`, compute capability 12.1, 48 SMs, 24 MiB L2, 100 KiB SMEM/SM, ~238 GB/s practical LPDDR5X DRAM peak, driver `580.196.07`, CUDA `13.0` / `nvcc 13.0.88`, Rust `1.98.1`) with checkpoint revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`.

- Base commit: `06d3da7` on branch `optimization_part1` (Waves 1–3 CUDA + CPU/host optimizations)
- Build profile: `--release --locked --features paged-context` (1,048,576 positions)
- Runtime profile: `NANO_KV_CACHE=nvfp4` plus `tools/benchmarks/gb10-decode-2026-12-19/best-settings.sh`
- Benchmark protocol: single-process `batch` CLI via `tools/cuda_diag.py ab --require-exact`, 128 greedy tokens, 1 warmup + 3 measured repetitions per workload; medians reported below
- Correctness requirement: 100% bitwise-exact match on all 15 native CUDA reference tests, all 135 Rust unit tests, `gpu_unaligned_prompt_end_resume`, exact greedy `token_ids`/`accepted`/`proposed` on all 7 CLI A/B workloads, and identical SHA-256 output digest (`8a12559cd3c8c13e8be58184169095d768b004541216f2643d7a591aeaa84d6b`) on live 1-stream and 2-stream HTTP coding benchmarks

## Headline CLI A/B results (Wave 4 vs `06d3da7`)

| Workload | Base dec tok/s | Wave 4 dec tok/s | Decode gain | Base total ms | Wave 4 total ms | Saved ms | IDs/Drafts |
|---|---:|---:|---:|---:|---:|---:|---|
| `fp4_tide` | 80.63 | **81.29** | **+0.82%** | 2,088.9 | 2,081.5 | +7.5 | EXACT |
| `fp4_code` | 88.21 | **90.01** | **+2.04%** | 1,553.2 | 1,526.3 | +26.9 | EXACT |
| `fp4_prose` | 88.52 | **90.32** | **+2.03%** | 1,548.5 | 1,521.0 | +27.5 | EXACT |
| `fp4_4k` | 76.91 | **77.25** | **+0.45%** | 2,627.7 | 2,622.6 | +5.1 | EXACT |
| `mtp3_tide` | 77.11 | **78.09** | **+1.28%** | 2,511.3 | 2,498.5 | +12.8 | EXACT |
| `mtp3_code` | 81.53 | **83.25** | **+2.11%** | 1,695.6 | 1,664.7 | +30.9 | EXACT |
| `mtp3_prose` | 73.03 | **74.77** | **+2.38%** | 1,876.8 | 1,838.3 | +38.5 | EXACT |

Machine-readable A/B rows are in [ab.json](ab.json).

## Live HTTP 1-stream & 2-stream coding results (Wave 4 vs Dec 20 `06d3da7`)

Full 5-repeat benchmark record in [../gb10-two-stream-2026-12-21/README.md](../gb10-two-stream-2026-12-21/README.md):

| Streams | Dec 20 dec tok/s | Wave 4 dec tok/s | Gain | Dec 20 agg tok/s | Wave 4 agg tok/s | Agg gain | Exact SHA-256 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 106.93 | **108.71** | **+1.66%** | 106.93 | **108.71** | **+1.66%** | Match |
| 2 | 74.69 | **77.60** | **+3.90%** | 148.48 | **154.20** | **+3.85%** | Match |

## Summary of Wave 4 optimizations

All engine code remains strictly Rust and CUDA (no C++ engine code).

1. **Zero-copy rotating `state_bank` (`cuda/ops.cuh`, `cuda/mixer_decode.cuh`, `cuda/engine.cu`)**
   - Eliminated `1,044.58 MB` (`7.84 ms`) of device-to-device rollback `cudaMemcpyAsync` on `fp4_tide` and `rollback_second` D2D copies in unconstrained 2-stream decode by rotating through the 6 pre-allocated `recurrent_state` and `history` banks with compile-time `template <bool Rotate>` and branchless wrap (`if (nb >= 6) nb -= 6`).
   - Preserved bank-0 deferred rollback for constrained `nc_commit_pairs` (`test_pairs.cu` passes unmodified).
2. **Fused `gate_norm_q8` (`cuda/ops.cuh`, `cuda/engine.cu`, `cuda/test_fusion.cu`)**
   - Fused `gate_norm<<<24 * n, 64>>>` + `quant_q8(..., 1536 * n)` into one 64-thread-per-head kernel (`-52.5%` to `-54.3%` in 32-layer cold-L2 graph microbenchmarks; removes 2,112 launches per 128-token decode).
3. **Batched multi-stream drafting `propose_multi<Batch>()` (`cuda/engine.cu`, `cuda/q8.cuh`, `cuda/mtp.cuh`)**
   - Unconstrained multi-stream paired decode (`pairs<Batch, false>`) now runs batched drafting directly inside the single verifier CUDA graph, reading layer 72, layer 73, and classifier `COMMON` weights once across all concurrent streams instead of once per stream, and eliminating 2 graph launches + 2 H2D copies + 2 memsets per 2-stream step (**+3.85%** aggregate 2-stream decode).
4. **Draft W2 sparse kernel (`sparse_w2::project_draft`) & `q8::gemv` `cols == 6144` (`cuda/ops.cuh`, `cuda/q8.cuh`, `cuda/engine.cu`)**
   - Packed draft layer 73 W2 into sparse column format and dispatched `sparse_w2::project_draft`, keeping `_ZN9sparse_w27projectE` non-templated and target-only for `tools/spark_decode.py --w2-counters`.
   - Added `cols == 6144` (`2 * D` draft fusion) specialization in `gemv_q8` for `Batch != 2`.
5. **Named subgroup barriers in `decode_stream_norm` (`cuda/ops.cuh`)**
   - Replaced 2 of 4 full 1024-thread `__syncthreads()` barriers with named 256-thread `bar.sync` barriers (`-4.3%` to `-5.1%` in 32-layer graph microbenchmarks across `B = 1..4`).
6. **Flat `SINGLE_VERIFY_GRAPH` & `dsa::decode_limit` binding in `nc_verify` (`cuda/engine.cu`, `cuda/mtp.cuh`)**
   - Captured the `batch == 1` fallback (`add_candidate_device` + `forward<1>` + `shortlist`) into a flat CUDA graph and bound `dsa::decode_limit(pos + batch)` in `nc_verify` so direct `batch` CLI calls also use `dense_only` (`<= 2K`) and `compact` (`<= 16K`) graphs.
7. **Rust scheduler zero-alloc guard (`src/scheduler.rs`, `src/generation.rs`)**
   - Count active grammars before allocating `slot_ids`/`grammars` vectors in `Scheduler::prepare_masks`.

## Candidates microbenchmarked and rejected (not shipped)

- **CUDA 13.0 conditional graphs (`cudaGraphCondTypeIf` + `cudaGraphCondTypeSwitch` with 6 large child graphs)**: profiled on `fp4_tide` and regressed `+85 ms` (`~1.8 ms` per switch transition and `3.5x` intra-graph gap `0.53 us -> 1.83 us`). Unprofiled flat `cudaGraphLaunch` + `cudaStreamSynchronize` overhead was measured at only `3.9 us/launch` via `tools/bench_sync_gb10.cu`.
- **Removing `__ldcs` in `expert_mv`**: regressed `+11%` to `+35.5%` in cold-L2 microbenchmarks (`tools/bench_kernels_gb10.cu`).
- **Dynamic unique-expert grouped `expert_mv`**: regressed `+6%` to `+24%` due to register pressure and dynamic loop overhead.
- **`routing::select<32>` / `<128>` in decode**: regressed `+25%` to `+178%` vs `select<512>`.
- **Half-warp `low::project` `3072x1536`**: regressed `+2.8%` to `+5.0%` at `B = 3`.
- **`NANO_PDL=1` on `06d3da7`**: `80.95` vs `81.25 tok/s` (`-0.37%`). Kept `NANO_PDL=0`.

## Tools added and preserved in `tools/`

- `tools/decode_overhead.py` — Nsight Systems SQLite decode gap, runtime API, memcpy, and launch-count analyzer (with `--self-test`).
- `tools/bench_kernels_gb10.cu` — Cold-L2 microbenchmarks for `expert_mv`, `low::project 1536`, `batched_bf16`, `gate_norm_q8`, and `sparse_w2::project`.
- `tools/bench_kernels_gb10_p2.cu` — Cold-L2 graph microbenchmarks for `routing::select`, `low::project 1536` (32-layer), `q8::gemv 6144`, and `decode_stream_norm` named barriers.
- `tools/bench_sync_gb10.cu` — Unprofiled GB10 flat graph launch, `cudaStreamSynchronize`, `cudaDeviceScheduleSpin`, and mapped-memory poll latency microbenchmark.
