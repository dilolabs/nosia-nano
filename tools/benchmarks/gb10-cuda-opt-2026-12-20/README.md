# Nosia Nano GB10 CUDA optimization record, December 20, 2026

Measured on one NVIDIA DGX Spark GB10 (`sm_121a`, compute capability 12.1, 48 SMs, 24 MiB L2, 100 KiB SMEM/SM, 99 KiB opt-in SMEM/block, ~238 GB/s practical LPDDR5X DRAM peak, driver `580.196.07`, CUDA `13.0` / `nvcc 13.0.88`, Rust `1.98.1 (48a229cea 2026-09-01)`) with checkpoint revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`.

- Base commit: `f4bca25` on branch `cache`
- Build profile: `--release --locked --features paged-context` (1,048,576 positions)
- Runtime profile: `NANO_KV_CACHE=nvfp4` plus `tools/benchmarks/gb10-decode-2026-12-19/best-settings.sh`
- Benchmark protocol: single-process `batch` CLI, 128 greedy tokens, 1 warmup + 3 measured repetitions per workload; medians reported below
- Correctness requirement: 100% bitwise-exact match on all native CUDA reference tests and exact greedy `token_ids`, `accepted`, and `proposed` counts on every full-model A/B workload

## Headline results (Wave 3 final vs `f4bca25` baseline)

| Workload | Prompt tokens | Base decode tok/s | Opt decode tok/s | Decode gain | Base TTFT ms | Opt TTFT ms | TTFT change | Base total ms | Opt total ms | Saved ms | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fp4_tide` | 2117 | 72.77 | **80.90** | **+11.18%** | 509.3 | 511.5 | -0.42% | 2255.5 | 2082.1 | **+173.3** | True |
| `fp4_code` | 43 | 84.21 | **88.56** | **+5.16%** | 110.6 | 112.4 | -1.65% | 1617.9 | 1546.5 | **+71.5** | True |
| `fp4_prose` | 45 | 84.56 | **89.20** | **+5.49%** | 111.1 | 112.1 | -0.90% | 1612.4 | 1536.4 | **+76.0** | True |
| `fp4_4k` | 4089 | 72.50 | **80.03** | **+10.39%** | 868.1 | 860.3 | +0.90% | 2620.0 | 2446.9 | **+173.1** | True |
| `fp4_8k` | 8033 | 68.14 | **75.53** | **+10.84%** | 1656.5 | 1654.2 | +0.14% | 3521.4 | 3338.3 | **+183.1** | True |
| `mtp3_tide` | 2117 | 70.67 | **77.25** | **+9.30%** | 862.6 | 866.9 | -0.50% | 2659.6 | 2511.4 | **+148.2** | True |
| `mtp3_code` | 43 | 77.76 | **81.61** | **+4.96%** | 134.2 | 135.9 | -1.31% | 1766.8 | 1692.0 | **+74.7** | True |
| `mtp3_prose` | 45 | 69.74 | **73.05** | **+4.74%** | 134.8 | 137.2 | -1.75% | 1956.9 | 1875.2 | **+81.7** | True |

## Summary of optimizations

All engine and test code remains strictly Rust and CUDA (no C++ engine code). Modified files:

- `cuda/decode_heads.cuh`
  - **Wave 1**: Replaced per-head scalar `mix_nvfp4` with `mix_nvfp4_tiled<Dense, SubBlocks, ChPerThread, Tile>` + `softmax_nvfp4_8`, sharing NVFP4 V loads and hardware dequantization across 8 query heads while preserving the exact 256-thread softmax reduction and serial FMA accumulation order. Measured impact on `REQ2 fp4_tide`: `125.49 ms -> 34.38 ms` (**-91.11 ms**, **3.65x faster**).
  - **Wave 3**: Switched `score_nvfp4` to 8-head register-cached `score_nvfp4<Dense, 8>` (4 warps/CTA, 2 head-groups) using `ue4m3_full` + `sanitize_e2m1x8` + hardware `native_pair`, halving K loads relative to `Heads=4`. Widened `mix_nvfp4_tiled` tile size to `128` for `n=1..3` based on cold-L2 microbenchmarks.
- `cuda/ops.cuh`, `cuda/long.cuh`, `cuda/engine.cu`
  - **Wave 1**: Added `decode_stream_norm` / `launch_decode_stream_norm` fusing `write_stream` + `norm`/`norm_pair` + `quant_q8` (+ raw pre-MX `r->ff` for attention indexers, skipping the redundant `norm<D>` in `index_rows`) when `!block && compressed && gb10_fusion`. Hoisted `bf(sigmoid(float(read[s])))` outside the `j` loop in `norm_row`, short-circuited `activation<Routed>` with `if (!(x > 0.f)) return 0.f;` (skipping `tanhf` on ~80% of W1 outputs; `expert_mv` `-18.46 ms`), and added `__ldcs` in `expert_rows` (`W1` and draft `W2`).
  - **Wave 2**:
    - Reverted Wave 1's `__ldcs` + `wb[8]` changes in `sparse_w2::project` (keeping `sparse_w2::project` non-templated and target-only for `tools/spark_decode.py --w2-counters` compatibility).
    - Widened `decode_stream_norm` from 256 to 1024 threads (4 groups of 256, `xs[12][256]` / optional `ys[12][256]` SMEM staging, parallel `x` and shortcut reductions preserving exact `j=0..11` FMA order).
    - Added 1024-thread `norm_wide` (`cuda/ops.cuh`) and `index_norm_wide` (`cuda/long.cuh`) preserving exact 256-thread reduction order.
    - Fused layer-71 `write_stream` + `head` `norm<D>` + `quant_q8` when `!block && fuse_decode && n == Batch`.
    - Parallelized `cache_rows_nvfp4` (512 threads/row) and `index_nvfp4` (128 threads/row) to 1 thread per element using warp-half shuffle reductions and sign-aware `e2m1_index`.
    - Replaced scalar `nvfp4_kv_load8_u4` and `nvfp4_kv_pair` with `ue4m3_full` + `sanitize_e2m1x8` + hardware `native_pair`, and added `nvfp4_kv_pair_lo_hi` decoding `(elem, elem+1)` and `(elem+8, elem+9)` from one 16-bit load.
  - **Wave 3**: Added fused parallel `matvec_kv` (fusing K+V across all 8 attention layers and `draft_cache`) and `matvec_idx_kw` (fusing DSA key + BF16 weights and eliminating `cast_rows`).
- `cuda/kv.cuh`
  - **Wave 2**: Added shared `ue4m3_full` helper (2x `ue4m3_to_fp32` for hardware E2M1 half-value conversion) and sign-aware 8-way exact `e2m1_index` (only code 0 and same-sign nonzero codes can beat 0).
- `cuda/select.cuh`
  - **Wave 2**: Capped `dsa::score<true>` / `dsa::score_nvfp4<true>` decode grids to `min((length + 127) / 128, 192)` CTAs with a grid-stride loop (eliminating ~8,000 empty CTAs/launch on 1M-context graphs). Added single-CTA 3-pass `decode_single_cut` for `compact` graphs and dynamic `active_parts` (1/4/8/16/32) in `decode_hist` / `decode_cut`.
- `cuda/prefill.cuh`
  - **Wave 2**: Added `prefill_trial::project_gb10` (used when `gb10_kernels && !group_trial`), keeping `W1` at the L2-friendly `grid=(4, tiles, 16)` while enabling `Fixed=true, Linear=true, Vector=true` for W1/W2. `prefill_trial::grid[0..9]` remains unchanged for all explicit `group_trial` runs.
- `cuda/prefill_qk.cuh`, `cuda/sparse.cuh`
  - **Wave 2**: Switched sparse prefill QK kernels (`prefill_qk::score_nvfp4` and `sparse_qk_nvfp4`) to `nvfp4_kv_pair_lo_hi`.
- `cuda/batched_bf16.cuh`
  - **Wave 1**: Added `__ldcs`, hoisted BF16-to-FP32 weight conversion outside the batch loop, and adjusted unroll (`Expand ? 3 : 2`).
- `cuda/head_projection.cuh`
  - **Wave 2**: Reverted Wave 1's `__ldcs` on `weight` after `nsys` showed +1.12 ms regression from evicting reused vocabulary rows.
- `cuda/mixer_decode.cuh`
  - **Wave 3**: Kept parallel `coefficients<<<dim3(12, B), 256>>>` after cold-L2 microbenchmarks confirmed serializing across `B` regressed `B >= 2`.
- `cuda/test_fusion.cu`
  - Added bitwise-exact tests covering 144 `decode_stream_norm` configurations, 1024-thread `norm_wide` / `index_norm_wide`, and fused `matvec_kv` / `matvec_idx_kw`.

## Regressions identified and reverted during profiling

- **`head_projection::score` `__ldcs` (Wave 1 -> reverted in Wave 2)**: `+1.12 ms` regression on `REQ2 fp4_tide` due to evicting reused vocabulary rows.
- **`sparse_w2::project` `__ldcs` + `wb[8]` (Wave 1 -> reverted in Wave 2)**: `+3.37 ms` regression on `REQ2 fp4_tide` under real skewed expert overlap.
- **`grouped_fp4` W1 `grid=(16, tiles, 4)` (Wave 1 -> fixed in Wave 2)**: `+7.50 ms` regression on 2048-token prefill chunk from exceeding the 24 MiB L2 working set; `project_gb10` keeps W1 at `grid=(4, tiles, 16)` while retaining the Linear/Vector W2 path.
- **16-head SMEM-staged `score_nvfp4_16` (Wave 2 -> replaced in Wave 3)**: `+2.68 ms` regression on `REQ2 fp4_tide` (`15.51 ms -> 18.18 ms`); replaced with register-cached 8-head `score_nvfp4<Dense, 8>` (4 warps/CTA).
- **Batch-serialized `mixer_decode::coefficients<B>` & `matvec_batched` (Wave 2 -> replaced in Wave 3)**: `+5.67 ms` and `+2.30 ms` regressions on `REQ2 fp4_tide` because single-pass parallel CTAs saturated LPDDR5X latency better than looping over `B=2..4` inside one CTA.

## Progression across waves (full-model A/B vs `f4bca25`)

### Wave 1

| Workload | Base decode | Opt decode | Decode gain | Base TTFT ms | Opt TTFT ms | Base total ms | Opt total ms | Saved ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp4_tide` | 72.75 | 77.61 | +6.68% | 508.5 | 519.6 | 2255.7 | 2155.5 | +100.1 |
| `fp4_code` | 84.02 | 85.64 | +1.92% | 111.4 | 109.8 | 1622.9 | 1592.7 | +30.2 |
| `fp4_prose` | 84.39 | 85.96 | +1.85% | 112.3 | 111.0 | 1616.6 | 1588.8 | +27.8 |
| `fp4_4k` | 69.24 | 73.93 | +6.76% | 977.5 | 999.5 | 2810.2 | 2720.1 | +90.1 |
| `mtp3_tide` | 70.74 | 73.74 | +4.24% | 867.1 | 862.3 | 2662.3 | 2583.6 | +78.7 |
| `mtp3_code` | 78.01 | 78.81 | +1.03% | 135.3 | 134.2 | 1763.4 | 1745.5 | +18.0 |
| `mtp3_prose` | 69.55 | 70.70 | +1.65% | 135.7 | 134.7 | 1961.7 | 1930.9 | +30.8 |

### Wave 2

| Workload | Base decode | Opt decode | Decode gain | Base TTFT ms | Opt TTFT ms | Base total ms | Opt total ms | Saved ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp4_tide` | 72.76 | 79.60 | +9.39% | 509.1 | 510.2 | 2257.8 | 2105.4 | +152.3 |
| `fp4_code` | 84.23 | 87.25 | +3.59% | 112.3 | 111.7 | 1620.1 | 1566.6 | +53.5 |
| `fp4_prose` | 84.66 | 88.06 | +4.02% | 111.8 | 111.8 | 1612.4 | 1553.4 | +59.0 |
| `fp4_4k` | 72.15 | 78.69 | +9.05% | 871.5 | 859.0 | 2631.0 | 2473.2 | +157.8 |
| `mtp3_tide` | 70.45 | 75.93 | +7.77% | 864.0 | 865.7 | 2666.6 | 2540.1 | +126.5 |
| `mtp3_code` | 77.98 | 80.59 | +3.35% | 135.5 | 135.3 | 1764.1 | 1710.8 | +53.3 |
| `mtp3_prose` | 69.43 | 71.88 | +3.52% | 136.4 | 136.0 | 1965.8 | 1902.9 | +62.9 |

*(Wave 3 results are shown in the headline table above, adding `fp4_8k`.)*

## Nsight Systems kernel breakdown (`REQ2 fp4_tide`, Base vs Wave 1 vs Wave 2)

Captured with `nsys profile -t cuda --cuda-graph-trace=node` (Wave 2 trace). Wave 3 fixes were applied after this trace and validated with cold-L2 microbenchmarks and the final full-model A/B above.

### Decode (`REQ2 fp4_tide`)

- Wall time: Base `1800.03 ms` -> Wave 1 `1679.95 ms` (`-120.08 ms`) -> Wave 2 `1636.91 ms` (**`-163.12 ms` vs base**, `-43.04 ms` vs Wave 1)
- GPU kernel sum (launches): Base `1724.71 ms` (`67,928`) -> Wave 1 `1611.72 ms` (`57,962`) -> Wave 2 `1570.10 ms` (`57,008`)

| Kernel bucket | Base ms | Wave 1 ms | Wave 2 ms | Wave 2 - Wave 1 | Wave 2 - Base | Wave 2 launches |
|---|---:|---:|---:|---:|---:|---:|
| `low::project` | 300.59 | 308.82 | 302.11 | -6.71 | +1.52 | 5,722 |
| `expert_mv` | 306.64 | 289.45 | 288.18 | -1.26 | **-18.46** | 2,084 |
| `mixer_decode::project` | 282.33 | 287.82 | 285.15 | -2.66 | +2.82 | 2,112 |
| `sparse_w2::project` | 182.08 | 185.45 | 194.77 | +9.31 | +12.68 | 1,848 |
| `decode_heads::mix` | 125.49 | 34.72 | 34.38 | -0.33 | **-91.11** | 646 |
| `batched_bf16::apply` | 119.88 | 117.61 | 118.42 | +0.81 | -1.46 | 3,932 |
| `norm+stream+write+q8` | 83.15 | 63.00 | 46.35 | **-16.65** | **-36.80** | 8,518 |
| `q8::gemv` | 63.23 | 62.64 | 62.17 | -0.47 | -1.06 | 884 |
| `low::shared_project` | 56.68 | 58.94 | 56.90 | -2.04 | +0.22 | 1,736 |
| `matvec*` *(fixed in Wave 3)* | 34.31 | 33.48 | 35.77 | +2.30 | +1.46 | 3,228 |
| `recurrent` | 24.79 | 25.07 | 24.85 | -0.22 | +0.06 | 2,112 |
| `mixer_decode::coefficients` *(fixed in Wave 3)* | 16.25 | 15.43 | 21.11 | +5.67 | +4.85 | 2,112 |
| `head_projection::score` | 19.82 | 20.95 | 19.95 | -0.99 | +0.13 | 65 |
| `decode_heads::score` *(fixed in Wave 3)* | 15.53 | 15.51 | 18.18 | +2.68 | +2.65 | 646 |
| `dsa::threshold` | 16.27 | 16.21 | 6.14 | **-10.07** | **-10.13** | 3,876 |
| `dsa::score` | 12.64 | 12.65 | 4.25 | **-8.40** | **-8.39** | 646 |
| `nvfp4_quant_kv+idx` | 11.09 | 10.96 | 4.13 | **-6.83** | **-6.96** | 1,408 |
| `index_norm` | 6.84 | 6.79 | 1.36 | **-5.43** | **-5.48** | 704 |
| `cast_rows<float, BF>` | 0.81 | 0.83 | 0.00 | -0.83 | -0.81 | 0 |

### Prefill (`REQ2 fp4_tide`, 2,117 tokens = 2,048 + 69)

- GPU kernel sum (launches): Base `548.30 ms` (`3,190`) -> Wave 1 `536.58 ms` (`3,190`) -> Wave 2 `535.10 ms` (`3,186`)
- `prefill_qk::score_nvfp4`: `1.14 ms -> 0.72 ms` (**-0.42 ms**, **1.58x faster**)
- `grouped_fp4_W1`: Wave 1 `124.06 ms` -> Wave 2 `114.92 ms` (**-9.14 ms** vs Wave 1, `-1.96 ms` vs base)
- `grouped_fp4_W2`: Base `156.66 ms` -> Wave 2 `154.90 ms` (`-1.76 ms` vs base)
- `prompt_recurrent`: Base `87.02 ms` -> Wave 2 `77.71 ms` (`-9.31 ms` vs base)

## Cold-L2 microbenchmarks guiding Wave 3

### `decode_heads::score_nvfp4` (us/layer, `length=3000`)

| Batch `n` | `orig (H=4)` | `fast (H=4)` | `fast (H=8, 256t)` | `fast (H=8, 128t)` | `smem (H=16)` |
|---:|---:|---:|---:|---:|---:|
| 1 | 14.34 | 14.34 | 14.13 | **12.29** | 19.40 |
| 2 | 22.55 | 22.53 | 21.70 | **21.30** | 26.63 |
| 3 | 30.72 | 32.93 | 28.65 | **24.60** | 36.44 |
| 4 | 38.92 | 40.80 | 36.84 | **32.76** | 49.21 |

### `decode_heads::mix_nvfp4_tiled` (cold L2, 32 layers, us/layer)

| Batch `n` | `SB1_C1_T64` | `SB2_C1_T64` | `SB2_C1_T128` | `SB4_C2_T64` | `SB4_C2_T128` | `SB8_C4_T64` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | **46.78** | 52.56 | 49.71 | 67.80 | 63.13 | 103.21 |
| 2 | 81.40 | 53.77 | **51.28** | 84.37 | 67.90 | 110.38 |
| 3 | 83.61 | 51.20 | **49.10** | 66.61 | 62.63 | 101.77 |
| 4 | 124.64 | 92.32 | 88.38 | 65.65 | **62.48** | 101.29 |

### `mixer_decode::coefficients` (cold L2, 64 layers, 96x3072, us/layer)

| Batch `B` | `par (12x256)` | `par (24x128)` | `bat (12x256)` | `bat (24x128)` | `bat (48x64)` |
|---:|---:|---:|---:|---:|---:|
| 1 | 6.45 | 6.34 | 6.49 | 6.41 | 6.27 |
| 2 | **6.35** | **6.33** | 8.80 | 8.49 | 8.39 |
| 3 | **6.40** | **6.41** | 9.98 | 9.65 | 11.31 |
| 4 | **6.29** | **6.36** | 10.60 | 10.17 | 10.17 |

### Attention K+V (cold L2, 64 layers, 256+256x3072, us/layer)

| Batch `B` | `2x matvec` | `kv_par (64x256)` | `kv_par (128x128)` | `kv_bat (64x256)` | `kv_bat (128x128)` |
|---:|---:|---:|---:|---:|---:|
| 1 | 21.93 | 16.36 | **16.06** | 16.09 | 16.08 |
| 2 | 20.72 | **16.12** | 16.23 | 17.61 | 17.04 |
| 3 | 21.96 | **16.30** | 17.11 | 17.82 | 17.08 |
| 4 | 20.46 | **16.22** | 16.23 | 18.74 | 17.25 |

### `matvec` for `w[12]` (128x3072) and `w[17]` (512x3072) (cold L2, us/layer)

| Shape | Batch `B` | `orig (8w, B)` | `bat (8w)` | `bat (4w)` | `bat (2w)` |
|---|---:|---:|---:|---:|---:|
| 128x3072 | 2 | **7.95** | 11.92 | 10.19 | 10.17 |
| 128x3072 | 3 | **7.95** | 10.26 | 10.23 | 10.23 |
| 128x3072 | 4 | **7.99** | 10.26 | 10.24 | 10.24 |
| 512x3072 | 2 | **16.12** | 17.11 | 17.16 | 17.06 |
| 512x3072 | 3 | **16.30** | 17.33 | 17.27 | 17.32 |
| 512x3072 | 4 | **16.24** | 17.45 | 19.13 | 17.43 |

## Verification

- **14 native CUDA tests (`sm_121a`, bitwise exact)**:
  `test_decode_heads`, `test_expert_decode`, `test_batched_bf16`, `test_head_projection`, `test_fusion`, `test_prompt`, `test_first_pair`, `test_nvfp4`, `test_cache`, `test_cache_paged`, `test_paged_selection`, `test_mixer_decode`, `test_select`, `test_prefill_pv`.
- **Rust unit suite**: `cargo test --locked --features paged-context` — `132 passed; 0 failed; 54 ignored`.
- **GPU integration test**: `NANO_KV_CACHE=nvfp4 NANO_ISOLATED_GPU=1 NANO_TEST_DIR=<MODEL_DIR> cargo test --release --locked --features paged-context gpu_unaligned_prompt_end_resume -- --ignored --nocapture` — passed (`aligned 2048->2051 max_logit_abs_delta=0e0`, `warm_vs_peer_delta=0e0`, `fork_vs_peer_delta=0e0`).
- **Live HTTP cache diagnostic** (`NANO_KV_CACHE=nvfp4`, 2 sessions, `tests/cache_diag.py --prompt-tokens 8192`):
  - `cold`: `cached=0, computed=8192, first_ms=1998.223, total_ms=2238.250`
  - `exact`: `cached=8192, computed=0, first_ms=1.579, total_ms=218.299, identical_text=true` (`1265.4x` TTFT speedup, `10.25x` total speedup)
  - `continuation` (8192+3): `cached=8192, computed=3, first_ms=55.362, identical_text=true`
  - `partial_edits`: 8191 (`cached=6144`), 4096 (`cached=2048`), 819 (`cached=0`)
  - `salt_miss` / `score_miss`: `cached=0, computed=8192`
  - `fork` (active source 8192): `cached=8192, computed=0, first_ms=34.042, copy_seconds=0.001307`
  - `short_continuation` (883+3): `cached=883, computed=3, first_ms=39.603, same_split_identical_text=true`, peer and fork exact match (`copy_seconds=0.000352`)

## Reproduction

```sh
# Build paged 1M release binary
CUDA_HOME=/usr/local/cuda cargo build --release --locked --features paged-context

# Run native CUDA tests (example)
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -gencode=arch=compute_121a,code=sm_121a \
    --default-stream=per-thread cuda/test_fusion.cu -lcublas -lcublasLt -o /tmp/test_fusion
/tmp/test_fusion

# Run Rust tests
CUDA_HOME=/usr/local/cuda cargo test --locked --features paged-context

# Run full-model batch A/B with best decode settings
source tools/benchmarks/gb10-decode-2026-12-19/best-settings.sh
./target/release/nosia-nano <MODEL_DIR> batch < requests.jsonl
```

## Remaining decode budget notes

After Wave 3, the largest decode buckets (`mixer_decode::project` ~285 ms, `low::project` layers ~178 ms, LM head `low::project` ~125 ms, `low::shared_project` ~57 ms, `batched_bf16::apply` ~118 ms) are close to GB10's ~238 GB/s practical LPDDR5X DRAM peak. Further large single-stream gains likely require either algorithmic/weight-format reductions or targeting prefill kernels (`prompt_recurrent`, `prompt_stream`, `grouped_fp4`) and long-context (>16K) sparse prefill attention.
