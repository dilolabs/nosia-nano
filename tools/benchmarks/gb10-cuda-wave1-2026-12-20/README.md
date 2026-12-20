# Nosia Nano GB10 CUDA Wave 1 optimization benchmark, December 20, 2026

Measured on one NVIDIA DGX Spark GB10 (`sm_121a`, compute capability 12.1,
CUDA 13.0, nvcc 13.0.88, 48 SMs, 24 MiB L2) with the NemoChonk Nano 95B-A7B
checkpoint revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`.

- **Baseline**: commit `f4bca25` (`paged-context`, 1,048,576 positions)
- **Optimized**: commit `1bd0926` (`perf(cuda): tile NVFP4 mix attention and fuse decode stream-norm-q8`)
- **Profile**: `tools/benchmarks/gb10-decode-2026-12-19/best-settings.sh` (`NANO_KV_CACHE=nvfp4`, `NANO_GB10_SPARSE_W2=1`), single-client CLI `batch` mode, 128 greedy tokens, `temperature=0`, 1 warmup + 3 measured repetitions per workload.
- **Exactness**: every workload matched baseline greedy `token_ids`, `accepted`, and `proposed` counters verbatim. All 11 native `sm_121a` CUDA correctness tests passed bitwise-exact (`test_decode_heads`, `test_expert_decode`, `test_batched_bf16`, `test_head_projection`, `test_prompt`, `test_first_pair`, `test_nvfp4`, `test_cache`, `test_cache_paged`, `test_paged_selection`, `test_fusion`).

## Full-model A/B results

Medians across the 3 measured repetitions per workload:

| Workload | Mode | Base dec tok/s | Opt dec tok/s | Dec gain | Base TTFT ms | Opt TTFT ms | TTFT gain | Base total ms | Opt total ms | Saved ms | IDs / drafts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fp4_tide` | `fp4` | 72.75 | 77.61 | +6.68% | 508.5 | 519.6 | -2.18% | 2,255.7 | 2,155.5 | +100.1 | EXACT |
| `fp4_code` | `fp4` | 84.02 | 85.64 | +1.92% | 111.4 | 109.8 | +1.38% | 1,622.9 | 1,592.7 | +30.2 | EXACT |
| `fp4_prose` | `fp4` | 84.39 | 85.96 | +1.85% | 112.3 | 111.0 | +1.15% | 1,616.6 | 1,588.8 | +27.8 | EXACT |
| `fp4_4k` | `fp4` | 69.24 | 73.93 | +6.76% | 977.5 | 999.5 | -2.24% | 2,810.2 | 2,720.1 | +90.1 | EXACT |
| `mtp3_tide` | `mtp3` | 70.74 | 73.74 | +4.24% | 867.1 | 862.3 | +0.56% | 2,662.3 | 2,583.6 | +78.7 | EXACT |
| `mtp3_code` | `mtp3` | 78.01 | 78.81 | +1.03% | 135.3 | 134.2 | +0.84% | 1,763.4 | 1,745.5 | +18.0 | EXACT |
| `mtp3_prose` | `mtp3` | 69.55 | 70.70 | +1.65% | 135.7 | 134.7 | +0.74% | 1,961.7 | 1,930.9 | +30.8 | EXACT |

`fp4_4k` uses the built-in tide log repeated twice (`TIDE + "\n\n" + TIDE`) to exercise a 4K+ prefill and sparse attention path.

## Nsight Systems kernel breakdown (`fp4_tide`, request 2)

Captured separately with `nsys profile --trace=cuda --sample=none --cuda-graph-trace=node` on the second (warm) `fp4_tide` request (2,117 prompt tokens, 128 greedy tokens; 61 accepted / 100 proposed over 66 rounds). Shares and sums include CUDA kernel time per family.

### Decode wall: 1,803.21 ms -> 1,682.45 ms (-120.76 ms)

| Kernel family | Base ms (launches) | Opt ms (launches) | Delta ms | Change |
|---|---:|---:|---:|---|
| `mix_nvfp4` | 125.88 (648) | 34.81 (648) | -91.08 | 3.62x faster |
| `norm+write+q8` | 89.78 (21,162) | 69.63 (11,196) | -20.16 | -9,966 launches |
| `expert_mv` | 307.03 (2,088) | 289.78 (2,088) | -17.26 | faster at n=1..4 |
| `batched_bf16::apply` | 119.99 (3,936) | 117.73 (3,936) | -2.26 | faster |
| `other` | 69.94 (15,799) | 68.10 (15,799) | -1.84 | faster |
| `matvec` | 34.45 (3,414) | 33.53 (3,414) | -0.92 | faster |
| `q8::gemv` | 64.28 (898) | 63.68 (898) | -0.60 | noise/small win |
| `dsa::*` | 21.25 (5,184) | 21.11 (5,184) | -0.14 | noise |
| `score_nvfp4` | 28.24 (1,296) | 28.22 (1,296) | -0.02 | unchanged |
| `recurrent` | 24.79 (2,112) | 25.07 (2,112) | +0.28 | noise |
| `low::project` (LM head) | 123.56 (66) | 124.59 (66) | +1.03 | noise/L2 |
| `head_projection::score` | 19.82 (65) | 20.95 (65) | +1.12 | regression (`__ldcs`) |
| `low::shared_project` | 56.68 (1,736) | 58.94 (1,736) | +2.26 | cache effect |
| `sparse_w2::project` | 182.08 (1,848) | 185.45 (1,848) | +3.37 | regression (`__ldcs` + batched loads) |
| `mixer_decode::project` | 282.33 (2,112) | 287.82 (2,112) | +5.49 | cache effect |
| `low::project` (layers) | 177.04 (5,656) | 184.23 (5,656) | +7.19 | cache effect |

### Prefill wall: 487.29 ms -> 499.11 ms (+11.82 ms)

| Kernel family | Base ms (launches) | Opt ms (launches) | Delta ms |
|---|---:|---:|---:|
| `prompt_recurrent` | 87.02 (64) | 78.96 (64) | -8.06 |
| `grouped_fp4` (total) | 273.54 (112) | 269.41 (112) | -4.13 |
| - W2 (2,048 chunk) | 120.61 (28) | 109.43 (28) | -11.18 |
| - W1 (2,048 chunk) | 82.59 (28) | 90.09 (28) | +7.50 |
| - W2 (69 chunk) | 36.05 (28) | 35.93 (28) | -0.12 |
| - W1 (69 chunk) | 34.29 (28) | 33.96 (28) | -0.33 |
| `matvec` | 6.85 (1) | 6.62 (1) | -0.23 |
| `norm+write+q8` | 2.74 (53) | 2.75 (53) | +0.02 |
| `prompt_stream` | 38.49 (144) | 38.85 (144) | +0.36 |
| `other` | 135.72 (2,660) | 136.57 (2,660) | +0.85 |

## Summary of Wave 1 changes (`1bd0926`)

1. **`cuda/decode_heads.cuh`** — Replaced per-head scalar `mix_nvfp4` with `mix_nvfp4_tiled`, sharing NVFP4 V loads and `ue4m3_full` + `native_pair` dequantization across 8 query heads while preserving the exact 256-thread softmax reduction and serial FMA order (`n=1`: `SB=1, Ch=1, T=64`; `n=2..3`: `SB=2, Ch=1, T=64`; `n=4..6`: `SB=4, Ch=2, T=128`; `n>=7`: `SB=8, Ch=4, T=64`).
2. **`cuda/ops.cuh`, `cuda/engine.cu`** — Added `decode_stream_norm` / `launch_decode_stream_norm` fusing `write_stream` + `norm`/`norm_pair` + `quant_q8` (+ optional pre-MX `r->ff` for attention indexers); hoisted `bf(sigmoid(float(read[s])))` in `norm_row`; short-circuited `activation<Routed>` for `x <= 0`; added `__ldcs` to `expert_rows` and `sparse_w2::project` (with zero-8-group skip and batched `wb[8]` loads); enabled `prefill_trial` variant 9 when `gb10_kernels` is set.
3. **`cuda/batched_bf16.cuh`** — Added `__ldcs`, hoisted `BF -> float` conversion outside the batch loop, and adjusted loop unrolling.
4. **`cuda/head_projection.cuh`** — Added `__ldcs` to weight reads in `head_projection::score`.
5. **`cuda/test_fusion.cu`** — Added a 144-case bitwise verification test for `decode_stream_norm`.

## Identified Wave 2 follow-ups

- Revert `__ldcs` + batched `wb[8]` loads in `sparse_w2::project` (+3.37 ms regression on skewed expert reuse) and `__ldcs` in `head_projection::score` (+1.12 ms regression on reused vocab rows).
- Keep `grouped_fp4` W1 at L2-friendly `grid=(4, tiles, 16)` while keeping variant 9's `Linear=true, Vector=true` W2 win (-11.18 ms on the 2,048-token chunk).
- Widen `decode_stream_norm` from 256 to 1024 threads (microbenchmarked bitwise-exact at ~30% faster: 8.98-9.25 us/layer -> 6.10-6.57 us/layer).
- Investigate `dsa::score_nvfp4` launching `grid=(8192, 1)` on 2,117-token prompts (`12.69 ms`, 648 launches).
- Tile `decode_heads::score_nvfp4` (`28.22 ms`) across heads to reuse NVFP4 K loads, and apply `ue4m3_full` + `native_pair` to sparse NVFP4 prefill attention (`prefill_qk`, `prefill_pv`).
