# Nosia Nano GB10 decode benchmarks, December 19, 2026

Measured on one NVIDIA DGX Spark GB10 (`sm_121a`, compute capability 12.1, driver 580.196.07, CUDA 13.0, nvcc 13.0.88, Rust 1.98.1) with the NemoChonk Nano 95B-A7B checkpoint revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`. All results below are single-client CLI measurements over synthetic prompts. The fifth run used `NANO_KV_CACHE=nvfp4` for every profile, fixed MTP draft depth 3, 128 greedy tokens, one warmup and three measured repetitions per workload in two reversed-order passes.

## Fixed MTP 3 best-settings graphs

![GB10 fixed MTP 3 decode throughput on NVFP4](decode.png)

![GB10 fixed MTP 3 first-token latency on NVFP4](prefill.png)

Both graphs are generated from `decode.csv` for the fixed MTP 3 comparison
where `sparse-w2` is the best measured decode setting. SVG files are
[decode.svg](decode.svg) and [prefill.svg](prefill.svg). Regenerate them with
`python3 tools/plot_decode.py --csv tools/benchmarks/gb10-decode-2026-12-19/decode.csv --png`;
the script writes SVG with the standard library and optional PNG with Pillow.

## Best measured configuration: NVFP4 with sparse W2

The best decode profile in the fifth run is the fixed MTP 3, NVFP4-cache `sparse-w2` profile. Every decode benchmark in this record uses `NANO_KV_CACHE=nvfp4`; it retains the 3.478x smaller cache of NVFP4 versus E4M3. Source `best-settings.sh` before starting the engine to apply the measured settings. The script clears inherited `NANO_*` switches that were not part of the tested profile and leaves MTP at its default depth 3 (`Mode::Mtp` and `Mode::Mtp3` both map to depth 3).

| Workload | Profile | Pass 1 tok/s | Pass 2 tok/s | Median tok/s | Change vs fast | Saved ms | First token ms | Drafts accepted / proposed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tide | fast | 65.61 | 65.95 | 65.80 | +0.00% | +0.0 | 831.2 | 70 / 167 |
| tide | prior-sparse | 69.19 | 68.65 | 68.90 | +4.71% | +52.1 | 866.3 | 70 / 167 |
| tide | sparse-w2 | 70.06 | 70.24 | 70.18 | +6.64% | +97.7 | 853.4 | 70 / 167 |
| code | fast | 72.31 | 72.57 | 72.44 | +0.00% | +0.0 | 117.5 | 71 / 166 |
| code | prior-sparse | 76.08 | 75.61 | 76.00 | +4.92% | +82.4 | 117.8 | 71 / 166 |
| code | sparse-w2 | 77.52 | 77.43 | 77.47 | +6.95% | +113.5 | 117.9 | 71 / 166 |
| prose | fast | 64.27 | 64.27 | 64.27 | +0.00% | +0.0 | 117.4 | 64 / 189 |
| prose | prior-sparse | 67.91 | 67.48 | 67.67 | +5.30% | +99.3 | 118.3 | 64 / 189 |
| prose | sparse-w2 | 69.52 | 69.35 | 69.50 | +8.14% | +147.7 | 118.4 | 64 / 189 |

The suggested 5% screen against `fast` is met in all six workload and pass comparisons. The repeatability floor is fast +0.00%, prior-sparse +4.10%, sparse-w2 +6.52%. Greedy token IDs and draft counts matched within each workload. The revision also improved on the original sparse W2 from the fourth run: +1.85% tide, +1.94% code, +2.70% prose, with a repeatability floor of +1.26% against prior-sparse.

### Max-prefill suggestion on NVFP4

If first-token latency matters more than decode throughput, use the same NVFP4 fast profile with `NANO_GB10_SPARSE_W2` unset. In the fifth run it reduced first-token time by 22.2 ms on tide, 0.4 ms on code and 1.0 ms on prose while lowering decode by 6.64% to 8.14%. The prefill tradeoff is reported separately rather than hidden in the decode gain.

```sh
source tools/benchmarks/gb10-decode-2026-12-19/best-settings.sh
unset NANO_GB10_SPARSE_W2   # max-prefill suggestion on NVFP4
```

The current live HTTP service benchmark in `../nvfp4-gb10-2026-12-19/README.md` measures the same two NVFP4 choices on the paged 1,048,576-position build across 2K-64K frontiers: best decode (sparse W2 on) reached 4,850.5 prefill and 103.61 decode tok/s, while the max-prefill suggestion (sparse W2 off) reached 4,949.6 prefill and 96.48 decode tok/s. That service record supersedes the old cache-mode graph and is the end-to-end reference for this branch.

## Benchmark history on GB10

All five Spark runs are summarized here and in `tools/SPARK.md`; evidence files for runs 2-5 are retained in `evidence/`. Run numbers follow the runbook order.

### Run 1: PDL opt-in (December 19)

Commit `50112e3`, one 2,117-token tide-log prompt, 128 greedy tokens, six samples per cell from two processes. Source: `tools/SPARK.md` section "December 19, 2026 results".

| Decode mode | PDL off tok/s | PDL on tok/s | Change | Process pairs |
|---|---:|---:|---:|---|
| Target only | 49.72 | 50.09 | +0.76% | 49.70 to 50.05; 49.84 to 50.13 |
| Adaptive MTP | 68.11 | 68.22 | +0.16% | 68.11 to 68.22; 68.12 to 68.23 |

Neither gain reached the 3% qualification criterion. PDL remains opt-in and off by default (`NANO_PDL=0`).

### Run 2: stock, native, projections, fast and reuse (commit 00a1611)

E4M3 cache, adaptive MTP, 16 requests per process (4 cases x 1 warmup + 3 measured), 10 processes alternating forward and reverse profile order. Source: `evidence/run2-decode-report.md`.

| Case | Profile | Pass 1 | Pass 2 | Change vs stock | Saved ms | First token ms | Drafts accepted / proposed |
|---|---|---:|---:|---:|---:|---:|---:|
| target | stock | 49.23 | 49.79 | +0.00% | +0.0 | 496.7 | 0 / 0 |
| target | native | 49.89 | 49.99 | +0.80% | +19.4 | 498.6 | 0 / 0 |
| target | projections | 50.88 | 50.99 | +2.85% | +73.4 | 495.2 | 0 / 0 |
| target | fast | 52.79 | 52.63 | +6.45% | +168.5 | 484.2 | 0 / 0 |
| target | reuse | 52.74 | 52.73 | +6.52% | +168.5 | 485.7 | 0 / 0 |
| tide | stock | 67.64 | 67.99 | +0.00% | +0.0 | 500.9 | 64 / 100 |
| tide | native | 69.97 | 69.84 | +2.91% | +54.5 | 500.9 | 64 / 100 |
| tide | projections | 69.53 | 69.38 | +2.34% | +46.0 | 498.7 | 64 / 100 |
| tide | fast | 74.07 | 73.57 | +8.77% | +165.2 | 486.8 | 64 / 100 |
| tide | reuse | 73.31 | 73.19 | +7.85% | +151.9 | 486.4 | 64 / 100 |
| code | stock | 70.87 | 71.43 | +0.00% | +0.0 | 94.2 | 62 / 97 |
| code | native | 73.33 | 73.40 | +3.08% | +53.3 | 94.6 | 62 / 97 |
| code | projections | 73.23 | 73.14 | +2.83% | +49.1 | 93.9 | 62 / 97 |
| code | fast | 77.01 | 76.57 | +7.89% | +131.8 | 92.8 | 62 / 97 |
| code | reuse | 76.38 | 76.31 | +7.27% | +122.4 | 92.7 | 62 / 97 |
| prose | stock | 70.08 | 70.70 | +0.00% | +0.0 | 94.8 | 63 / 105 |
| prose | native | 73.09 | 73.10 | +3.57% | +63.1 | 94.3 | 63 / 105 |
| prose | projections | 72.81 | 72.62 | +2.93% | +51.4 | 94.5 | 63 / 105 |
| prose | fast | 76.54 | 76.39 | +8.36% | +141.1 | 92.4 | 63 / 105 |
| prose | reuse | 75.87 | 75.96 | +7.60% | +130.0 | 92.2 | 63 / 105 |

Repeatability floors: stock +0.00%, native +2.72%, projections +2.05%, fast +7.19%, reuse +6.83%. Only `fast` cleared 5% in every comparison. `reuse` was slower than `fast` on all three MTP workloads (-0.85% tide, -0.57% code, -0.70% prose); keep `NANO_GB10_EXPERT_REUSE` unset.

### Run 3: paired-row expert kernel (commit fc430ad)

E4M3 cache, fixed MTP 3, 4 processes (fast, rows, rows, fast), 12 requests per process (3 workloads x 1 warmup + 3 measured). Source: `evidence/run3-decode-report.md`.

| Workload | Fast pass 1 / 2 | Rows pass 1 / 2 | Change | Saved ms | First token ms |
|---|---:|---:|---:|---:|---:|
| tide | 64.27 / 64.61 | 64.63 / 64.84 | +0.42% | +8.8 | 816.6 to 813.6 |
| code | 78.30 / 78.62 | 78.71 / 78.76 | +0.24% | +3.5 | 116.8 to 116.9 |
| prose | 63.99 / 64.07 | 64.05 / 64.09 | +0.11% | +0.9 | 118.2 to 117.6 |

Repeatability floor: rows +0.02%. The paired-row kernel is bitwise correct but did not clear the 5% screen end to end; keep `NANO_GB10_EXPERT_ROWS` unset. The Systems trace showed 761.02 ms of expert kernels on fast versus 764.44 ms on rows over equal launch counts.

### Run 4: NVFP4 decoder fix and initial sparse W2 (commit 01d7eb6)

Previous engine commit `fc430ad`; both current profiles use NVFP4 cache, fixed MTP 3, 6 processes, 12 requests per process. Source: `evidence/run4-decode-report.md`, `evidence/run4-w2-only.md`.

| Workload | Profile | Pass 1 | Pass 2 | Change vs previous | Saved ms | First token ms |
|---|---|---:|---:|---:|---:|---:|
| tide | previous | 45.78 | 45.91 | +0.00% | +0.0 | 1227.9 |
| tide | fast | 65.76 | 65.73 | +43.25% | +1237.1 | 828.1 |
| tide | sparse-w2 | 68.65 | 68.80 | +49.62% | +1282.9 | 865.6 |
| code | previous | 70.38 | 70.66 | +0.00% | +0.0 | 118.8 |
| code | fast | 72.24 | 72.72 | +2.83% | +50.0 | 117.9 |
| code | sparse-w2 | 75.77 | 75.61 | +7.16% | +120.9 | 118.1 |
| prose | previous | 61.96 | 62.63 | +0.00% | +0.0 | 118.4 |
| prose | fast | 64.24 | 64.19 | +3.12% | +62.9 | 117.3 |
| prose | sparse-w2 | 67.54 | 67.38 | +8.40% | +157.6 | 118.5 |

Repeatability floors: previous +0.00%, fast +2.48%, sparse-w2 +7.00%. Sparse W2 gained +4.45% tide, +4.21% code, +5.13% prose over fast, floor +3.98%, so it remained on hold in this run; the fifth run then revised its scale and activation loads.

### Run 5: revised sparse W2 (commit 80e30e4b)

See the best-measured-configuration table above and `evidence/run5-decode-report.md`, `evidence/run5-vs-prior-sparse.md`. This run clears the decode screen and provides the supported settings.

## Memory budgets

`evidence/run5-budgets.json`:

| Quantity | Value |
|---|---:|
| Context positions | 270,336 |
| Sessions | 2 |
| Snapshots per session | 6 |
| NVFP4 cache per session | 895,352,832 bytes |
| `session_bytes` | 802,191,360 |
| `cache_bytes` | 1,790,705,664 |
| `fixed_bytes` | 70,571,623,040 |
| `margin_bytes` | 4,294,967,296 |
| `required_bytes` | 77,459,487,360 |

All three fifth-run profiles matched exactly. Timing uses one session. The 1M paged-context build uses 1,048,576 positions per session with 2 sessions; its budget is covered in `BENCHMARK.md` section 8.0.

## CUDA correctness and profiler evidence

All checks in the fifth run passed; the raw test lines are in `evidence/run5-correctness/`:

- graph: one PDL programmatic edge on compute capability 12; execution and ordinary edges OK.
- int4: CPU decode, FP64 dots, BF16, guards, CUDA graph and bitwise batches 1..8 OK; synthetic Q4/Q8 relative RMSE 0.07977 and 0.00868.
- mixer: 13 batch layouts, one layer; exact QKV, gate, dt, beta, history and snapshots.
- nvfp4: 36-byte layout, 256 scales, 16 E2M1 codes, random rows exact.
- prompt: residuals, normalization, shortcuts, NVFP4 bytes and synthetic IDs exact; in-place W2 BF16 and MXFP4 prefill bitwise equal; NVFP4 scales and cuBLASLt OK.
- decode-heads: two widths, three lengths, ten modes exact; scores and outputs exact; NVFP4 device positions, lanes, ragged batches and graphs exact.
- experts: sparse W2 bitwise equal for rows 1..8 at 0, 1, 25, 50 and 100 percent density; native and two-output expert warps bitwise equal for rows 1..8 and MTP draft; expert reuse bitwise equal for disjoint, partial and reversed routes for rows 2..8.
- `python3 tools/spark_decode.py --self-test` passed.

Profiler and counter results:

- Nsight Systems traces completed for fast, prior-sparse and sparse-w2; `nsys.log` contains only the expected warning that CPU context switch tracing is unsupported and disabled.
- Four-row verifier W2 kernel time from `evidence/run5-kernels.md`: 209.97 us per launch on fast, 163.80 us on prior-sparse, 140.31 us on sparse-w2 (1,540 launches each).
- Nsight Compute L1TEX global load sectors from `evidence/run5-w2-counters.md`: 964,239,360 fast, 118,156,992 prior-sparse (-87.75%), 25,259,712 sparse-w2 (-97.38%).
- Non-root Nsight Compute collection failed because `RmProfilingAdminOnly` was 1; root retry succeeded and produced the sector report above. DRAM bytes are not available on this GB10 metric query and are not claimed.
- Active decode telemetry: 330 samples, 159 at or above 90% utilization, 2,171 to 2,190 MHz with median 2,190 MHz, peak temperature 64 C, peak power 68.09 W.

## Reproducing the results

The historical commit identifiers in retained evidence and metadata match
this repository history; the recorded source trees and engine SHA-256 values
are unchanged. The runbook in `tools/SPARK.md` contains the exact build, test, profile, profiler and counter commands for all five runs. The short path is:

```sh
export MODEL_DIR=/absolute/path/to/checkpoint
# Build both engines from the recorded commits and compile the CUDA test binaries.
bash tools/check-spark.sh --sparse-w2
# Optional counter retry with GPU counter access:
python3 tools/spark_decode.py --w2-counters --model "$MODEL_DIR" --output receipts/spark-TIMESTAMP/counters-retry
```

Rendering and validation of the historical files are offline:

```sh
python3 tools/spark_decode.py --self-test
python3 tools/spark_pdl.py --self-test
python3 tools/bench_sweep.py --self-test
python3 tools/plot_bench.py --self-test
python3 tools/plot_decode.py --self-test
# Optional bar-chart rendering from the fixed-MTP-3 CSV:
python3 tools/plot_decode.py --csv tools/benchmarks/gb10-decode-2026-12-19/decode.csv --png
```
