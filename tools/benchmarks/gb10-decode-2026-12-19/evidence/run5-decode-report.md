# Spark decode comparison

Greedy IDs and draft counts matched within each workload. All profiles used fixed `mtp3`. Changes and savings compare with **fast**.

Each pass shows median decode tok/s after warmup. Savings use the median time for all 128 tokens including prefill. Positive values are faster.

| Case | Profile | Pass 1 | Pass 2 | Change | Saved ms | First token ms | Drafts accepted / proposed |
|---|---|---:|---:|---:|---:|---:|---:|
| tide | fast | 65.61 | 65.95 | +0.00% | +0.0 | 831.2 | 70 / 167 |
| tide | prior-sparse | 69.19 | 68.65 | +4.71% | +52.1 | 866.3 | 70 / 167 |
| tide | sparse-w2 | 70.06 | 70.24 | +6.64% | +97.7 | 853.4 | 70 / 167 |
| code | fast | 72.31 | 72.57 | +0.00% | +0.0 | 117.5 | 71 / 166 |
| code | prior-sparse | 76.08 | 75.61 | +4.92% | +82.4 | 117.8 | 71 / 166 |
| code | sparse-w2 | 77.52 | 77.43 | +6.95% | +113.5 | 117.9 | 71 / 166 |
| prose | fast | 64.27 | 64.27 | +0.00% | +0.0 | 117.4 | 64 / 189 |
| prose | prior-sparse | 67.91 | 67.48 | +5.30% | +99.3 | 118.3 | 64 / 189 |
| prose | sparse-w2 | 69.52 | 69.35 | +8.14% | +147.7 | 118.4 | 64 / 189 |

## Repeatability

Smallest median decode change across the three MTP workloads and both passes. The 5% screen is a suggested threshold for further testing.

- fast +0.00%
- prior-sparse +4.10%
- sparse-w2 +6.52%

**sparse-w2** cleared 5% in every comparison.

Revised sparse W2 vs fast: **PASS**. Full-request regressions: none.

## Settings

All inherited `NANO_*` settings were cleared. PDL stayed off.

- fast `NANO_NATIVE_EXPERT=1` `NANO_GB10_PROJECTIONS=1` `NANO_GB10_KERNELS=1` `NANO_SHARED_INT4=1` `NANO_GB10_PIPELINE=1` `NANO_GB10_FUSION=1` `NANO_GB10_DECODE_ATTENTION=1` `NANO_FUSED_PREFILL=1` `NANO_KV_CACHE=nvfp4`
- prior-sparse `NANO_NATIVE_EXPERT=1` `NANO_GB10_PROJECTIONS=1` `NANO_GB10_KERNELS=1` `NANO_SHARED_INT4=1` `NANO_GB10_PIPELINE=1` `NANO_GB10_FUSION=1` `NANO_GB10_DECODE_ATTENTION=1` `NANO_FUSED_PREFILL=1` `NANO_KV_CACHE=nvfp4` `NANO_GB10_SPARSE_W2=1`
- sparse-w2 `NANO_NATIVE_EXPERT=1` `NANO_GB10_PROJECTIONS=1` `NANO_GB10_KERNELS=1` `NANO_SHARED_INT4=1` `NANO_GB10_PIPELINE=1` `NANO_GB10_FUSION=1` `NANO_GB10_DECODE_ATTENTION=1` `NANO_FUSED_PREFILL=1` `NANO_KV_CACHE=nvfp4` `NANO_GB10_SPARSE_W2=1`

NVFP4 cache at 270,336 positions: 895,352,832 bytes per session. All two-session budgets matched (see `budgets.json`). Timing uses one session.

nosia-nano SHA-256 `d8e526a2336d458ed0f8a662ceccfafaa8773454d0a6e910ab3c38c621450d4a`

nosia-nano-previous SHA-256 `a47aeed5c3366b5a7ad9e5ae79eee69f59ae98685a679c845df71ab2026cfe6d`
