# Spark decode comparison

Greedy IDs and draft counts matched within each workload. All profiles used fixed `mtp3`. Changes and savings compare with **prior-sparse**.

Each pass shows median decode tok/s after warmup. Savings use the median time for all 128 tokens including prefill. Positive values are faster.

| Case | Profile | Pass 1 | Pass 2 | Change | Saved ms | First token ms | Drafts accepted / proposed |
|---|---|---:|---:|---:|---:|---:|---:|
| tide | prior-sparse | 69.19 | 68.65 | +0.00% | +0.0 | 866.3 | 70 / 167 |
| tide | sparse-w2 | 70.06 | 70.24 | +1.85% | +45.6 | 853.4 | 70 / 167 |
| code | prior-sparse | 76.08 | 75.61 | +0.00% | +0.0 | 117.8 | 71 / 166 |
| code | sparse-w2 | 77.52 | 77.43 | +1.94% | +31.1 | 117.9 | 71 / 166 |
| prose | prior-sparse | 67.91 | 67.48 | +0.00% | +0.0 | 118.3 | 64 / 189 |
| prose | sparse-w2 | 69.52 | 69.35 | +2.70% | +48.5 | 118.4 | 64 / 189 |

## Repeatability

Smallest median decode change across the three MTP workloads and both passes. The 5% screen is a suggested threshold for further testing.

- prior-sparse +0.00%
- sparse-w2 +1.26%

No candidate cleared 5% in every comparison.

## Settings

All inherited `NANO_*` settings were cleared. PDL stayed off.

- prior-sparse `NANO_NATIVE_EXPERT=1` `NANO_GB10_PROJECTIONS=1` `NANO_GB10_KERNELS=1` `NANO_SHARED_INT4=1` `NANO_GB10_PIPELINE=1` `NANO_GB10_FUSION=1` `NANO_GB10_DECODE_ATTENTION=1` `NANO_FUSED_PREFILL=1` `NANO_KV_CACHE=nvfp4` `NANO_GB10_SPARSE_W2=1`
- sparse-w2 `NANO_NATIVE_EXPERT=1` `NANO_GB10_PROJECTIONS=1` `NANO_GB10_KERNELS=1` `NANO_SHARED_INT4=1` `NANO_GB10_PIPELINE=1` `NANO_GB10_FUSION=1` `NANO_GB10_DECODE_ATTENTION=1` `NANO_FUSED_PREFILL=1` `NANO_KV_CACHE=nvfp4` `NANO_GB10_SPARSE_W2=1`
