# Spark decode comparison

Greedy IDs and draft counts matched within each workload. All profiles used fixed `mtp3`. Changes and savings compare with **fast**.

Each pass shows median decode tok/s after warmup. Savings use the median time for all 128 tokens including prefill. Positive values are faster.

| Case | Profile | Pass 1 | Pass 2 | Change | Saved ms | First token ms | Drafts accepted / proposed |
|---|---|---:|---:|---:|---:|---:|---:|
| tide | fast | 65.76 | 65.73 | +0.00% | +0.0 | 828.1 | 70 / 167 |
| tide | sparse-w2 | 68.65 | 68.80 | +4.45% | +45.7 | 865.6 | 70 / 167 |
| code | fast | 72.24 | 72.72 | +0.00% | +0.0 | 117.9 | 71 / 166 |
| code | sparse-w2 | 75.77 | 75.61 | +4.21% | +70.9 | 118.1 | 71 / 166 |
| prose | fast | 64.24 | 64.19 | +0.00% | +0.0 | 117.3 | 64 / 189 |
| prose | sparse-w2 | 67.54 | 67.38 | +5.13% | +94.7 | 118.5 | 64 / 189 |

## Repeatability

Smallest median decode change across the three MTP workloads and both passes. The 5% screen is a suggested threshold for further testing.

- fast +0.00%
- sparse-w2 +3.98%

No candidate cleared 5% in every comparison.

## Settings

All inherited `NANO_*` settings were cleared. PDL stayed off.

- fast `NANO_NATIVE_EXPERT=1` `NANO_GB10_PROJECTIONS=1` `NANO_GB10_KERNELS=1` `NANO_SHARED_INT4=1` `NANO_GB10_PIPELINE=1` `NANO_GB10_FUSION=1` `NANO_GB10_DECODE_ATTENTION=1` `NANO_FUSED_PREFILL=1` `NANO_KV_CACHE=nvfp4`
- sparse-w2 `NANO_NATIVE_EXPERT=1` `NANO_GB10_PROJECTIONS=1` `NANO_GB10_KERNELS=1` `NANO_SHARED_INT4=1` `NANO_GB10_PIPELINE=1` `NANO_GB10_FUSION=1` `NANO_GB10_DECODE_ATTENTION=1` `NANO_FUSED_PREFILL=1` `NANO_KV_CACHE=nvfp4` `NANO_GB10_SPARSE_W2=1`
