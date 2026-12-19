# Spark decode comparison

Greedy IDs and draft counts matched within each workload. All profiles used fixed `mtp3`. Changes and savings compare with **previous**.

Each pass shows median decode tok/s after warmup. Savings use the median time for all 128 tokens including prefill. Positive values are faster.

| Case | Profile | Pass 1 | Pass 2 | Change | Saved ms | First token ms | Drafts accepted / proposed |
|---|---|---:|---:|---:|---:|---:|---:|
| tide | previous | 45.78 | 45.91 | +0.00% | +0.0 | 1227.9 | 70 / 167 |
| tide | fast | 65.76 | 65.73 | +43.25% | +1237.1 | 828.1 | 70 / 167 |
| tide | sparse-w2 | 68.65 | 68.80 | +49.62% | +1282.9 | 865.6 | 70 / 167 |
| code | previous | 70.38 | 70.66 | +0.00% | +0.0 | 118.8 | 71 / 166 |
| code | fast | 72.24 | 72.72 | +2.83% | +50.0 | 117.9 | 71 / 166 |
| code | sparse-w2 | 75.77 | 75.61 | +7.16% | +120.9 | 118.1 | 71 / 166 |
| prose | previous | 61.96 | 62.63 | +0.00% | +0.0 | 118.4 | 64 / 189 |
| prose | fast | 64.24 | 64.19 | +3.12% | +62.9 | 117.3 | 64 / 189 |
| prose | sparse-w2 | 67.54 | 67.38 | +8.40% | +157.6 | 118.5 | 64 / 189 |

## Repeatability

Smallest median decode change across the three MTP workloads and both passes. The 5% screen is a suggested threshold for further testing.

- previous +0.00%
- fast +2.48%
- sparse-w2 +7.00%

**sparse-w2** cleared 5% in every comparison.

## Settings

All inherited `NANO_*` settings were cleared. PDL stayed off.

- previous `NANO_NATIVE_EXPERT=1` `NANO_GB10_PROJECTIONS=1` `NANO_GB10_KERNELS=1` `NANO_SHARED_INT4=1` `NANO_GB10_PIPELINE=1` `NANO_GB10_FUSION=1` `NANO_GB10_DECODE_ATTENTION=1` `NANO_FUSED_PREFILL=1` `NANO_KV_CACHE=nvfp4`
- fast `NANO_NATIVE_EXPERT=1` `NANO_GB10_PROJECTIONS=1` `NANO_GB10_KERNELS=1` `NANO_SHARED_INT4=1` `NANO_GB10_PIPELINE=1` `NANO_GB10_FUSION=1` `NANO_GB10_DECODE_ATTENTION=1` `NANO_FUSED_PREFILL=1` `NANO_KV_CACHE=nvfp4`
- sparse-w2 `NANO_NATIVE_EXPERT=1` `NANO_GB10_PROJECTIONS=1` `NANO_GB10_KERNELS=1` `NANO_SHARED_INT4=1` `NANO_GB10_PIPELINE=1` `NANO_GB10_FUSION=1` `NANO_GB10_DECODE_ATTENTION=1` `NANO_FUSED_PREFILL=1` `NANO_KV_CACHE=nvfp4` `NANO_GB10_SPARSE_W2=1`

NVFP4 cache at 270,336 positions: 895,352,832 bytes per session. Both two-session budgets matched (see `budgets.json`). Timing uses one session.

nosia-nano SHA-256 `fa413dba5003df9416933f5d6520fd5d980b0e5be8012101210369fd1c4ab2ad`

nosia-nano-previous SHA-256 `a6d636ad335217a9cf4459fbdfe16fd52d817c8beefe387e053e39015b4ef6ce`
