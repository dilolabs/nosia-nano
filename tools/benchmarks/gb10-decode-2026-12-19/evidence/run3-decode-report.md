# Spark decode comparison

Greedy IDs and draft counts matched within each workload. Both profiles used fixed `mtp3`. Changes and savings compare with **fast**.

Each pass shows median decode tok/s after warmup. Savings use the median time for all 128 tokens including prefill. Positive values are faster.

| Case | Profile | Pass 1 | Pass 2 | Change | Saved ms | First token ms | Drafts accepted / proposed |
|---|---|---:|---:|---:|---:|---:|---:|
| tide | fast | 64.27 | 64.61 | +0.00% | +0.0 | 816.6 | 67 / 178 |
| tide | rows | 64.63 | 64.84 | +0.42% | +8.8 | 813.6 | 67 / 178 |
| code | fast | 78.30 | 78.62 | +0.00% | +0.0 | 116.8 | 75 / 153 |
| code | rows | 78.71 | 78.76 | +0.24% | +3.5 | 116.9 | 75 / 153 |
| prose | fast | 63.99 | 64.07 | +0.00% | +0.0 | 118.2 | 63 / 189 |
| prose | rows | 64.05 | 64.09 | +0.11% | +0.9 | 117.6 | 63 / 189 |

## Repeatability

Smallest median decode change across the three MTP workloads and both passes. The 5% screen is a suggested threshold for further testing.

- fast +0.00%
- rows +0.02%

No candidate cleared 5% in every comparison.

## Settings

All inherited `NANO_*` settings were cleared. PDL stayed off.

- fast `NANO_NATIVE_EXPERT=1` `NANO_GB10_PROJECTIONS=1` `NANO_GB10_KERNELS=1` `NANO_SHARED_INT4=1` `NANO_GB10_PIPELINE=1` `NANO_GB10_FUSION=1` `NANO_GB10_DECODE_ATTENTION=1` `NANO_FUSED_PREFILL=1`
- rows `NANO_NATIVE_EXPERT=1` `NANO_GB10_PROJECTIONS=1` `NANO_GB10_KERNELS=1` `NANO_SHARED_INT4=1` `NANO_GB10_PIPELINE=1` `NANO_GB10_FUSION=1` `NANO_GB10_DECODE_ATTENTION=1` `NANO_FUSED_PREFILL=1` `NANO_GB10_EXPERT_ROWS=1`

Engine SHA-256 `95ab7320789d8dee903949e317ba5d7a8f43e3332709b373d689de565f292335`
