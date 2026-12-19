# Spark decode comparison

Greedy IDs and draft counts matched within each workload. The target and MTP tide outputs also matched.

Each pass shows median decode tok/s after warmup. Savings use the median time for all 128 tokens including prefill. Positive values are faster.

| Case | Profile | Pass 1 | Pass 2 | Change | Saved ms | First token ms | Drafts accepted / proposed |
|---|---|---:|---:|---:|---:|---:|---:|
| target | stock | 49.23 | 49.79 | +0.00% | +0.0 | 496.7 | 0 / 0 |
| target | native | 49.89 | 49.99 | +0.80% | +19.4 | 498.6 | 0 / 0 |
| target | projections | 50.88 | 50.99 | +2.85% | +73.4 | 495.2 | 0 / 0 |
| target | fast | 52.79 | 52.63 | +6.45% | +168.5 | 484.2 | 0 / 0 |
| target | reuse | 52.74 | 52.73 | +6.52% | +168.5 | 485.7 | 0 / 0 |
| target | reuse vs fast | | | +0.07% | +0.0 | | |
| tide | stock | 67.64 | 67.99 | +0.00% | +0.0 | 500.9 | 64 / 100 |
| tide | native | 69.97 | 69.84 | +2.91% | +54.5 | 500.9 | 64 / 100 |
| tide | projections | 69.53 | 69.38 | +2.34% | +46.0 | 498.7 | 64 / 100 |
| tide | fast | 74.07 | 73.57 | +8.77% | +165.2 | 486.8 | 64 / 100 |
| tide | reuse | 73.31 | 73.19 | +7.85% | +151.9 | 486.4 | 64 / 100 |
| tide | reuse vs fast | | | -0.85% | -13.3 | | |
| code | stock | 70.87 | 71.43 | +0.00% | +0.0 | 94.2 | 62 / 97 |
| code | native | 73.33 | 73.40 | +3.08% | +53.3 | 94.6 | 62 / 97 |
| code | projections | 73.23 | 73.14 | +2.83% | +49.1 | 93.9 | 62 / 97 |
| code | fast | 77.01 | 76.57 | +7.89% | +131.8 | 92.8 | 62 / 97 |
| code | reuse | 76.38 | 76.31 | +7.27% | +122.4 | 92.7 | 62 / 97 |
| code | reuse vs fast | | | -0.57% | -9.4 | | |
| prose | stock | 70.08 | 70.70 | +0.00% | +0.0 | 94.8 | 63 / 105 |
| prose | native | 73.09 | 73.10 | +3.57% | +63.1 | 94.3 | 63 / 105 |
| prose | projections | 72.81 | 72.62 | +2.93% | +51.4 | 94.5 | 63 / 105 |
| prose | fast | 76.54 | 76.39 | +8.36% | +141.1 | 92.4 | 63 / 105 |
| prose | reuse | 75.87 | 75.96 | +7.60% | +130.0 | 92.2 | 63 / 105 |
| prose | reuse vs fast | | | -0.70% | -11.1 | | |

Changes and savings compare with stock unless labeled **reuse vs fast**.

## Repeatability

Smallest median decode change across the three MTP workloads and both passes. The 5% screen is a suggested threshold for further testing.

- stock +0.00%
- native +2.72%
- projections +2.05%
- fast +7.19%
- reuse +6.83%

**fast** cleared 5% in every comparison.

## Settings

All inherited `NANO_*` settings were cleared. PDL stayed off.

- stock (defaults)
- native `NANO_NATIVE_EXPERT=1`
- projections `NANO_GB10_PROJECTIONS=1`
- fast `NANO_NATIVE_EXPERT=1` `NANO_GB10_PROJECTIONS=1` `NANO_GB10_KERNELS=1` `NANO_SHARED_INT4=1` `NANO_GB10_PIPELINE=1` `NANO_GB10_FUSION=1` `NANO_GB10_DECODE_ATTENTION=1` `NANO_FUSED_PREFILL=1`
- reuse `NANO_NATIVE_EXPERT=1` `NANO_GB10_PROJECTIONS=1` `NANO_GB10_KERNELS=1` `NANO_SHARED_INT4=1` `NANO_GB10_PIPELINE=1` `NANO_GB10_FUSION=1` `NANO_GB10_DECODE_ATTENTION=1` `NANO_FUSED_PREFILL=1` `NANO_GB10_EXPERT_REUSE=1`

Engine SHA-256 `c01f4c9dff2141ff8c2e76380309e4cea2f67fa7cf907c3de53757846149751f`
