# Recommendation - Spark decode comparison 2026-12-19T18:33:24Z

## Recommendation

Enable the fast decode profile on the GB10 and leave the paired expert reuse kernel off.

Recommended settings:

    NANO_NATIVE_EXPERT=1
    NANO_GB10_PROJECTIONS=1
    NANO_GB10_KERNELS=1
    NANO_SHARED_INT4=1
    NANO_GB10_PIPELINE=1
    NANO_GB10_FUSION=1
    NANO_GB10_DECODE_ATTENTION=1
    NANO_FUSED_PREFILL=1

Keep NANO_GB10_EXPERT_REUSE unset (default 0), keep PDL off, and leave all other inherited NANO_* settings cleared. Keep the MTP draft depth at 3: Mode::Mtp3 and the default Mode::Mtp both report depth 3 (src/engine.rs:278-282), no profile in this comparison changes it, and depth 3 is the fastest draft configuration in operational use.

Why:

- The fast profile cleared the suggested 5% decode screen on every adaptive MTP workload (tide, code and prose) in both passes, with a smallest median gain of +7.19%. It also gained +6.45% on the target-only tide-log control.
- The reuse profile reached +6.83% floor, but it is slower than fast on all three MTP workloads (-0.85% tide, -0.57% code, -0.70% prose) and its target-only difference is only +0.07%, so the paired expert kernel does not earn its extra flag.
- native (+2.72% floor) and projections (+2.05% floor) are below the 5% screen individually; fast combines them with the GB10 kernels.

## Results summary

Cases are tide log, code and prose with adaptive MTP; target is the target-only tide log. Each pass is the median decode tok/s after warmup.

| Case | stock pass 1 / 2 | fast pass 1 / 2 | fast vs stock | reuse pass 1 / 2 | reuse vs stock | reuse vs fast |
|---|---:|---:|---:|---:|---:|---:|
| target | 49.23 / 49.79 | 52.79 / 52.63 | +6.45% | 52.74 / 52.73 | +6.52% | +0.07% |
| tide | 67.64 / 67.99 | 74.07 / 73.57 | +8.77% | 73.31 / 73.19 | +7.85% | -0.85% |
| code | 70.87 / 71.43 | 77.01 / 76.57 | +7.89% | 76.38 / 76.31 | +7.27% | -0.57% |
| prose | 70.08 / 70.70 | 76.54 / 76.39 | +8.36% | 75.87 / 75.96 | +7.60% | -0.70% |

Repeatability floor (smallest median change across the three MTP workloads and both passes): stock +0.00%, native +2.72%, projections +2.05%, fast +7.19%, reuse +6.83%. Only fast cleared 5% in every comparison. The full per-profile table, saved milliseconds, first-token times and draft acceptance counts are in decode/report.md.

## Verification, identity and profiling

All correctness and validation gates passed:

- test_graph: pass; 1 programmatic PDL graph edge on compute capability 12, execution and ordinary edges OK.
- test_low: pass; INT4 OK for CPU decode, FP64 dots, BF16, guards, CUDA graph and bitwise batches 1..8.
- test_mixer_decode: pass; 13 batch layouts, 1 layers, exact QKV, gate, dt, beta, history and snapshots.
- test_expert_decode: pass; bitwise equality for E2M1 pairs, activation and W2, disjoint/partial/reversed reuse routes equal for rows 2..8, and alternating native/reuse timings for shared experts 0, 1, 5 and 10.
- spark_decode.py --self-test passed; the comparison validated greedy IDs, draft counts, 128-token continuations, prompt lengths, target/MTP tide agreement and reuse logging.

Identity and host: source commit 00a16119293eb75d6be864890defae7e9e92a405; engine SHA-256 c01f4c9dff2141ff8c2e76380309e4cea2f67fa7cf907c3de53757846149751f; NVIDIA GB10, compute capability 12.1, driver 580.196.07; CUDA 13.0, nvcc V13.0.88; Nsight Systems 2025.3.2.

Telemetry: 651 gpu.csv samples, 362 at 90% or higher utilization; SM clocks 2177 to 2190 MHz and peak temperature 61 C.

Profiling outputs produced: nsys.log; trace/kernels.md with stock, fast and reuse adaptive MTP rankings; trace/stock, trace/fast and trace/reuse .nsys-rep and .sqlite files; experts.ncu-rep and ncu.log for both two-row expert kernels, 9 passes each, collected as root because RmProfilingAdminOnly is 1. Nsight Compute warned that GPU clocks were not fixed, so counter values may vary; this does not affect the timing comparison. No profiling step failed or left partial files.

## Limits

This is a single-client CLI comparison over synthetic prompts with 128 greedy tokens, one warmup and three measured requests per case per process, in two order-reversed passes. It does not qualify HTTP serving, concurrent sessions, long context, other tuning combinations or a full qualification gate; the 5% screen is a suggested threshold for further testing. PDL, model precision and KV cache precision were unchanged.
