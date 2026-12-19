# DGX Spark GB10 decode experiments

## Fifth Spark run

Run on the idle GB10 with Python 3.10+, Rust, CUDA 13 and cuBLAS 13. Use a
fresh checkout and the existing checkpoint. Set `MODEL_DIR` to its absolute
path. Put `nsys` and `ncu` on PATH if installed. Build both revisions on the
same Spark with the same compiler and default 270,336-position profile.

```bash
set -euo pipefail
export MODEL_DIR=/absolute/path/to/NemoChonk-Nano
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
git clone --branch feature/pdl-edge-rewrite-optimize <repository-url> nosia-spark-w2
cd nosia-spark-w2
git rev-parse HEAD
git worktree add --detach ../nosia-spark-previous 01d7eb6a5acbb996cb41a132f2585a3acf3e490d
mkdir -p target/spark
export CARGO_TARGET_DIR="$PWD/target"
cargo build --locked --release --manifest-path ../nosia-spark-previous/Cargo.toml --target-dir target/previous
cp target/previous/release/nosia-nano target/spark/nosia-nano-previous
cargo build --locked --release
cp target/release/nosia-nano target/spark/
for test in test_graph test_low test_mixer_decode test_expert_decode test_nvfp4 test_prompt test_decode_heads; do
  "$CUDA_HOME/bin/nvcc" -gencode=arch=compute_121a,code=sm_121a \
    -O3 -std=c++17 --default-stream=per-thread "cuda/$test.cu" \
    -lcublas -lcublasLt -o "target/spark/$test"
done
python3 tools/spark_decode.py --self-test
bash tools/check-spark.sh --sparse-w2
```

Return the full new `receipts/spark-*/` directory, including logs on failure.
Stop on a failed CUDA check, budget mismatch or changed greedy IDs or draft
counts. All three profiles explicitly set `NANO_KV_CACHE=nvfp4` after clearing
inherited switches. Each process runs fixed `mtp3` on tide, code and prose
once for warmup and three times for timing. Tide crosses the 2,048-token
attention window. This does not establish full-capacity performance.

| Execution order | Binary | Change |
|---|---|---|
| 1, 6 — fast | `nosia-nano` | NVFP4 with native W2 |
| 2, 5 — prior-sparse | `nosia-nano-previous` | Original sparse W2 from `01d7eb6` |
| 3, 4 — sparse-w2 | `nosia-nano` | Revised sparse W2 |

Both sparse profiles set `NANO_GB10_SPARSE_W2=1`. Read `decode/report.md`
for the comparison with fast and `decode/vs-prior-sparse.md` to isolate the
revision. Report first-token and full-request times as well as decode tok/s.
The screen passes if revised sparse W2 gains at least 5% against fast in
all six workload/pass comparisons and no workload's median full-request
time increases. Report any prefill slowdown separately. Keep sparse W2,
paired rows and reuse off in the service pending review.

### What to measure

The [decode kernel](../cuda/ops.cuh) stages the 8 KiB of scales for 64
outputs once per block. Each warp reads eight activations in two aligned
loads and still skips weight reads for exact zeros. The scale layout,
in-place weights, dot order and context budget are unchanged.

In the local `sm_121a` cross-build, the two halves of the loop together
use four 128-bit activation loads instead of 16 scalar loads. Global scale
reads move outside the loop. Register use fell from 40 to 38 per thread,
and shared memory rose from 5,376 to 13,696 bytes per block. The extra
barrier and shared memory could offset the savings.

For the same 28 launches, the predicted L1TEX total is about 25.3 million
sectors, down from 118.2 million. This assumes unchanged weight and route
reads. Per block, scale requests drop from 4,096 to 256 sectors and
activation requests from 4,096 to 1,024 across 480 blocks per launch.
Use the counters to check this estimate. Only clean timings establish speed.

[Prefill](../cuda/prefill.cuh) now assembles four row pairs at a time
with register byte permutations before exchanging complete words in
shared memory. The compiled BF16 W2 kernel went from 32 shared loads to
four 64-bit shared loads per stripe. Check both prefill formats for exact
outputs and compare the grouped W2 time in `trace/kernels.md`.

### Compact context and weight storage

The [cache layout](../cuda/kv.cuh) uses nine layers of 288 bytes of K/V
and 80 bytes of DSA keys, totaling 3,312 bytes per token per session.
The [engine budget](../cuda/engine.cu) and [Rust accounting](../src/engine.rs)
agree. These figures cover the context cache alone.

| Positions | NVFP4 bytes per session | GiB |
|---:|---:|---:|
| 270,336 | 895,352,832 | 0.834 |
| 524,288 | 1,736,441,856 | 1.617 |
| 1,048,576 | 3,472,883,712 | 3.234 |

`decode/budgets.json` compares all three profiles using the engine's
two-session budget command. It must report identical totals and exactly
3,312 bytes per position per session. The timed batch uses one session.
The budget estimates allocations. It does not measure peak physical memory.

The discarded design duplicated 28 × 512 × 768 × 4,096 W2 values and
their scales at 17 bytes per 32 weights, adding 22.3125 GiB. The revised
[W2 packer](../cuda/ops.cuh) transposes each 64 × 128 tile in place at
load. Scales stay in the original order. Each nonzero input selects a
32-byte sector for 64 outputs. The warp skips that read for exact zeros
and preserves the native reduction order. All target widths use this
layout. The draft keeps its original layout. [BF16 and MXFP4 prefill](../cuda/prefill.cuh)
reconstruct the original fragments in shared memory, which may cost time.

On the GPU, the NVFP4 cache decoder now constructs normal UE4M3 scales
from exponent and mantissa bits and uses a register byte lookup for E2M1.
`test_nvfp4` covers all 256 scale bytes × 16 codes plus a mixed block.
`test_prompt` checks both W2 prefill paths and NVFP4 attention.
`test_decode_heads` checks compact attention against decoded cache values.
`test_expert_decode` compares W2 bitwise at five activation densities
for batches 1 through 8. The local ARM64 release and both changed CUDA
fixtures cross-compiled. GPU correctness and timings require the Spark.

### Profiler outputs

Inspect `trace/kernels.md` for NVFP4 attention and the four-row W2 time.
Compare equal launch counts. The [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)
run samples the first 28 verifier W2 launches per profile on the real
tide prompt. The fast filter skips three native draft launches. The CSV
reader checks the four-row grid and 28 distinct launch IDs. Check
`counters/report.md`, the raw CSVs and `ncu.log`. Replay and cache flushing
can affect counters. Only the clean runs determine throughput.

If counters were unavailable, run the following from the checkout with
counter access and `ncu` on PATH. Set `run` to the new receipt directory.

```bash
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3 tools/spark_decode.py --w2-counters --model "$MODEL_DIR" --output "$run/counters-retry"
```

### Fifth Spark run results

Receipt `receipts/spark-20261219T205121Z/` compared `80e30e4b` against the
prior `01d7eb6` engine on GB10 with driver 580.196.07. Greedy IDs and draft
counts matched, all profiles used fixed MTP 3 and NVFP4 cache, and all six
workload/pass comparisons cleared the 5% screen against fast with a
repeatability floor of +6.52% and no full-request regression.

| Workload | fast pass 1 / 2 | prior-sparse pass 1 / 2 | sparse-w2 pass 1 / 2 | sparse-w2 vs fast | First token sparse / fast ms |
|---|---:|---:|---:|---:|---:|
| Tide | 65.61 / 65.95 | 69.19 / 68.65 | 70.06 / 70.24 | +6.64% | 853.4 / 831.2 |
| Code | 72.31 / 72.57 | 76.08 / 75.61 | 77.52 / 77.43 | +6.95% | 117.9 / 117.5 |
| Prose | 64.27 / 64.27 | 67.91 / 67.48 | 69.52 / 69.35 | +8.14% | 118.4 / 117.4 |

The revision gained +1.85% tide, +1.94% code and +2.70% prose against
prior-sparse (floor +1.26%). The four-row verifier W2 kernel fell from
209.97 to 140.31 us per launch over 1,540 launches; L1TEX global load
sectors across 28 W2 launches fell from 964,239,360 on fast to 25,259,712
on sparse-w2 (-97.38%). All correctness binaries passed. Keep the best
decode profile (`best-settings.sh` in
`benchmarks/gb10-decode-2026-12-19/`); the max-prefill suggestion on NVFP4
is the same profile without `NANO_GB10_SPARSE_W2`. The complete table,
graphs, CSV, budgets and evidence are in
[the GB10 decode record](../tools/benchmarks/gb10-decode-2026-12-19/README.md).
The fifth-run figures were measured on the 270,336-position build; a
paged-context 1M build restores the larger service context and is not
separately benchmarked in that receipt.

## Fourth Spark run

Receipt `receipts/spark-20261219T200310Z/` compared `01d7eb6` against
`fc430ad` on GB10 with driver 580.196.07. Replaying all 72 responses
reproduced both reports with matching IDs, draft counts and fixed MTP 3.
Both current profiles budgeted 895,352,832 bytes per NVFP4 session at
270,336 positions and 77,459,487,360 bytes total for two sessions.

| Workload | NVFP4 fast vs previous | Sparse vs fast | First token change vs fast | Full request saved vs fast |
|---|---:|---:|---:|---:|
| Tide | +43.25% | +4.45% | +37.5 ms | 45.7 ms |
| Code | +2.83% | +4.21% | +0.2 ms | 70.9 ms |
| Prose | +3.12% | +5.13% | +1.2 ms | 94.7 ms |

Keep the NVFP4 decoder. The `mix_nvfp4` trace fell from 892.90 to
118.65 ms over 623 launches. Sparse W2 cleared 5% against the old engine
but its smallest gain against fast was 3.98%, so it remains opt-in.
Across 1,540 four-row verifier launches W2 fell from 211.29 to 163.37 µs
per launch. The 56 grouped BF16 W2 prefill launches rose from 203.48 to
215.64 ms. These summed kernel times do not explain all of the first-token
change.

Nsight Compute 2025.3.1 on this GB10 rejected `dram__bytes_read.sum`.
The two `counters-retry/*.csv` files contain 964,239,360 and 118,156,992
L1TEX global load sectors across 28 launches, a reduction of 87.75%.
The collector now requests only that supported metric. Sectors include
cache hits, so DRAM read volume remains unknown. The Spark required
counter access for this step.

## Third Spark run

Receipt `receipts/spark-20261219T192028Z/` used commit `fc430ad` on GB10,
driver 580.196.07. Replaying all 48 responses reproduced the prior report.
The three workloads matched greedy IDs, draft counts and fixed depth three.
The original comparison used the default E4M3 cache. Use the new NVFP4
baseline for the fourth run.

| Workload | Paired rows vs fast | Saved ms per request |
|---|---:|---:|
| Tide | +0.42% | 8.8 |
| Code | +0.24% | 3.5 |
| Prose | +0.11% | 0.9 |

The smallest gain was +0.02%. Keep `NANO_GB10_EXPERT_ROWS` unset.
The trace showed 761.02 ms of expert kernels for fast and 764.44 ms
for rows. Four-row verification accounted for 377.44 ms of W1 and
345.66 ms of W2 across 1,652 launches each on fast. W2 averaged 209.24 µs.
At 64.44 tok/s, a 5% gain over 127 decode intervals would require roughly
94 ms saved, or about 152 µs per W2 launch if all other time stayed constant
and W2 savings translated directly into wall time. This is a sizing estimate.

To repeat the paired-row experiment use `bash tools/check-spark.sh --expert-rows`.
The runner clears inherited `NANO_*` switches and uses one binary in
**fast → rows → rows → fast** order. Both profiles use explicit `mtp3`
on the same tide, code and prose prompts. The only change is
`NANO_GB10_EXPERT_ROWS=1`. PDL and cross-token expert reuse stay off.
Each process warms up all three prompts before three timed repetitions.
The comparison rejects changed greedy IDs, draft counts, mismatched modes,
invalid timing or drafts over three. The last round can be shorter.

Use the smaller gain across all six workload/pass comparisons as the
decision point. Keep **fast** if **rows** misses the suggested 5% screen
or makes complete requests slower. Leave the new switch unset to revert.
The Spark passed the CUDA correctness checks. To run the baseline manually
from a clean environment, use

```bash
NANO_MODE=mtp3 NANO_NATIVE_EXPERT=1 NANO_GB10_PROJECTIONS=1 NANO_GB10_KERNELS=1 \
NANO_SHARED_INT4=1 NANO_GB10_PIPELINE=1 NANO_GB10_FUSION=1 \
NANO_GB10_DECODE_ATTENTION=1 NANO_FUSED_PREFILL=1 \
target/spark/nosia-nano "$MODEL_DIR" generate 'Explain how tides work.' 256
```

### Evidence from the second run

The local `receipts/spark-20261219T183324Z/` run used GB10 driver
580.196.07. Replaying all 160 responses reproduced `decode/report.md`
and the fast kernel table from `trace/fast.sqlite`. All profiles matched
on greedy token IDs and draft totals within each case.

| Workload | Fast vs stock | Cross-token reuse vs fast |
|---|---:|---:|
| Tide, target only | +6.45% | +0.07% |
| Tide, speculative | +8.77% | −0.85% |
| Code | +7.89% | −0.57% |
| Prose | +8.36% | −0.70% |

The prior recommendation mentions depth three. The actual speculative
requests in `decode/requests.jsonl` used adaptive `fp4`. The fast tide
response counted one round each at depths four and five. Fixed `mtp3`
also changes prefill, so compare against the **fast** arm in the new run.

### What changed in CUDA

The fast trace attributed 297.01 ms to W1 and 276.08 ms to W2 across
1,885 launches each, together 33.7% of summed graph kernel time. Overlap
means this share cannot directly predict wall-clock gains.
[`expert_two_rows`](../cuda/ops.cuh) keeps the eight-row packed panel
and uses four warps per block. Each warp loads an activation vector once
for two neighboring output rows with independent weights, scales and
accumulators. Each output keeps the original FMA order, warp reduction,
BF16 rounding and activation. This works even with disjoint expert IDs.
The draft, verifier and batched decoder share the dispatch.

In the cross-built `sm_121a` engine, `cuobjdump -sass` shows six
128-bit activation loads for two W1 outputs per lane versus six for one.
W2 uses two such loads per pair per inner iteration versus two per
single output. W1 and W2 use 40 and 39 registers respectively with zero
stack, local or shared memory reported. Weight bytes are unchanged.
Less warp parallelism and existing cache hits may reduce the benefit.

- `experts.txt` checks both outputs bitwise for batches 1–8 and the draft
  grid. Compare median `native_us` and `two_rows_us` at batches one and
  four. These isolated CUDA graph timings reuse a small set of weights.
- `trace/kernels.md` compares `expert_mv` and `expert_two_rows` under
  Nsight Systems if available. Compare W1 and W2 separately on equal
  launch counts. The profiler runs after timing.
- `experts.ncu-rep` targets both projections for both paths at batch
  four if Nsight Compute counters are available. Inspect `ncu.log` and
  `nsys.log` for collection failures. Use `gpu.csv` to check clocks.

## Second Spark run

The results above cover this earlier adaptive experiment.
Use a fresh directory on the idle Spark with the local NemoChonk Nano
checkpoint, Python 3.10+, CUDA 13 runtime and cuBLAS 13. No installation
or server is required. Leave the existing engine in place.

```bash
set -e
sha256sum -c nosia-nano-spark-decode.tar.gz.sha256
tar -xzf nosia-nano-spark-decode.tar.gz
cd nosia-nano-spark-decode
export MODEL_DIR=/absolute/path/to/the/checkpoint
bash tools/check-spark.sh --decode
```

Return the new `receipts/spark-<UTC>/` directory. Start with
`decode/report.md` and `spark-build.md`. The latter identifies the
cross-built binary. Review logs and profiler traces for machine details
before sharing. The benchmark uses only synthetic input. A failed
correctness check stops the comparison and leaves the partial files.

### Changes under test

| Profile | Difference from stock |
|---|---|
| stock | Default E4M3, PDL off |
| native | Native FP4 expert conversion and fused activation |
| projections | Grouped mixer projections and head rescoring |
| fast | Both above plus GB10 kernels, shared INT4, pipeline, fusion, decode attention and fused prefill |
| reuse | The fast profile plus the new paired expert kernel |

[`cuda/ops.cuh`](../cuda/ops.cuh) matches the ten routed expert IDs of
adjacent speculative verification rows. For each match, one warp reads
and converts the weights once, computes two independent dot products in
the original order and writes each result to its own route slot. Unmatched
experts and an odd final row use single-row calculations. The engine
excludes multi-session batches, prefill, single-row drafts and ordinary
target-only steps. Model and KV precision remain unchanged.

One shared expert avoids one logical read of both packed 768 × 4,096
matrices and their 32-value scales, or 3,342,336 bytes (3.1875 MiB).
Cache hits may already satisfy some of those reads. Matching also costs
instructions, and CUDA 13.0.88 reports 44/48 registers per thread for
the new up/down kernels versus 39/40 for native. Neither new kernel
uses local memory in the cross-build. The net effect depends on routing.

### How to decide

1. The runner checks hashes and runs graph, INT4, mixer and expert tests.
   `experts.txt` includes bitwise tests and alternating CUDA event timings
   for 0, 1, 5 and 10 shared experts per pair. Compare `native_us` and
   `reuse_us` at each overlap level. Synthetic timings explain the tradeoff.
2. The same binary runs all five profiles, then repeats them in reverse
   order. Each of the ten processes has one warmup and three measured
   requests per case. The tide log runs in target-only and adaptive MTP
   modes. Code and prose use adaptive MTP. Every request asks for 128
   greedy tokens. Token or draft-count differences within a case, missing
   rows and early EOS below 128 tokens invalidate the comparison.
3. Check both passes and milliseconds saved including prefill. As a suggested
   screen for a noticeable improvement, look for at least 5% faster decode
   on all three MTP workloads in both passes. Inspect the separate
   **reuse vs fast** rows before attributing a gain to the new kernel.
   Target-only is a control for reuse. Check `gpu.csv` for clock drift.
4. After timing, installed profilers run separately. `trace/kernels.md`
   ranks graph kernels for stock, fast and reuse on the same adaptive MTP
   request. Nsight Compute targets the compiled two-row expert kernels
   using mangled names. Check `experts.ncu-rep`, `nsys.log` and `ncu.log`.
   Missing profilers or restricted counters leave clean timings intact.
   To rerun only Systems, use `python3 tools/spark_decode.py --trace
   --model "$MODEL_DIR" --output receipts/mtp-trace` with a fresh output path.

To try the fast profile on a single request after reviewing the comparison,
run the following from the extracted directory. Add
`NANO_GB10_EXPERT_REUSE=1` only if reuse itself helped. Remove the
per-command assignments to return to stock.

```bash
NANO_MODE=fp4 NANO_NATIVE_EXPERT=1 NANO_GB10_PROJECTIONS=1 NANO_GB10_KERNELS=1 \
NANO_SHARED_INT4=1 NANO_GB10_PIPELINE=1 NANO_GB10_FUSION=1 \
NANO_GB10_DECODE_ATTENTION=1 NANO_FUSED_PREFILL=1 \
target/spark/nosia-nano "$MODEL_DIR" generate 'Explain how tides work.' 256
```

## First Spark run

**First Spark run complete. Keep PDL opt-in.** The short target-only test
improved slightly. Adaptive MTP needs more evidence. Keep the existing
installation intact and run the test from its own directory.

## December 19, 2026 results

The local receipt `receipts/spark-20261219T170032Z/` covers one GB10 on
driver `580.196.07`, one 2,117-token tide-log prompt and 128 generated tokens.
Recomputing rates from the raw JSONL reproduced `ab/report.md`. The table
excludes eight warmups and uses six samples per cell from two processes.

| Decode mode | Off, tok/s | On, tok/s | Change | Off → on by process pair |
|---|---:|---:|---:|---|
| Target only | 49.72 | 50.09 | +0.76% | 49.70 → 50.05 and 49.84 → 50.13 |
| Adaptive MTP | 68.11 | 68.22 | +0.16% | 68.11 → 68.22 and 68.12 → 68.23 |

Both target-only pairs improved and their sample ranges were separate. MTP
ranges overlapped (67.87–68.23 off, 68.11–68.29 on). Neither gain reached
the [older 3% throughput criterion](../BENCHMARK.md#74-candidate--qualification-protocol).
This CLI run does not exercise that full HTTP protocol.

- All 32 continuations, including warmups and both modes, had identical
  token IDs. MTP accepted 64 of 100 proposals every time. Both enabled
  processes rewrote 168 edges on each of graphs 1–6. The standalone graph
  and INT4 tests passed. Memcheck reported zero errors for `test_low`.
- In the 88 telemetry samples with at least 90% GPU utilization, SM clocks
  ran at 2,171–2,190 MHz (median 2,190) and temperature peaked at 54 °C.
- The reported engine SHA-256 was
  `579a06cbf30491251f3148afe0f5995358ccc9c2fc66262c7f9a0aa4b0e390b2`.
  The local cross-build was
  `cc2ef23de4fd89ea8bcf6bf1a34c2e15a93ff3b9625af73aad212f7f236564e6`.
  The receipt lacks a source revision and build flags. Attribute these
  measurements to the reported binary. Record the build commit, local diff,
  profile, compiler versions and binary hash alongside the next run.

### Where decode time went

Both Nsight Systems exports contain 31 target-only graph launches with 1,297
kernels each. Filtering to graph nodes removes startup weight packing and
prefill from the ranking. The percentages below divide summed kernel time
by the baseline's 574.30 ms of graph kernel time. Overlapping kernels can
contribute simultaneously, so these fractions are not projected speedups.

| Baseline kernel group | ms per replay | Share |
|---|---:|---:|
| INT4 projections, all widths including vocabulary | 9.18 | 49.5% |
| ↳ PDL-eligible 3,072-column projections alone | 5.60 | 30.2% |
| Routed experts (`expert_mv`) | 4.41 | 23.8% |
| BF16 matrix-vector products (`matvec`) | 2.26 | 12.2% |
| Normalization (`norm`) | 1.03 | 5.6% |

The mean interval from first kernel start to last kernel end went from
19.21 to 19.11 ms per replay. Total overlapping kernel time across 31
replays rose from about 0.002 to 10.39 ms, while summed kernel durations
also increased. This is consistent with a small net gain. Use the unprofiled
measurements above for throughput.

**Follow-up design.** Keep PDL off and test `NANO_NATIVE_EXPERT=1` alone
first. It covers both target and draft expert projections and fuses an
activation. Then test `NANO_GB10_PROJECTIONS=1` alone for grouped mixer
projections and head rescoring. Compare each to the same unmodified baseline
with matching greedy IDs, draft counts and repeated timings on code and
prose as well as the tide log. The [server benchmark](../tests/performance.py)
has `native-expert` and `projections` variants. The PDL runner deliberately
clears inherited `NANO_*` flags. Setting those flags around it will have no
effect. Capture a separate adaptive MTP trace before tuning draft kernels.

To reproduce the ranking from these exports, run this from the checkout.

```bash
python3 - <<'PY'
import sqlite3
from pathlib import Path

run = Path("receipts/spark-20261219T170032Z")
for flag in (0, 1):
    db = sqlite3.connect(f"file:{run}/trace-{flag}.sqlite?mode=ro", uri=True)
    launches, nodes, total = db.execute("""
        SELECT count(DISTINCT correlationId), count(*), sum(end-start)
        FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphNodeId > 0
    """).fetchone()
    assert (launches, nodes) == (31, 31 * 1297)
    print(f"PDL={flag}, {launches} replays, {total / 1e6:.2f} ms summed")
    for name, ns in db.execute("""
        SELECT s.value, sum(k.end-k.start) AS ns
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
        WHERE k.graphNodeId > 0 GROUP BY s.value ORDER BY ns DESC LIMIT 10
    """):
        print(f"{name:20} {ns / launches / 1e6:.2f} ms/replay {ns / total:.1%}")
    db.close()
PY
```

## Reproduce the original PDL run

Use an idle Linux ARM64 DGX Spark, Python 3.10 or later, the CUDA 13 runtime
and cuBLAS 13, and the complete local NemoChonk Nano checkpoint. Stop other
inference workloads first. The runner checks the files against
[`model.sha256`](../model.sha256) for revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`. The archive contains no weights,
API keys or CUDA libraries. No server, network connection or root access is
needed for the measurement.

From the directory containing the archive and its checksum, run in Bash with
the actual checkpoint directory in `MODEL_DIR`.

```bash
set -e
sha256sum -c nosia-nano-spark-pdl.tar.gz.sha256
tar -xzf nosia-nano-spark-pdl.tar.gz
cd nosia-nano-spark-pdl
export MODEL_DIR=/absolute/path/to/the/checkpoint
bash tools/check-spark.sh
```

Set `CUDA_HOME` first if the runtime is outside `/usr/local/cuda` and the
loader cannot find it. The reported driver `580.196.07` is in the
[CUDA 13 driver range](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/).
The CUDA version displayed by `nvidia-smi` describes driver support. Check
`"$CUDA_HOME/bin/nvcc" --version` separately if rebuilding. NVIDIA lists
[GB10 as compute capability 12.1](https://developer.nvidia.com/cuda/gpus).

**Return the new `receipts/spark-<UTC>/` directory.** Start with
`ab/report.md`. It includes per-process rates, overall medians, ranges,
first-token latency, draft counts, GPU, driver and engine SHA-256. The raw
`ab/*.jsonl` files contain synthetic requests and model output. Review logs
before sharing. If a check fails, keep the partial directory, the terminal
error and the corresponding `ab/*.log`. A missing report means the comparison
did not finish. Early failures before the GPU tests only print to the terminal.

## What changed and why

The branch at `50112e334f4b58da30580cd04d248f347e837d84` already had a
programmatic dependent launch (PDL) graph rewrite, but only a standalone
test registered a consumer. The engine's registry stayed empty.

- [`low.cuh`](../cuda/low.cuh) adds a separate INT4 projection for width
  3,072 and rounded output, selected through [`shared_int4.cuh`](../cuda/shared_int4.cuh)
  and [`engine.cu`](../cuda/engine.cu) only with `NANO_PDL=1`. Its first weight
  load can start early. It waits before reading packed activations or their
  scales. Width 3,072 has three complete stripes, so all active lanes wait.
- [`graph.cuh`](../cuda/graph.cuh) rewrites eligible incoming kernel edges
  during capture finalization. The shared two-row kernel, other widths, full
  precision outputs and prefill computations keep their existing paths.
  Arithmetic, model files, cache format and memory allocation are unchanged.
- Launch overlap is opportunistic under [CUDA's PDL rules](https://docs.nvidia.com/cuda/archive/13.0.3/pdf/CUDA_C_Programming_Guide.pdf#page=72).
  Hiding part of a weight load may reduce gaps between small decode kernels.
  Resource contention or the wait itself may erase the benefit. Unset
  `NANO_PDL` or set it to `0` and restart to return to ordinary graph edges.

The [earlier GB10 measurements](../BENCHMARK.md#90-nvfp4-kv-cache) on the
same driver reported 52.02 decode tokens/s for E4M3 and 34.03 for NVFP4 KV
on the experimental paged build. Those numbers informed the choice to keep
E4M3 fixed. They are historical HTTP results from a different build and
workload. Use the paired baseline below to judge this change.

## How to read the results

1. [`check-spark.sh`](check-spark.sh) checks the host, libraries, archive
   binaries when a manifest is present, and checkpoint. `test_graph` checks
   graph edges and visibility. `test_low` clears the packed inputs, captures
   quantization followed by the new projection, requires one rewrite, and
   checks eight replays bit for bit against the ordinary computation.
2. [`spark_pdl.py`](spark_pdl.py) clears inherited `NANO_*` settings for the
   child processes and runs one 270,336-token engine at a time in off, on,
   on, off order. Each process loads the model once. Each mode gets one warmup
   and three measured greedy continuations of 128 tokens. The deterministic
   tide log comes from [`bench_sweep.py`](bench_sweep.py). Each batch request
   resets the cache. `fp4q8` measures the target alone and `fp4` uses adaptive
   multi-token prediction (MTP). Both use FP4 prefill. Model load is excluded.
3. The tool rejects missing rewrites on target and verifier graphs 1–6,
   invalid timings, incomplete batches, early stops below 128 tokens, or any
   change in prompt length, token IDs or draft counts within a mode, including
   warmups. The BF16 graph and draft-only graphs may have zero rewrites.
4. Compare process 2 with 1 and process 3 with 4 for each mode. If gains
   change sign, ranges overlap substantially, or clocks drop as temperature
   rises in `gpu.csv`, repeat on a cooled, idle Spark. Unsupported telemetry
   can appear as `N/A`. Prefill is a control. Check a large prefill shift
   for load or thermal drift. Keep PDL off on mismatches or inconclusive
   runs. This single-client check leaves long context, concurrent serving
   and other tuning combinations unqualified.

## Find the next bottleneck

Run profilers separately after the clean comparison. Keep their timings out
of the report. With the optional [Nsight Systems CLI](https://docs.nvidia.com/nsight-systems/UserGuide/index.html),
set `run` to the actual receipt directory and use a short target-only prompt
to limit trace size. Run from the unpacked project root.

```bash
run=receipts/spark-REPLACE_WITH_TIMESTAMP
export LD_LIBRARY_PATH="${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for pdl in 0 1; do
  NANO_PDL=$pdl NANO_MODE=fp4q8 nsys profile --trace=cuda --sample=none \
    --cuda-graph-trace=node -o "$run/trace-$pdl" \
    target/spark/nosia-nano "$MODEL_DIR" generate 'List the integers from 1 to 200.' 32
  nsys stats --report cuda_gpu_kern_sum,cuda_api_sum "$run/trace-$pdl.nsys-rep" \
    > "$run/stats-$pdl.txt"
done
```

Inspect the repeated graph launches **after** initialization and prefill.
Node tracing adds overhead. Long host gaps around synchronous copies point to
`nc_step` and `prediction` in `cuda/engine.cu`. If projections dominate GPU
time, check memory throughput, occupancy and register use with
[Nsight Compute](https://docs.nvidia.com/nsight-compute/NsightComputeCli/).
The standalone test avoids replaying the full model. It uses synthetic data,
so confirm any hypothesis with the model comparison.

```bash
ncu --set basic --kernel-name-base demangled \
  --kernel-name 'regex:low::project<[(]bool[)]0, [(]int[)]8, [(]int[)]3072, [(]bool[)]1>' \
  --launch-count 1 -o "$run/int4" target/spark/test_low
compute-sanitizer --tool memcheck --error-exitcode 42 target/spark/test_low
```

The first `ncu-out.txt` reported `No kernels were profiled.` The old filter
expected `false` and `true`. The corrected expression matches entry 41 in
that file's kernel list. Verify that a report with counters is produced on
the Spark. Until then the traces cannot establish a memory or compute limit.
If GPU counters are restricted, keep the Systems trace and comparison files.
For a context-dependent slowdown, use the [HTTP sweep and plot tools](README.md)
against separate idle servers, holding all options except PDL constant. Use
[the repository's broader benchmark gates](../BENCHMARK.md) before enabling
the switch for other workloads.

## Build record and native rebuild

The handoff uses the standard 270K profile, release optimization, a single
`sm_121a` image and per-thread default streams from [`build.rs`](../build.rs).
It was cross-compiled on x86_64 Linux using Rust 1.98.0, Cargo 1.99.0, Arm GNU
14.3.Rel1, CUDA 13.0.2 (nvcc 13.0.88) and ARM64 SBSA CUDA runtime and cuBLAS
libraries. The cross toolchains and locked Cargo cache were staged in `/tmp`.
No CUDA runtime or compiler was installed system-wide.

The initial offline build lacked the locked `jsonschema` crate. After fetching
the lockfile dependencies and staging the missing cuRAND headers, the release
build succeeded with `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-none-linux-gnu-gcc`,
nvcc `-ccbin=aarch64-none-linux-gnu-g++` and
`cargo build --frozen --target aarch64-unknown-linux-gnu --release -j 6`.
The two CUDA checks were cross-compiled with the flags below and linked with
the Arm C++ compiler and `-lcudart`. Debug symbols were stripped.
`spark.sha256` records the packaged files.

Local static checks found Linux AArch64 executables and `sm_121a` cubins in
all three binaries. The engine requires glibc 2.38 or newer, libstdc++,
libgcc, libcudart 13, cuBLAS 13 and cuBLASLt 13. Disassembly with
`cuobjdump -sass` showed one weight vector load before `ACQBULK` in each
PDL specialization for batches 1–8. The corresponding ordinary kernels have
no such instruction. This establishes instruction placement only.

The offline Python checks and ShellCheck passed. A synthetic end-to-end
fixture exercised the runner, log files and Markdown deltas without a GPU.
`bash scripts/check-cpu.sh`
reached `tests/install.sh` and stopped with `Linux ARM64 required.` on the
x86_64 build host. The returned run covers GPU tests, Systems traces and
the live CLI comparison. Installer verification and Compute counters remain open.

To rebuild from source on a Spark with Rust, CUDA 13 development tools and
cuBLAS headers, use a fresh checkout of these changes. Keep original handoff
binaries separate so the checksum manifest stays valid.

```bash
set -e
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
cargo build --locked --release
mkdir -p target/spark
cp target/release/nosia-nano target/spark/
for test in test_graph test_low test_mixer_decode test_expert_decode; do
  "$CUDA_HOME/bin/nvcc" -gencode=arch=compute_121a,code=sm_121a \
    -O3 -std=c++17 --default-stream=per-thread "cuda/$test.cu" -o "target/spark/$test"
done
python3 tools/spark_pdl.py --self-test
python3 tools/spark_decode.py --self-test
bash tools/check-spark.sh --decode
```
