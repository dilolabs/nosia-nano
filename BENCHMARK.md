# Nosia Nano — DGX Spark measurements

## 9.0 NVFP4 live service benchmark (December 20, final)

The final live HTTP measurement ran on one DGX Spark GB10 (`sm_121a`,
compute capability 12.1, driver 580.196.07, CUDA 13.0, nvcc 13.0.88, Rust
1.98.1) with Nosia Nano 9.0.0 at 1,048,576 positions, two sessions,
`NANO_KV_CACHE=nvfp4`, the best-decode settings, automatic MTP policy and
checkpoint `9cd610c3f4de49ebdaed5ca745acee74757713d6`. The running live server
stayed up for the sweep; it was not restarted or stopped, and only the
active sparse-W2 profile was measured. Source commit:
`d67877b0a402e18b22ffba30cc6c91dc26fb38cf`; engine binary SHA-256:
`de5a3ef7546e5b65a919bf3533d23963f37d12f934dae70a02c4fa6465de8c83`
(24,438,352 bytes).

The sweep covered 32 frontiers from 2,048 to 65,536 tokens in 2,048-token
steps with 128 greedy tokens per request, fresh cache salt, zero cached
prompt tokens, one unrecorded 2,512-token warmup, full usage/token/timing
validation and the built-in tide-log corpus SHA-256
`8c9b0c83863be52beee50dbcd3952b96975c72d23345eb685e1859acfabd004e`. TTFT is
the server `first_token_sec` scheduler timer. The sweep recorded 3,671
proposed and 2,861 accepted MTP tokens and Spark SM clocks of 2,184 to
2,190 MHz.

![Nosia Nano GB10 final live HTTP throughput on NVFP4](tools/benchmarks/nvfp4-gb10-2026-12-20/throughput.png)

| Variant | Runs | Prefill tok/s | Decode tok/s | TTFT s |
|---|---:|---:|---:|---:|
| Best decode: NVFP4 + sparse W2 | 1 | 4,910.6 | 114.29 | 7.012 |

Summary cells are the mean over the 32 frontiers for the single run;
per-frontier medians are 4,934.7 prefill tok/s, 114.22 decode tok/s and
6.848 s TTFT. At 2K, 8K, 16K, 32K and 64K tokens prefill was 5,203.61,
5,023.27, 5,043.83, 4,938.83 and 4,631.58 tok/s, decode was 132.43, 116.36,
115.48, 109.80 and 102.38 tok/s, and first token took 0.394, 1.631, 3.248,
6.635 and 14.150 s. The measured conditions, raw CSV, metadata, SVG and PNG
are in [the benchmark record](tools/benchmarks/nvfp4-gb10-2026-12-20/README.md).
The graph was rendered from the fresh CSV with `tools/plot_bench.py --single`.

## 9.0 NVFP4 live service benchmark (December 19 baseline)

One fresh `nosia-nano` 9.0.0 HTTP `serve` process per profile on one DGX
Spark GB10 measured `NANO_KV_CACHE=nvfp4` across 32 frontiers from 2,048 to
65,536 tokens in 2,048-token steps. The two profiles are the best decode
setting and the suggested max-prefill setting on NVFP4; the only switch
difference is `NANO_GB10_SPARSE_W2`. Both used the paged-context build at
1,048,576 positions, two sessions, automatic MTP policy, 128 greedy tokens
per request, zero cached prompt tokens, 2,512 unrecorded warmup tokens per
process and the built-in tide-log corpus.

![Nosia Nano GB10 service throughput on NVFP4](tools/benchmarks/nvfp4-gb10-2026-12-19/throughput.png)

| Variant | Runs | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|
| Best decode: NVFP4 + sparse W2 | 1 | 4,850.5 | 103.61 |
| Max prefill: NVFP4 fast (sparse W2 off) | 1 | 4,949.6 | 96.48 |

Summary cells are the median of run means over the 32 frontiers. Best decode
adds +7.39% decode throughput at -2.00% prefill throughput versus the
max-prefill profile. At 64K tokens the values were 4,570.61 prefill, 93.55
decode and 14.339 s first token for best decode, versus 4,670.37, 86.88 and
14.032 s for max prefill. The measured conditions, per-frontier tables, raw
CSVs, metadata, summary, SVG and PNG are in
[the benchmark record](tools/benchmarks/nvfp4-gb10-2026-12-19/README.md).
The graph was drawn with `tools/plot_bench.py` from the
`tools/bench_sweep.py` CSV files. Source commit
`80e30e4281e35da9fc0750312499d7815c54b97c`; engine binary SHA-256
`15cdc7ca0eddf272dc8f0d9c4fafbdcb1ea1ffc33bdfa27ee979473e882446e9`;
checkpoint `9cd610c3f4de49ebdaed5ca745acee74757713d6`; driver 580.196.07,
CUDA 13.0, nvcc 13.0.88, Rust 1.98.1; measured SM clocks 2,184-2,190 MHz.
Every request reported zero cached tokens and passed token, usage and timing
validation; both profiles recorded the same 3,671 proposed and 2,861
accepted MTP tokens. The 1,048,576-position NVFP4 cache reservation is
3,472,883,712 bytes per session versus 12,079,595,520 for E4M3; `NANO_KV_CACHE`
remains opt-in with E4M3 as the source default.

## 9.0 Two-stream coding concurrency (December 20, final)

One idle Nosia Nano 9.0.0 paged-context server at 1,048,576 positions, two
sessions, NVFP4 cache and `NANO_GB10_SPARSE_W2=1` was driven by one and two
simultaneous streaming chat requests with the same coding prompt, fresh cache
salt, greedy decoding, `ignore_eos`, fixed 512 completion tokens per stream
and five measured groups per concurrency after one warmup. The live server
was not restarted or stopped for the measurement. Both streams occupied both
server sessions at once; every group returned the same output digest and
passed usage, zero-cached-token and server-counter validation.

![Nosia Nano GB10 one and two concurrent coding streams](tools/benchmarks/gb10-two-stream-2026-12-20/streams.png)

| Streams | Per-stream decode tok/s | Aggregate decode tok/s | Aggregate e2e tok/s | Median first token ms | First token range ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 106.93 | 106.93 | 105.07 | 93.83 | 93.41-94.17 |
| 2 | 74.69 | 148.48 | 146.75 | 140.26 | 93.61-187.85 |

Two concurrent streams reach 148.48 aggregate decode tok/s and 146.75
end-to-end tok/s, a 1.39x aggregate decode speedup over one stream; each
stream runs at 74.69 tok/s, 69.8% of the single-stream rate. Per-request CSV,
summary JSON, SVG and PNG are in
[the two-stream benchmark record](tools/benchmarks/gb10-two-stream-2026-12-20/README.md).
The run used source commit `d67877b0a402e18b22ffba30cc6c91dc26fb38cf` and
engine binary SHA-256
`de5a3ef7546e5b65a919bf3533d23963f37d12f934dae70a02c4fa6465de8c83`. The run
is single-client with one fixed coding prompt and 512 tokens per stream; it
records no power or clock telemetry and does not qualify a third stream.

## 9.0 GB10 decode optimizations

Five single-client CLI experiments on one DGX Spark GB10 (`sm_121a`, driver
580.196.07, CUDA 13.0, nvcc 13.0.88, Rust 1.98.1) evaluated the PDL graph
rewrite, the fast decode profile, paired rows, cross-token reuse, the NVFP4
cache decoder and sparse W2. The checkpoint is revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`.

The live HTTP service benchmark above is the current end-to-end result; the
five CLI experiments below document the kernel and switch selection.

The fifth run used `NANO_KV_CACHE=nvfp4` for every profile, fixed MTP draft
depth 3, 128 greedy tokens, one warmup and three measured repetitions per
workload in two reversed-order passes. Greedy token IDs and draft counts
matched within each workload. Against the NVFP4 `fast` profile, the
`sparse-w2` profile gained +6.64% on the tide log, +6.95% on code and +8.14%
on prose, with a repeatability floor of +6.52% and full-request savings of
97.7, 113.5 and 147.7 ms. Its first-token time was 853.4, 117.9 and 118.4 ms
against 831.2, 117.5 and 117.4 ms for `fast`. The three profiles budgeted
895,352,832 NVFP4 cache bytes per session at 270,336 positions and
77,459,487,360 bytes total for two sessions.

| Run | Commit | Cache | Comparison | Decode result |
|---|---|---|---|---|
| 1 | `50112e3` | e4m3 | PDL off vs on, 2,117-token tide log | target +0.76%, adaptive MTP +0.16%; kept opt-in and off |
| 2 | `00a1611` | e4m3 | stock, native, projections, fast, reuse (adaptive MTP) | fast +6.45% target, +8.77% tide, +7.89% code, +8.36% prose; reuse slower than fast |
| 3 | `fc430ad` | e4m3 | fast vs paired rows (fixed MTP 3) | +0.42% tide, +0.24% code, +0.11% prose; rows unset |
| 4 | `01d7eb6` | nvfp4 | previous, fast, sparse-w2 (fixed MTP 3) | NVFP4 decoder +43.25% tide, +2.83% code, +3.12% prose; first sparse W2 +4.45%/+4.21%/+5.13% over fast, held |
| 5 | `80e30e4b` | nvfp4 | fast, prior-sparse, sparse-w2 (fixed MTP 3) | revised sparse W2 +6.64% tide, +6.95% code, +8.14% prose; screen passed |

Recommended decode settings: NVFP4 cache, `NANO_NATIVE_EXPERT=1`,
`NANO_GB10_PROJECTIONS=1`, `NANO_GB10_KERNELS=1`, `NANO_SHARED_INT4=1`,
`NANO_GB10_PIPELINE=1`, `NANO_GB10_FUSION=1`,
`NANO_GB10_DECODE_ATTENTION=1`, `NANO_FUSED_PREFILL=1`,
`NANO_GB10_SPARSE_W2=1`, `NANO_PDL=0`, with MTP draft depth 3 and paired
rows/reuse unset. For a max-prefill suggestion on NVFP4, keep the same block
without `NANO_GB10_SPARSE_W2`: in the live HTTP service benchmark above it
raises prefill throughput by 2.00% and first-token latency is 14.032 s versus
14.339 s at 64K while decode is 7.39% lower.

The fourth run showed the NVFP4 attention kernel `mix_nvfp4` falling from
892.90 to 118.65 ms over 623 launches, and the first sparse W2 L1TEX load
sectors falling 87.75% (964,239,360 to 118,156,992). Revised sparse W2
reduced L1TEX load sectors 97.38% versus fast (25,259,712) and four-row
verifier W2 time from 209.97 to 140.31 us per launch over 1,540 launches;
the revision improved over prior-sparse by +1.85%/+1.94%/+2.70% on the same
workloads. All CUDA correctness tests passed; see
[the decode benchmark record](tools/benchmarks/gb10-decode-2026-12-19/README.md)
for all tables, raw CSV, budgets and evidence. The fifth-run figure is for the
270,336-position build; the 1M paged-context build is covered by the live
service benchmark above.

## 8.1–8.2 experiments

Before measuring `NANO_SPLIT_MTP=1`, run the isolated 270K test on a free GB10:

```bash
NANO_ISOLATED_GPU=1 NANO_TEST_DIR="$MODEL_DIR" cargo test --frozen --release \
  scheduler::gpu_tests::split_mtp_ids_match_reference -- --exact --ignored --nocapture
```

It compares generated IDs at widths 5–8, temperatures 0 and 0.7, cold and
cached. The ordinary 64-token requests keep the batch full and change only
the split flag. They must produce zero proposals in the unsplit run and at
least as many proposals as initial slots in the split run. A separate mixed workload
also enables constrained verification and sparse drafts. Then repeat the
270K reference protocol with only the split flag changed.
Report TTFT, visible text, throughput and accepted drafts separately.

For `NANO_PREFIX_POLICY=tail`, host planner tests on a 500,000-token input
give the following reusable lengths. These are counts of matching tokens.
No wall time or model accuracy is inferred from them.

| Edit starts at | Adaptive | Tail |
|---|---:|---:|
| 10% | 0 | 0 |
| 50% | 202,752 | 249,856 |
| 90% | 403,456 | 436,224 |

Use the [500K replay test](tests/prefix_bench.py) to compare identical
prompts against cold completions on an isolated 512K server.

## 8.0 profile guide

| Profile | Intended use | Evidence on one GB10 |
|---|---|---|
| 270K × 8 | More simultaneous clients | SparkModelBench protocol 2, all seven workloads, `df3d7fe` |
| 512K × 4 | Longer interactive contexts | V8 API, streaming, tools and OpenCode smoke checks; no full V8 score for this profile |
| 1M × 1–2 | Experimental paged storage | Synthetic boundary tests; full-model retrieval and endurance pending |

On 2026-12-19 the 270K run used `throughput-attention-sparse`, the pinned
Mistral revision, FP4 + MTP, FP8 K/V quantization and low reasoning effort.
The median generation rates for code, prose and structured prompts were
90.53, 84.77 and 118.19 tokens/s. Cold 32K and 256K reads reached 5,216.59
and 3,216.04 tokens/s. Staggered C4 took 25.25 s. At eight simultaneous
requests the aggregate was 187.09 tokens/s; all 45 concurrency streams
across the four levels hit the 256-token cap during reasoning. Generation
checks passed 15/15, retrieval 24/24 and Quality 10/12. `statement-redact`
and `payment-recovery` failed. Short/long mean NLL: 1.499594/0.675491.

Use the [complete protocol](tests/sparkmodelbench.md) for a new comparison.
Reference suite `ecc51d7b4747dceda20e0b0f235ba353f9bf9359`, result SHA-256
`25de493b8750e8ec230cb76b02439e83d4aca3e800824accf5014e40ec2ad7c7`.
Reproduce the switches listed in that receipt. The default configuration
and interactive 512K profile have different scheduling settings.

## 8.0 experimental context

The `1m-experimental` image reads the checkpoint metadata without uploading
weights when run with `/model inspect`. For revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6` and six snapshots it reports
these startup estimates, in bytes:

| Sessions | Fixed | Session state | Full K/V + DSA | Margin | Required |
|---:|---:|---:|---:|---:|---:|
| 1 | 71,080,113,792 | 407,321,600 | 12,079,595,520 | 4,294,967,296 | 87,861,998,208 |
| 2 | 71,080,113,792 | 814,643,200 | 24,159,191,040 | 4,294,967,296 | 100,348,915,328 |

These are calculated budgets. Physical cache mappings grow by 90 MiB per
8,192 rows per session on the tested GB10. With `NANO_KV_CACHE=nvfp4`, the
per-session full cache falls from 12,079,595,520 to 3,472,883,712 bytes and
the calculated budgets become:

| Sessions | Fixed | Session state | Full K/V + DSA | Margin | Required |
|---:|---:|---:|---:|---:|---:|
| 1 | 71,080,113,792 | 407,321,600 | 3,472,883,712 | 4,294,967,296 | 79,255,286,400 |
| 2 | 71,080,113,792 | 814,643,200 | 6,945,767,424 | 4,294,967,296 | 83,135,491,712 |

The NVFP4 paged layout uses 288-byte K/V rows and 80-byte DSA key strides,
368 bytes per layer and token. The GB10 allocation granularity gives it
131,072-row tiles of 434,110,464 bytes (414 MiB) per session rather than
8,192-row tiles. `cuda/test_nvfp4.cu` checks the 36-byte block and quantizer
against the llama.cpp scalar reference; the decode, prefill, sparse,
first-pair, DSA selection, cache and paged tests compare every NVFP4 read
and write path against a dequantized-BF16 oracle. On the GB10 with the
checkpoint, the full-model `gpu_precision` run reports variant 0 NLL 1.227059
with `NANO_KV_CACHE=nvfp4` against 1.220643 with the default E4M3 cache, and
36.71 target tokens/s against 36.99; the production variant reports 51.97
against 53.30. The synthetic paged checks passed at the 1M boundary; the
full-model NVFP4 boundary prompt run was deferred by the operator and remains
unverified. The intentional deviations from llama.cpp are the single
K/V/DSA switch and BF16 dequantize-on-load reads instead of Q8 dot-product
and FP4 paths. `NANO_TRUSTED_GB10=1 bash
scripts/check-paged.sh` tests the virtual mappings and CUDA kernels with
synthetic data under Compute Sanitizer. `test_paged_selection` checks 416 rows
against an independent tie-breaking and attention oracle. It replays graphs
after remapping, including the transitions at 4K, 8K, 16K and 32K and the
last target and draft positions at 1M. The measured result on GB10 was
851,968 matching indices and 1,703,936 matching attention values under
memcheck, initcheck and synccheck. The additional decode check compares
262,144 FP32 scores and 32,768 output values on the original and tuned
paths. It uses distinct scores for each client and covers target layer 7
and draft layer 8, including graph replay after remapping. The inputs are
synthetic. Retrieval with the checkpoint requires the three runs below.
`python3 tests/context.py --self-test`
checks the report reader without a GPU.

### Offline boundary checks

The scheduler can exercise the exact retrieval prompts with the real
Tekken tokenizer and native host checkpoint planner, without loading
weights. This covers the 512K and 1M inputs in the paged build. It checks
the embedded code, final question, prompt limits, cache reuse immediately
before and after each checkpoint, salt separation, a concurrent fork and
two synthetic 32-token outputs.

```bash
TEKKEN_JSON="$MODEL_DIR/tekken.json" CUDA_VISIBLE_DEVICES='' \
  cargo test --release --frozen --features paged-context \
  scheduler::tests::boundary_prompt_and_fork -- --exact --ignored --nocapture
```

Run with `--features long-context` for the original 512K profile or omit
the feature flag for 270K. The model is mocked: this measures neither
generation quality nor GPU speed. Use the separate full-model test below
to check that the model actually retrieves the code.

The offline `scheduler::tests::archive_probes_cover_distinct_depths_at_the_context_limit`
test also checks fixtures at 10%, 50%, 90% and 99% of each context. It
uses the real tokenizer and checks each marker's exact position and the
32-token output reservation. Each depth has a different expected code.

### Full-model comparison

Use an exclusive GB10 with no inference server or other GPU workload. Run
from one reviewed Git commit. The following three invocations each load the
checkpoint and perform two long prefills. They run sequentially. `MODEL_DIR`
must contain the pinned checkpoint. Keep the original logs with the report.

```bash
set -euo pipefail
export NANO_TEST_DIR="$(realpath "$MODEL_DIR")" NANO_ISOLATED_GPU=1
out=$(mktemp -d)
git diff --exit-code HEAD
manifest="$PWD/model.sha256"
(cd "$NANO_TEST_DIR" && sha256sum -c "$manifest") > "$out/weights.log"
{
    git rev-parse HEAD
    rustc --version
    nvcc --version
    nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
} > "$out/environment.log"
run_context() {
    cargo test --release --frozen --features "$1" "gpu_tests::$2" -- \
        --exact --ignored --nocapture --test-threads=1 > "$out/$3.log" 2>&1
}
run_context long-context gpu_context_boundary long
run_context paged-context gpu_matched_512k matched
run_context paged-context gpu_context_boundary full
python3 tests/context.py --tekken "$NANO_TEST_DIR/tekken.json" \
    --compare "$out/long.log" "$out/matched.log" "$out/full.log" \
    > "$out/context.json"
run_context long-context gpu_archive_depths depths-long
run_context paged-context gpu_archive_depths depths-full
python3 tests/context.py --tekken "$NANO_TEST_DIR/tekken.json" \
    --depths "$out/depths-long.log" "$out/depths-full.log" > "$out/depths.json"
```

The two depth runs each perform four additional cold prefills. They require
the answer to start with the correct code and the simultaneous prefix
clone to produce identical IDs. On the paged engine each case also checks
that releasing both sessions returns mapped bytes to zero. Retain the
`archive` records separately from the matched timing comparison. The reader
requires all four positions per build in order, compares both raw token
streams and decodes each answer independently with the pinned tokenizer.

The 512K tests use the same 524,256 input IDs. Both must recover the code
near the start of the prompt and agree on all 32 generated IDs and both MTP
counters. With two identical streams and 31 intervals each, at most 60
proposals are possible: the final interval alone cannot start a pair.
The reader verifies the tokenizer digest and independently decodes
all three streams of IDs before accepting the reported answers. The 1M
test uses 1,048,544 input IDs. Each test checks both MTP streams against
its own target-only run. The two boundary tests consume the last legal
position and reject a further step. The paged tests also check the byte
count after cloning, releasing a session, replaying and resetting the cache.

`load`, `target`, `prefill`, `fork` and `decode` report elapsed seconds,
peak process MiB from `nvidia-smi`, and minimum host available and swap-free
KiB from `/proc/meminfo`. The sampler waits 250 ms between reads and takes
a final sample. Brief spikes may fall between samples. Host and GPU memory
share the same physical pool on GB10; never add these figures. Decode
throughput counts 31 intervals per stream, excluding the two first tokens.
Keep stdout and stderr together as shown. The reader checks the exact test
name, phase order, PID, field sets, maximum sample count for each interval,
the final boundary record and the timed Rust success line. The five phase
durations must fit inside the test duration. A synthetic log can exercise
these checks but cannot establish GPU performance or retrieval accuracy.
The comparison describes one retrieval case. Broader quality, endurance
and full-model memory measurements are still pending.

## 7.4 candidate — qualification protocol

Use the same `tests/performance.py` from this checkout for both servers.
Point `NANO_BASE_URL` and `NANO_API_KEY_FILE` at an isolated server. Supply
the precise build and checkpoint identifiers as documented by `--help`.
The reference must identify itself as Nosia Nano 7.3.0. With the candidate,
enable only the indicated option. For example, use `NANO_CONSTRAINED_MTP=1`
on the server with `--variant pairs` on the client:

```sh
python3 tests/performance.py --commit "$BASE_SHA" --label 7.3 --output ref.json
python3 tests/performance.py --commit "$TEST_SHA" --label 7.4 --variant pairs --output pairs.json
python3 tests/performance.py --compare ref.json pairs.json --variant pairs --target schema
```

Every run includes one warmup and two series of five rounds. Each round
includes cold 4K and 32K prompts, ordinary decode, code, prose and a strict
schema. Reports record the observed switches, committed prompt and answer
hashes, scheduler timings, cold token counts and MTP counters. The comparison
requires identical outputs and counts, at least 3% median throughput gain on
each target and at most 2% regression elsewhere in each series. Exit 1 means
the timings are inconclusive; exit 2 means invalid evidence. Raw token ID
comparisons on the actual checkpoint remain a separate release requirement.

An initial CPU microbenchmark on the GB10 with the real Tekken vocabulary
(31 trials) measured 278.0 µs for cold compilation and 5.1 µs on a cache hit.
At four clients, mask preparation took 298.9 µs serially and 424.4 µs with
thread startup included. These timings cover only the CPU components. All
experimental optimizations remain disabled by default.

### 7.4 GB10 results

These are measurements of isolated 7.4 configurations on one GB10 with the
512K × 4 profile, FP4 and MTP. The reference was 7.3.0 (`294652c`). The
two figures in each cell are medians of five cold requests each, in tokens/s. The first two
rows count prompt tokens over server prefill time. The remaining rows
count intervals between generated tokens, excluding the first token.

| Workload | 7.3.0 | Projected sparse | Joined | Joined sparse |
|---|---:|---:|---:|---:|
| 4K prefill | 4899.34 / 4898.69 | 5094.03 / 5096.46 | 5722.93 / 5718.82 | 5691.22 / 5672.47 |
| 32K prefill | 4773.42 / 4762.66 | 5026.82 / 5053.28 | 5091.43 / 5075.11 | 5067.79 / 5051.30 |
| Ordinary decode | 76.62 / 76.02 | 80.83 / 81.31 | 80.88 / 81.25 | 80.61 / 80.65 |
| Code | 79.96 / 79.75 | 85.85 / 86.23 | 85.11 / 85.24 | 84.83 / 85.85 |
| Prose | 71.22 / 71.14 | 75.68 / 75.81 | 75.16 / 75.06 | 75.46 / 75.39 |
| Strict JSON | 52.94 / 53.73 | 87.06 / 86.41 | 84.34 / 84.62 | 85.61 / 86.24 |

`throughput-projected-sparse` used `c7a9731`. `throughput-joined` and
`throughput-joined-sparse` used `79afbd3`. Each passed the two-series
thresholds against 7.3. The reference and candidates ran in separate
windows; thermals and background load can affect small differences.
On the joined build, 60 direct continuations across five inputs matched
the target IDs, all 262,144 FP32 prefill logits and MTP counts. Prefix
copies and replay at 2,048 and 26,624 tokens retained exact logits.
The 7.8 client completed 30/30 tasks on each sparse server in this table.

**Decode attention.** The next isolated 7.4 build, `6587437`, added
`NANO_GB10_DECODE_ATTENTION` to the joined configurations. The table
uses the same 7.3.0 reference, workloads and two series of five requests.

| Workload | Attention (tokens/s) | Gain vs 7.3.0 | Gain vs joined |
|---|---:|---:|---:|
| 4K prefill | 5739.81 / 5731.79 | +17.15 / +17.01% | +0.29 / +0.23% |
| 32K prefill | 5095.41 / 5088.17 | +6.75 / +6.83% | +0.08 / +0.26% |
| Ordinary decode | 81.04 / 80.82 | +5.76 / +6.32% | +0.20 / −0.52% |
| Code | 85.74 / 85.82 | +7.22 / +7.61% | +0.73 / +0.68% |
| Prose | 75.85 / 75.42 | +6.50 / +6.02% | +0.92 / +0.48% |
| Strict JSON | 84.94 / 84.86 | +60.45 / +57.93% | +0.71 / +0.29% |

`throughput-attention` cleared the six throughput thresholds against
7.3.0. Compared with `throughput-joined`, all changes were below one
percentage point in magnitude. The [kernel timings](tests/decode_heads.md)
exclude projections and most of the model. The isolated server runs do
not establish a 3% incremental benefit from the attention switch.
Keep the switch off by default.

| Workload | Attention sparse (tokens/s) | Gain vs 7.3.0 | Gain vs joined sparse |
|---|---:|---:|---:|
| 4K prefill | 5765.50 / 5712.26 | +17.68 / +16.61% | +1.31 / +0.70% |
| 32K prefill | 5118.16 / 5085.97 | +7.22 / +6.79% | +0.99 / +0.69% |
| Ordinary decode | 81.80 / 80.97 | +6.76 / +6.51% | +1.47 / +0.40% |
| Code | 86.66 / 86.25 | +8.38 / +8.15% | +2.15 / +0.46% |
| Prose | 76.47 / 76.06 | +7.37 / +6.91% | +1.34 / +0.88% |
| Strict JSON | 86.93 / 86.71 | +64.20 / +61.38% | +1.54 / +0.54% |

`throughput-attention-sparse` also cleared all six thresholds against
7.3.0. Its incremental gains against `throughput-joined-sparse` ranged
from 0.40% to 2.15%. Full HTTP time fell by 14.15 / 13.35% for 4K and
36.39 / 35.42% for strict JSON against 7.3.0. The agent client completed
30/30 tasks including 10 retries. On separate warm streaming workloads,
seven repetitions gave 94.91 tokens/s for the schema, 87.19 for a named
tool and 250.19 in aggregate for four concurrent schema requests.

The direct test on `6587437` checked 70 continuations (14 configurations
and five inputs) against the reference IDs, MTP counts and all 262,144
FP32 prefill logits. Six cross-session prefix copies and replays matched
at 2,048 and 26,624 tokens. The strict JSON workload was checked
separately over HTTP.

**Concurrency cost.** With the same `79afbd3` sparse image, toggling only
`NANO_GB10_FIRST_PAIR` changed how long a second request waited. A 46-token
code prompt arrived about 7 ms into a 4,096-token prompt. Both requested
one token. The server reported one active job and one queued job before
the first block finished. After one warmup, two series of five pairs gave
the following median HTTP durations, including transport:

| Request | Original windows | Joined first block |
|---|---:|---:|
| 4,096 tokens | 897.19 / 898.03 ms | 721.59 / 723.45 ms |
| 46 tokens | 461.29 / 463.65 ms | 808.56 / 811.35 ms |

The short request took an extra 347.27 / 347.70 ms. From `6587437` onward
the scheduler keeps the 2,048-token boundary if it already knows about
another active or waiting request. An arrival during a running CUDA block
still cannot interrupt it. Leave grouping off when interactive latency
takes priority. These results do not establish throughput or retrieval
accuracy for the experimental 1M profile.

## 7.2.2 — Filtered sampling

On 18 December 2026, the Docker 512K × 4 service ran on one DGX Spark GB10
with FP4 and MTP. Both tests used authenticated streaming chat completions
over loopback, Prose prompts, `temperature: 0.7`, `top_k: 40`, thinking
enabled and no fixed seed. Each test started with a 32-token warmup, then
generated 400 tokens per stream with EOS masked.

| `top_p` | Concurrent streams | Aggregate tokens/s | Mean tokens/s per stream | Mean time to first token (ms) | MTP accepted / proposed |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 68.50 | 68.50 | 33.82 | 166 / 300 |
| 1 | 2 | 98.67 | 49.93 | 227.24 | 302 / 494 |
| 0.9 | 1 | 67.18 | 67.18 | 35.18 | 167 / 319 |
| 0.9 | 2 | 96.98 | 49.32 | 32.02 | 305 / 492 |

The first test called [sparkDash DecodeBench](https://github.com/MiaAI-Lab/sparkDash/blob/1a728d0fecb86f996f4bb61d726fa2bde6fa6b0e/server/collectors/DecodeBench.js)
with `topK: 40`. That collector fixes `top_p` at `1`. The second test used
the same prompt selector and streaming client directly to send `top_p: 0.9`.
All six streams completed with reasoning. Each row represents one run.
Prompt cache reuse and sampled tokens can affect timings, so the differences
between rows do not isolate the cost of filtering.

Decode rates exclude the first token of each stream. Aggregate throughput
uses the time from the earliest first token to the latest last token.
MTP counts come from the change in Prometheus counters during each run.

## 7.2.1 — sparkDash DecodeBench

On 18 December 2026, the [sparkDash DecodeBench collector](https://github.com/MiaAI-Lab/sparkDash/blob/1a728d0fecb86f996f4bb61d726fa2bde6fa6b0e/server/collectors/DecodeBench.js)
ran against the Docker 512K × 4 service on one DGX Spark GB10. The client
used authenticated streaming chat completions over loopback, Prose prompts,
`temperature: 0.7`, `top_p: 1` and thinking enabled. No seed was specified.
After a 32-token warmup, each stream generated 400 tokens with EOS masked.

| Concurrent streams | Aggregate tokens/s | Mean tokens/s per stream | Mean time to first token (ms) | MTP accepted / proposed |
|---:|---:|---:|---:|---:|
| 1 | 69.92 | 69.92 | 33.94 | 167 / 291 |
| 2 | 96.97 | 48.49 | 229.20 | 288 / 508 |

All three streams completed and included reasoning. Per-stream decode rate
uses 399 tokens divided by the time from the first to the last token.
Aggregate rate uses the earliest first token and the latest last token.
MTP counts are differences between Prometheus scrapes around each run.
This is one run at each concurrency. Sampling and cache reuse can affect
timings. The 7.2.0 comparison below measures end-to-end throughput using
a different workload.

## 7.2.0 — Native and Docker

On 18 December 2026, `tests/serve_bench.py` compared the native server and
the Docker Compose service on one NVIDIA DGX Spark GB10. Both used the same
checkpoint, FP4 + MTP, CUDA 13.0, cuBLAS 13.1.0.3 and driver 580.196.07.
The client used authenticated HTTP on loopback with streamed completions.

Each run warmed up the loaded engine, then measured five pairs of requests
with 4,096 input tokens and 96 output tokens. Each pair used a fresh cache
salt followed by an exact replay. The table shows median time to first
nonempty text and end-to-end throughput (96 divided by median elapsed
seconds through `[DONE]`). Cold means no prefix reuse. Model load time is
excluded.

| Profile | Server | Cold first text (ms) | Cached first text (ms) | Cold tokens/s | Cached tokens/s |
|---|---|---:|---:|---:|---:|
| 270K × 8 | Native | 794.46 | 1.52 | 43.38 | 69.13 |
| 270K × 8 | Docker | 808.34 | 1.91 | 43.08 | 68.94 |
| 512K × 4 | Native | 774.91 | 1.33 | 43.90 | 69.07 |
| 512K × 4 | Docker | 778.03 | 1.57 | 43.73 | 69.07 |

All four runs returned the same completion text (SHA-256
`cfbb9c3816afb335db45440c9af829e89cdef947fa802ea46526d13c301e0715`).
The session counts describe the server configuration. The timing test used
one client and one prompt. These measurements do not establish throughput
under concurrent load or a SparkIndex score for 7.2.0.

In a separate OpenCode 2.6.4 test, the 512K container processed 506,195
input tokens, called `read`, reused 505,856 tokens on the next turn and
returned both the reference at the start of the prompt and the file contents.
The complete tool round trip took 223.6 seconds.

## 7.1 — SparkIndex 2.1

On 18 December 2026, the v7.1 engine completed all seven SparkModelBench
lanes on one NVIDIA DGX Spark GB10, Linux ARM64, CUDA 13.0, driver 580.196.07.
The **local** SparkIndex 2.1 score was **92.2/100**. The result has not
been submitted to the public leaderboard.

### Conditions

- [SparkModelBench](https://github.com/enntity/sparkmodelbench/tree/a569d6d688ce470ed3c6ad17887805106a00448b),
  protocol v2, `sparkmodelbench-v1`, low effort, all default lengths and trials.
- Model `mistralai/NemoChonk-Nano-95B-A7B-Preview`, revision
  `9cd610c3f4de49ebdaed5ca745acee74757713d6`, checkpoint Tekken tokenizer.
- FP4 mode: NVFP4 dense and MXFP4 expert prefill, FP32 recurrent state,
  INT4 dense decode with Q8 activations, BF16 candidate rescoring, full
  BF16 first-token and prompt-logprob projections, FP8 K/V stored as BF16.
  Exact top-2048 DSA, ten routed experts, adaptive MTP, eight sessions.
- The local scoring run added four receipts under one package to 167
  published receipts. Both leaderboard selection passes were retained.
  Speed baselines depend on the comparison set. This model family had no
  reference NLL in that leaderboard, so fidelity earned partial credit.

| Pillar | Score |
|---|---:|
| Quality | 21.7 / 25 |
| Fidelity and retrieval | 15.6 / 20 |
| Staggered C4 | 20.0 / 20 |
| Prefill and replay | 14.9 / 15 |
| Decode | 12.0 / 12 |
| Concurrency | 8.0 / 8 |

### Results

- Median decode: 84.42 tokens/s code, 80.75 prose, 111.66 structured;
  geometric mean 91.31. All 15 generation checks passed.
- Aggregate throughput at 1/2/4/8 clients: 74.68/98.92/130.69/171.55 tokens/s.
  Staggered C4: 26.22 s median wall time, 0.85 s maximum visible gap.
- Cold prefill at 8K/32K/64K/128K/256K: 5,285/4,962/4,527/3,934/3,134
  tokens/s. All 15 full-prefix replays were cache hits.
- 24/24 long-context retrievals, 12/12 conversations finished and 10/12
  quality tasks passed. `statement-redact` and `payment-recovery` failed.
- Prompt NLL: 1.499594 short and 0.675491 long, 52,384 scored tokens, no
  non-finite values. On a separate 512-position decode check, mean NLL rose
  by 0.002531 nat/token versus the Q8 baseline. The BF16 argmax was recovered
  on all 512 positions. This finite check does not guarantee exact decoding.

### Provenance

The 7.1.0 distribution executable was rebuilt from the same Rust and CUDA engine
sources with local paths remapped. These measurements refer to the original
benchmark build. The release includes separate SHA-256 checksums.

| Artifact | SHA-256 |
|---|---|
| Original engine | `0f50539d0d80ea5747f7ca0f5210e183364ad1b0ea3144bfbeadec654c730713` |
| Original source archive | `a95c3763f8da13cc370aa7e8396ccd56f811c84683c0a729862ce497747ac68d` |
| Benchmark `result.json` | `529641833e1a56c0321468054a9eb06947dab199159695946c84993e072c903a` |
| Protocol | `93538adaee3c3f03f4031d0d6b176478f2ea9b410fe8c5a9b1b01fbd178bf4cc` |
