# Benchmark tools

The tools in this directory measure Nosia Nano on an idle DGX Spark GB10
(`sm_121a`). They cover live HTTP context sweeps, offline CLI decode
comparisons, PDL graph-edge comparisons, CUDA correctness gates, Nsight
Systems traces, Nsight Compute counters, and graph rendering. All tools are
offline-testable; live runs need a Spark, CUDA 13 runtime and cuBLAS 13, the
checkpoint directory in `MODEL_DIR`, and for HTTP runs an idle authenticated
server (`NANO_BASE_URL`, `NANO_API_KEY_FILE`, or `--base-url` and
`--api-key-file`).

| Tool | What it measures | Prerequisites |
|---|---|---|
| `bench_sweep.py` | Full-prefill context sweep against a running HTTP server: one greedy request per frontier (2,048 to 65,536 tokens by default), fresh cache salt, zero cached prompt tokens, scheduler timers for prefill and decode rates. Writes CSV and a metadata sidecar without credentials or local paths. | Python 3.10+, idle authenticated server |
| `bench_streams.py` | Runs 1 and 2 concurrent streaming coding requests against an idle server; validates usage, zero cached tokens, server counter deltas and output parity. Writes per-request CSV, summary JSON and a two-panel SVG graph. | Python 3.10+, idle authenticated server with at least two sessions |
| `plot_bench.py` | Validates a campaign directory and renders prefill, decode and TTFT panels with median curves and min-max bands; writes `summary.json` (including `first_token_sec`), `tables.md`, `throughput.svg`; `--png` adds PNG when matplotlib is installed; `--single` plots one sweep with dual axes. | Python 3.10+; matplotlib only for `--png` |
| `spark_decode.py` | Offline CLI comparison for stock/native/projections/fast/reuse, `--expert-rows` (fast vs rows), or `--sparse-w2` (NVFP4 fast vs prior-sparse vs sparse-w2). Uses `mtp3` fixed depth 3 for the NVFP4-row comparisons and adaptive MTP for the five-profile comparison. Validates greedy IDs, draft counts, timings, mode, and budgets. `--trace` collects Nsight Systems kernel tables; `--w2-counters` profiles the first four-row verifier with 28 W2 launches under Nsight Compute. | Built engine and test binaries, checkpoint, idle GB10; `nsys`/`ncu` for profiler modes |
| `spark_pdl.py` | Compares `NANO_PDL=0` and `1` in off-on-on-off order with one target-only and one adaptive-MTP tide-log case, checks rewrites and greedy parity, writes `report.md`. | Built engine and checkpoint, idle GB10 |
| `check-spark.sh` | Runs a full Spark runbook: host/library/checkpoint checks, CUDA test binaries, mode-specific decode comparison, optional telemetry (`gpu.csv`), Nsight Systems trace, and Nsight Compute counters under `receipts/spark-<UTC>/`. Modes: default PDL, `--decode`, `--expert-rows`, `--sparse-w2`. | Extracted experiment or checkout with `target/spark/` binaries and `MODEL_DIR` |
| `cuda_diag.py` | Reusable Nsight Systems profiler, SQLite kernel/timeline analyzer, base-vs-opt family diff, and full-model CLI `batch` A/B comparator across `fp4`/`mtp3` workloads with exact token/draft parity checks. Offline `--self-test`. | Python 3.10+; `nsys` for `profile`; built engines and `MODEL_DIR` for `ab` |
| `check-cuda-tests.sh` | Compiles and runs all 11 native `sm_121a` CUDA correctness tests using `${CUDA_HOME:-/usr/local/cuda}/bin/nvcc` with the required cuBLAS/CUDA link flags; pass a test name to run one. | CUDA 13 toolkit, GB10 |
| `bench_cpu.py` | Benchmarks and exactness-checks CPU/host optimizations (`bench-cpu` subcommand): multi-threaded + pure-ASCII Tekken v15 tokenization, persistent `MaskPool` vs serial/scoped grammar masks, and batched multi-reader checkpoint shard reads. Runs with zero GPU allocation. Offline `--self-test`. | Python 3.10+, built engine, `MODEL_DIR` |
| `bench_load.py` | Compares cold HTTP serve startup time (spawn to `/health` and the logged `Loaded FP4 + MTP in ... s` line) between baseline and optimized binaries on an idle GPU, alternating variant order and recording binary hashes, switches and per-trial times. Offline `--self-test` uses fake servers. | Python 3.10+, built engines, idle GB10, `MODEL_DIR` |
| `check-cpu-opt.sh` | One-command verification runner: release build, full Rust unit suite, real-`tekken.json` tokenizer equivalence tests, checkpoint plan/upload tests, and `bench_cpu.py`. | Rust toolchain, CUDA 13 toolkit, `MODEL_DIR` |
| `plot_cpu.py` | Validates `cpu-bench.json`, `load-1.json` and `decode-ab-1.json` in a record directory and renders `cpu-opt.svg` (tokenizer speedups, MaskPool latencies, batched shard read throughput) and `full-model.svg` (cold serve load, decode tokens/s and TTFT change per workload). Standard-library SVG. Offline `--self-test`. | Python 3.10+ |
| `plot_decode.py` | Renders decode and first-token latency graphs from a decode CSV. Standard-library SVG; `--png` adds PNG when Pillow is installed. | Python 3.10+; Pillow only for `--png` |
| `SPARK.md` | Reproducible runbooks for the five Spark runs, including build commands, CUDA checks, decision thresholds, profiler notes, and receipt requirements. | Read with the tools above |

## Measured records

- `benchmarks/gb10-cpu-opt-2026-12-20/` records the Dec 20 CPU/host
  optimization benchmark (paged-context 1M build, `bench-cpu` via
  `tools/check-cpu-opt.sh`): multi-threaded + exact pure-ASCII Tekken v15
  tokenization (`16.29x` on `ascii_code_512k`, `10.71x` on
  `minified_json_128k`, `2.05-2.63x` on UTF-8 workloads), persistent
  `MaskPool` (`1.56-2.51x` vs scoped threads, `2.28x` vs serial at 8 masks),
  and coalesced multi-reader checkpoint reads (`60,585 -> 7,150` syscalls,
  `29.27 GiB/s` vs `18.86 GiB/s` warm serial), all verified exact. An
  idle-GPU follow-up measured cold serve load at 1.278x (38.844 to 30.384 s
  ready median) and full-model decode A/B exact with decode rates unchanged
  (-0.15% to +0.49%) and TTFT within -0.54% to +1.09%. Artifacts: raw CSVs
  and metadata, `cpu-bench.json/md`, `load-1.json/md`, `decode-ab-1.json/md`,
  and the `cpu-opt.svg` and `full-model.svg` graphs rendered by
  `tools/plot_cpu.py`.
- `benchmarks/nvfp4-gb10-2026-12-20/` is the final live HTTP service
  benchmark at commit `d67877b` on the running GB10 paged-context 1M,
  two-session NVFP4 best-decode server (the server was not restarted or
  stopped). Over 32 frontiers with 128 greedy tokens, fresh salts, zero
  cached tokens, 2,512-token warmup and automatic MTP, the run measured
  4,910.6 prefill tok/s, 114.29 decode tok/s and 7.012 s mean TTFT, with
  per-frontier medians 4,934.7 prefill tok/s, 114.22 decode tok/s and
  6.848 s TTFT. Raw `best-1.csv`, `best-1.meta.json`, `throughput.svg` and
  `throughput.png` are retained at the directory root.
- `benchmarks/nvfp4-gb10-2026-12-19/` is the live HTTP service benchmark
  on one DGX Spark GB10 at the 9.0.0 paged-context 1,048,576-position,
  two-session profile with NVFP4 cache. One fresh process per profile covered
  32 frontiers from 2K to 64K with 128 greedy tokens, zero cached tokens and
  the automatic MTP policy. Summary cells are the median of run means:
  best decode (sparse W2) 4,850.5 prefill / 103.61 decode tok/s; max prefill
  (sparse W2 off) 4,949.6 / 96.48. The only switch difference is
  `NANO_GB10_SPARSE_W2`; the 1M NVFP4 cache is 3,472,883,712 bytes per
  session (3.478x smaller than E4M3). Raw CSV, metadata, summary, tables and
  the SVG/PNG graph are retained at the directory root.
- `benchmarks/gb10-two-stream-2026-12-20/` records the final live streaming
  coding concurrency benchmark on the 9.0.0 paged-context 1M NVFP4 sparse-W2
  server at commit `d67877b`: one stream measured 106.93 decode tok/s and
  105.07 e2e tok/s; two concurrent streams measured 74.69 tok/s each and
  148.48 aggregate decode tok/s (1.39x aggregate speedup, 146.75 aggregate
  end-to-end tok/s), with 512 greedy coding tokens per stream across five
  groups per concurrency. The first-token median was 93.83 ms for one stream
  and 140.26 ms across two streams (range 93.61 to 187.85 ms). Raw CSV,
  summary JSON and SVG/PNG graphs are in that directory.
- `benchmarks/gb10-cuda-wave1-2026-12-20/` records the Wave 1 GB10 CUDA
  optimization A/B and `nsys` kernel diff (`f4bca25` vs `1bd0926`, paged 1M
  NVFP4, `best-settings.sh`): `fp4_tide` +6.68% (72.75 to 77.61 tok/s,
  -100.1 ms), `fp4_4k` +6.76%, `mtp3_tide` +4.24%, with `mix_nvfp4` dropping
  from 125.88 to 34.81 ms (3.62x) and exact greedy token/draft parity across
  all seven workloads.
- `benchmarks/gb10-decode-2026-12-19/` records all five GB10 CLI decode
  experiments on fixed prompts and workloads. The fifth run establishes the
  supported NVFP4 settings: `NANO_KV_CACHE=nvfp4` with the fast switches plus
  `NANO_GB10_SPARSE_W2=1`, fixed MTP depth 3. Against `fast` on NVFP4 it
  gained +6.64% tide, +6.95% code and +8.14% prose, with a repeatability
  floor of +6.52% and full-request savings of 97.7, 113.5 and 147.7 ms.
  First-token time rose by 22.2, 0.4 and 1.0 ms. Each run's report, host
  record, correctness lines, budgets, kernel table and counter summary are
  in `evidence/`; the combined `decode.csv` is at the directory root and can
  be plotted with `tools/plot_decode.py`.

Recommended Spark decode settings are exported by
`benchmarks/gb10-decode-2026-12-19/best-settings.sh`:

```sh
source tools/benchmarks/gb10-decode-2026-12-19/best-settings.sh
# Max-prefill suggestion on NVFP4 (lower decode, lower first-token latency):
unset NANO_GB10_SPARSE_W2
```

The script clears inherited unmeasured switches, exports NVFP4, native
experts, GB10 projections, kernels, shared INT4, pipeline, fusion, decode
attention, fused prefill and sparse W2, and sets `NANO_PDL=0`. Keep the
server MTP policy at its default (`Mode::Mtp` and `Mode::Mtp3` both report
depth 3). `NANO_GB10_EXPERT_REUSE` and `NANO_GB10_EXPERT_ROWS` stay unset:
neither cleared the screen. The live service benchmark uses the same block
with `NANO_GB10_SPARSE_W2=1` for best decode and without it for max prefill.

## HTTP context sweep and plot

Run `bench_sweep.py` against an idle authenticated server:

```sh
export NANO_BASE_URL=http://127.0.0.1:8024/v1
export NANO_API_KEY_FILE="$HOME/.config/nosia-nano/api-key"

python3 tools/bench_sweep.py --expect-cache nvfp4 --label best-nvfp4 \
  --commit "$(git rev-parse HEAD)" \
  --flags "release, FP4, MTP, paged-context, sessions=2, NVFP4, sparse-W2, fast" \
  --output run/best-1.csv --meta run/best-1.meta.json
```

Use a corpus large enough for the largest frontier. Without `--corpus` the
tool generates a deterministic tide-log corpus large enough for the requested
frontiers. The script rejects a busy server, an unexpected cache mode, a
cache hit, a token-count mismatch or a non-greedy finish. Its sidecar records
server version, commit, settings, cache mode and corpus SHA-256 without
credentials or local paths. For the final live service record, the running
server stays up and only the active sparse-W2 profile is measured; render
the single-sweep graph with `--single` (see below).

To render an optional two-profile campaign when separate profiles are
allowed, collect at least one CSV per prefix in one directory
(`run/best-1.csv`, `run/prefill-1.csv`) and run:

```sh
python3 tools/plot_bench.py --data run \
  --left-prefix best --right-prefix prefill \
  --left-label "Best decode: NVFP4 + sparse W2" \
  --right-label "Max prefill: NVFP4 fast (sparse W2 off)" \
  --title "Nosia Nano GB10 service throughput on NVFP4" \
  --heading "Nosia Nano GB10 NVFP4 service throughput"
```

The tool validates equal frontiers and prompt counts, rejects cached
requests, writes `summary.json` (including TTFT), `tables.md` and
`throughput.svg`, and draws a three-panel graph (prefill, decode and TTFT)
with median curves and min-max bands. A `run/plot.json`
file can override titles, labels, prefixes, colors and footer lines. For one
sweep:

```sh
python3 tools/plot_bench.py --single run/best-1.csv -o run/best-1.svg
```

## Offline Spark decode comparison

`spark_decode.py` drives the engine's `batch` mode, one fresh process per
profile, two reversed-order passes, and 128 greedy tokens per request. It
defaults to the five-profile adaptive comparison; `--expert-rows` and
`--sparse-w2` select fixed MTP depth 3 comparisons. It validates engine
identity, settings logging, greedy token IDs, draft counts, timing
consistency, and memory budgets before writing `report.md`.

Prepare binaries as described in `SPARK.md` (five runs; the fifth run builds
`target/spark/nosia-nano` from the current commit and
`target/spark/nosia-nano-previous` from the previous commit, plus the CUDA
test binaries listed in the runbook), then:

```sh
export MODEL_DIR=/absolute/path/to/checkpoint
python3 tools/spark_decode.py --self-test
python3 tools/spark_decode.py --sparse-w2 --model "$MODEL_DIR" --output receipts/decode
# Optional profilers, after the clean timing run:
python3 tools/spark_decode.py --sparse-w2 --trace --model "$MODEL_DIR" --output receipts/trace
python3 tools/spark_decode.py --w2-counters --model "$MODEL_DIR" --output receipts/counters-retry
```

For the earlier PDL comparison, `spark_pdl.py` clears inherited `NANO_*`
settings for child processes, runs `NANO_PDL=0`, `1`, `1`, `0`, and writes
`report.md` with target-only and adaptive-MTP decode rates, first-token
timing, prefill rates, and draft counts. Run `python3 tools/spark_pdl.py
--self-test` offline.

## Full Spark runner

`check-spark.sh` requires the extracted experiment or checkout with
`target/spark/` binaries and `MODEL_DIR` set. It writes one
`receipts/spark-<UTC>/` directory per run:

```sh
export MODEL_DIR=/absolute/path/to/checkpoint
bash tools/check-spark.sh                 # PDL experiment
bash tools/check-spark.sh --decode        # adaptive five-profile comparison
bash tools/check-spark.sh --expert-rows   # fast vs paired rows
bash tools/check-spark.sh --sparse-w2     # NVFP4 fast/prior-sparse/sparse-w2
```

Before the GPU work it checks the host via `scripts/host.sh`, verifies the
checkpoint manifest, and records engine hashes and commit plus test sources
in `host.txt`. It runs `test_graph`, `test_low`, and the mode's mixer, expert
and model checks. During decode modes it samples `gpu.csv` and, after clean
timing, runs optional Nsight Systems and Nsight Compute collection. `--decode`
uses sparse/adaptive checks; `--sparse-w2` additionally runs `test_nvfp4`,
`test_prompt`, `test_decode_heads`, and `test_expert_decode`, and requests the
supported L1TEX global load sector metric for W2 counters. If Nsight Compute
cannot run without GPU counter access, keep `nsys` traces and timing files
and rerun the counter command with access as noted in `SPARK.md`. Inspect
`nsys.log` and `ncu.log` for collection failures; profiler timing is kept
separate from clean decode timing.

## Concurrent coding streams

`bench_streams.py` drives one or two simultaneous streaming
`/chat/completions` requests with the same coding prompt, fresh cache salts,
greedy decoding, `ignore_eos` and a fixed output count. It checks server
session count, NVFP4 and best decode switches, idle state, zero cached prompt
tokens, server counters and identical response digests:

```sh
export NANO_BASE_URL=http://127.0.0.1:8024/v1
export NANO_API_KEY_FILE="$HOME/.config/nosia-nano/api-key"
python3 tools/bench_streams.py --self-test
python3 tools/bench_streams.py --tokens 512 --repeats 5 \
  --output-dir tools/benchmarks/gb10-two-stream-2026-12-20 \
  --label two-stream-coding-final
```

It writes per-request `streams.csv`, `summary.json` and `streams.svg`
(standard library SVG). Decode throughput counts tokens after the first
token; aggregate decode throughput divides summed decoded tokens by the
overlap span from earliest first token to latest completion. The tool needs
at least two server sessions and rejects busy or mismatched servers.

## CUDA kernel diagnostics and A/B

Use `cuda_diag.py` and `check-cuda-tests.sh` when iterating on CUDA kernels:

```sh
python3 tools/cuda_diag.py --self-test
bash tools/check-cuda-tests.sh                  # all 11 sm_121a CUDA tests
bash tools/check-cuda-tests.sh test_fusion      # single test

source tools/benchmarks/gb10-decode-2026-12-19/best-settings.sh
python3 tools/cuda_diag.py profile --engine target/release/nosia-nano \
  --model "$MODEL_DIR" --output /tmp/nsys-opt/fp4_tide
python3 tools/cuda_diag.py summary /tmp/nsys-opt/fp4_tide.sqlite
python3 tools/cuda_diag.py diff /tmp/nsys-base/fp4_tide.sqlite /tmp/nsys-opt/fp4_tide.sqlite
python3 tools/cuda_diag.py ab --base /tmp/nosia-nano-baseline \
  --opt target/release/nosia-nano --model "$MODEL_DIR" --require-exact
```

`summary` and `diff` isolate one request by its starting non-graph `embed`
launch (`--embed-index 2` selects the second request of a two-chunk `TIDE`
prompt).

## Decode graphs

`plot_decode.py` reads a decode CSV with columns `run`, `profile`, `case`,
`median_decode_tok_s`, and `first_token_ms`. It writes grouped decode and
first-token bar charts:

```sh
python3 tools/plot_decode.py --self-test
python3 tools/plot_decode.py \
  --csv tools/benchmarks/gb10-decode-2026-12-19/decode.csv --png
```

`--png` requires Pillow; the SVG output requires only the standard library.

## Interpreting the measurements

- Decode rates are medians after warmup. A pass is the median of three
  measured repetitions per profile and workload in one process; the overall
  value is the median across both reversed-order passes.
- The repeatability floor is the smallest median decode change across the
  MTP workloads and both passes of a run. The 5% screen is a suggested
  threshold for further testing; also check full-request median time and
  first-token latency separately.
- Compare equal launch counts in kernel traces and keep trace overhead out of
  the timing table. Nsight Compute L1TEX sectors count global load traffic
  including cache hits; DRAM traffic is not reported on this GB10 query.
- The live service record benchmarks only NVFP4 profiles on the current
  paged 1,048,576-position build; the source default remains E4M3. Decode
  rates in `benchmarks/gb10-decode-2026-12-19/` are fixed-MTP-3 CLI medians
  from the 270,336-position build, while the live service record uses HTTP
  serve with the automatic MTP policy; report them separately and do not
  mix their values.

Run the offline checks in `scripts/check-cpu.sh` with:

```sh
bash scripts/check-cpu.sh
```

The self-tests of `bench_sweep.py`, `bench_streams.py`, `plot_bench.py`,
`spark_decode.py`, `spark_pdl.py`, `cuda_diag.py`, `plot_decode.py`,
`bench_cpu.py`, `bench_load.py` and `plot_cpu.py` require no server, model or
key.
