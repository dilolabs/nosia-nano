# Nosia Nano releases

## 9.0.0 — 270K and 512K candidate
- Record the December 20 GB10 live service benchmark on commit `2091edd`
  (Waves 1-3 CUDA optimizations) at the paged 1M NVFP4 two-session profile:
  best decode measured 4,919.4 prefill tok/s, 114.22 decode tok/s and 7.002 s
  TTFT; max prefill (sparse W2 off) measured 5,166.1, 106.67 and 6.662 s.
  Against the December 19 record this is +1.42% prefill, +10.24% decode and
  -1.33% TTFT for best decode and +4.37%, +10.56% and -4.13% for max prefill.
  Extend `tools/plot_bench.py` to include `first_token_sec` (TTFT) in
  `summary.json`, `tables.md` and a third graph panel; add raw CSVs, metadata,
  summary, tables, SVG and PNG under `tools/benchmarks/nvfp4-gb10-2026-12-20/`
  and reference them from `BENCHMARK.md`, `README.md` and `tools/README.md`.

- Fix fast-block attention for resumed unaligned prefixes within and crossing
  `WINDOW` (2048 tokens). `Gemm::attend` in `cuda/prefill.cuh` now takes a
  dense `prefix` offset so resumed suffixes ending within `WINDOW` attend over
  `prefix + n` cached keys instead of reading stale `dsa->selected` entries;
  `Engine::index_rows` and `first_pair_attention` in `cuda/engine.cu` and
  `cuda/sparse.cuh` now handle `0 < position < WINDOW` blocks crossing `WINDOW`
  by computing selection only for post-`WINDOW` rows and splitting dense prefix
  vs sparse suffix attention. Added native BF and NVFP4 tests for dense-prefix
  attention (`cuda/test_prompt.cu`) and cross-`WINDOW` prefix attention
  (`cuda/test_first_pair.cu`). Aligned `2048->2051` and `8192->8195`
  continuations match one-shot cold outputs; unaligned `883->886` and
  `883->2100` match identically across warm, peer and cross-slot fork at the
  same kept boundary while reporting one-shot cold separately (pure cold
  `prompt_logprobs=0` shifted by 9.4021 at 887, 12.8062 at 889 and 19.8096 at
  900/1024 on 886-token prefix, matching the reference-documented FP
  chunk-width caveat in `docs/knowledge/memory/partial-reuse.md`). Updated
  `gpu_unaligned_prompt_end_resume` and `tests/cache_diag.py` (plus
  `--self-test`) to match this contract.

- Resume text continuations from a non-window-aligned prompt-end checkpoint.
  `Prompt::token_hit` in `src/scheduler.rs` accepts an unaligned checkpoint
  only for exact replay or when it is the source prompt's own end
  (`end == source prompt length`) and the immutable prefix IDs match, while
  rejecting unprovable or out-of-prefix checkpoints; image, score, salt and
  client guards and aligned checkpoint behavior are unchanged. Admission
  records the reused 883 prompt-end state as exact and reports actual cached
  and computed tokens; the engine's PHASE 20 state validation covers restore
  and cross-slot clone. Scheduler unit tests cover 883 exact, 883+3
  continuation, pre-checkpoint mismatches, unaligned non-end rejection and
  aligned controls, and update existing fixtures that expected the final
  unaligned checkpoint to be unusable. `tests/cache_diag.py` now requires
  883+3 cached=883 computed=3 and adds a fresh-salt cold-vs-resumed parity
  check for the 886-token continuation (temperature 0, seed 42, identical
  completion text), with the named FP chunk-boundary caveat documented and
  its `--self-test` extended for the new assertions. README and CHANGELOG
  describe the enabled behavior.

- Validate resumable non-window-aligned prompt-end checkpoints in the CUDA
  engine. `nc_part` accepts an unaligned resume only with `resume=1`, an
  existing saved bank at the offset, ready or cloned session state,
  `offset <= seq.exact` for an unaligned offset and matching saved prefix
  IDs; score prefills and image patches stay rejected. `nc_clone_prefix`
  accepts unaligned lengths only from an existing source bank at or below
  `seq.exact` with paged NVFP4 coverage, and clears destination checkpoint
  state on any validation, allocation or copy failure, mirroring the
  llama.cpp `state_read` failure clearing at `56e2e3`
  (`src/llama-kv-cache.cpp:2535-2536`,
  `src/llama-memory-recurrent.cpp:955-956`). Checkpoint planning
  keeps source banks and the new prompt end only, never shifted-grid
  intermediates, and exact replay is not re-saved. Audited the saved state
  as the reference K contract: `state[GDP_BANK]`, `history[TAP_BANK]`,
  `last[D]` and `logits[VOCAB]` only at the exact prompt end
  (`ds4_ds41_kvreuse.inc:174-356`); K/V and DSA rows stay in the session or
  paged mapping, DSA selection rows are recomputed per block, and the MTP
  pair is rebuilt on resume. Added model-free CUDA tests for the 883->886
  plan, NVFP4 row copies across a 131072-row VMM tile boundary, reserve
  grow/trim around an unaligned start, saved-bank byte lengths, unaligned
  exact replay and failure paths, an ignored full-model token/logit parity
  test, and a host planner unit test. Documented the FP chunk-boundary caveat.

- Classify each admitted request's prefix reuse decision at admission as
  `cold`, `exact`, `partial` or `fork`, and each cold miss as
  `no-checkpoint`, `salt-or-client-mismatch`, `image-uncacheable`,
  `score-fresh-prefill` or `partial-final-unusable-for-continuation`, mirroring
  the reference `ReuseTaken`/`ReuseMiss` contract. Export
  `nosia_prefix_reuse_requests_total{kind}` and
  `nosia_prefix_miss_total{reason}` on `/metrics` without prompt text or
  client identifiers; keep existing usage fields and `vllm:` counters
  unchanged. `tests/cache_diag.py` now asserts the label deltas for exact
  replay, aligned continuation, partial edits, the active-source fork, the
  fresh-salt miss, the score miss, the no-checkpoint short cold prompt and the
  883-token prompt-end reuse path (continued in the item above).

- Add `tests/cache_diag.py`, a live prefix cache reuse and miss diagnostic
  over HTTP. It measures cold prefill, exact replay, an aligned continuation,
  descending partial edits, fresh-salt and `prompt_logprobs=0` score misses,
  active-source fork clone timing and the 883-token prompt-end continuation
  case; it checks `/metrics` counter deltas against every response usage and
  prints a JSON report with cached, computed, first-token and total timings
  plus cold-vs-warm speedup. Run it on an idle two-session server with
  `NANO_BASE_URL`, `NANO_API_KEY_FILE` and
  `python3 tests/cache_diag.py --prompt-tokens 8192 --output cache-diag.json`;
  its `--self-test` is registered in `scripts/check-cpu.sh` and `check.sh`.

- Add `tools/bench_streams.py` and the
  `tools/benchmarks/gb10-two-stream-2026-12-19/` live two-stream coding
  benchmark. On the 9.0.0 paged-context 1,048,576-position NVFP4 sparse-W2
  server, one stream measured 102.21 decode tok/s; two concurrent streams
  measured 71.65 per stream and 142.54 aggregate decode tok/s (1.39x
  aggregate speedup, 140.71 aggregate end-to-end tok/s), with a 153.06 ms
  median first-token latency across two streams. Records include CSV, JSON,
  SVG and PNG graphs.

- Add opt-in `NANO_PDL=1` graph edge rewrite with programmatic dependent
  launch registration for decode kernels; keep PDL off by default. The
  single-client GB10 comparison measured +0.76% target-only and +0.16%
  adaptive MTP, below the 3% criterion.
- Add opt-in GB10 decode switches `NANO_NATIVE_EXPERT=1`,
  `NANO_GB10_PROJECTIONS=1`, `NANO_GB10_KERNELS=1`, `NANO_SHARED_INT4=1`,
  `NANO_GB10_PIPELINE=1`, `NANO_GB10_FUSION=1`,
  `NANO_GB10_DECODE_ATTENTION=1` and `NANO_FUSED_PREFILL=1`; the fast
  profile gained +6.45% target-only and +8.77%/+7.89%/+8.36% on the tide,
  code and prose adaptive-MTP cases. Keep paired rows and cross-token reuse
  off: both were measured and neither cleared the 5% screen.
- Improve the NVFP4 cache decoder and add opt-in in-place sparse W2
  (`NANO_GB10_SPARSE_W2=1`) with GB10 expert kernels and a packed four-row
  verifier. The fifth GB10 run measured +6.64% tide, +6.95% code and +8.14%
  prose on NVFP4 against the fast profile with a +6.52% repeatability floor,
  a 97.38% L1TEX global-load-sector reduction, 140.31 us four-row W2 kernel
  time, and identical memory budgets. First-token latency is reported
  separately; the max-prefill suggestion on NVFP4 leaves sparse W2 off.
- Add `tools/plot_decode.py` and the
  `tools/benchmarks/gb10-decode-2026-12-19/` record with all five GB10
  decode experiments, raw CSV, settings, budgets, correctness and profiler
  evidence. `tools/plot_decode.py` renders bar graphs from a decode CSV.
  `tools/README.md` documents every benchmark tool and how to reproduce
  each measurement.

- Add `NANO_KV_CACHE=nvfp4` alongside the default `e4m3` cache. Pack 16-value
  sub-blocks with UE4M3 scales and E2M1 nibbles in 36 bytes, following the
  llama.cpp `block_nvfp4` reference. Store K/V rows in 288 bytes and DSA keys
  in 80-byte strides, reducing the 1M session cache from 11.25 GiB to
  3.234375 GiB.
- Quantize cache writes, prefix copies, reserve growth and paged mappings in
  both layouts. Read paths dequantize NVFP4 values to BF16 before the existing
  MMA, WMMA and cuBLAS kernels, verified bitwise against a dequantized oracle
  for decode, prefill, sparse attention, first-pair and DSA selection.
- Derive paged VMM tile rows from the runtime row size: 131,072 rows and
  414 MiB per NVFP4 mapping instead of 8,192 rows. Export
  `nosia_nvfp4_kv_enabled` and report the selected layout in
  `vllm:cache_config_info`.
- Document the two intentional deviations from llama.cpp: one switch for
  K/V and DSA instead of separate `-ctk`/`-ctv` arguments, and
  dequantize-to-BF16 reads instead of Q8 dot-product and FP4 paths.
- Add `scripts/start-engine.sh` to start, stop, restart, check or show logs
  for the native paged engine with port, bind, session and cache options.
- Add `tools/bench_sweep.py` and `tools/plot_bench.py` for live HTTP
  context sweeps and throughput graphs. The current 9.0.0 service benchmark
  at 1,048,576 paged context, two sessions and `NANO_KV_CACHE=nvfp4` covers
  32 frontiers from 2K to 64K: best decode (`NANO_GB10_SPARSE_W2=1`)
  measured 4,850.5 prefill and 103.61 decode tok/s; the max-prefill profile
  (sparse W2 off) measured 4,949.6 and 96.48. The mode stays opt-in with
  E4M3 default because the cache layout is selected explicitly. Raw CSV,
  metadata, summary, tables and the throughput graph are kept under
  `tools/benchmarks/nvfp4-gb10-2026-12-19/`.
- Keep `scripts/check-cpu.sh` clean under shellcheck 0.9.0 by rewriting two
  misleading conditionals in `install.sh` and `scripts/start-engine.sh`, and
  skip the single-position ragged combination in the NVFP4 decode-head test
  that the device API does not support. The paged memcheck and initcheck
  suites pass with zero errors.
- Check a host with `./install.sh --check` and an installation with
  `nosia-nano doctor`. Add `--profile auto` for capacity-based installation
  and `./install.sh --update` to retain the selected model and profile.
- Build local ARM64 images from a specific revision and use
  `NANO_IMAGE_PREFIX` in Compose. The image workflow has read-only permissions.
- Expose a host-only `budget` command across profiles. Test four additional
  retrieval depths separately from the matched 512K/1M comparison.
- Add opt-in `NANO_SPLIT_MTP=1` and `NANO_PREFIX_POLICY=tail`. The default
  scheduling, cache policy and experimental status of 1M are unchanged.
- Extend the local agent scenarios, compare fidelity receipts offline and
  preflight 24-hour endurance runs before sending inference requests.
- Require the split MTP and tail policy metrics in 9.0 benchmark receipts.
  Verify all four archive positions, original and replayed token IDs and
  independently decoded answers for the experimental context comparison.

## 8.0.0 — Experimental context candidate

- Add an opt-in `1m-experimental` Docker build and `paged-context` Cargo
  feature. Keep the 270K native and 512K Docker defaults.
- Map K/V and DSA storage on demand at stable virtual addresses. Limit this
  profile to two sessions, check the full budget at startup and release
  unused suffixes at idle. Export mapped bytes and retired slots.
- Test CUDA mapping recovery, prefix copies and the final address without
  weights. Add isolated full-model comparisons and phase memory sampling.
  The 1M profile still needs hardware and quality qualification.
- Carry over the optional GB10 projection, fusion and first-window prefill
  paths. Preserve the original checkpoint positions, including checkpoints
  inside a 4,096-token block. Keep all three options disabled by default.
- Add opt-in GB10 attention kernels for target and draft decoding. Verify
  their scores and outputs at the end of paged storage. Keep the first
  2,048-token scheduling boundary when another request is already waiting
  or active, even if first-window grouping is enabled.
- Validate the acceleration metrics for each candidate revision. Recheck
  SDK streaming and request limits with the Rust HTTP handler and simulated
  model outputs on all three profiles.
- Reject impossible proposal counts in the context comparison. Withhold
  energy estimates if a sample lacks a GPU process ID. Test the benchmark,
  agent and endurance command lines with isolated fixtures.

## 7.9.0 — Endurance candidate

- Record four concurrent HTTP workloads and periodic server, GPU memory
  and power readings. Recompute the report offline from timestamped JSONL.
- Require 24 hours of measured four-way overlap, full long-prompt replays,
  valid edited checkpoints and consistent counters. Short runs are labelled
  separately. A full hardware run is still pending.

## 7.8.0 — Agent evaluation candidate

- Check streamed lookup, invoice and recovery tasks on Chat and Responses.
  Verify tool inputs, replay history and compare strict answers with fresh
  challenges. Keep generated content and call identifiers out of reports.
- Report accuracy, latency and usage per task. Exclude malformed responses
  from token counts and keep failed attempts in the accuracy denominator.

## 7.7.0 — Benchmark candidate

- Prepare, collect and validate one candidate run of all seven SparkModelBench
  lanes. Bind the run to the commit, model, profile and sampling parameters.
- Check timing, transcripts, benchmark summaries and checksums offline.
  Keep incorrect answers and timeouts visible. A new measured score is pending.

## 7.6.0 — Compatibility and distribution candidate

- Add independently sampled choices, indexed streaming, aggregate usage and
  atomic admission to Completions and Chat Completions.
- Check responses to SDK tool requests, history, interrupted streams and
  selected draft 2020-12 schemas. Accept integral decimal size bounds.
- Separate hosted ARM64 CPU checks from manual trusted GB10 checks.

## 7.5.0 — Shared service candidate

- Add reloadable inference and metrics scopes with independent credentials.
  Partition prompt reuse by authenticated client and cache salt.
- Account for concurrent requests and reserved tokens, return 429 on quota
  exhaustion and balance short interactive work with older requests.
- Expose `/ready`, aggregate quota rejections and the drain state. SIGINT
  and SIGTERM allow admitted requests to finish up to a configured deadline.
- Keep the single-key deployment as the default. See [shared access and
  rotation](README.md#shared-access-and-rotation) for the Compose overlay.

## 7.4.0 — Agent performance experiments

- Add a bounded, opt-in cache of compiled JSON grammars and validators.
  Keep the mutable parser and generated bytes private to each request.
- Stage MTP proposals before applying the grammar mask. Commit the verified
  prefix and restore recurrent state on rejection before streaming.
- Offer exact partial top-k selection for advanced sampling, concurrent
  mask preparation and a two-bank prefix policy for comparison.
- Add opt-in hierarchical top-k for ordinary sampling, fused NVFP4 prefill
  and native FP4 expert decoding. Compare against the original kernels
  using the same seeds and prompts.
- Export separate compilation, mask, control upload and prefix copy timings.
  Add fixed-seed token comparisons and a 500K checkpoint benchmark.
- Existing deployments retain the 7.3 defaults. See the [startup
  options](README.md#agent-performance-options) for controlled experiments.

## 7.3.0 — Structured generation and prefix reuse

- Constrain JSON objects, supported JSON Schemas and strict tool arguments
  with a per-token CUDA mask. Force a function by name or require a tool.
  Automatic tool calls check the declared name and JSON object before success.
- Add `min_p`, repetition, frequency and presence penalties, `logit_bias`
  and generated log probabilities with up to 20 alternatives.
- Serve stateless `POST /v1/responses`, including named SSE events,
  reasoning, function calls, structured output and token usage.
- Reuse verified intermediate checkpoints after prompt edits. Preserve
  `cache_salt` separation, fresh prompt scoring and per-request sampling.
- See the [API examples](README.md#structured-output) and
  [roadmap through 8.0](ROADMAP.md).

### Upgrading from 7.2.2

Keep the same model, credentials, addresses and context profile. The new
grammar and validation crates are pinned in `Cargo.lock`. For offline
source builds, refresh the Cargo cache with `cargo fetch --locked` first.
Reinstall native builds with the same options. For Docker, build with
`docker compose build nano`, wait for active requests to finish and run
`docker compose up -d --no-build --wait --wait-timeout 240 nano`.

Review clients that send extra generation controls: unsupported options
can now return HTTP 400. Check the terminal status before using streamed
JSON or executing a tool. Dynamic controls can reduce speculative throughput.
Existing clients can omit the new options to keep the default decoding path.

## 7.2.2 — 2026-12-18

- Both completion endpoints and `batch` support CUDA `top_k` and `top_p`
  filtering. Set a positive temperature and use either filter or both.
  Nano limits the candidate count first, then applies the probability
  threshold to the remaining tokens. See [sampling options](README.md#temperature-and-seeds).
- Requests without filters keep the 7.2.1 sampling path. Temperature zero
  remains greedy. Invalid filter values now fail validation even at zero.
- See the [512K filtered sampling results](BENCHMARK.md#722--filtered-sampling)
  for one and two concurrent streams.

### Upgrading from 7.2.1

Keep the checkpoint, API key and profile. To reproduce the previous sampling
behavior, omit both filters or set `top_k: 0` and `top_p: 1`.

- **Docker:** use the 7.2.2 source tree with your existing `.env` and Compose
  file selection. Run `docker compose build nano`. Once requests finish, run
  `docker compose up -d --no-build --wait --wait-timeout 240 nano`.
  Allow about a minute for the model to reload on GB10.
- **Native:** stop the old server and rerun `./install.sh` with the same
  prefix and model directory. Use the ARM64 archive for 270K or build from
  source with `--long-context` for 512K. Source builds require the CUDA 13
  toolkit with CUB and cuRAND headers. Check `nosia-nano --version` before
  restarting the server.

## 7.2.1 — 2026-12-18

- Both completion endpoints and `batch` support CUDA temperature sampling
  from 0 to 2, with an optional signed integer `seed`. Zero and omitted
  temperatures keep greedy decoding. MTP verifies proposals against the
  sampled target, including when concurrent requests use different settings.
- Use `temperature: 0.7`, `top_p: 1` and thinking enabled for sparkDash
  DecodeBench. Leave `top_k` unset. Each request still produces one choice.
  See [temperature and seeds](README.md#temperature-and-seeds).
- See the [512K DecodeBench results](BENCHMARK.md#721--sparkdash-decodebench)
  for one and two concurrent streams.

### Upgrading from 7.2.0

Keep the existing checkpoint, API key and profile. For Docker, use the same
Compose files and `.env`. Run `docker compose build nano`, then
`docker compose up -d --no-build --wait --wait-timeout 240 nano` once
requests have finished. The service reloads the model during the upgrade.

For a native installation, stop the old server and rerun `./install.sh`
from the new distribution with the original options. Building from source
requires the CUDA 13 toolkit with cuRAND headers. The prebuilt archive is
for 270K; use `--long-context` from source for 512K.

## 7.2.0 — 2026-12-18

### Serving

- Run the Rust/CUDA FP4 + MTP engine on DGX Spark GB10 with Docker Compose.
  Compose defaults to 524,288 tokens and four sessions. Set `NANO_PROFILE=270k`
  for 270,336 tokens and up to eight sessions.
- Choose `--long-context` when installing from source to reserve two to four
  512K caches at startup. `NANO_SESSIONS` controls concurrency. The context
  budget includes the prompt, tools and output.
- Stream function calls over SSE, including incremental JSON arguments, stable
  call IDs and optional usage statistics. See the [OpenCode setup](README.md#tool-calls-and-opencode).
- Read Prometheus counters, gauges and latency histograms at `/metrics` and
  identify the engine at `/version`. The sparkDash integration test runs
  separately from the dashboard.

### Upgrading from 7.1

- The native binary archive retains the 270K profile and loopback port `18765`.
  Use the source archive for Docker or a native 512K build. Both profiles use
  the same checkpoint as 7.1. Weights and API keys are excluded from the archives.
- Compose publishes `127.0.0.1:8888` by default. Generate a key before starting
  it and configure clients to send `Authorization: Bearer <key>`. Native
  non-loopback binds also require `NANO_API_KEY_FILE`. With authentication
  enabled, only `GET /health` is public. HTTP headers and bodies must arrive
  within 30 seconds; generation can take longer.
- Stop the previous server and any relay on the selected port before starting
  Compose. See [installation and LAN access](README.md#docker-compose) and the
  [native and Docker measurements](BENCHMARK.md#720--native-and-docker).

## 7.1.0 — 2026-12-18

Native Linux AArch64 distribution for DGX Spark GB10 with FP4 prefill,
speculative decoding, prefix caching and up to eight concurrent sessions.
See the [original SparkIndex results](BENCHMARK.md#71--sparkindex-21).
