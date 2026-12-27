# Nosia Nano releases

## 10.3.0 — Anthropic Messages and GB10 decoding

- Serve [Anthropic Messages](README.md#anthropic-messages) locally at
  `POST /v1/messages` with streaming, inline images and client tools.
  Count input tokens with `POST /v1/messages/count_tokens`.
- Combine JSON output with optional tools in Chat Completions and Responses.
  Include the response schema in the prompt when a JSON reply is allowed.
  It counts toward input tokens. Limit whitespace between JSON tokens.
- Set `NANO_SERVED_NAME` to report a model alias. Clients can still use the
  original model ID.
- On GB10, overlap mixer and expert work during eligible decode steps.
  Native experts process two W1 rows per warp in batched target decoding.
  When text repeats, verify up to seven draft tokens at once.
- Add [opt-in settings](README.md#agent-performance-options) for speculative
  `min_p` sampling (`NANO_FAST_MIN_P`), sparse expert decoding
  (`NANO_GB10_SPARSE_W2`) and higher precision (`NANO_PRECISE_PREFILL`
  and `NANO_Q8_DECODE`). All four default to off.
  See [measurements](BENCHMARK.md).

Contributors: Cyril Blaecke and Oleksandr Leushchenko.

## 10.2.0 — GitHub installer and native user service

- [Install from GitHub Releases](README.md#quick-start) or run `./install.sh --service`
  from an archive. Start, stop and restart the systemd user service with
  `nosia-nano`. Startup is manual. Uninstall keeps weights, settings and keys.
- `nosia-nano update` verifies the latest release, keeps the selected profile
  and restarts only a running service. If startup fails, the installer tries
  to restore the previous version and checks readiness.
- The default API port changes from `18765` to `8888`. Compose now pulls the
  published 10.1.0 images from GitHub Container Registry and sets port `8888`
  explicitly. The inference engine is unchanged.

## 10.1.0 — Prefix reuse for continuations and images

- Resume from the end of a saved prompt, including prompts shorter than
  2,048 tokens. Appending three tokens to an 883-token prompt now reports
  883 cached tokens and prefills only the three new tokens ([#5](https://github.com/dilolabs/nosia-nano/issues/5)).
- Reuse verified checkpoints across image and tool turns. Match image bytes
  and positions, skip fully cached frames and reprocess a frame when the
  checkpoint falls inside it ([#4](https://github.com/dilolabs/nosia-nano/issues/4)).
- Prefill uses consistent reduction orders across prompt splits. Rounding
  and generated tokens can differ from 10.0.0. See the [cache checks](BENCHMARK.md#1010-prefix-cache-checks).

## 10.0.0 — Native vision and GB10 prefill

- Send up to four PNG, JPEG or WebP images through Chat Completions,
  Responses or OpenCode. The server loads the checkpoint's vision encoder
  on first use. Text prompts retain prefix reuse; image prompts bypass it.
- On the 270K profile, process eligible cold text in passes of up to 8,192
  positions. Keep 2,048-token checkpoints and limit the first pass to 4,096
  positions when several sessions share the server.
- Overlap the FP32 recurrence with routed experts, fuse attention scoring
  and softmax, and parallelize sparse key selection. The engine sources
  match `f65c0c395e84`. See [measurement scope](BENCHMARK.md#1000-engine-baseline).
- Add opt-in `NANO_GROUP_PREFILL` and `NANO_WIDE_MTP` for the 270K build.
  Both default to off. Docker still defaults to 512K with four sessions.
  The separate 1M build remains experimental.

## 9.0.0 — 270K and 512K candidate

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
