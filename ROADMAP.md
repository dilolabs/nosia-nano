# Nosia Nano roadmap

The target remains one DGX Spark GB10. Each milestone must keep the standard
270,336-token and long 524,288-token profiles usable. The dates and thresholds
for future releases depend on measurements on that hardware.

## 10.2 candidate and remaining qualification

On an idle GB10, exercise the [public installer](README.md#quick-start) with
the full model. Check readiness, inference, draining an active stream on
shutdown and recovery after an unsuccessful service update.

The [10.1.0 cache checks](BENCHMARK.md#1010-prefix-cache-checks) cover prompt
extensions inside and across a window. On an isolated GB10, compare live
continuations with cold requests and measure time to first token for short
appends, image prompts and tool turns.

The [10.0.0 engine baseline](BENCHMARK.md#1000-engine-baseline) includes
native vision and the cold text optimizations verified on the full model.
Qualify the 270K × 8 build with all seven SparkModelBench v2 lanes.
Targets: over 7,500 tokens/s at cold 32K, at least 100 tokens/s for decode,
220–240 aggregate tokens/s with eight clients, Quality 12/12 and SparkIndex
above 90. Report visible output separately from reasoning.

Keep the 512K × 4 service profile, text prefix reuse and authenticated
metrics. Measure vision cache isolation, 24-hour endurance and the
experimental 1M profile separately.

## 9.0 milestones

The [8.0 benchmark](BENCHMARK.md#80-profile-guide) is the comparison point.
The 9.0 candidate keeps the 270K and 512K profiles. Split MTP, the tail
policy and the 1M build remain opt-in experiments. The numbers below are
targets for repeatable measurements on one isolated GB10.

| Priority | Candidate or check | Remaining hardware gate |
|---|---|---|
| Developer experience | Native preflight, automatic profile, budget, doctor, upgrade and local ARM64 images | Repeat on a clean Spark with an empty model cache before distribution |
| 8.1 concurrency | [Split MTP verification](BENCHMARK.md#8182-experiments) in bounded groups | Check IDs and latency at widths 5–8. Target 220–240 aggregate tokens/s at eight clients and report visible output separately |
| 8.2 prefill and cache | Six snapshots biased towards late edits, measured against adaptive reuse | Check warm/cold equivalence at 500K. Optimize cold prefill separately towards 5,800 tokens/s at 32K |
| 8.3 agents | [Extended Chat and Responses tasks](README.md#agent-tasks) | Run on real weights, then the unchanged public protocol. Target Quality 11–12/12 and SparkIndex above 90 |
| 8.4 fidelity | [Matched receipt comparison](tests/fidelity_compare.md) | Acquire an independent high-precision reference with the same model, tokenizer and corpus |
| 8.5 reliability | [Read-only preflight and four-client stress](README.md#four-client-endurance) | Validate a full 24-hour trace with exclusive GPU power attribution |
| 9.0 context | [Matched 512K/1M and multi-depth probes](BENCHMARK.md#full-model-comparison) | Qualify full-model retrieval, latency, memory, recovery and isolation before enabling 1M |

Keep the 8.0 defaults until a candidate passes both correctness and performance
checks. Compare one option at a time, retaining the exact revisions, build
flags, driver, token IDs, cache state and raw reports for every trial.

## 7.3 — Structured generation and prefix reuse

- Constrain JSON objects, supported JSON Schemas and strict tool arguments
  during CUDA token selection. Support required and named functions.
- Add `min_p`, repetition, frequency and presence penalties, `logit_bias`
  and generated token log probabilities.
- Provide stateless `/v1/responses` with streaming. Reuse earlier portions of
  edited prompts and share verified prefixes across sessions.
- Check that truncation and invalid tool calls never signal successful
  execution. Compare cached results with cold requests under the same seed.

## 7.4 — Faster agents

The candidate includes [independent switches](README.md#agent-performance-options)
and keeps the 7.3 algorithms by default. Qualification requires fixed-seed
equivalence and repeated performance gains on an idle GB10. The isolated
HTTP comparisons and raw-token tests are described in the README.

On the 512K × 4 test server, the projected sparse, joined and tuned
attention configurations cleared the throughput thresholds on all six
workloads against 7.3.0. The additional attention optimization alone
fell short of 3% against the previous configuration. See
[the measurements and concurrency limits](BENCHMARK.md#74-gb10-results).
These measurements apply to the specified 7.4 builds. Repeat the comparisons
on the eventual release candidate before changing any defaults.

- Measure grammar compilation time, mask computation, CUDA transfers and
  time to first token separately. Cache immutable compiled grammars within
  a memory budget. Keep parser state private to each request.
- Restore speculative verification for constrained requests by advancing
  a temporary grammar for each proposal and committing only the accepted
  prefix. Test equivalence with one-token decoding, including mixed batches.
- Benchmark partial top-k selection and parallel mask processing. Keep the
  existing full-vocabulary implementation as a correctness reference.
- Compare checkpoint policies on edits at 10%, 50% and 90% of a 500K prompt.
  Measure extra memory, copy cost, reuse and latency before attempting shared
  K/V pages or a persistent prefix index.

## 7.5 — Shared service

The local candidate implements the shared server, including per-client
admission and drain. Socket tests exercise the HTTP boundary without
loading weights. Live concurrent model and shutdown trials remain pending.

- Add revocable, independently scoped keys for inference and metrics.
  Partition prefix reuse by authenticated client and `cache_salt`.
- Introduce per-client queue and token limits, fair admission and configurable
  priority for interactive clients. Test cancellation and slow readers.
- Add readiness and graceful shutdown: stop accepting new requests, finish
  active streams up to a deadline and expose the drain state in metrics.
- Document TLS termination and key rotation. Retain the single-key setup
  for existing local clients.

## 7.6 — Compatibility and distribution

The candidate includes [multiple choices](README.md#multiple-choices).
Hosted CI runs `bash scripts/check-cpu.sh` and `docker build --target
cpu-tests .` without GPU access. `scripts/check-gb10.sh` is manual and
requires a trusted local checkout, `NANO_TRUSTED_GB10=1`, `MODEL_DIR` and
`NANO_SCHEMA_SUITE` pointing at `tests/draft2020-12` from
[JSON Schema Test Suite 23.2.0](https://github.com/json-schema-org/JSON-Schema-Test-Suite/tree/95fe6ca20a90a019f4538f3670b6dd49d91dfdee).
Use `python3 tests/compatibility.py --self-test --suite "$NANO_SCHEMA_SUITE"`
for offline fixtures or `uv run --no-project --with 'openai>=2,<3' python
tests/compatibility.py --live --suite "$NANO_SCHEMA_SUITE"` for an isolated
server. Generation probes cover a subset of schemas. Live SDK and OpenCode
tests remain separate from the CPU checks. No response persistence is enabled.

For an intermediate check without weights, use a real SDK against the Rust
connection handler on an ephemeral loopback port. The handler uses Tekken,
the request queue and the normal HTTP and SSE encoders. A test worker supplies
token IDs, exercises interrupted streaming, and completes multiple choices
in reverse order. A fresh key is generated for the test. The final requests
use a shared array of `CONTEXT - 2` Tekken IDs, reserve two tokens per choice,
then exercise the length and vocabulary limits. This checks the protocol,
admission and cancellation; it does not measure inference or schema quality.

```sh
export TEKKEN_JSON="$MODEL_DIR/tekken.json"
for features in sdk-tests sdk-tests,long-context sdk-tests,paged-context; do
  CUDA_VISIBLE_DEVICES='' uv run --no-project --with 'openai==2.54.0' \
    cargo test --frozen --features "$features" server::sdk_tests::python_client_loopback \
    -- --exact --ignored --nocapture || exit 1
done
```

- Support multiple choices (`n > 1`) with independent seeds, SSE indices,
  usage accounting and explicit admission limits.
- Extend JSON Schema coverage against the upstream conformance suite.
  Test OpenAI SDK and OpenCode tool round trips, interrupted streams and
  Responses history. Evaluate opt-in response storage only with explicit
  retention, isolation and deletion policies.
- Automate CPU checks in CI and CUDA checks on a trusted GB10 runner.
  Verify two independent release builds, publish checksummed GitHub assets
  and evaluate versioned ARM64 images on GHCR.

## 7.7–7.9 — Validation before 8.0

7.7 includes a [benchmark client and receipt checks](tests/sparkmodelbench.md).
The CPU checks use synthetic data. A fresh complete run on each candidate
profile is still required before comparing scores.

7.8 adds [streaming agent tasks](README.md#agent-tasks) and offline fixtures.
Run both protocols against the candidate before reporting model accuracy.
The 7.8 client also completed all 30 scenarios on each of the isolated
7.4 builds `cc1f5c8`, `c7a9731`, `79afbd3` and `6587437`, including ten
recovery cases per build.
These runs exercise the test client on earlier server code.

7.9 adds [four-client endurance](README.md#four-client-endurance).
The hardware gate requires a validated 24-hour trace. Every power sample
must be attributable to the same process on an exclusive GPU. Offline
fixtures and short runs exercise the collector and validator only.

- Rerun the full SparkModelBench protocol for the candidate release. Keep
  historical receipts separate. Report the exact commit, profile, sampling
  settings, checkpoint, driver and toolchain with each measurement.
- Add end-to-end agent tasks measuring successful tool use, strict schema
  conformance, answer quality and recovery from truncated output.
- Run a 24-hour test with four concurrent agents. Collect p50/p95/p99 latency,
  time to first token, throughput, memory growth, MTP acceptance and energy
  per generated token. Include cold, edited and repeated long prompts.

## 8.0 — Context and memory architecture

The [experimental 1M profile](README.md#experimental-1m-context) supports
one or two sessions, paged K/V and DSA storage and at most six recurrent
checkpoints per session. The [qualification protocol](BENCHMARK.md#80-experimental-context)
compares retrieval, token IDs, latency and sampled memory peaks during load,
prefill, prefix copy and speculative decoding with the 512K profile.
On the GB10, synthetic CUDA graph replays at the 1M boundary reproduced
all 262,144 reference scores and 32,768 values in the tuned decode test.
Full-model measurements and long-context quality evaluation remain pending.

Ship 1M only after exact-boundary, out-of-memory recovery, isolation and
long-context quality checks pass on a single GB10. Keep both existing
profiles available regardless of the outcome.
