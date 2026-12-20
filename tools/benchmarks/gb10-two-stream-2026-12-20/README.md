# Nosia Nano GB10 final two-stream coding benchmark, December 20, 2026

Measured live over HTTP streaming against the running idle Nosia Nano 9.0.0
paged-context server on one NVIDIA DGX Spark GB10 (`sm_121a`, compute
capability 12.1, 48 SMs, driver 580.196.07, CUDA 13.0, nvcc 13.0.88, Rust
1.98.1) with checkpoint `9cd610c3f4de49ebdaed5ca745acee74757713d6`. Source
commit: `d67877b0a402e18b22ffba30cc6c91dc26fb38cf`. Engine binary SHA-256:
`de5a3ef7546e5b65a919bf3533d23963f37d12f934dae70a02c4fa6465de8c83`
(24,438,352 bytes). The live server was not restarted or stopped for this
measurement.

![Nosia Nano GB10 one and two concurrent coding streams](streams.png)

SVG: [streams.svg](streams.svg).

## Conditions

- One idle `serve` process: NVFP4 cache, two sessions, 1,048,576 positions,
  six snapshots per session, automatic MTP policy, `NANO_GB10_SPARSE_W2=1`,
  native experts, GB10 projections, kernels, shared INT4, pipeline, fusion,
  decode attention, fused prefill and `NANO_PDL=0`; paired rows, expert reuse
  and other unmeasured switches are off.
- Coding prompt (same text for every stream):
  `Implement a Python LRU cache with a configurable capacity, get and put methods, type hints, docstrings and unittest tests. Start with code.`
  Prompt SHA-256: `ad9b346a16c0348c666576a2ab810e62c28ffb23080f0e32802081fc2ab7190e`;
  46 prompt tokens.
- Chat completions streaming (`stream: true`, `stream_options.include_usage:
  true`), greedy temperature 0, `ignore_eos: true`, fixed 512 completion
  tokens per stream, fresh `cache_salt` per stream, zero cached prompt tokens.
- Concurrency levels 1 and 2; five measured groups per level after one
  unrecorded 64-token warmup, alternating order by repeat so drift affects
  both levels equally. Two streams start through a barrier and both server
  sessions are active at once.
- Every group validates usage, finish reason `length`, zero cached prompt
  tokens, server counter deltas (completed requests, generated tokens,
  prefill/first-token/decode/e2e counts), and that all streams return the same
  output digest. All groups passed; response SHA-256
  `8a12559cd3c8c13e8be58184169095d768b004541216f2643d7a591aeaa84d6b`.

## Results

Decode throughput excludes each stream's first token:
`(completion_tokens - 1) / (first_token_to_done_seconds)`. Aggregate decode
throughput is `sum(completion_tokens - 1) / (latest end - earliest first
token)`. First-token time starts at request send and ends at the first
non-empty content delta.

| Streams | Groups | Per-stream decode tok/s | Aggregate decode tok/s | Aggregate e2e tok/s | Median first token ms | First token range ms | Median request ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 106.93 | 106.93 | 105.07 | 93.83 | 93.41 - 94.17 | 4,872.88 |
| 2 | 5 | 74.69 | 148.48 | 146.75 | 140.26 | 93.61 - 187.85 | 6,977.55 |

Two concurrent coding streams reach 148.48 aggregate decode tok/s and 146.75
end-to-end tok/s, a 1.39x aggregate decode speedup over one stream (+38.9%).
Each stream runs at 74.69 tok/s, 69.8% of the single-stream rate. Two streams
fill both available server sessions; a third stream is not a supported
configuration in the current paged-context code.

Per-request rows are in [streams.csv](streams.csv); summary and server
settings are in [summary.json](summary.json).

## Reproducing

```sh
export NANO_BASE_URL=http://127.0.0.1:8024/v1
export NANO_API_KEY_FILE="$HOME/.config/nosia-nano/api-key"
python3 tools/bench_streams.py --self-test
python3 tools/bench_streams.py --tokens 512 --repeats 5 \
  --output-dir tools/benchmarks/gb10-two-stream-2026-12-20 \
  --label two-stream-coding-final \
  --commit d67877b0a402e18b22ffba30cc6c91dc26fb38cf \
  --checkpoint 9cd610c3f4de49ebdaed5ca745acee74757713d6 \
  --flags "release, FP4, MTP, paged-context, sessions=2, NVFP4, sparse-W2, fast, final"
```

The server must be idle and stay running with at least two sessions and the
settings above; do not restart or stop it during the measurement. The tool
rejects busy servers, missing switches, wrong session counts, cached prompt
tokens, malformed streams, non-length finishes, token count mismatches and
unexpected server counter deltas. It writes `streams.csv`, `summary.json` and
`streams.svg`; `streams.png` was rasterized from the SVG with the full
1120x1080 viewBox.

## Artifact hashes

```text
4c1ebd86b799a83a1077ed6470aa2e9056a761e40df832b2eda4eb18d05ca9eb  streams.csv
746213bd0caa78df0e30839443b7779b4213204799f9d8c7213fd832b9519711  summary.json
91c26f08f535e0f8099cbd9a6a8359c824ace5f136a4ff66413ad04ac135cb94  streams.svg
da21f19e769b77b2e83f4594e716ab28a00022ce011446a2d08e19fc811b947e  streams.png
```

## Limits

These are single-client streaming measurements over one fixed coding prompt,
512 generated tokens per stream, one run per group and five groups per
concurrency on one GB10 and build. They measure concurrent coding throughput
and first-token latency at concurrency 1 and 2; they do not qualify longer
generations, other coding tasks, a third stream, profiler counters, power
telemetry or sustained endurance. Server clocks and power were not recorded
by this tool.
