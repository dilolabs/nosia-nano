# Nosia Nano GB10 two-stream coding benchmark, December 19, 2026

Measured live over HTTP streaming against an idle Nosia Nano 9.0.0
paged-context server on one NVIDIA DGX Spark GB10 (`sm_121a`, compute
capability 12.1, driver 580.196.07, CUDA 13.0, nvcc 13.0.88, Rust 1.98.1)
with checkpoint `9cd610c3f4de49ebdaed5ca745acee74757713d6`. Source commit:
`80e30e4281e35da9fc0750312499d7815c54b97c`. Engine binary SHA-256:
`15cdc7ca0eddf272dc8f0d9c4fafbdcb1ea1ffc33bdfa27ee979473e882446e9`.

![Nosia Nano GB10 one and two concurrent coding streams](streams.png)

SVG: [streams.svg](streams.svg).

## Conditions

- One idle `serve` process bound to loopback during measurement: NVFP4 cache,
  two sessions, 1,048,576 positions, six snapshots per session, automatic MTP
  policy, `NANO_GB10_SPARSE_W2=1`, native experts, GB10 projections, kernels,
  shared INT4, pipeline, fusion, decode attention, fused prefill and
  `NANO_PDL=0`; paired rows, expert reuse and other unmeasured switches are
  off.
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
| 1 | 5 | 102.21 | 102.21 | 100.43 | 95.32 | 94.92 - 110.46 | 5,098.03 |
| 2 | 5 | 71.65 | 142.54 | 140.71 | 153.06 | 95.44 - 209.77 | 7,277.09 |

Top aggregate speed with two concurrent coding streams is 142.54 decode
tok/s and 140.71 end-to-end tok/s, a 1.39x aggregate decode speedup over one
stream (+39.46%). Each stream sees 71.65 tok/s, 70.1% of the single-stream
rate (-29.90% per stream). Aggregate end-to-end throughput scales by 1.40x.
Two streams fill both available server sessions; a third stream is not a
supported configuration in the current paged-context code.

Per-request rows are in [streams.csv](streams.csv); summary and server
settings are in [summary.json](summary.json).

## Reproducing

```sh
export NANO_BASE_URL=http://127.0.0.1:8024/v1
export NANO_API_KEY_FILE="$HOME/.config/nosia-nano/api-key"
python3 tools/bench_streams.py --self-test
python3 tools/bench_streams.py --tokens 512 --repeats 5 \
  --output-dir tools/benchmarks/gb10-two-stream-2026-12-19 \
  --label two-stream-coding \
  --commit 80e30e4281e35da9fc0750312499d7815c54b97c \
  --checkpoint 9cd610c3f4de49ebdaed5ca745acee74757713d6 \
  --flags "release, FP4, MTP, paged-context, sessions=2, NVFP4, sparse-W2, fast"
```

The server must be idle with at least two sessions and the settings above.
The tool rejects busy servers, missing switches, wrong session counts,
cached prompt tokens, malformed streams, non-length finishes, token count
mismatches and unexpected server counter deltas. It writes `streams.csv`,
`summary.json` and `streams.svg`; the committed PNG was rasterized from
`streams.svg`.

## Limits

These are single-client streaming measurements over one fixed coding prompt,
512 generated tokens per stream, one run per group and five groups per
concurrency on one GB10 and build. They measure concurrent coding throughput
and first-token latency at concurrency 1 and 2; they do not qualify longer
generations, other coding tasks, a third stream, profiler counters, power
telemetry or sustained endurance. Server clocks and power were not recorded
by this tool.
