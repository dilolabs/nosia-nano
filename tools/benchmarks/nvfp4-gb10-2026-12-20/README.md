# Nosia Nano GB10 live service benchmark on NVFP4 after Waves 1-3, December 20, 2026

Measured through the HTTP `serve` path on one NVIDIA DGX Spark GB10
(`sm_121a`, compute capability 12.1, driver 580.196.07, CUDA 13.0, nvcc
13.0.88, Rust 1.98.1) with Nosia Nano 9.0.0, the NemoChonk Nano 95B-A7B
checkpoint revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`, and the
paged-context two-session build at 1,048,576 positions. Source commit:
`2091edd557856bd1e7144b9a664f2f8a4e2027f1` (Waves 1-3 CUDA optimizations
on top of prefix-cache commit `f4bca25`). Engine binary SHA-256:
`f118cdd3d87ffe506d865c9f3a50d1d2af17f2a06b3d8b381a29a8211e0d620d`
(24,166,120 bytes).

This record repeats the December 19 NVFP4 live service campaign on the
optimized binary and adds time to first token (TTFT) to the summary, tables
and graph. It compares the best measured decode profile with the suggested
max-prefill profile on the same engine, binary and checkpoint; the only
switch difference is `NANO_GB10_SPARSE_W2`.

![Nosia Nano GB10 service throughput on NVFP4 after Waves 1-3](throughput.png)

SVG: [throughput.svg](throughput.svg).

## Conditions

- One fresh `serve` process per profile, single-client during measurement so
  each sweep is isolated. Each process received one unrecorded
  2,512-token warmup request and then one greedy request per frontier.
- 32 frontiers from 2,048 to 65,536 tokens in 2,048-token steps, 128 greedy
  tokens per request, fresh cache salt per request, zero cached prompt tokens,
  and full usage/token/timing validation by `tools/bench_sweep.py`.
- Built-in deterministic tide-log corpus: SHA-256
  `8c9b0c83863be52beee50dbcd3952b96975c72d23345eb685e1859acfabd004e`,
  126,924 tokens available.
- Two sessions, six prefix snapshots per session, 1,048,576 context positions,
  automatic MTP policy on the server, and SM clock readings of 2,184 to 2,190
  MHz across the recorded requests.
- Both profiles set `NANO_KV_CACHE=nvfp4`, `NANO_NATIVE_EXPERT=1`,
  `NANO_GB10_PROJECTIONS=1`, `NANO_GB10_KERNELS=1`, `NANO_SHARED_INT4=1`,
  `NANO_GB10_PIPELINE=1`, `NANO_GB10_FUSION=1`,
  `NANO_GB10_DECODE_ATTENTION=1`, `NANO_FUSED_PREFILL=1`, `NANO_PDL=0`.
  Paired rows, expert reuse and all other unmeasured switches are off.
- Best decode profile: `NANO_GB10_SPARSE_W2=1`.
- Max-prefill profile: `NANO_GB10_SPARSE_W2` unset (`nosia_gb10_sparse_w2_enabled=0`).
- Metadata sidecars `best-1.meta.json` and `prefill-1.meta.json` record the
  actual `/metrics` switches; the only difference is sparse W2.
- TTFT is the server's `first_token_sec` scheduler timer (full prefill to
  first generated token) recorded for every frontier request.

## Results

Summary cells are the median of run means over the 32 frontiers from
`tools/plot_bench.py` (`tables.md` and `summary.json`; one run per profile).
TTFT is the median of the run's mean TTFT in seconds.

| Variant | Runs | Prefill tok/s | Decode tok/s | TTFT s |
|---|---:|---:|---:|---:|
| Best decode: NVFP4 + sparse W2 | 1 | 4,919.4 | 114.22 | 7.002 |
| Max prefill: NVFP4 fast (sparse W2 off) | 1 | 5,166.1 | 106.67 | 6.662 |

Versus the December 19 NVFP4 record on the same protocol, checkpoint and
hardware:

| Variant | Prefill change | Decode change | TTFT change |
|---|---:|---:|---:|
| Best decode | 4,850.5 to 4,919.4 (+1.42%) | 103.61 to 114.22 (+10.24%) | 7.096 to 7.002 s (-1.33%) |
| Max prefill | 4,949.6 to 5,166.1 (+4.37%) | 96.48 to 106.67 (+10.56%) | 6.949 to 6.662 s (-4.13%) |

The best decode profile gives +7.08% decode throughput over the
max-prefill profile at -4.77% full-prompt prefill throughput. Both profiles
produced the same MTP totals across the sweep: 3,671 proposed and 2,861
accepted.

Representative frontier values:

| Frontier | Input tokens | Best decode prefill | Max prefill prefill | Best decode gen | Max prefill gen | Best first token s | Max prefill first token s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2K | 2,048 | 5,290.96 | 5,265.55 | 131.80 | 120.44 | 0.388 | 0.389 |
| 8K | 8,192 | 5,060.40 | 5,306.35 | 116.48 | 107.80 | 1.619 | 1.544 |
| 16K | 16,384 | 5,060.94 | 5,304.39 | 113.43 | 107.61 | 3.237 | 3.089 |
| 32K | 32,768 | 4,945.70 | 5,199.99 | 110.19 | 102.76 | 6.626 | 6.302 |
| 64K | 65,536 | 4,637.63 | 4,876.90 | 102.84 | 96.45 | 14.132 | 13.438 |

Per-frontier medians and min-max cells are in [tables.md](tables.md);
machine-readable values are in [best-1.csv](best-1.csv) and
[prefill-1.csv](prefill-1.csv), with summary statistics including TTFT in
[summary.json](summary.json).

## Settings and recommendation

Use `NANO_KV_CACHE=nvfp4` with the fast decode switches and
`NANO_GB10_SPARSE_W2=1` for maximum decode throughput (`best-1.csv`).
For the suggested max-prefill profile on NVFP4, use the same block with
`NANO_GB10_SPARSE_W2` unset (`prefill-1.csv`): full-prompt prefill is 4.77%
higher, TTFT is 0.29 s lower on the sweep mean, and decode is 7.08% lower
in this benchmark. Both profiles keep MTP at the server default policy.
`tools/benchmarks/gb10-decode-2026-12-19/best-settings.sh` exports the
shared block; unset `NANO_GB10_SPARSE_W2` after sourcing it for the
max-prefill suggestion.

## Reproducing the benchmark

Start an idle authenticated Nosia Nano 9.0.0 paged-context server on the
checkpoint with the profile settings and two sessions. The sweep requires an
idle server and rejects busy servers, cache hits, token mismatches or timing
inconsistencies.

```sh
export NANO_BASE_URL=http://127.0.0.1:8025/v1
export NANO_API_KEY_FILE="$HOME/.config/nosia-nano/api-key"

python3 tools/bench_sweep.py --expect-cache nvfp4 --label best-nvfp4 \
  --commit 2091edd557856bd1e7144b9a664f2f8a4e2027f1 \
  --checkpoint 9cd610c3f4de49ebdaed5ca745acee74757713d6 \
  --flags "release, FP4, MTP, paged-context, sessions=2, NVFP4, sparse-W2, fast, Waves 1-3" \
  --output tools/benchmarks/nvfp4-gb10-2026-12-20/best-1.csv \
  --meta tools/benchmarks/nvfp4-gb10-2026-12-20/best-1.meta.json

# Restart serve with NANO_GB10_SPARSE_W2 unset, then repeat with label prefill-nvfp4:
python3 tools/bench_sweep.py --expect-cache nvfp4 --label prefill-nvfp4 \
  --commit 2091edd557856bd1e7144b9a664f2f8a4e2027f1 \
  --checkpoint 9cd610c3f4de49ebdaed5ca745acee74757713d6 \
  --flags "release, FP4, MTP, paged-context, sessions=2, NVFP4, fast, sparse-W2 off, Waves 1-3" \
  --output tools/benchmarks/nvfp4-gb10-2026-12-20/prefill-1.csv \
  --meta tools/benchmarks/nvfp4-gb10-2026-12-20/prefill-1.meta.json

python3 tools/plot_bench.py --data tools/benchmarks/nvfp4-gb10-2026-12-20
```

`plot_bench.py` reads `plot.json` for titles, labels, colors and footer lines,
writes `summary.json` (prefill, decode and TTFT), `tables.md` and
`throughput.svg` with prefill, decode and TTFT panels. The committed PNG was
rendered from the same campaign summary with Pillow; `plot_bench.py --png`
requires matplotlib.

## Artifact hashes

```text
071adbad82e95070253cff1041c27ad93561e3fe18623ed298dac0e4ee57dc79  best-1.csv
83ce0c32c35fb9fccfd6fc7d2e8991e108a0633cbee7729a2fa483d56d4dde12  best-1.meta.json
a94552e9b1feca0a97aea226364fc5e939b13585bbf099d43ba22adba6a18923  prefill-1.csv
1a2cb4fbfdb89afa852d7481a3a33f1e92e7381124aa392af8ff33e19883bb0e  prefill-1.meta.json
2425f1c6bd3518c76978f1d384f93f91627e2a017e5f39ae05bb291f85a24964  plot.json
1fd8b1dd7345b0a45fc9bf822f123bedde876493b3c1270fa86dbfebd845e7a3  summary.json
7c11b4dae5130e842240b46eb99648366a6852b9a5fc1e6d783c412f1a9619cf  tables.md
4392dcb56db90bdf468b1189230385a95042819452089ed7de2a15e3af0fc221  throughput.svg
00c1c9ced08f31ce9b1b293b9d77e0997f8de351cfa8b0c1686e11cbd4900156  throughput.png
```

## Limits

These are single-client measurements over a deterministic synthetic corpus
with one fresh serve process per profile, one run per profile, 2K to 64K in
2K steps, and 128 greedy tokens. They do not qualify concurrent sessions,
longer prompts, other workloads, profiler counters, TTFT under concurrency or
full endurance. The two profiles differ only in `NANO_GB10_SPARSE_W2`; the
source default remains E4M3 and NVFP4 is selected explicitly by
`NANO_KV_CACHE=nvfp4`. TTFT is measured on the same full-prefill requests and
includes prompt prefill through the first generated token.
