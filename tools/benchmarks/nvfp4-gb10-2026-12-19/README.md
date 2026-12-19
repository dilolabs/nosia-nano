# Nosia Nano GB10 live service benchmark on NVFP4, December 19, 2026

Measured through the HTTP `serve` path on one NVIDIA DGX Spark GB10
(`sm_121a`, compute capability 12.1, driver 580.196.07, CUDA 13.0, nvcc
13.0.88, Rust 1.98.1) with Nosia Nano 9.0.0, the NemoChonk Nano 95B-A7B
checkpoint revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`, and the
paged-context two-session build at 1,048,576 positions. Source commit:
`80e30e4281e35da9fc0750312499d7815c54b97c`. Engine binary SHA-256:
`15cdc7ca0eddf272dc8f0d9c4fafbdcb1ea1ffc33bdfa27ee979473e882446e9`.

This record replaces the earlier cache-mode comparison. It uses NVFP4 KV
cache for every profile and compares the best measured decode profile with
the suggested max-prefill profile on the same engine, binary and checkpoint.
The only switch difference is `NANO_GB10_SPARSE_W2`.

![Nosia Nano GB10 service throughput on NVFP4](throughput.png)

SVG: [throughput.svg](throughput.svg).

## Conditions

- One fresh `serve` process per profile, bound to loopback during measurement
  so each sweep is single-client. Each process received one unrecorded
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

## Results

Summary cells are the median of run means over the 32 frontiers from
`tools/plot_bench.py` (`tables.md` and `summary.json`; one run per profile).

| Variant | Runs | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|
| Best decode: NVFP4 + sparse W2 | 1 | 4,850.5 | 103.61 |
| Max prefill: NVFP4 fast (sparse W2 off) | 1 | 4,949.6 | 96.48 |

The best decode profile gives +7.39% decode throughput over the max-prefill
profile at -2.00% full-prompt prefill throughput. Both profiles produced the
same MTP totals across the sweep: 3,671 proposed and 2,861 accepted.

Representative frontier values:

| Frontier | Input tokens | Best decode prefill | Max prefill prefill | Best decode gen | Max prefill gen | Best first token s | Max prefill first token s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2K | 2,048 | 5,011.26 | 5,089.52 | 117.50 | 108.04 | 0.409 | 0.403 |
| 8K | 8,192 | 4,976.61 | 5,102.91 | 105.93 | 98.17 | 1.646 | 1.606 |
| 16K | 16,384 | 4,996.86 | 5,094.89 | 104.64 | 96.81 | 3.279 | 3.216 |
| 32K | 32,768 | 4,878.76 | 4,972.58 | 99.45 | 92.74 | 6.717 | 6.590 |
| 64K | 65,536 | 4,570.61 | 4,670.37 | 93.55 | 86.88 | 14.339 | 14.032 |

Per-frontier medians and min-max cells are in [tables.md](tables.md);
machine-readable values are in [best-1.csv](best-1.csv) and
[prefill-1.csv](prefill-1.csv), with summary statistics in
[summary.json](summary.json).

## Fixed MTP 3 best-settings comparison

The live HTTP service benchmark above uses the server's automatic MTP policy
with maximum draft depth 3 at 1,048,576 context positions. The fixed MTP 3
comparison that selected sparse W2 as the best decode setting, measured on
the 270,336-position CLI build, is retained with its graphs in
[the decode benchmark record](../gb10-decode-2026-12-19/README.md):
[decode.svg](../gb10-decode-2026-12-19/decode.svg) and
[prefill.svg](../gb10-decode-2026-12-19/prefill.svg). There, fixed MTP 3
`sparse-w2` measured 70.18, 77.47 and 69.50 decode tok/s on the tide, code
and prose cases against 65.80, 72.44 and 64.27 for fast.

## Settings and recommendation

Use `NANO_KV_CACHE=nvfp4` with the fast decode switches and
`NANO_GB10_SPARSE_W2=1` for maximum decode throughput (`best-1.csv`).
For the suggested max-prefill profile on NVFP4, use the same block with
`NANO_GB10_SPARSE_W2` unset (`prefill-1.csv`): full-prompt prefill is 2.00%
higher and decode is 7.39% lower in this benchmark. Both profiles keep MTP
at the server default policy. `tools/benchmarks/gb10-decode-2026-12-19/best-settings.sh`
exports the shared block; unset `NANO_GB10_SPARSE_W2` after sourcing it for
the max-prefill suggestion.

## Reproducing the benchmark

Start an idle authenticated Nosia Nano 9.0.0 paged-context server on the
checkpoint with the profile settings and two sessions. The sweep requires an
idle server and rejects busy servers, cache hits, token mismatches or timing
inconsistencies.

```sh
export NANO_BASE_URL=http://127.0.0.1:8024/v1
export NANO_API_KEY_FILE="$HOME/.config/nosia-nano/api-key"

python3 tools/bench_sweep.py --expect-cache nvfp4 --label best-nvfp4 \
  --commit 80e30e4281e35da9fc0750312499d7815c54b97c \
  --checkpoint 9cd610c3f4de49ebdaed5ca745acee74757713d6 \
  --flags "release, FP4, MTP, paged-context, sessions=2, NVFP4, sparse-W2, fast" \
  --output tools/benchmarks/nvfp4-gb10-2026-12-19/best-1.csv \
  --meta tools/benchmarks/nvfp4-gb10-2026-12-19/best-1.meta.json

# Restart serve with NANO_GB10_SPARSE_W2 unset, then repeat with label prefill-nvfp4:
python3 tools/bench_sweep.py --expect-cache nvfp4 --label prefill-nvfp4 \
  --commit 80e30e4281e35da9fc0750312499d7815c54b97c \
  --checkpoint 9cd610c3f4de49ebdaed5ca745acee74757713d6 \
  --flags "release, FP4, MTP, paged-context, sessions=2, NVFP4, fast, sparse-W2 off" \
  --output tools/benchmarks/nvfp4-gb10-2026-12-19/prefill-1.csv \
  --meta tools/benchmarks/nvfp4-gb10-2026-12-19/prefill-1.meta.json

python3 tools/plot_bench.py --data tools/benchmarks/nvfp4-gb10-2026-12-19 --png
```

`plot_bench.py` reads `plot.json` for titles, labels, colors and footer lines,
writes `summary.json`, `tables.md` and `throughput.svg`; `--png` requires
matplotlib and writes `throughput.png`. The committed PNG was rasterized from
`throughput.svg`.

## Limits

These are single-client measurements over a deterministic synthetic corpus
with one fresh serve process per profile, one run per profile, 2K-64K in 2K
steps, and 128 greedy tokens. They do not qualify concurrent sessions, longer
prompts, other workloads, profiler counters or full endurance. The two
profiles differ only in `NANO_GB10_SPARSE_W2`; the source default remains
E4M3 and NVFP4 is selected explicitly by `NANO_KV_CACHE=nvfp4`.
