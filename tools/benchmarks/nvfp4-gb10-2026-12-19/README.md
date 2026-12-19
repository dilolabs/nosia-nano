# Nosia Nano NVFP4 KV cache on one DGX Spark: 2K-64K, December 19

Three fresh `nosia-nano` processes per cache mode on one DGX Spark GB10. Every
request prefills the whole prompt and generates 128 greedy tokens with the
automatic MTP policy. Rates are the server scheduler timers.

![Nosia Nano E4M3 and NVFP4 cache prefill and decode on one DGX Spark](throughput.png)

| Variant | Runs | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|
| E4M3 cache | 3 | 4,760.4 | 52.02 |
| NVFP4 cache | 3 | 3,538.0 | 34.03 |

Summary cells are the median of run means over 32 frontiers. The three run
means span 26.4 tok/s prefill and 0.35 tok/s decode for E4M3, and 15.8 tok/s
prefill and 0.03 tok/s decode for NVFP4. All samples and metadata are retained
in `e4m3-1.csv` through `nvfp4-3.csv` and their `meta.json` sidecars.
[All frontier samples](tables.md), the [summary](summary.json) and the
[SVG](throughput.svg) are retained.

| Frontier | Input tokens | Prefill E4M3 | Prefill NVFP4 | Decode E4M3 | Decode NVFP4 |
|---:|---:|---:|---:|---:|---:|
| 2K | 2,048 | 5,241.8 | 5,069.0 | 51.76 | 33.63 |
| 8K | 8,192 | 4,983.5 | 3,893.4 | 52.63 | 32.31 |
| 16K | 16,384 | 4,968.1 | 3,716.5 | 51.78 | 38.76 |
| 32K | 32,768 | 4,740.3 | 3,449.5 | 50.74 | 31.84 |
| 64K | 65,536 | 4,417.6 | 3,111.5 | 55.68 | 34.76 |

Cells are per-frontier medians of three fresh processes. MTP totals per mode
over the three runs were 5,178 proposed and 2,493 accepted for E4M3, and 5,103
proposed and 2,457 accepted for NVFP4 (both 0.481).

## Conditions

Historical commit identifiers in metadata and evidence match this repository
history; source trees and engine SHA-256 values are unchanged.

- One NVIDIA DGX Spark GB10 (`sm_121a`), driver 580.196.07,
  CUDA 13.0 (nvcc 13.0.88), Rust 1.98.1, Cargo 1.98.1. Request SM clocks
  ranged 2,171-2,190 MHz with a median of 2,190 MHz.
- Engine binary `target/release/nosia-nano` built with `--features paged-context`
  from commit `d0a3bb7ca0865e3f981db62829de3390357e5f97`, SHA-256
  `9adf9c58ccda105babff304756f54f0583ad80f7f7e1ac40b2152ace5c98162c`.
  Checkpoint revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`.
- Launch flags: `NANO_SESSIONS=2`, `NANO_BIND=0.0.0.0`, port 8024,
  release FP4 and MTP defaults. Both modes used the same binary, checkpoint,
  sessions and optional switches. Only `NANO_KV_CACHE` changed between E4M3
  and NVFP4. Optional GB10 switches and constraints were off.
- `tools/bench_sweep.py` in attach mode: one fresh server process per run,
  three interleaved runs per mode. Each process ran an unrecorded 2,512-token
  warmup request and then 32 frontiers from 2,048 to 65,536 tokens in
  2,048-token steps. The prompt is the matching token slice of
  `promessi_sposi.txt` (1,329,139 bytes, SHA-256
  `f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f`,
  360,825 Tekken tokens). Every request used `temperature=0`, `ignore_eos`,
  128 output tokens and a fresh cache salt; every request reported zero
  cached prompt tokens.
- Prefill tok/s is prompt tokens divided by
  `vllm:request_prefill_time_seconds_sum`; decode tok/s is 127 divided by
  `vllm:request_decode_time_seconds_sum`, matching the HTTP benchmarks in
  `BENCHMARK.md`.

## Reading the curves

- E4M3 prefill falls from 5,241.8 tok/s at 2K to 4,417.6 at 64K. NVFP4 falls
  from 5,069.0 to 3,111.5. The median run means are 4,760.4 against 3,538.0
  tok/s (`-25.7%` for NVFP4).
- E4M3 decode is 52.02 tok/s median run mean against 34.03 for NVFP4
  (`-34.6%`). The per-frontier MTP dip at 52K in the NVFP4 curve and the
  14K spike in E4M3 follow accepted draft counts; both modes have the same
  0.481 acceptance overall.
- The gains are in memory, not speed. The 1M cache reservation falls from
  12,079,595,520 to 3,472,883,712 bytes per session (3.478x), and the
  calculated two-session startup requirement falls from 100,348,915,328 to
  83,135,491,712 bytes. NVFP4 paged tiles hold 131,072 rows in 434,110,464
  bytes (414 MiB) instead of 8,192 rows. The speed cost is the intentional
  BF16 dequantize-on-load deviation from the llama.cpp FP4/Q8 dot-product
  paths; the mode remains opt-in with E4M3 as the default.

## Fast profile

The documented `throughput-attention` switches were measured in one fresh
process per cache mode in [the fast profile record](fast/README.md), with the
same engine automatic adaptive MTP policy. E4M3 measured 4,956.1 prefill and
55.68 decode tokens/s; NVFP4 measured 3,618.3 and 35.26. This is +3.9% prefill
and +7.0% decode for E4M3, and +2.2% and +3.6% for NVFP4 over the default
profile. NVFP4 remains slower than E4M3 and keeps the 3.478x cache memory gain;
MTP acceptance stays at 0.481 in both profiles.

## Validation

`tools/bench_sweep.py` rejects a busy server, an unexpected cache mode, a
cache hit, a token-count mismatch or a non-greedy finish. All 192 measured
rows (`2 modes x 3 runs x 32 frontiers`) passed: exact prompt and completion
tokens, zero cached tokens, one request per scheduler timer interval and
consistent timing inequalities. `tools/plot_bench.py --data
tools/benchmarks/nvfp4-gb10-2026-12-19 --png` validated equal frontiers and prompt
counts, wrote `summary.json` and `tables.md`, and rendered the comparison
graph. The offline self-tests of both tools run in `scripts/check-cpu.sh`.

Plot: `python3 tools/plot_bench.py --data
tools/benchmarks/nvfp4-gb10-2026-12-19 --png` (matplotlib 3.11.2 for PNG; the
SVG needs only the standard library).
