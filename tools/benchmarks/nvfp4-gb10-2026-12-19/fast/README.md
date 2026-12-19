# Nosia Nano NVFP4 KV cache - fast profile, December 19

One fresh `nosia-nano` process per cache mode on one DGX Spark GB10 with the
README `throughput-attention` switches enabled: `NANO_CONSTRAINED_MTP=1`,
`NANO_GRAMMAR_CACHE_MIB=32`, `NANO_PARTIAL_TOP_K=1`, `NANO_FAST_TOP_K=1`,
`NANO_FUSED_PREFILL=1`, `NANO_NATIVE_EXPERT=1`, `NANO_GB10_KERNELS=1`,
`NANO_SHARED_INT4=1`, `NANO_GB10_PIPELINE=1`, `NANO_GB10_FUSION=1`,
`NANO_GB10_PROJECTIONS=1`, `NANO_GB10_FIRST_PAIR=1` and
`NANO_GB10_DECODE_ATTENTION=1`. MTP remains the engine's automatic adaptive
`Mode::Mtp` policy used by every ordinary request.

![Nosia Nano E4M3 and NVFP4 fast profile prefill and decode on one DGX Spark](throughput.png)

| Variant | Runs | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|
| E4M3 cache | 1 | 4,956.1 | 55.68 |
| NVFP4 cache | 1 | 3,618.3 | 35.26 |

| Frontier | Input tokens | Prefill E4M3 | Prefill NVFP4 | Decode E4M3 | Decode NVFP4 |
|---:|---:|---:|---:|---:|---:|
| 2K | 2,048 | 5,367.9 | 5,174.1 | 55.38 | 34.72 |
| 8K | 8,192 | 5,279.5 | 4,016.6 | 56.29 | 33.39 |
| 16K | 16,384 | 5,119.2 | 3,771.3 | 55.57 | 40.21 |
| 32K | 32,768 | 4,947.3 | 3,522.4 | 54.24 | 33.01 |
| 64K | 65,536 | 4,600.5 | 3,172.6 | 60.12 | 36.00 |

The E4M3 run mean rises from 4,769.1 prefill and 52.05 decode tokens/s in the
default profile to 4,956.1 and 55.68 here (+3.9% and +7.0%). NVFP4 rises from
3,541.8 and 34.03 to 3,618.3 and 35.26 (+2.2% and +3.6%). NVFP4 is still slower
than E4M3 in this profile (-27.0% prefill, -36.7% decode), and its memory gain is
unchanged. MTP counters were 1,726 proposed and 831 accepted for E4M3 and 1,701
proposed and 819 accepted for NVFP4 (0.481 each).

Conditions match the default profile: same release paged-context binary
(commit `cd2e399f3b4f009c885b6109355caf23a52b0c0f`, SHA-256
`9adf9c58ccda105babff304756f54f0583ad80f7f7e1ac40b2152ace5c98162c`),
checkpoint `9cd610c3f4de49ebdaed5ca745acee74757713d6`, two sessions, driver
580.196.07, CUDA 13.0, Rust 1.98.1, the same `promessi_sposi.txt` corpus and the
same 2,048-65,536 token frontiers with 128 greedy tokens each and zero cached
prompt tokens. Raw CSVs and metadata are `e4m3-1.csv`, `nvfp4-1.csv` and their
`meta.json` sidecars; `summary.json`, `tables.md`, `throughput.svg` and
`throughput.png` were written by `tools/plot_bench.py --data
tools/benchmarks/nvfp4-gb10-2026-12-19/fast --png`.

Plot: `python3 tools/plot_bench.py --data
tools/benchmarks/nvfp4-gb10-2026-12-19/fast --png` (matplotlib 3.11.2 for PNG;
the SVG needs only the standard library).
