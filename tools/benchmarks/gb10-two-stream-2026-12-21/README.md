# Nosia Nano GB10 Wave 4 two-stream coding benchmark, December 21, 2026

Measured live over HTTP streaming against the running idle Nosia Nano 9.0.0
paged-context server on one NVIDIA DGX Spark GB10 (`sm_121a`, compute
capability 12.1, 48 SMs, driver 580.196.07, CUDA 13.0, nvcc 13.0.88, Rust
1.98.1) with checkpoint `9cd610c3f4de49ebdaed5ca745acee74757713d6` (Wave 4
build on top of `06d3da7`).

SVG: [streams.svg](streams.svg).

## Conditions

- One idle `serve` process: NVFP4 cache, two sessions, 1,048,576 positions,
  six snapshots per session, automatic MTP policy, `NANO_GB10_SPARSE_W2=1`,
  native experts, GB10 projections, kernels, shared INT4, pipeline, fusion,
  decode attention, fused prefill and `NANO_PDL=0`.
- Coding prompt (46 prompt tokens, SHA-256
  `ad9b346a16c0348c666576a2ab810e62c28ffb23080f0e32802081fc2ab7190e`), greedy
  temperature 0, `ignore_eos: true`, fixed 512 completion tokens per stream,
  fresh `cache_salt` per stream, zero cached prompt tokens.
- Concurrency levels 1 and 2; five measured groups per level after one
  unrecorded 64-token warmup, alternating order by repeat.
- All groups passed parity and counter checks with exact response SHA-256
  `8a12559cd3c8c13e8be58184169095d768b004541216f2643d7a591aeaa84d6b` (identical
  to the December 20 baseline).

## Results (Wave 4 vs December 20 `06d3da7`)

| Streams | Groups | Per-stream decode tok/s | Aggregate decode tok/s | Aggregate e2e tok/s | Median first token ms | Median request ms | vs Dec 20 agg decode |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | **108.71** | **108.71** | **106.79** | 94.85 | 4,794.28 | **+1.66%** (vs 106.93) |
| 2 | 5 | **77.60** | **154.20** | **152.33** | 140.14 | 6,722.22 | **+3.85%** (vs 148.48) |

Two concurrent coding streams reach **154.20 aggregate decode tok/s** and
**152.33 end-to-end tok/s**, a **1.42x** aggregate speedup over one stream
(+41.8%). Per-request rows are in [streams.csv](streams.csv) and summary
metadata is in [summary.json](summary.json).

## Artifact hashes

```text
ec473039925c550c9ed1b43844af927fff15acae00d63e18debe  streams.csv
0d91c74353b01ab82ab516ee8fc1e04a21c2df0ae47c26bb8bc5f47fe5fcb49d  summary.json
b7882dd7930306442b3e6a447dfe8bf974ce2c0042126f197074cecba0dc9151  streams.svg
```
