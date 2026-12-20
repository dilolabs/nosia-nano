# Nosia Nano GB10 final live HTTP service benchmark on NVFP4, December 20, 2026

Measured live over HTTP against the running idle Nosia Nano 9.0.0
paged-context server on one NVIDIA DGX Spark GB10 (`sm_121a`, compute
capability 12.1, 48 SMs, driver 580.196.07, CUDA 13.0, nvcc 13.0.88, Rust
1.98.1) with checkpoint `9cd610c3f4de49ebdaed5ca745acee74757713d6`. Source
commit: `d67877b0a402e18b22ffba30cc6c91dc26fb38cf`. Engine binary SHA-256:
`de5a3ef7546e5b65a919bf3533d23963f37d12f934dae70a02c4fa6465de8c83`
(24,438,352 bytes). The live server stayed up for the entire measurement; it
was not restarted or stopped. Only the active best-decode profile was
measured.

![Nosia Nano GB10 final live HTTP throughput on NVFP4](throughput.png)

SVG: [throughput.svg](throughput.svg).

## Conditions

- Live HTTP `serve` process bound to the benchmark LAN address during
  measurement: NVFP4 cache, two sessions, 1,048,576 positions, six snapshots
  per session, automatic MTP policy, `NANO_GB10_SPARSE_W2=1`, native experts,
  GB10 projections, kernels, shared INT4, pipeline, fusion, decode attention,
  fused prefill and `NANO_PDL=0`; paired rows, expert reuse and all other
  unmeasured switches are off.
- One unrecorded 2,512-token warmup request and then one greedy request per
  frontier: 32 frontiers from 2,048 to 65,536 tokens in 2,048-token steps,
  128 greedy tokens per request, fresh cache salt per request, zero cached
  prompt tokens, and full usage/token/timing validation by
  `tools/bench_sweep.py`.
- Built-in deterministic tide-log corpus: SHA-256
  `8c9b0c83863be52beee50dbcd3952b96975c72d23345eb685e1859acfabd004e`,
  126,924 tokens available.
- Capability readings: source `clock_mhz` column records Spark SM clocks of
  2,184 to 2,190 MHz across the 32 requests. The sweep recorded 3,671 proposed
  and 2,861 accepted MTP tokens.
- TTFT is the server `first_token_sec` scheduler timer (full prefill through
  first generated token) recorded for every frontier request.

## Results

Summary cells are the mean over the 32 frontiers for the single run: prefill
4,910.6 tok/s, decode 114.29 tok/s and TTFT 7.012 s. Per-frontier medians are
4,934.7 prefill tok/s, 114.22 decode tok/s and 6.848 s TTFT.

| Variant | Runs | Prefill tok/s | Decode tok/s | TTFT s |
|---|---:|---:|---:|---:|
| Best decode: NVFP4 + sparse W2 | 1 | 4,910.6 | 114.29 | 7.012 |

Representative frontier values:

| Frontier | Input tokens | Prefill tok/s | Decode tok/s | First token s | SM clock MHz |
|---:|---:|---:|---:|---:|---:|
| 2K | 2,048 | 5,203.61 | 132.43 | 0.394 | 2,190 |
| 8K | 8,192 | 5,023.27 | 116.36 | 1.631 | 2,190 |
| 16K | 16,384 | 5,043.83 | 115.48 | 3.248 | 2,190 |
| 32K | 32,768 | 4,938.83 | 109.80 | 6.635 | 2,190 |
| 64K | 65,536 | 4,631.58 | 102.38 | 14.150 | 2,184 |

Machine-readable rows and metadata are in [best-1.csv](best-1.csv) and
[best-1.meta.json](best-1.meta.json).

## Settings

`source tools/benchmarks/nvfp4-gb10-2026-12-20/best-settings.sh`
selects `NANO_KV_CACHE=nvfp4`, native experts, GB10 projections, kernels,
shared INT4, pipeline, fusion, decode attention, fused prefill and
`NANO_GB10_SPARSE_W2=1`, with paired rows, expert reuse and `NANO_PDL` off.
The engine MTP policy stays at the server default.

## Reproducing

Start an idle authenticated Nosia Nano 9.0.0 paged-context server on the
checkpoint with the profile settings and two sessions. Keep it running; do
not restart or stop it for the sweep.

```sh
export NANO_BASE_URL=http://127.0.0.1:8024/v1
export NANO_API_KEY_FILE="$HOME/.config/nosia-nano/api-key"
python3 tools/bench_sweep.py --self-test
python3 tools/bench_sweep.py --expect-cache nvfp4 --label best-nvfp4-final \
  --commit d67877b0a402e18b22ffba30cc6c91dc26fb38cf \
  --checkpoint 9cd610c3f4de49ebdaed5ca745acee74757713d6 \
  --flags "release, FP4, MTP, paged-context, sessions=2, NVFP4, sparse-W2, fast, final" \
  --output tools/benchmarks/nvfp4-gb10-2026-12-20/best-1.csv \
  --meta tools/benchmarks/nvfp4-gb10-2026-12-20/best-1.meta.json
python3 tools/plot_bench.py --single tools/benchmarks/nvfp4-gb10-2026-12-20/best-1.csv \
  -o tools/benchmarks/nvfp4-gb10-2026-12-20/throughput.svg \
  --title "Nosia Nano GB10 final live HTTP throughput on NVFP4"
```

`throughput.png` was rasterized from the SVG viewBox at 980x560.

## Artifact hashes

```text
01584b49968590381c5daed11d2c3a4545c7d584c89d2de341cf7eb92a16af52  best-settings.sh
4688c405b5d1113ea4a890b80180642979db203c7f5448e95925bc36138e268f  best-1.csv
4f2313fa285fdef64abdd4ba30e72ac01c8e046d694e51f677dd1cc15775b749  best-1.meta.json
03c51a123cb4529a038b978c873447ae694a240a2cde8fdf8c7a96e8660c342c  throughput.svg
d64b5256b3be1fd0a1ade12bc246d65d34dd4e5883e06f93adf72b1bc4b78f90  throughput.png
```

## Limits

These are single-client measurements over a deterministic synthetic corpus
with one live serve process, one run, 2K to 64K in 2K steps and 128 greedy
tokens. They do not qualify concurrent sessions, longer prompts, other
workloads, profiler counters, TTFT under concurrency or full endurance. The
source default remains E4M3 and NVFP4 is selected explicitly by
`NANO_KV_CACHE=nvfp4`. TTFT is measured on the same full-prefill requests and
includes prompt prefill through the first generated token. The live server
was not restarted, so no second profile was measured in this record.
