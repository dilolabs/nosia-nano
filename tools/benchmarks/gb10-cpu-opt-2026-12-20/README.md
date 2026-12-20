# Nosia Nano GB10 CPU/host optimization record, December 20, 2026

Measured on one NVIDIA DGX Spark GB10 (20 ARM64 cores: 10× Cortex-X925 up to 3.9 GHz and 10× Cortex-A725 up to 2.8 GHz, 48 Blackwell SMs, 128 GiB unified LPDDR5X, driver `580.196.07`, CUDA `13.0` / `nvcc 13.0.88`, Rust `1.98.1 (48a229cea 2026-09-01)`) with checkpoint revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`.

- Base commit: `ea140be` on branch `cache`
- Build profile: `--release --locked --features paged-context` (1,048,576 positions)
- Verification command: `bash tools/check-cpu-opt.sh --trials 11 --upload-mib 512`
- Correctness requirement: 100% exact token IDs on Tekken tokenization, 100% exact grammar mask bitsets, and byte-for-byte / fingerprint-exact checkpoint reads
- Scope note: All engine and test code remains strictly Rust and CUDA (no C++ engine code). CPU-side benchmarks run with zero GPU memory allocation so they can execute without disturbing a running server.

![CPU and host optimization benchmark panels](cpu-opt.svg)

![Full-model GPU checks: cold serve load and decode A/B](full-model.svg)

## Summary of optimizations

1. **Multi-threaded + zero-alloc exact Tekken v15 tokenizer (`src/tokenizer.rs`)**
   - Reused `BpeScratch` buffers (`next`, `prev`, `pairs`) across tokens to eliminate per-token heap allocations in BPE merging.
   - Added zero-context Tekken v15 chunk splitting (`is_v15_safe_cut` / `split_v15_chunks`) for prompts `>= 16 KiB`, distributing work across up to 8 threads (`PARALLEL_ENCODE_MAX_THREADS = 8`).
   - Added a zero-allocation exact pure-ASCII Tekken v15 scanner (`scan_v15_ascii_next`) matching every alternation branch and boundary of `TEKKEN_V15_PATTERN`.
   - Added per-worker `Regex` pooling (`v15_regex_pool`) for UTF-8 chunks to eliminate `fancy_regex` internal cache contention across threads.
   - Kept a parallel BPE fallback for single-line/minified inputs without safe newline cuts (using `scan_v15_ascii_next` when pure ASCII).

2. **Persistent CPU `MaskPool` for parallel grammar masks (`src/grammar.rs`, `src/scheduler.rs`)**
   - Replaced per-step OS thread creation (`std::thread::Builder::spawn_scoped`) in `Scheduler::prepare_masks` with a lazily initialized, panic-safe persistent worker pool (`MaskPool`).
   - Task 0 runs inline on the caller thread while remaining masks wake warm worker threads; idle workers block on a `Condvar` with zero busy-wait.

3. **Parallel shard header parsing & pipelined pinned-memory weight uploader (`src/weights.rs`, `src/engine.rs`, `cuda/engine.cu`)**
   - Parallelized reading and JSON parsing of the 4 `.safetensors` shard headers in `Plan::headers`.
   - Added `Plan::upload_pipelined`, coalescing contiguous per-tensor `pread`s and DMA spans into 8 MiB batches and overlapping multi-threaded shard reads with asynchronous host-to-device DMA.
   - Added temporary 8×8 MiB pinned ring lifecycle FFI (`nc_upload_begin`, `nc_upload_submit`, `nc_upload_wait`, `nc_upload_end`), freed before `nc_prepare` so steady-state GPU memory is unchanged.

4. **Pinned host staging for decode/verify/commit transfers (`cuda/engine.cu`)**
   - Allocated a pinned `HostStage` struct in `nc_open` (freed in `nc_close`) and switched `prediction`, `nc_step`, `nc_verify`, `nc_commit_pairs`, and `nc_decode` (including per-lane `pair_step[SLOTS]` and `pair_draft[SLOTS]`) to `cudaMemcpyAsync` on `cudaStreamPerThread`, avoiding pageable-to-pinned staging copies during decode.

5. **New test & benchmark tools (`src/cpu_bench.rs`, `src/main.rs`, `tools/bench_cpu.py`, `tools/check-cpu-opt.sh`)**
   - Added the zero-GPU-allocation `bench-cpu` CLI subcommand (`--trials`, `--threads`, `--upload-mib`).
   - Added `tools/bench_cpu.py` to execute `bench-cpu`, enforce exactness assertions, and format Markdown/JSON reports.
   - Added `tools/check-cpu-opt.sh` to build, run all Rust unit tests, real-`tekken.json` equivalence tests, real-checkpoint weight tests, and `bench_cpu.py`.

## Benchmark results (`bash tools/check-cpu-opt.sh --trials 11 --upload-mib 512`)

CPU threads detected: `20` | tokenizer threads: `8` | trials: `11`

### 1. Multi-threaded Tekken BPE tokenizer (serial `fancy_regex` vs parallel)

| Workload | Bytes | Tokens | Serial ms | Parallel ms | Speedup | Serial MB/s | Parallel MB/s | Parallel tok/s | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ascii_code_512k` | 577,200 | 213,200 | 31.58 | **1.94** | **16.29x** | 17.4 | **283.9** | 109,970,542 | True |
| `utf8_code_64k` | 70,200 | 24,960 | 3.70 | **1.80** | **2.05x** | 18.1 | **37.1** | 13,844,047 | True |
| `utf8_code_512k` | 561,600 | 199,680 | 29.41 | **11.49** | **2.56x** | 18.2 | **46.6** | 17,380,339 | True |
| `utf8_prose_256k` | 233,320 | 76,760 | 14.36 | **5.45** | **2.63x** | 15.5 | **40.8** | 14,080,585 | True |
| `minified_json_128k` | 122,000 | 47,000 | 7.74 | **0.72** | **10.71x** | 15.0 | **161.0** | 65,050,913 | True |

### 2. Persistent CPU `MaskPool` (serial vs old scoped threads vs `MaskPool`)

| Masks | Serial us | Old scoped-threads us | New `MaskPool` us | vs Serial | vs Scoped | Exact |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 118.4 | 318.2 | **126.6** | 0.93x | **2.51x** | True |
| 2 | 193.3 | 319.5 | **204.7** | 0.94x | **1.56x** | True |
| 4 | 288.3 | 343.8 | **166.3** | **1.73x** | **2.07x** | True |
| 8 | 441.0 | 383.8 | **193.6** | **2.28x** | **1.98x** | True |

### 3. Checkpoint plan & pipelined shard reading

- Parallel 4-shard `Plan::load`: **1,181.8 ms** (55.83 GiB, **60,585** tensors)
- 8 MiB batching: **60,585** per-tensor reads -> **7,150** coalesced `pread` syscalls across **7,148** batches (**67,604** coalesced DMA spans; **8.47x** fewer read syscalls)

| Mode | Sample MiB | Read calls | Elapsed ms | Throughput GiB/s | vs Serial | Exact |
|---|---:|---:|---:|---:|---:|---|
| Serial per-tensor | 512.0 | 216 | 26.51 | 18.86 | 1.00x | True |
| Pipelined batched (1 reader) | 512.0 | 64 | 39.56 | 12.64 | 0.67x | True |
| Pipelined batched (2 readers) | 512.0 | 64 | **17.08** | **29.27** | **1.55x** | True |
| Pipelined batched (4 readers) | 512.0 | 64 | 18.31 | 27.31 | 1.45x | True |

*(Warm page-cache prefix after one warmup pass. Prior to warming, the first cold/partially-cached comparison measured `352.12 ms` (`1.42 GiB/s`, serial 216 calls) vs `22.25 ms` (`22.47 GiB/s`, 2 readers, 64 calls) and `22.31 ms` (`22.41 GiB/s`, 4 readers, 64 calls).)*

## Tokenizer thread-count sweep (GB10, 7 trials, prior to ASCII scanner & `Regex` pooling)

Sweeping thread counts on the shared-`Regex` UTF-8 path showed peak throughput at 8 threads before spilling past GB10's 10 Cortex-X925 performance cores onto Cortex-A725 cores and hitting `fancy_regex` contention, motivating `PARALLEL_ENCODE_MAX_THREADS = 8`:

| Threads | `code_64k` ms (speedup) | `code_512k` ms (speedup) | `prose_256k` ms (speedup) | `minified_json_128k` ms (speedup) | Exact |
|---:|---:|---:|---:|---:|---|
| 2 | 6.69 (0.56x) | 44.46 (0.67x) | 23.84 (0.60x) | 9.73 (0.80x) | True |
| 4 | 3.36 (1.09x) | 26.39 (1.11x) | 12.45 (1.15x) | 9.39 (0.82x) | True |
| 6 | 2.36 (1.57x) | 17.71 (1.67x) | 8.43 (1.71x) | 8.25 (0.95x) | True |
| 8 | **1.83 (2.01x)** | **13.57 (2.17x)** | **6.42 (2.22x)** | 8.42 (0.92x) | True |
| 10 | 2.47 (1.50x) | 23.59 (1.25x) | 11.76 (1.22x) | 7.95 (0.98x) | True |

## Verification results

- `cargo test --release --locked --features paged-context`: **135 passed, 0 failed, 55 ignored**
- `TEKKEN_JSON="$MODEL_DIR/tekken.json" cargo test --release --locked --features paged-context tokenizer::tests:: -- --include-ignored --nocapture`: **6 passed, 0 failed** (including `v15_safe_cuts_preserve_exact_regex_segmentation`, `v15_ascii_scanner_matches_regex_exhaustively` with 2,000 randomized ASCII fuzz strings, and `parallel_encode_matches_serial_exactly`)
- `NANO_TEST_DIR="$MODEL_DIR" cargo test --release --locked --features paged-context weights::tests:: -- --nocapture`: **3 passed, 0 failed** (including `pipelined_upload_matches_serial_byte_for_byte` and error-propagation deadlock test)
- `TEKKEN_JSON="$MODEL_DIR/tekken.json" cargo test --release --locked --features paged-context generation::tests::tekken_grammar_masks_cuda_even_when_eos_dominates -- --exact --ignored --nocapture`: **passed** (live GB10 CUDA sampler fixture)
- A second `bash tools/check-cpu-opt.sh --trials 11 --upload-mib 512` run on `d67877b` reproduced all exactness checks (`tokenizer`, `grammar_masks`, `read_bench` all `True`) with `ascii_code_512k` 14.17x, `utf8_code_64k` 2.00x, `utf8_code_512k` 2.66x, `utf8_prose_256k` 2.39x and `minified_json_128k` 11.32x tokenizer speedups, MaskPool 1.98-2.71x over scoped threads, and batched 2-reader reads at 30.04 GiB/s versus 18.59 GiB/s serial.

## Full-model GPU checks on idle GB10

After the CPU benchmark, the live server was stopped and the Spark GPU used
exclusively. Baseline: pre-CPU binary SHA-256
`f118cdd3d87ffe506d865c9f3a50d1d2af17f2a06b3d8b381a29a8211e0d620d`
(24,166,120 bytes). Optimized: d67877b binary SHA-256
`de5a3ef7546e5b65a919bf3533d23963f37d12f934dae70a02c4fa6465de8c83`
(24,438,352 bytes). Both used the best-decode settings block
(`NANO_KV_CACHE=nvfp4`, sparse W2, fast decode switches), two sessions and
1,048,576 positions.

### Cold HTTP serve load

`tools/bench_load.py`: one unrecorded warmup per variant, then three
measured alternating trials each (ready trials shown in trial order). The
only warmup difference was baseline 26.872 s ready versus optimized 19.973 s
ready. Switches captured from `/metrics` were equal between variants.

| Variant | Binary SHA-256 | Ready median s | Logged load median s | Ready trials s |
|---|---|---:|---:|---|
| Baseline pre-CPU | `f118cdd3d87ffe50...` | 38.844 | 38.740 | 35.894, 43.131, 38.844 |
| Optimized d67877b | `de5a3ef7546e5b65...` | **30.384** | **30.210** | 29.848, 30.384, 31.409 |

Ready-to-health speedup: **1.278x** (38.844 to 30.384 s, -8.46 s / -21.8%);
logged load speedup: **1.282x** (38.740 to 30.210 s). Raw per-trial data,
binary hashes, switches and warmups are in `load-1.json`; markdown summary in
`load-1.md`.

### Decode A/B (`HostStage` pinned staging)

`python3 tools/cuda_diag.py ab --require-exact` over the seven full-model
CLI workloads, 128 greedy tokens, one warmup and three measured repeats per
workload. Both binaries loaded all 55.828 GiB tensors and prepared Q8; the
batch load lines were baseline 24.94 s and optimized 20.45 s. Greedy token IDs
and draft counts matched exactly on all seven workloads (`EXACT`).

| Workload | Base dec | Opt dec | Dec gain | Base TTFT ms | Opt TTFT ms | TTFT gain | Base tot ms | Opt tot ms | Saved ms | IDs/Drafts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fp4_tide` | 80.47 | 80.57 | +0.13% | 510.7 | 512.3 | -0.31% | 2089.0 | 2089.6 | -0.6 | EXACT |
| `fp4_code` | 88.16 | 88.30 | +0.15% | 112.2 | 111.6 | +0.49% | 1554.0 | 1550.0 | +4.0 | EXACT |
| `fp4_prose` | 88.85 | 88.72 | -0.14% | 112.6 | 111.8 | +0.77% | 1542.0 | 1543.2 | -1.2 | EXACT |
| `fp4_4k` | 76.63 | 76.56 | -0.08% | 973.5 | 978.8 | -0.54% | 2628.5 | 2636.6 | -8.1 | EXACT |
| `mtp3_tide` | 76.78 | 77.16 | +0.49% | 866.1 | 868.8 | -0.31% | 2520.1 | 2515.9 | +4.3 | EXACT |
| `mtp3_code` | 81.31 | 81.19 | -0.15% | 135.6 | 134.5 | +0.79% | 1697.6 | 1698.4 | -0.7 | EXACT |
| `mtp3_prose` | 72.73 | 72.84 | +0.15% | 137.4 | 135.9 | +1.09% | 1883.1 | 1879.5 | +3.6 | EXACT |

Decode rate change stayed between -0.15% and +0.49% (within run noise), TTFT
between -0.54% and +1.09%, and full-request time between -8.1 ms and +4.3 ms;
there was no regression and all token/draft outputs were exact. Machine-readable
rows are in `decode-ab-1.json`; the formatted table is in `decode-ab-1.md`.

## Notes

- GB10 shares one LPDDR5X memory bus (~238 GB/s practical peak) across the 20 ARM64 cores and 48 Blackwell SMs. These optimizations target host-side bottlenecks (prompt tokenization, parallel grammar masks, checkpoint loading/DMA overlap, and pinned host staging) without competing with GPU kernels for DRAM bandwidth.
- The tools for the full-model checks are `tools/bench_load.py` (cold serve
  startup, alternating trials, hashes and switches) and
  `python3 tools/cuda_diag.py ab --base BASELINE --opt OPT --require-exact`.
  Both have offline self-tests included in `scripts/check-cpu.sh`.

## Reproducing

```bash
export MODEL_DIR=/path/to/9cd610c3f4de49ebdaed5ca745acee74757713d6
bash tools/check-cpu-opt.sh --trials 11 --upload-mib 512
python3 tools/bench_cpu.py --model-dir "$MODEL_DIR" --trials 11 --upload-mib 512 --json-out out.json --md-out out.md
python3 tools/plot_cpu.py --data tools/benchmarks/gb10-cpu-opt-2026-12-20

# With an idle GPU and server stopped:
python3 tools/bench_load.py --base-bin BASELINE --opt-bin OPTIMIZED \
  --model-dir "$MODEL_DIR" --trials 3 --warmup 1 \
  --json-out load.json --md-out load.md
python3 tools/cuda_diag.py ab --base BASELINE --opt OPTIMIZED \
  --model "$MODEL_DIR" --max-tokens 128 --warmup 1 --repeats 3 \
  --require-exact --json-out decode-ab.json
```

## Artifact hashes

```text
db9d16a25ab989d5bf5841d9a8896724dcf43d1c4933be49d66b7a47c08d7937  cpu-bench.json
5d00e0c85f4aae79d4e963508873f3765d9adcce1acc74fdf5c480cb9b7d1013  cpu-bench.md
b266b6666a607de24639e7d74ab1d006e6c870286b1f1bc0abc46896f81f87c6  cpu-opt.svg
1c631ab92b6d3bc885c3cf8a52a87a9593a25de5658651ac94bb52f6d510f6d8  full-model.svg
45e8c6b2bc9305d30f1c219aafb863261483071bbc51608afa740c27e4fec3ae  load-1.json
f426a9dc270ef80849032977c0ff2dd90baa06ccd1e63509c555f160130e8496  load-1.md
c4fe9d9b7764178a7da822ec81094b92d61c51631c22565adf0ab0f56b31e1a9  decode-ab-1.json
7da8855135162ccdad0e91957b3845e415a3fab1b9f4f6eb719b2daa44cc3ec6  decode-ab-1.md
```
