# DGX Spark GB10 decode experiment

**Status — cross-built, awaiting a Spark run.** No model was loaded or timed
on the build host. The optimization is off by default. Keep the existing
installation intact and run the test from its own directory.

## Run the handoff on the Spark

Use an idle Linux ARM64 DGX Spark, Python 3.10 or later, the CUDA 13 runtime
and cuBLAS 13, and the complete local NemoChonk Nano checkpoint. Stop other
inference workloads first. The runner checks the files against
[`model.sha256`](../model.sha256) for revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`. The archive contains no weights,
API keys or CUDA libraries. No server, network connection or root access is
needed for the measurement.

From the directory containing the archive and its checksum, run in Bash with
the actual checkpoint directory in `MODEL_DIR`.

```bash
set -e
sha256sum -c nosia-nano-spark-pdl.tar.gz.sha256
tar -xzf nosia-nano-spark-pdl.tar.gz
cd nosia-nano-spark-pdl
export MODEL_DIR=/absolute/path/to/the/checkpoint
bash tools/check-spark.sh
```

Set `CUDA_HOME` first if the runtime is outside `/usr/local/cuda` and the
loader cannot find it. The reported driver `580.196.07` is in the
[CUDA 13 driver range](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/).
The CUDA version displayed by `nvidia-smi` describes driver support. Check
`"$CUDA_HOME/bin/nvcc" --version` separately if rebuilding. NVIDIA lists
[GB10 as compute capability 12.1](https://developer.nvidia.com/cuda/gpus).

**Return the new `receipts/spark-<UTC>/` directory.** Start with
`ab/report.md`. It includes per-process rates, overall medians, ranges,
first-token latency, draft counts, GPU, driver and engine SHA-256. The raw
`ab/*.jsonl` files contain synthetic requests and model output. Review logs
before sharing. If a check fails, keep the partial directory, the terminal
error and the corresponding `ab/*.log`. A missing report means the comparison
did not finish. Early failures before the GPU tests only print to the terminal.

## What changed and why

The branch at `78fe815cdf0d650ede042beada6ec041d8dc6418` already had a
programmatic dependent launch (PDL) graph rewrite, but only a standalone
test registered a consumer. The engine's registry stayed empty.

- [`low.cuh`](../cuda/low.cuh) adds a separate INT4 projection for width
  3,072 and rounded output, selected through [`shared_int4.cuh`](../cuda/shared_int4.cuh)
  and [`engine.cu`](../cuda/engine.cu) only with `NANO_PDL=1`. Its first weight
  load can start early. It waits before reading packed activations or their
  scales. Width 3,072 has three complete stripes, so all active lanes wait.
- [`graph.cuh`](../cuda/graph.cuh) rewrites eligible incoming kernel edges
  during capture finalization. The shared two-row kernel, other widths, full
  precision outputs and prefill computations keep their existing paths.
  Arithmetic, model files, cache format and memory allocation are unchanged.
- Launch overlap is opportunistic under [CUDA's PDL rules](https://docs.nvidia.com/cuda/archive/13.0.3/pdf/CUDA_C_Programming_Guide.pdf#page=72).
  Hiding part of a weight load may reduce gaps between small decode kernels.
  Resource contention or the wait itself may erase the benefit. Unset
  `NANO_PDL` or set it to `0` and restart to return to ordinary graph edges.

The [earlier GB10 measurements](../BENCHMARK.md#90-nvfp4-kv-cache) on the
same driver reported 52.02 decode tokens/s for E4M3 and 34.03 for NVFP4 KV
on the experimental paged build. Those numbers informed the choice to keep
E4M3 fixed. They are historical HTTP results from a different build and
workload. Use the paired baseline below to judge this change.

## How to read the results

1. [`check-spark.sh`](check-spark.sh) checks the host, libraries, archive
   binaries when a manifest is present, and checkpoint. `test_graph` checks
   graph edges and visibility. `test_low` clears the packed inputs, captures
   quantization followed by the new projection, requires one rewrite, and
   checks eight replays bit for bit against the ordinary computation.
2. [`spark_pdl.py`](spark_pdl.py) clears inherited `NANO_*` settings for the
   child processes and runs one 270,336-token engine at a time in off, on,
   on, off order. Each process loads the model once. Each mode gets one warmup
   and three measured greedy continuations of 128 tokens. The deterministic
   tide log comes from [`bench_sweep.py`](bench_sweep.py). Each batch request
   resets the cache. `fp4q8` measures the target alone and `fp4` uses adaptive
   multi-token prediction (MTP). Both use FP4 prefill. Model load is excluded.
3. The tool rejects missing rewrites on target and verifier graphs 1–6,
   invalid timings, incomplete batches, early stops below 128 tokens, or any
   change in prompt length, token IDs or draft counts within a mode, including
   warmups. The BF16 graph and draft-only graphs may have zero rewrites.
4. Compare process 2 with 1 and process 3 with 4 for each mode. If gains
   change sign, ranges overlap substantially, or clocks drop as temperature
   rises in `gpu.csv`, repeat on a cooled, idle Spark. Unsupported telemetry
   can appear as `N/A`. Prefill is a control. Check a large prefill shift
   for load or thermal drift. Keep PDL off on mismatches or inconclusive
   runs. This single-client check leaves long context, concurrent serving
   and other tuning combinations unqualified.

## Find the next bottleneck

Run profilers separately after the clean comparison. Keep their timings out
of the report. With the optional [Nsight Systems CLI](https://docs.nvidia.com/nsight-systems/UserGuide/index.html),
set `run` to the actual receipt directory and use a short target-only prompt
to limit trace size. Run from the unpacked project root.

```bash
run=receipts/spark-REPLACE_WITH_TIMESTAMP
export LD_LIBRARY_PATH="${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for pdl in 0 1; do
  NANO_PDL=$pdl NANO_MODE=fp4q8 nsys profile --trace=cuda --sample=none \
    --cuda-graph-trace=node -o "$run/trace-$pdl" \
    target/spark/nosia-nano "$MODEL_DIR" generate 'List the integers from 1 to 200.' 32
  nsys stats --report cuda_gpu_kern_sum,cuda_api_sum "$run/trace-$pdl.nsys-rep" \
    > "$run/stats-$pdl.txt"
done
```

Inspect the repeated graph launches **after** initialization and prefill.
Node tracing adds overhead. Long host gaps around synchronous copies point to
`nc_step` and `prediction` in `cuda/engine.cu`. If projections dominate GPU
time, check memory throughput, occupancy and register use with
[Nsight Compute](https://docs.nvidia.com/nsight-compute/NsightComputeCli/).
The standalone test avoids replaying the full model. It uses synthetic data,
so confirm any hypothesis with the model comparison.

```bash
ncu --set basic --kernel-name-base demangled \
  --kernel-name 'regex:low::project<false, 8, 3072, true>' \
  --launch-count 1 -o "$run/int4" target/spark/test_low
compute-sanitizer --tool memcheck --error-exitcode 42 target/spark/test_low
```

If GPU counters are restricted, keep the Systems trace and comparison files.
For a context-dependent slowdown, use the [HTTP sweep and plot tools](README.md)
against separate idle servers, holding all options except PDL constant. Use
[the repository's broader benchmark gates](../BENCHMARK.md) before enabling
the switch for other workloads.

## Build record and native rebuild

The handoff uses the standard 270K profile, release optimization, a single
`sm_121a` image and per-thread default streams from [`build.rs`](../build.rs).
It was cross-compiled on x86_64 Linux using Rust 1.98.0, Cargo 1.99.0, Arm GNU
14.3.Rel1, CUDA 13.0.2 (nvcc 13.0.88) and ARM64 SBSA CUDA runtime and cuBLAS
libraries. The cross toolchains and locked Cargo cache were staged in `/tmp`.
No CUDA runtime or compiler was installed system-wide.

The initial offline build lacked the locked `jsonschema` crate. After fetching
the lockfile dependencies and staging the missing cuRAND headers, the release
build succeeded with `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-none-linux-gnu-gcc`,
nvcc `-ccbin=aarch64-none-linux-gnu-g++` and
`cargo build --frozen --target aarch64-unknown-linux-gnu --release -j 6`.
The two CUDA checks were cross-compiled with the flags below and linked with
the Arm C++ compiler and `-lcudart`. Debug symbols were stripped.
`spark.sha256` records the packaged files.

Local static checks found Linux AArch64 executables and `sm_121a` cubins in
all three binaries. The engine requires glibc 2.38 or newer, libstdc++,
libgcc, libcudart 13, cuBLAS 13 and cuBLASLt 13. Disassembly with
`cuobjdump -sass` showed one weight vector load before `ACQBULK` in each
PDL specialization for batches 1–8. The corresponding ordinary kernels have
no such instruction. This establishes instruction placement only.

The offline Python checks and ShellCheck passed. A synthetic end-to-end
fixture exercised the runner, log files and Markdown deltas without a GPU.
`bash scripts/check-cpu.sh`
reached `tests/install.sh` and stopped with `Linux ARM64 required.` on the
x86_64 build host. GPU execution, profiling, installer verification and live
model results remain pending on the Spark.

To rebuild from source on a Spark with Rust, CUDA 13 development tools and
cuBLAS headers, use a fresh checkout of these changes. Keep original handoff
binaries separate so the checksum manifest stays valid.

```bash
set -e
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
cargo build --locked --release
mkdir -p target/spark
cp target/release/nosia-nano target/spark/
for test in test_graph test_low; do
  "$CUDA_HOME/bin/nvcc" -gencode=arch=compute_121a,code=sm_121a \
    -O3 -std=c++17 --default-stream=per-thread "cuda/$test.cu" -o "target/spark/$test"
done
python3 tools/spark_pdl.py --self-test
bash tools/check-spark.sh
```
