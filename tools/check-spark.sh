#!/usr/bin/env bash
# Run from the unpacked Spark experiment or a checkout with the same binaries.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/host.sh
case ${1:-} in
    "") experiment=pdl ;;
    --decode) experiment=decode ;;
    *) echo "Usage: bash tools/check-spark.sh [--decode]" >&2; exit 2 ;;
esac
model=$(realpath -- "${MODEL_DIR:?Set MODEL_DIR to the local NemoChonk Nano checkpoint}")
out=receipts/spark-$(date -u +%Y%m%dT%H%M%SZ)
export LD_LIBRARY_PATH="${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
gpu=$(nano_gpu)
echo "$gpu"
if [[ -f spark.sha256 ]]; then sha256sum -c spark.sha256; fi
nano_libraries target/spark/nosia-nano
echo "Checking checkpoint SHA-256 hashes. This reads all four weight shards."
manifest=$PWD/model.sha256
(cd "$model" && sha256sum -c "$manifest")
mkdir -p receipts
mkdir "$out"
echo "Writing $out"
echo "$gpu" > "$out/host.txt"
sha256sum target/spark/nosia-nano >> "$out/host.txt"
if [[ -f spark-build.md ]]; then cp spark-build.md "$out/"; fi
if [[ -e .git ]] && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git rev-parse HEAD >> "$out/host.txt"
    git status --short -- src cuda build.rs Cargo.toml Cargo.lock tools >> "$out/host.txt"
fi
target/spark/test_graph | tee "$out/graph.txt"
target/spark/test_low | tee "$out/int4.txt"
if [[ $experiment == decode ]]; then
    target/spark/test_mixer_decode | tee "$out/mixer.txt"
    NANO_BENCH_EXPERT=1 target/spark/test_expert_decode | tee "$out/experts.txt"
fi
nvidia-smi --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw,utilization.gpu \
    --format=csv --loop=1 > "$out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
if [[ $experiment == decode ]]; then
    python3 tools/spark_decode.py --model "$model" --output "$out/decode"
    kill "$monitor" 2>/dev/null || true
    trap - EXIT
    if command -v nsys >/dev/null; then
        echo "Profiling adaptive MTP separately from the clean timing runs."
        python3 tools/spark_decode.py --trace --model "$model" --output "$out/trace" \
            > "$out/nsys.log" 2>&1 || echo "Nsight Systems capture failed. See $out/nsys.log." >&2
    fi
    if command -v ncu >/dev/null; then
        echo "Collecting counters for the two-row expert kernels."
        if ! ncu --set basic --clock-control none --kernel-name-base mangled \
            --kernel-name 'regex:^_Z9expert_mvILb[01]ELb1ELb1EE' --launch-skip 2 --launch-count 2 \
            -o "$out/experts" target/spark/test_expert_decode > "$out/ncu.log" 2>&1 ||
            [[ ! -s $out/experts.ncu-rep ]] || grep -q 'No kernels were profiled' "$out/ncu.log"; then
            echo "Nsight Compute counters unavailable. See $out/ncu.log." >&2
        fi
    fi
    echo "Results in $out/decode/report.md"
else
    python3 tools/spark_pdl.py --engine target/spark/nosia-nano --model "$model" --output "$out/ab"
fi
