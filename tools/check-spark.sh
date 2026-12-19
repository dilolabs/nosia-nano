#!/usr/bin/env bash
# Run from the unpacked Spark experiment or a checkout with the same binaries.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/host.sh
model=$(realpath -- "${MODEL_DIR:?Set MODEL_DIR to the local NemoChonk Nano checkpoint}")
out=receipts/spark-$(date -u +%Y%m%dT%H%M%SZ)
export LD_LIBRARY_PATH="${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nano_gpu
if [[ -f spark.sha256 ]]; then sha256sum -c spark.sha256; fi
nano_libraries target/spark/nosia-nano
echo "Checking checkpoint SHA-256 hashes. This reads all four weight shards."
manifest=$PWD/model.sha256
(cd "$model" && sha256sum -c "$manifest")
mkdir -p receipts
mkdir "$out"
echo "Writing $out"
target/spark/test_graph | tee "$out/graph.txt"
target/spark/test_low | tee "$out/int4.txt"
nvidia-smi --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw,utilization.gpu \
    --format=csv --loop=1 > "$out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
python3 tools/spark_pdl.py --engine target/spark/nosia-nano --model "$model" --output "$out/ab"
