#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-$HOME/.cache/nosia-nano/9cd610c3f4de49ebdaed5ca745acee74757713d6}"
FEATURES="${NANO_FEATURES:-paged-context}"

cd "$ROOT"

echo "==> [1/5] Building release binary (--locked --features $FEATURES)"
cargo build --release --locked --features "$FEATURES"

echo "==> [2/5] Running full Rust unit test suite"
cargo test --release --locked --features "$FEATURES"

echo "==> [3/5] Running Tekken tokenizer exactness tests (real tekken.json)"
TEKKEN_JSON="$MODEL_DIR/tekken.json" \
  cargo test --release --locked --features "$FEATURES" tokenizer::tests:: -- --include-ignored --nocapture

echo "==> [4/5] Running checkpoint plan & pipelined weight upload tests"
NANO_TEST_DIR="$MODEL_DIR" \
  cargo test --release --locked --features "$FEATURES" weights::tests:: -- --nocapture

echo "==> [5/5] Running CPU optimization benchmark & exactness verification"
python3 "$ROOT/tools/bench_cpu.py" --model-dir "$MODEL_DIR" "$@"
