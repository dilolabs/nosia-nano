#!/usr/bin/env bash
# Run manually from a reviewed commit on an idle, trusted GB10. No HTTP calls.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ ${NANO_TRUSTED_GB10:-} == 1 ]] || { echo 'Set NANO_TRUSTED_GB10=1 on the trusted runner.' >&2; exit 2; }
git diff --exit-code HEAD
git log -1 --format=%H
unset NANO_API_KEY_FILE NANO_CLIENT_KEYS_FILE NANO_BASE_URL NANO_ISOLATED_GPU
export NANO_TEST_DIR="${MODEL_DIR:?provide the local checkpoint path}"
export TEKKEN_JSON="$MODEL_DIR/tekken.json"
export NANO_SCHEMA_SUITE="${NANO_SCHEMA_SUITE:?point to JSON Schema Test Suite 23.2.0 tests/draft2020-12}"
cargo fmt --all -- --check
cargo clippy --frozen --all-targets -- -D warnings
cargo clippy --frozen --all-targets --features long-context -- -D warnings
cargo clippy --frozen --all-targets --features paged-context -- -D warnings
bash scripts/check-cpu.sh
bash check.sh
# Its fresh slot case only shows an uninitialized read under initcheck.
compute-sanitizer --tool initcheck --error-exitcode 42 target/test_wide_pairs
cargo test --frozen --features long-context -- --include-ignored --skip gpu_tests::
cargo test --frozen --features paged-context -- --include-ignored --skip gpu_tests::
for test in test_filter test_advanced test_pairs test_cache test_prompt test_decode_branch; do
    nvcc -DNANO_LONG_CONTEXT -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17 \
        --default-stream=per-thread "cuda/$test.cu" -lcublas -lcublasLt -o "target/${test}_long"
    for tool in memcheck initcheck; do
        flags=()
        # The branch test checks that CUDA refuses a graph update. Do not count that refusal.
        if [[ $test == test_decode_branch && $tool == memcheck ]]; then flags=(--report-api-errors no); fi
        args=()
        if [[ $test == test_prompt ]]; then args=(--fp4); fi
        compute-sanitizer --tool "$tool" "${flags[@]}" --error-exitcode 42 "target/${test}_long" "${args[@]}"
    done
done
bash scripts/check-paged.sh
# These load the full checkpoint, one process each.
for test in gpu_default_prefill gpu_precise_prefill; do
    for features in "" long-context paged-context; do
        NANO_ISOLATED_GPU=1 cargo test --release --frozen --features "$features" "gpu_tests::$test" -- \
            --ignored --exact --test-threads=1
    done
done
