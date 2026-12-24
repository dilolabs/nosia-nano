#!/usr/bin/env bash
# Synthetic VMM checks. No HTTP service, checkpoint, or model weights.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ ${NANO_TRUSTED_GB10:-} == 1 ]] || { echo 'Set NANO_TRUSTED_GB10=1 on the trusted runner.' >&2; exit 2; }
mkdir -p target
for test in test_pages test_cache test_pairs test_select test_filter test_advanced test_paged_selection test_first_pair test_decode_heads test_decode_branch; do
    nvcc -DNANO_PAGED_CONTEXT -DNANO_PAGE_TEST -gencode=arch=compute_121a,code=sm_121a \
        -O3 -std=c++17 --default-stream=per-thread "cuda/$test.cu" \
        -lcuda -lcublas -lcublasLt -o "target/${test}_paged"
    args=()
    if [[ $test == test_select ]]; then args=(--test); fi
    for tool in memcheck initcheck; do
        flags=()
        # The branch test checks that CUDA refuses a graph update. Do not count that refusal.
        if [[ $test == test_decode_branch && $tool == memcheck ]]; then flags=(--report-api-errors no); fi
        compute-sanitizer --tool "$tool" "${flags[@]}" --error-exitcode 42 "target/${test}_paged" "${args[@]}"
    done
done
