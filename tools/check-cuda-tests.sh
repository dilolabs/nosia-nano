#!/usr/bin/env bash
# Compile and run the native sm_121a CUDA correctness test suite for Nosia Nano.
# Always invokes ${CUDA_HOME:-/usr/local/cuda}/bin/nvcc (never an older system nvcc).
set -euo pipefail
cd "$(dirname "$0")/.."

cuda_home=${CUDA_HOME:-/usr/local/cuda}
nvcc="$cuda_home/bin/nvcc"
arch=${NANO_CUDA_ARCH:-sm_121a}
out_dir=${NANO_CUDA_TEST_DIR:-target/cuda-tests}
only=${1:-}

if [[ ! -x $nvcc ]]; then
    echo "check-cuda-tests: missing nvcc at $nvcc (set CUDA_HOME)" >&2
    exit 1
fi

export LD_LIBRARY_PATH="$cuda_home/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
compute_arch=${arch#sm_}
flags=("-gencode=arch=compute_${compute_arch},code=${arch}" -O3 -std=c++17 --default-stream=per-thread)

mkdir -p "$out_dir"

run_test() {
    local name=$1
    shift
    if [[ -n $only && $only != "$name" ]]; then
        return 0
    fi
    echo "=== $name ==="
    "$nvcc" "${flags[@]}" "$@" -o "$out_dir/$name"
    "$out_dir/$name"
}

run_test test_decode_heads    cuda/test_decode_heads.cu
run_test test_expert_decode   cuda/test_expert_decode.cu
run_test test_batched_bf16    cuda/test_batched_bf16.cu
run_test test_head_projection cuda/test_head_projection.cu
run_test test_fusion          cuda/test_fusion.cu
run_test test_nvfp4           cuda/test_nvfp4.cu
run_test test_prompt          cuda/test_prompt.cu -lcublas -lcublasLt
run_test test_first_pair      cuda/test_first_pair.cu -lcublas -lcublasLt
run_test test_cache           cuda/test_cache.cu -lcublas -lcublasLt
run_test test_cache_paged     -DNANO_PAGED_CONTEXT -DNANO_PAGE_TEST cuda/test_cache.cu -lcuda -lcublas -lcublasLt
run_test test_paged_selection -DNANO_PAGED_CONTEXT -DNANO_PAGE_TEST cuda/test_paged_selection.cu -lcuda

echo "All selected CUDA tests passed ($out_dir)."
