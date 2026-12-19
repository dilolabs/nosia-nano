#!/usr/bin/env bash
# Best measured GB10 decode settings from tools/benchmarks/gb10-decode-2026-12-19.
# All profiles in that record use NANO_KV_CACHE=nvfp4; the sparse W2 profile
# cleared the 5% screen against fast in every fixed-MTP-3 comparison.
# Keep MTP draft depth at 3 (Mode::Mtp and Mode::Mtp3 both map to depth 3).
#
# Source this file: source best-settings.sh
# For the max-prefill suggestion on NVFP4, unset NANO_GB10_SPARSE_W2 after
# sourcing; see README.md section "Max-prefill suggestion on NVFP4".

unset NANO_GB10_EXPERT_REUSE
unset NANO_GB10_EXPERT_ROWS
unset NANO_CONSTRAINED_MTP
unset NANO_SPLIT_MTP
unset NANO_SPARSE_DRAFT
unset NANO_PARTIAL_TOP_K
unset NANO_FAST_TOP_K
unset NANO_GB10_FIRST_PAIR
unset NANO_PARALLEL_MASKS

export NANO_KV_CACHE=nvfp4
export NANO_NATIVE_EXPERT=1
export NANO_GB10_PROJECTIONS=1
export NANO_GB10_KERNELS=1
export NANO_SHARED_INT4=1
export NANO_GB10_PIPELINE=1
export NANO_GB10_FUSION=1
export NANO_GB10_DECODE_ATTENTION=1
export NANO_FUSED_PREFILL=1
export NANO_GB10_SPARSE_W2=1
export NANO_PDL=0
