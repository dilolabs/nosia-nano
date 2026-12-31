#!/usr/bin/env bash
set -euo pipefail
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
if [[ -z ${MODEL_DIR:-} ]]; then
  cache=${XDG_CACHE_HOME:-$HOME/.cache}
  hf_home=${HF_HOME:-$cache/huggingface}
  hub=${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-$hf_home/hub}}
  revision=9cd610c3f4de49ebdaed5ca745acee74757713d6
  MODEL_DIR="$hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/$revision"
  if [[ ! -s $MODEL_DIR/params.json || ! -s $MODEL_DIR/consolidated-00004-of-00004.safetensors ]]; then
    MODEL_DIR="$cache/nosia-nano/$revision"
  fi
fi
for file in tekken.json params.json consolidated.safetensors.index.json; do
  if [[ ! -r $MODEL_DIR/$file ]]; then
    printf 'Cannot read %s/%s. Set MODEL_DIR to the NemoChonk Nano checkpoint directory.\n' "$MODEL_DIR" "$file" >&2
    exit 1
  fi
done
MODEL_DIR=$(realpath -- "$MODEL_DIR")
cd -- "$(dirname -- "$(realpath -- "$0")")"
mkdir -p target
export NANO_TEST_DIR="$MODEL_DIR" TEKKEN_JSON="$MODEL_DIR/tekken.json"
cargo test --locked -- --include-ignored --skip gpu_tests::
python3 tests/agents.py --self-test
python3 tests/performance.py --self-test
python3 tests/compatibility.py --self-test
python3 tests/sparkmodelbench.py --self-test
python3 tests/agent_tasks.py --self-test
python3 tests/endurance.py --self-test
python3 tests/context.py --self-test
python3 tests/test_grouped.py
python3 tests/test_routing.py
python3 tests/test_batched_bf16.py
python3 tests/test_pack_lanes.py
python3 tests/test_prefill_pv.py
python3 tests/test_suffix.py
python3 tests/test_suffix_history.py
python3 tests/test_fused_q8.py
python3 tests/test_gate_packing.py
python3 tests/test_route_tiles.py
python3 tests/test_latent.py
python3 tests/test_head_projection.py
python3 tests/test_mixer_decode.py
python3 tests/test_decode_heads.py
python3 tests/prefix_bench.py --self-test
for test in test_block test_visual_rows test_q8 test_select test_long test_low test_shared_int4 test_head test_sampling \
  test_filter test_advanced test_cache test_pairs test_wide_pairs test_group_prefill test_sparse_draft test_panel test_expert_decode \
  test_grouped test_windows test_decode_attention test_routing test_batched_bf16 test_pack_lanes \
  test_prefill_pv test_prefill_qk test_suffix test_fused_q8 test_fusion test_gate_packing test_route_tiles test_latent \
  test_head_projection test_mixer_decode test_first_pair test_decode_heads test_decode_branch test_mx8; do
  "$CUDA_HOME/bin/nvcc" -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17 --default-stream=per-thread "cuda/$test.cu" -lcublas -lcublasLt -o "target/$test"
  "target/$test"
done
"$CUDA_HOME/bin/nvcc" -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17 --default-stream=per-thread \
  cuda/test_prompt.cu -lcublasLt -lcublas -o target/test_prompt
target/test_prompt
"$CUDA_HOME/bin/nvcc" -arch=sm_121 -O3 -std=c++17 cuda/test.cu -o target/test_ops
python3 - "$MODEL_DIR" <<'PY' | target/test_ops checkpoint
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
index = json.loads((root / "consolidated.safetensors.index.json").read_text())["weight_map"]
for key, size in [
    ("layers.0.attention.wq.weight", 8 * 3072 * 2),
    ("tok_embeddings.weight", 3072 * 2),
    ("layers.5.experts.0.w1.weight", 8 * 384),
    ("layers.5.experts.0.w1.weight_scale", 8 * 24),
]:
    with (root / index[key]).open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        f.seek(8 + n + header[key]["data_offsets"][0])
        sys.stdout.buffer.write(f.read(size))
PY
