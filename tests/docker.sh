#!/usr/bin/env bash
# Validate the local images and Compose defaults without loading weights on the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export MODEL_DIR=${MODEL_DIR:-$HOME/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6}
for profile in 270k 512k; do
    export NANO_PROFILE=$profile
    NANO_CLIENT_KEYS_DIR=/tmp/example-clients docker compose -f compose.yaml -f compose.clients.yaml config --format json | python3 -c '
import json, sys
service = json.load(sys.stdin)["services"]["nano"]
assert service["environment"]["NANO_API_KEY_FILE"] == ""
assert service["environment"]["NANO_CLIENT_KEYS_FILE"] == "/run/secrets/api-key/clients.json"
assert len(service["volumes"]) == 8
secret, = [v for v in service["volumes"] if v["target"] == "/run/secrets/api-key"]
assert secret["source"] == "/tmp/example-clients" and secret["read_only"]
assert not secret["bind"].get("create_host_path")
assert service["stop_grace_period"] == "45s"
'
    if [[ $profile == 270k ]]; then context=270336; else context=524288; fi
    docker compose -f compose.yaml config --format json | python3 -c '
import json, sys
service = json.load(sys.stdin)["services"]["nano"]
assert service["ports"][0]["host_ip"] == "127.0.0.1"
assert service["read_only"] and service["cap_drop"] == ["ALL"]
assert service["init"] and len(service["ports"]) == 1
assert all(v["read_only"] and not v["bind"].get("create_host_path") for v in service["volumes"])
assert {v["target"] for v in service["volumes"] if v["target"].startswith("/model/")} == {
    "/model/" + line.split()[1] for line in open("model.sha256")
}
assert service["environment"]["NANO_API_KEY_FILE"] == "/run/secrets/api-key"
assert "NANO_SPLIT_MTP" in service["environment"]
for key in ("GRAMMAR_CACHE_MIB","PARALLEL_MASKS","PARTIAL_TOP_K","CONSTRAINED_MTP","SPARSE_DRAFT","PREFIX_POLICY","FAST_TOP_K","FAST_MIN_P","DEFAULT_TEMPERATURE","DEFAULT_MIN_P","DEFAULT_MAX_TOKENS","Q8_DECODE","PRECISE_PREFILL","FUSED_PREFILL","NATIVE_EXPERT","GB10_KERNELS","SHARED_INT4","GB10_PIPELINE","GB10_FUSION","GB10_PROJECTIONS","GB10_FIRST_PAIR","GB10_DECODE_ATTENTION","GB10_SPARSE_W2"):
    assert "NANO_" + key in service["environment"]
assert service["restart"] == "unless-stopped"
assert service["image"].endswith("-" + service["build"]["args"]["PROFILE"])
'
    image=$(docker compose -f compose.yaml config --images)
    run=(docker run --rm --pull=never --network none --runtime runc --read-only --cap-drop ALL)
    # Expand UID inside the container.
    # shellcheck disable=SC2016
    "${run[@]}" --entrypoint bash "$image" -ec '
        test "$UID" != 0
        ! command -v cargo || exit 1
        ! command -v python3 || exit 1
        test ! -e /model/params.json
        test -f /usr/share/doc/nosia-nano/COPYRIGHT-library.html
    '
    while read -r _ name; do
        run+=(--mount "type=bind,src=$MODEL_DIR/$name,dst=/model/$name,readonly")
    done < model.sha256
    run+=(--user "$(id -u):$(id -g)" "$image" /model)
    "${run[@]}" inspect | grep -F "$context positions"
    if output=$("${run[@]}" serve 8888 2>&1); then
        echo "Unexpected startup without a secret" >&2
        exit 1
    fi
    grep -F 'cannot read NANO_API_KEY_FILE' <<<"$output"
done
