#!/usr/bin/env bash
# Offline Docker smoke test. Requires the NVIDIA driver for libcuda.so.1;
# inspect and rejection of an invalid session count never upload the model.
set -euo pipefail
cd "$(dirname "$0")/.."
export NANO_PROFILE=1m-experimental
export MODEL_DIR="${MODEL_DIR:?provide the checkpoint path}"
unset NANO_API_KEY_FILE NANO_CLIENT_KEYS_FILE NANO_SESSIONS
docker compose -f compose.yaml config --format json | python3 -c '
import json,sys
service=json.load(sys.stdin)["services"]["nano"]
assert service["ports"][0]["host_ip"]=="127.0.0.1"
assert service["read_only"] and service["cap_drop"]==["ALL"]
assert len(service["volumes"])==8 and all(v["read_only"] for v in service["volumes"])
assert service["build"]["args"]["PROFILE"]=="1m-experimental"
assert service["image"]=="nosia-nano:8.0.0-1m-experimental"
assert service["environment"].get("NANO_SESSIONS") is None
'
image=$(docker compose -f compose.yaml config --images)
[[ $(docker image inspect "$image" --format '{{index .Config.Labels "org.opencontainers.image.version"}}') == 8.0.0 ]]
run=(docker run --gpus all --rm --pull=never --network none --read-only --cap-drop ALL)
while read -r _ name; do
    run+=(--mount "type=bind,src=$MODEL_DIR/$name,dst=/model/$name,readonly")
done < model.sha256
run+=(--user "$(id -u):$(id -g)")
"${run[@]}" "$image" /model inspect | python3 -c '
import json,sys
assert "1048576 positions" in next(sys.stdin)
one,two=map(json.loads,sys.stdin)
for i,row in enumerate((one,two),1):
    assert row["experimental"] is True and row["sessions"]==i and row["context"]==1048576
    budget=row["budget"]
    assert budget["cache_bytes"]==12079595520*i and budget["margin_bytes"]==4<<30
    assert budget["required_bytes"]==sum(budget[k] for k in ("fixed_bytes","session_bytes","cache_bytes","margin_bytes"))
    print(row)
'
"${run[@]}" -e NANO_KV_CACHE=nvfp4 "$image" /model inspect | python3 -c '
import json,sys
assert "1048576 positions" in next(sys.stdin)
one,two=map(json.loads,sys.stdin)
for i,row in enumerate((one,two),1):
    assert row["experimental"] is True and row["sessions"]==i and row["context"]==1048576
    budget=row["budget"]
    assert budget["cache_bytes"]==3472883712*i and budget["margin_bytes"]==4<<30
    assert budget["required_bytes"]==sum(budget[k] for k in ("fixed_bytes","session_bytes","cache_bytes","margin_bytes"))
    print(row)
'
if output=$("${run[@]}" -e NANO_SESSIONS=3 "$image" /model serve 18765 2>&1); then
    echo "Unexpected startup with three sessions" >&2
    exit 1
fi
grep -F 'expected NANO_SESSIONS in 1..=2' <<<"$output"
if output=$("${run[@]}" -e NANO_KV_CACHE=invalid "$image" /model serve 18765 2>&1); then
    echo "Unexpected startup with an invalid cache mode" >&2
    exit 1
fi
grep -F 'expected e4m3 or nvfp4 for NANO_KV_CACHE' <<<"$output"
