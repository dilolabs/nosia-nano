#!/usr/bin/env bash
# Offline Compose checks. No daemon, key, checkpoint or live server required.
set -euo pipefail
cd "$(dirname "$0")/.."
export MODEL_DIR=/model/example
unset NANO_IMAGE_PREFIX NANO_PROFILE NANO_PORT
compose=(docker compose --env-file /dev/null -f compose.yaml config --images)
[[ $("${compose[@]}") == nosia-nano:10.1.0-512k ]]
export NANO_IMAGE_PREFIX=ghcr.io/dilolabs/nosia-nano:test
for profile in 270k 512k; do
    expected=$NANO_IMAGE_PREFIX-$profile
    actual=$(NANO_PROFILE=$profile "${compose[@]}")
    if [[ $actual != "$expected" ]]; then
        echo "Expected $expected, got $actual" >&2
        exit 1
    fi
done
if git rev-parse --verify HEAD >/dev/null 2>&1; then
    prefix=$(bash scripts/docker-images.sh --print)
    [[ $prefix == "ghcr.io/dilolabs/nosia-nano:10.1.0-$(git rev-parse --short=12 HEAD)" ]]
    if bash scripts/docker-images.sh --print unexpected 2>/dev/null; then exit 1; fi
fi
NANO_LAN_IP=192.0.2.10 docker compose --env-file /dev/null -f compose.yaml -f compose.lan.yaml config --format json | python3 -c '
import json, sys
service = json.load(sys.stdin)["services"]["nano"]
ports = service["ports"]
assert {p["host_ip"] for p in ports} == {"127.0.0.1", "192.0.2.10"}
assert all(p["protocol"] == "tcp" and p["published"] == "8888" and p["target"] == 8888 for p in ports)
assert service["command"] == ["/model", "serve", "8888"]
assert "/dev/tcp/127.0.0.1/8888" in service["healthcheck"]["test"][-1]
'
echo 'Image and Compose contracts passed.'
