#!/usr/bin/env bash
# Offline Compose checks. No daemon, key, checkpoint or live server required.
set -euo pipefail
cd "$(dirname "$0")/.."
export MODEL_DIR=/model/example
unset NANO_IMAGE_PREFIX NANO_PROFILE NANO_PORT
compose=(docker compose --env-file /dev/null -f compose.yaml config --images)
check_image() {
    local actual
    actual=$("${compose[@]}")
    if [[ $actual != "$1" ]]; then
        echo "Expected $1, got $actual" >&2
        exit 1
    fi
}
registry=ghcr.io/dilolabs/nosia-nano
# Compose uses the published images. Local builds use the source version.
release=$registry:10.1.0
check_image "$release-512k"
NANO_PROFILE=270k check_image "$release-270k"
NANO_PROFILE=1m-experimental check_image "$release-1m-experimental"
for profile in 270k 512k 1m-experimental; do
    NANO_IMAGE_PREFIX=nosia-nano:local NANO_PROFILE=$profile check_image "nosia-nano:local-$profile"
done
if git rev-parse --verify HEAD >/dev/null 2>&1; then
    prefix=$(bash scripts/docker-images.sh --print)
    version=$(git show HEAD:Cargo.toml | sed -n 's/^version = "\(.*\)"/\1/p')
    [[ $prefix == "$registry:$version-$(git rev-parse --short=12 HEAD)" ]]
    NANO_IMAGE_PREFIX=$prefix check_image "$prefix-512k"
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
