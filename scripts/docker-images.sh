#!/usr/bin/env bash
# Only build local ARM64 images, from committed sources. No registry writes.
set -euo pipefail
cd "$(dirname "$0")/.."
revision=$(git rev-parse --verify HEAD)
version=$(git show "$revision:Cargo.toml" | sed -n 's/^version = "\(.*\)"/\1/p')
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || exit 1
prefix="ghcr.io/dilolabs/nosia-nano:$version-${revision:0:12}"
case $#:${1:-} in
    1:--print) echo "$prefix"; exit ;;
    0:) set -- 270k 512k ;;
    1:270k|1:512k) ;;
    *) echo 'Usage: bash scripts/docker-images.sh [--print | 270k | 512k]' >&2; exit 2 ;;
esac
git diff --exit-code --quiet "$revision" -- . ||
    { echo 'Commit the changes before building revision-tagged images.' >&2; exit 1; }
for profile; do
    tag=$prefix-$profile
    git archive "$revision" -- Dockerfile .dockerignore Cargo.toml Cargo.lock build.rs \
        src cuda LICENSE NOTICE THIRD_PARTY_NOTICES.md MODEL-LICENSE.md model.sha256 test_sessions.py |
        docker build --platform linux/arm64 --load --build-arg "PROFILE=$profile" \
            --label "org.opencontainers.image.revision=$revision" --tag "$tag" -
    docker image inspect --format '{{.Id}} {{.Architecture}} {{index .Config.Labels "org.opencontainers.image.revision"}}' "$tag"
done
echo "NANO_IMAGE_PREFIX=$prefix"
