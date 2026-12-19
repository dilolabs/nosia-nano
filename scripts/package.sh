#!/usr/bin/env bash
# Build the release from committed sources in a fresh directory.
set -euo pipefail
cd "$(dirname "$(dirname "$(realpath "$0")")")"
git diff --exit-code HEAD -- .
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml)
name=nosia-nano-$version
out=$PWD/dist
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
src=$work/$name-source
pkg=$work/$name-linux-aarch64
mkdir -p "$src" "$pkg/bin" "$pkg/scripts" "$out"
git archive HEAD -- .gitignore .gitattributes Cargo.toml Cargo.lock build.rs \
    Dockerfile .dockerignore compose.yaml compose.lan.yaml compose.clients.yaml \
    README.md CHANGELOG.md BENCHMARK.md ROADMAP.md LICENSE NOTICE THIRD_PARTY_NOTICES.md MODEL-LICENSE.md \
    examples/opencode-512k.json \
    install.sh model.sha256 check.sh test_sessions.py sparkbench.py src cuda tests scripts \
    tools/README.md tools/SPARK.md tools/check-spark.sh tools/spark_pdl.py \
    tools/spark_decode.py tools/bench_sweep.py tools/plot_bench.py |
    tar -xf - -C "$src"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export CARGO_ENCODED_RUSTFLAGS="--remap-path-prefix=$work=/build"$'\x1f'"--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo"$'\x1f'"--remap-path-prefix=$HOME=/builder"
# CUDA 13 hashes the absolute source path into CUB symbols even with
# --frandom-seed. Give the single translation unit a stable path for packaging.
export NVCC_APPEND_FLAGS="-Xcudafe=--orig_src_path_name=/build/cuda/engine.cu"
cargo build --locked --release --manifest-path "$src/Cargo.toml" --target-dir "$work/target"
install -m 755 "$work/target/release/nosia-nano" "$pkg/bin/"
if ! LC_ALL=C readelf -h "$pkg/bin/nosia-nano" | grep -Eq 'Machine:[[:space:]]+AArch64$'; then
    echo "Expected an AArch64 ELF executable" >&2
    exit 1
fi
# nvcc embeds its process ID in a temporary FILE symbol. Keep function symbols.
strip --strip-debug "$pkg/bin/nosia-nano"
strings "$pkg/bin/nosia-nano" > "$work/strings"
if grep -qF -e "$HOME/" -e "$work/" -e '/home/' -e '/tmp/' -e 'tmpxft_' "$work/strings"; then
    echo "Unexpected build path or temporary filename in release executable" >&2
    exit 1
fi
cp "$src"/{README.md,CHANGELOG.md,BENCHMARK.md,ROADMAP.md,LICENSE,NOTICE,THIRD_PARTY_NOTICES.md,MODEL-LICENSE.md,install.sh,model.sha256} "$pkg/"
cp -r "$src/examples" "$pkg/"
cp -r "$src/tools" "$pkg/"
cp "$src/scripts/"{nosia-nano,host.sh} "$pkg/scripts/"
cp "$(rustc --print sysroot)/share/doc/rust/COPYRIGHT-library.html" "$pkg/"
(cd "$pkg" && sha256sum bin/nosia-nano > binary.sha256)
epoch=$(git log -1 --format=%ct)
for dir in "$src" "$pkg"; do
    if find "$dir" \( -type l -o -name '.env*' -o -name '*.safetensors' -o -name 'target' \
        -o -name 'receipts' -o -name '*.log' -o -name '*.part' \) -print -quit | grep -q .; then
        echo "Unexpected file in release tree: $dir" >&2
        exit 1
    fi
    tar --sort=name --mtime="@$epoch" --owner=0 --group=0 --numeric-owner \
        -C "$work" -cf - "${dir##*/}" | gzip -n > "$out/${dir##*/}.tar.gz"
done
cd "$out"
sha256sum "$name-source.tar.gz" "$name-linux-aarch64.tar.gz" > SHA256SUMS
sha256sum -c SHA256SUMS
