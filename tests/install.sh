#!/usr/bin/env bash
# Exercise the real installer with a tiny checkpoint and no GPU or network.
set -euo pipefail
root=$(dirname "$(dirname "$(realpath "$0")")")
version=$(sed -n 's/^version = "\(.*\)"/\1/p' "$root/Cargo.toml")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export HOME="$tmp/home" XDG_CACHE_HOME="$tmp/cache"
unset MODEL_DIR PREFIX HF_HOME HF_HUB_CACHE HF_HUB_OFFLINE NANO_SESSIONS NANO_CLIENT_KEYS_FILE
export NANO_API_KEY_FILE="$tmp/not-for-disclosure"
pkg="$tmp/release copy"
prefix="$tmp/local prefix"
cli="$prefix/bin/nosia-nano"
dest="$prefix/lib/nosia-nano"
mkdir -p "$pkg/bin" "$tmp/mocks" "$tmp/files" "$HOME"
cp -r "$root"/{install.sh,scripts,LICENSE,NOTICE,THIRD_PARTY_NOTICES.md,MODEL-LICENSE.md} "$pkg/"
cd "$pkg"
export PATH="$tmp/mocks:$PATH" FIXTURES="$tmp/files"
cat > "$tmp/mocks/nvidia-smi" <<'EOF'
#!/bin/bash
echo "${GPU:-NVIDIA GB10, 12.1, 580.196.07}"
EOF
cat > "$tmp/mocks/awk" <<'EOF'
#!/bin/bash
if [[ ${!#} == /proc/meminfo ]]; then
    echo "${MEM_KIB:-120000000}"
else
    exec /usr/bin/awk "$@"
fi
EOF
cat > "$tmp/mocks/ldd" <<'EOF'
#!/bin/bash
echo "libcudart.so.13 => /cuda/lib64/libcudart.so.13"
EOF
cat > "$tmp/mocks/curl" <<'EOF'
#!/bin/bash
set -eu
echo requested >> "$FIXTURES/requests"
while (( $# )); do
    case $1 in
        --output|-o) out=$2; shift ;;
        https://*) name=${1##*/} ;;
    esac
    shift
done
cp "$FIXTURES/$name" "$out"
EOF
cat > bin/nosia-nano <<'EOF'
#!/bin/bash
set -eu
[[ -s $1/params.json ]]
if [[ $2 == budget && ${3:-} == --gib ]]; then echo 99; exit; fi
printf '%s\n' "$NANO_MODE" "$@"
if [[ $2 == inspect ]]; then echo "MTP, ${CONTEXT:-270336} positions"; fi
if [[ $2 == budget ]]; then echo "sessions=$NANO_SESSIONS"; fi
EOF
chmod +x "$tmp"/mocks/* bin/nosia-nano
sha256sum bin/nosia-nano > binary.sha256
while read -r _ name; do
    echo "$name" > "$FIXTURES/$name"
    (cd "$FIXTURES" && sha256sum "$name")
done < "$root/model.sha256" > model.sha256

fail() { echo "unexpected success: $*" >&2; exit 1; }
reject() {
    if "$@" </dev/null > "$tmp/error" 2>&1; then fail "$@"; fi
}
install=(./install.sh --prefix "$prefix")
./install.sh --help | grep -Fq "Install Nosia Nano $version for Linux ARM64"
"${install[@]}" --check --profile auto --model-dir "$FIXTURES" > "$tmp/check"
grep -q '270k' "$tmp/check"
[[ ! -e $prefix && ! -e $FIXTURES/requests ]]
reject "${install[@]}" --update
reject "${install[@]}" --check --uninstall
reject "${install[@]}" --profile 1m-experimental
reject "${install[@]}" --profile auto --long-context
reject "${install[@]}" --check --offline
reject env MEM_KIB=10000 "${install[@]}" --check --model-dir "$FIXTURES"
grep -qi 'memory' "$tmp/error"
reject env GPU='NVIDIA GB10, 12.1, 570.1' "${install[@]}" --check --model-dir "$FIXTURES"
[[ ! -e $prefix && ! -e $FIXTURES/requests ]]
reject "${install[@]}" --unknown
reject "${install[@]}" --offline --download
reject "${install[@]}" --long-context --offline --model-dir "$FIXTURES"
grep -q 'source' "$tmp/error"
reject "${install[@]}" --offline
reject "${install[@]}"
reject "${install[@]}" --model-dir "$tmp/absent"
reject env GPU='Other, 8.0' "${install[@]}" --model-dir "$FIXTURES"
reject env XDG_CACHE_HOME="$prefix/lib" "${install[@]}" --download
[[ ! -e $FIXTURES/requests && ! -e $cli ]]
[[ ! -e $prefix/lib/nosia-nano ]]

mkdir -p "$prefix/bin"
echo unrelated > "$cli"
reject "${install[@]}" --model-dir "$FIXTURES"
reject "${install[@]}" --uninstall
grep -qx unrelated "$cli"
rm "$cli"

"${install[@]}" --offline --model-dir "$FIXTURES"
"$cli" --version | grep -Fxq "nosia-nano $version"
"$cli" doctor --verify > "$tmp/report"
"$cli" budget | grep -Fxq 'sessions=8'
NANO_SESSIONS=3 "$cli" budget | grep -Fxq 'sessions=3'
grep -Fq '270k' "$tmp/report"
grep -Fq '~99 GiB' "$tmp/report"
grep -Fq 'tekken.json' "$tmp/report"
if grep -Fq 'not-for-disclosure' "$tmp/report"; then fail 'credential path disclosed'; fi
reject "$cli" doctor --unknown
reject env NANO_SESSIONS=9 "$cli" doctor
reject env CONTEXT=524288 "$cli" doctor
reject env CONTEXT=524288 "${install[@]}" --update --offline
"$cli" doctor >/dev/null
reject env MEM_KIB=10000 "$cli" doctor
reject env GPU='Other, 8.0, 580.0' "$cli" doctor
echo extra >> "$FIXTURES/tekken.json"
reject "$cli" doctor --verify
reject "${install[@]}" --update --offline
echo tekken.json > "$FIXTURES/tekken.json"
"${install[@]}" --update --offline > /dev/null
"$cli" doctor > /dev/null
[[ ! -e $FIXTURES/requests ]]
"$cli" generate 'two words' 32 > "$tmp/output"
printf 'fp4\n%s\ngenerate\ntwo words\n32\n' "$FIXTURES" | diff -u - "$tmp/output"
"$cli" serve | tail -2 | diff -u <(printf 'serve\n8888\n') -
"$cli" --help | grep -Fq 'default: 127.0.0.1:8888'
"$cli" serve 9000 | tail -2 | diff -u <(printf 'serve\n9000\n') -
reject "$cli" serve 0
reject "$cli" serve 65536
"${install[@]}" --offline --model-dir "$FIXTURES"
cp bin/nosia-nano "$tmp/good"
echo '# changed' >> bin/nosia-nano
reject "${install[@]}" --model-dir "$FIXTURES"
cmp "$tmp/good" "$prefix/lib/nosia-nano/engine"
cp "$tmp/good" bin/nosia-nano
cp -r "$FIXTURES" "$tmp/corrupt"
echo 'bad' > "$tmp/corrupt/params.json"
reject "${install[@]}" --model-dir "$tmp/corrupt"
"$cli" inspect
[[ ! -e $FIXTURES/requests ]]
# Even a complete backup or a copy under another allowed name cannot uninstall.
cp -r "$dest" "$dest.backup"
reject "$dest.backup/nosia-nano" uninstall
cp "$dest/nosia-nano" "$dest/engine"
reject "$dest/engine" uninstall
cp "$dest.backup/engine" "$dest/engine"
[[ -L $cli && -x $cli ]]
reject "$cli" uninstall extra
reject flock -n "$prefix" "$cli" uninstall
touch "$prefix/lib/nosia-nano/extra"
reject "$cli" uninstall
rm "$prefix/lib/nosia-nano/extra"
mv "$FIXTURES/params.json" "$tmp/saved"
mv "$FIXTURES" "$tmp/saved-model"
mv "$pkg" "$tmp/saved-release"
(cd "$HOME" && "$cli" uninstall)
mv "$tmp/saved-release" "$pkg"
mv "$tmp/saved-model" "$FIXTURES"
mv "$tmp/saved" "$FIXTURES/params.json"
[[ ! -L $cli && ! -e $prefix/lib/nosia-nano ]]
[[ ! -e $cli && -s $FIXTURES/params.json ]]

bash "$root/tests/service.sh" "$pkg" "$tmp" "$root"

# Refuse symlinked helpers and user files added to legacy installations.
"${install[@]}" --offline --model-dir "$FIXTURES" > /dev/null
marker=$dest/.nosia-install
printf 'touch %q\n' "$tmp/helper-ran" > "$tmp/user-helper"
ln -sf "$tmp/user-helper" "$dest/service.sh"
reject "$cli" uninstall
[[ ! -e $tmp/helper-ran ]]
rm "$dest/service.sh"
: > "$marker"
cp "$tmp/user-helper" "$dest/service.sh"
reject "${install[@]}" --update --offline
reject "${install[@]}" --uninstall
reject "$cli" uninstall
[[ ! -e $tmp/helper-ran && -L $cli ]]
cmp "$tmp/user-helper" "$dest/service.sh"
echo unknown > "$marker"
reject "$cli" uninstall
[[ ! -e $tmp/helper-ran ]]
rm "$dest/service.sh"
reject "${install[@]}" --update --offline
reject "${install[@]}" --uninstall

# A clean legacy installation can be upgraded and removed by its new launcher.
: > "$marker"
"${install[@]}" --update --offline > /dev/null
[[ -s $marker ]]
cmp scripts/service.sh "$dest/service.sh"
"$cli" uninstall
[[ ! -L $cli && ! -e $cli && ! -e $dest ]]
(cd "$FIXTURES" && sha256sum --status -c "$pkg/model.sha256")

export HF_HUB_CACHE="$tmp/partial hub"
partial=$HF_HUB_CACHE/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6
mkdir -p "$partial"
cp "$FIXTURES/params.json" "$tmp/params.blob"
ln -s "$tmp/params.blob" "$partial/params.json"
"${install[@]}" --download > "$tmp/download.log"
grep -q 'commercial license' "$tmp/download.log"
[[ -s $FIXTURES/requests ]]
model=$("$cli" inspect | sed -n 2p)
cmp MODEL-LICENSE.md "$model/LICENSE.md"
rm "$partial/params.json" "$tmp/params.blob"
cmp "$FIXTURES/params.json" "$model/params.json"
rm "$FIXTURES/requests"
"${install[@]}" --offline
[[ ! -e $FIXTURES/requests ]]
cd "$HOME"
"$cli" inspect
# Clean legacy installations also support removal directly from the installer.
: > "$marker"
rm "$dest/service.sh"
"$pkg/install.sh" --prefix "$prefix" --uninstall
[[ -s $model/params.json && ! -L $cli && ! -e $cli && ! -e $dest ]]

# The 512K profile needs a source build; a binary package must not silently
# install the standard profile when the longer context is requested.
cd "$pkg"
mv bin/nosia-nano "$tmp/mock-engine"
rm binary.sha256
export CUDA_HOME="$tmp/cuda"
mkdir -p "$CUDA_HOME"/{bin,lib64,include/cccl/cub/{block,device}}
printf '%s\n' '#!/bin/bash' 'echo "release 13.0,"' > "$CUDA_HOME/bin/nvcc"
touch "$CUDA_HOME"/lib64/lib{cudart,cublas,cublasLt}.so \
    "$CUDA_HOME"/include/{cuda_runtime,cuda_fp4,cublas_v2,cublasLt}.h \
    "$CUDA_HOME"/include/cccl/cub/{block/block_{scan,reduce,radix_sort},device/device_radix_sort}.cuh
cat > "$tmp/mocks/rustc" <<'EOF'
#!/bin/bash
[[ ${RUSTUP_AUTO_INSTALL:-1} == 0 && $1 == --version ]] || exit 1
echo "rustc ${RUST_TEST_VERSION:-1.100.0} (mock)"
EOF
cat > "$tmp/mocks/cargo" <<'EOF'
#!/bin/bash
set -eu
[[ ${RUSTUP_AUTO_INSTALL:-1} == 0 ]]
if [[ $1 == --version ]]; then echo 'cargo 1.100.0'; exit; fi
printf '%s\n' "$@" > "$FIXTURES/build-flags"
target=${!#}
mkdir -p "$target/release"
cp "$FIXTURES/../mock-engine" "$target/release/nosia-nano"
if [[ $target == */long ]]; then sed -i 's/270336/524288/g' "$target/release/nosia-nano"; fi
EOF
chmod +x "$tmp/mocks/"{cargo,rustc} "$CUDA_HOME/bin/nvcc"
reject "${install[@]}" --check --model-dir "$FIXTURES"
grep -q curand_kernel "$tmp/error"
touch "$CUDA_HOME/include/curand_kernel.h"
reject env RUST_TEST_VERSION=1.87.0 "${install[@]}" --check --model-dir "$FIXTURES"
RUST_TEST_VERSION=1.88.0 "${install[@]}" --check --model-dir "$FIXTURES" > /dev/null
[[ ! -e $FIXTURES/build-flags && ! -e $FIXTURES/requests ]]
"${install[@]}" --offline --long-context --model-dir "$FIXTURES"
grep -Fxq -- '--offline' "$FIXTURES/build-flags"
grep -Fxq -- '--features=long-context' "$FIXTURES/build-flags"
"${install[@]}" --update --offline > /dev/null
grep -Fxq -- '--features=long-context' "$FIXTURES/build-flags"
rm "$prefix/lib/nosia-nano/profile"
reject "${install[@]}" --update --offline
"${install[@]}" --update --offline --profile auto > /dev/null
grep -Fxq -- '--features=long-context' "$FIXTURES/build-flags"
"$cli" doctor | grep '512k' > /dev/null
reject env NANO_SESSIONS=5 "$cli" doctor
reject env NANO_SESSIONS=9 "${install[@]}" --offline --profile auto --model-dir "$FIXTURES"
reject env MEM_KIB=10000 "${install[@]}" --offline --profile auto --model-dir "$FIXTURES"
grep -Fxq -- '--features=long-context' "$FIXTURES/build-flags"
MEM_KIB=$((84 * 1024 * 1024)) "${install[@]}" --offline --profile auto --model-dir "$FIXTURES" > /dev/null
if grep -Fq -- '--features=long-context' "$FIXTURES/build-flags"; then fail 'unexpected long profile'; fi
grep -Fxq '270k' "$prefix/lib/nosia-nano/profile"
grep -Fxq '3' "$prefix/lib/nosia-nano/sessions"
"${install[@]}" --update --offline > /dev/null
grep -Fxq '3' "$prefix/lib/nosia-nano/sessions"
NANO_SESSIONS=8 "${install[@]}" --update --offline --profile auto > /dev/null 2>"$tmp/eight.err"
[[ ! -s $tmp/eight.err ]] || fail 'unexpected diagnostics for eight sessions'
grep -Fxq '270k' "$prefix/lib/nosia-nano/profile"
grep -Fxq '8' "$prefix/lib/nosia-nano/sessions"
MEM_KIB=10000 "${install[@]}" --update --offline > /dev/null
grep -Fxq '8' "$prefix/lib/nosia-nano/sessions"
"${install[@]}" --uninstall
echo "Installer checks passed."
