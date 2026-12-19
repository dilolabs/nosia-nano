#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: ./install.sh [--prefix DIR] [--model-dir DIR] [--offline | --download] [--long-context]
       ./install.sh [--prefix DIR] --uninstall

Install Nosia Nano 8.0.0 for Linux ARM64 / DGX Spark GB10.
  --prefix DIR      Install in DIR/bin and DIR/lib (default: ~/.local)
  --model-dir DIR   Use an existing checkpoint, without modifying it
  --offline         Disable model and Cargo downloads
  --download        Allow downloading missing model files without a prompt
  --long-context    Build for 524288 tokens and 2–4 server sessions (source only)
  --uninstall       Remove this installation, keeping the model
  -h, --help        Show help
EOF
}
die() { echo "nosia-nano: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null || die "Missing command: $1"; }

prefix=${PREFIX:-"$HOME/.local"}
model=${MODEL_DIR:-}
offline=0 download=0 remove=0 long_context=0
while (( $# )); do
    case $1 in
        --prefix|--model-dir)
            [[ -n ${2:-} && $2 != --* ]] || die "Missing path after $1"
            if [[ $1 == --prefix ]]; then prefix=$2; else model=$2; fi
            shift ;;
        --offline) offline=1 ;;
        --download) download=1 ;;
        --long-context) long_context=1 ;;
        --uninstall) remove=1 ;;
        --help|-h) usage; exit ;;
        *) die "Unknown option: $1 (see --help)" ;;
    esac
    shift
done
(( !offline || !download )) || die '--download and --offline conflict'
prefix=$(realpath -m -- "$prefix")
[[ $prefix != / && $prefix != *$'\n'* ]] || die 'Invalid installation prefix'
if (( !remove )); then mkdir -p -- "$prefix"; fi
need flock
exec 9< "$prefix"
flock -n 9 || die "Another installer is using $prefix"
cli=$prefix/bin/nosia-nano
dest=$prefix/lib/nosia-nano
link=../lib/nosia-nano/nosia-nano
check_model_path() {
    local path managed
    path=$(realpath -m -- "$1")
    managed=$(realpath -m -- "$dest")
    [[ $path != *$'\n'* && $path != "$managed" && $path != "$managed/"* ]] ||
        die "Keep the model outside $managed"
}
if [[ -e $cli || -L $cli ]]; then
    [[ -L $cli && $(readlink "$cli") == "$link" ]] || die "Unrelated command: $cli"
fi
if [[ -e $dest || -L $dest ]]; then
    [[ ! -L $dest && -f $dest/.nosia-install ]] || die "Unmanaged installation: $dest"
    # Never discard user data that was added to the installation directory.
    (
        shopt -s dotglob nullglob
        for file in "$dest"/*; do
            [[ -f $file && ! -L $file ]] || die "Unexpected entry: $file"
            case ${file##*/} in
                .nosia-install|engine|nosia-nano|model-dir|cuda-dir|LICENSE|NOTICE|MODEL-LICENSE.md|THIRD_PARTY_NOTICES.md|COPYRIGHT-library.html) ;;
                *) die "Unmanaged file: $file" ;;
            esac
        done
    )
fi
if (( remove )); then
    [[ -f $dest/.nosia-install ]] || die "No installation under $prefix"
    if [[ -L $cli ]]; then rm -- "$cli"; fi
    rm -rf -- "$dest"
    echo "Removed Nosia Nano from $prefix. Cached models were kept."
    exit
fi

[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || die 'Linux ARM64 required'
need nvidia-smi
gpu=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader) || die 'Check the NVIDIA driver'
[[ ${gpu%%$'\n'*} == *'GB10, 12.1' ]] || die "Expected a GB10 (SM121); found: $gpu"
need sha256sum
root=$(dirname "$(realpath "$0")")
[[ -z $model ]] || model=$(realpath -e -- "$model") || die 'Model directory not found'
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
CUDA_HOME=$(realpath -m -- "$CUDA_HOME")
if [[ -d $CUDA_HOME/lib64 ]]; then
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [[ -f $root/binary.sha256 || -e $root/bin/nosia-nano ]]; then
    (( !long_context )) || die '--long-context requires a source archive or Git checkout'
    (cd "$root" && sha256sum --strict -c binary.sha256) || die 'Binary checksum failed'
    engine=$root/bin/nosia-nano
else
    need cargo
    need g++
    [[ -x $CUDA_HOME/bin/nvcc ]] || die 'CUDA Toolkit 13 required. Set CUDA_HOME.'
    target=$root/target
    flags=(--locked --release)
    if (( long_context )); then
        flags+=(--features=long-context)
        target=$root/target/long
    fi
    if (( offline )); then
        # A rustup proxy runs before Cargo can process --offline.
        export RUSTUP_AUTO_INSTALL=0
        flags+=(--offline)
    fi
    (cd "$root" && cargo build "${flags[@]}" --target-dir "$target")
    engine=$target/release/nosia-nano
fi
if ! libs=$(LC_ALL=C ldd "$engine" 2>&1) || [[ $libs == *"not found"* ]]; then
    die "Cannot load engine. Check glibc, CUDA 13 runtime and cuBLAS: $libs"
fi

revision=9cd610c3f4de49ebdaed5ca745acee74757713d6
repo=mistralai/NemoChonk-Nano-95B-A7B-Preview
cache=${XDG_CACHE_HOME:-"$HOME/.cache"}
hf_home=${HF_HOME:-"$cache/huggingface"}
hub=${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-"$hf_home/hub"}}
snapshot=$hub/models--${repo/\//--}/snapshots/$revision
local_model=$cache/nosia-nano/$revision

complete() {
    local name
    while read -r _ name; do
        [[ -s $1/$name ]] || return 1
    done < "$root/model.sha256"
}
fetch_model() {
    local hash name part
    if (( offline )) || [[ ${HF_HUB_OFFLINE:-0} == 1 ]]; then
        die 'No cached model. Supply --model-dir DIR or allow downloads.'
    fi
    need curl
    echo "$repo (~63.3 GB for a fresh download)"
    echo "Mistral 5 Ecosystem Open-Weight License: $root/MODEL-LICENSE.md"
    echo "https://huggingface.co/$repo/blob/$revision/LICENSE.md"
    cat "$root/MODEL-LICENSE.md"
    printf '\n'
    if (( !download )); then
        [[ -t 0 ]] || die 'Non-interactive install: use --download to allow the model download.'
        read -r -p "Download missing weights under $local_model? [y/N] " answer
        [[ $answer == [yY] || $answer == [yY][eE][sS] ]] || die 'Download cancelled'
    fi
    check_model_path "$local_model"
    mkdir -p -- "$local_model"
    exec 8< "$local_model"
    flock -n 8 || die "Another download is using $local_model"
    install -m 644 "$root/MODEL-LICENSE.md" "$local_model/LICENSE.md"
    while read -r hash name; do
        [[ ! -e $local_model/$name ]] || continue
        part=$local_model/$name.part
        [[ ! -L $part ]] || die "Unexpected symlink: $part"
        if [[ -s $snapshot/$name ]]; then
            # Keep partial cache hits usable if Hugging Face prunes its blobs.
            ln -L -- "$snapshot/$name" "$local_model/$name" 2>/dev/null ||
                {
                    cp -L --remove-destination --reflink=auto -- "$snapshot/$name" "$local_model/$name.copy"
                    mv -T -- "$local_model/$name.copy" "$local_model/$name"
                }
            continue
        else
            [[ ! -e $part || ( -f $part && $(stat -c %h "$part") == 1 ) ]] || die "Unsafe partial file: $part"
            echo "Downloading $name"
            curl -q --fail --location --proto '=https' --proto-redir '=https' \
                --retry 4 --connect-timeout 30 --progress-bar --continue-at - \
                --output "$part" "https://huggingface.co/$repo/resolve/$revision/$name"
        fi
        if ! (cd "$local_model" && printf '%s  %s.part\n' "$hash" "$name" | sha256sum --status -c -); then
            rm -f -- "$part"
            die "Checksum failed: $name. Re-run to retry."
        fi
        mv -T -- "$part" "$local_model/$name"
    done < "$root/model.sha256"
}
if [[ -z $model ]]; then
    if complete "$snapshot"; then
        model=$snapshot
    else
        if ! complete "$local_model"; then fetch_model; fi
        model=$local_model
    fi
fi
model=$(realpath -e -- "$model")
check_model_path "$model"
echo "Checking model SHA-256 ($model)…"
(cd "$model" && sha256sum --strict -c "$root/model.sha256") || die "Expected checkpoint $revision. Check --model-dir."
mkdir -p -- "$prefix/bin" "$prefix/lib"
stage=$(mktemp -d "$prefix/lib/.nosia-nano.XXXXXXXX")
cleanup() {
    if [[ -d $stage/old && ! -e $dest ]]; then mv -T "$stage/old" "$dest"; fi
    rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir "$stage/new"
install -m 755 "$engine" "$stage/new/engine"
install -m 755 "$root/scripts/nosia-nano" "$stage/new/nosia-nano"
install -m 644 "$root"/{LICENSE,NOTICE,THIRD_PARTY_NOTICES.md,MODEL-LICENSE.md} "$stage/new/"
if [[ -f $root/COPYRIGHT-library.html ]]; then
    install -m 644 "$root/COPYRIGHT-library.html" "$stage/new/"
fi
printf '%s\n' "$model" > "$stage/new/model-dir"
printf '%s\n' "$CUDA_HOME" > "$stage/new/cuda-dir"
touch "$stage/new/.nosia-install"
"$stage/new/nosia-nano" inspect
if [[ -d $dest ]]; then mv -T "$dest" "$stage/old"; fi
mv -T "$stage/new" "$dest"
if [[ ! -L $cli ]]; then ln -s -- "$link" "$cli"; fi
echo "Installed $cli"
printf 'Run: %q serve\n' "$cli"
