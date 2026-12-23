#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: ./install.sh [--check | --update] [--service] [--prefix DIR] [--model-dir DIR]
                    [--offline | --download] [--profile auto|270k|512k]
       ./install.sh [--prefix DIR] --uninstall

Install Nosia Nano 10.1.0 for Linux ARM64 / DGX Spark GB10.
  --prefix DIR      Install in DIR/bin and DIR/lib (default: ~/.local)
  --model-dir DIR   Use an existing checkpoint, without modifying it
  --check           Check requirements and local model without changing files
  --update          Reuse the installed model and profile with this release
  --service         Install a stopped, disabled systemd user service
  --profile NAME    270k (default), 512k (source only), or auto by free memory
  --offline         Disable model and Cargo downloads
  --download        Allow downloading missing model files without a prompt
  --long-context    Alias for --profile 512k
  --uninstall       Remove this installation, keeping the model
  -h, --help        Show help
EOF
}
die() { echo "nosia-nano: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null || die "Missing command: $1"; }

prefix=${PREFIX:-"$HOME/.local"}
model=${MODEL_DIR:-}
offline=0 download=0 remove=0 update=0 check=0 service=0 profile='' sessions=''
root=$(dirname "$(realpath "$0")")
binary=0
if [[ -f $root/binary.sha256 || -e $root/bin/nosia-nano ]]; then binary=1; fi
while (( $# )); do
    case $1 in
        --prefix|--model-dir)
            [[ -n ${2:-} && $2 != --* ]] || die "Missing path after $1"
            if [[ $1 == --prefix ]]; then prefix=$2; else model=$2; fi
            shift ;;
        --offline) offline=1 ;;
        --download) download=1 ;;
        --check) check=1 ;;
        --update) update=1 ;;
        --service) service=1 ;;
        --profile|--long-context)
            [[ -z $profile ]] || die 'Choose one profile only'
            if [[ $1 == --long-context ]]; then
                profile=512k
            else
                case ${2:-} in
                    auto|270k|512k) profile=$2; shift ;;
                    *) die 'Choose --profile auto, 270k or 512k' ;;
                esac
            fi ;;
        --uninstall) remove=1 ;;
        --help|-h) usage; exit ;;
        *) die "Unknown option: $1 (see --help)" ;;
    esac
    shift
done
(( !offline || !download )) || die '--download and --offline conflict'
(( remove + update + check <= 1 )) || die 'Choose one of --check, --update or --uninstall'
(( !check || !download )) || die '--check never downloads'
resolve_prefix() {
    local resolved
    # Preserve trailing newlines so nano_paths can reject them.
    IFS= read -r -d '' resolved < <(realpath -mz -- "$prefix")
    # The downloader already supplied a canonical prefix. Never follow a new link.
    if [[ -v NANO_RELEASE_FROM ]]; then
        [[ $resolved == "$prefix" && ! -L $prefix/bin && ! -L $prefix/lib ]] ||
            die "Installation path changed: $prefix"
    fi
    prefix=$resolved
}
resolve_prefix
# shellcheck source=scripts/service.sh
source "$root/scripts/service.sh"
nano_paths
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
        [[ -s $1/$name && -f $1/$name && -r $1/$name ]] || return 1
    done < "$root/model.sha256"
}
need flock
if (( !check )); then
    if (( !remove && !update )); then mkdir -p -- "$prefix"; fi
    [[ -d $prefix ]] || die "No installation under $prefix"
    exec 9< "$prefix"
    flock -n 9 || die "Another installer is using $prefix"
fi
check_external_path() {
    local path managed
    path=$(realpath -m -- "$1")
    managed=$(realpath -m -- "$dest")
    [[ $path != *$'\n'* && $path != "$managed" && $path != "$managed/"* ]] ||
        die "Keep $2 outside $managed"
}
check_installation() {
    local identity=fresh
    if [[ -v NANO_RELEASE_FROM ]]; then
        resolve_prefix
        [[ $prefix -ef /proc/self/fd/9 ]] || die "Installation prefix changed: $prefix"
    fi
    nano_check_prefix
    # A release download runs without the prefix lock. Reject a stale decision.
    if [[ -v NANO_RELEASE_FROM ]]; then
        if [[ -d $dest ]]; then identity=$(stat -Lc '%d:%i' "$dest"); fi
        [[ $identity == "$NANO_RELEASE_FROM" ]] || die 'Installation changed during download. Please retry.'
    fi
}
check_installation
if (( remove )); then
    nano_remove
    exit
fi

registered=0
if nano_has_unit; then
    (( update || check )) || die "Use --update for the installed $unit"
    service=1 registered=1
fi
if (( service )); then
    for cmd in systemctl ss curl cmp; do need "$cmd"; done
    nano_safe_unit_paths || die 'Unsafe path for systemd'
    check_external_path "${unit_link%/*}" 'the systemd configuration'
    if (( registered )); then
        if (( check )); then
            nano_owned || die "Cannot verify $unit; --update can restore a missing registration"
        else
            nano_require_unit
        fi
    else
        [[ ! -e $unit_link && ! -L $unit_link ]] || die "Existing unit: $unit_link"
        nano_is LoadState not-found || die "User manager unavailable or $unit already exists"
    fi
fi

if (( update )); then
    [[ -f $dest/.nosia-install && -s $dest/model-dir ]] || die 'No managed installation to update'
    if [[ -z $profile ]]; then
        [[ -s $dest/profile && -s $dest/sessions ]] || die 'Legacy installation: specify --profile 270k or 512k'
        profile=$(<"$dest/profile")
        sessions=$(<"$dest/sessions")
        [[ $profile == 270k || $profile == 512k ]] || die 'Invalid installed profile'
    fi
    if [[ -z $model ]]; then model=$(<"$dest/model-dir"); fi
    if [[ -z ${CUDA_HOME:-} && -s $dest/cuda-dir ]]; then CUDA_HOME=$(<"$dest/cuda-dir"); fi
fi
# shellcheck source=scripts/host.sh
source "$root/scripts/host.sh"
nano_gpu
need sha256sum
[[ -z $model ]] || model=$(realpath -e -- "$model") || die 'Model directory not found'
profile=${profile:-270k}
if [[ $profile == auto ]]; then
    available=$(nano_memory)
    selected=$(nano_auto "$available" "$binary" "${NANO_SESSIONS:-}")
    read -r profile sessions <<< "$selected"
fi
if [[ $profile == 512k ]]; then
    (( !binary )) || die '512k requires a source archive or Git checkout'
    sessions=${sessions:-4}
else
    sessions=${sessions:-8}
fi
nano_required "$profile" "$sessions" >/dev/null
echo "Selected: $profile x $sessions"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
CUDA_HOME=$(realpath -m -- "$CUDA_HOME")
if [[ -d $CUDA_HOME/lib64 ]]; then
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if (( binary )); then
    (cd "$root" && sha256sum --strict -c binary.sha256) || die 'Binary checksum failed'
    engine=$root/bin/nosia-nano
else
    need cargo
    need rustc
    need g++
    [[ -x $CUDA_HOME/bin/nvcc ]] || die 'CUDA Toolkit 13 required. Set CUDA_HOME.'
fi
if (( check )); then
    status=0
    if (( binary )); then
        nano_libraries "$engine" || status=1
    else
        export RUSTUP_AUTO_INSTALL=0
        for tool in rustc cargo; do
            version=$(cd "$root" && "$tool" --version) || die "No local $tool toolchain"
            [[ $version =~ ^[^[:space:]]+[[:space:]]([0-9]+)\.([0-9]+)\. ]] ||
                die "Cannot determine version: $version"
            (( BASH_REMATCH[1] > 1 || (BASH_REMATCH[1] == 1 && BASH_REMATCH[2] >= 88) )) ||
                die "Rust 1.88+ required; found $version"
            echo "$version"
        done
        "$CUDA_HOME/bin/nvcc" --version | grep 'release 13\.' || die 'CUDA Toolkit 13 required'
        for file in include/{cuda_runtime,cuda_fp4,cublas_v2,cublasLt,curand_kernel}.h \
                    lib64/lib{cudart,cublas,cublasLt}.so; do
            [[ -r $CUDA_HOME/$file ]] || die "Missing $file. Check CUDA_HOME and CUDA 13 development packages."
        done
        for file in cub/{block/block_{scan,reduce,radix_sort},device/device_radix_sort}.cuh; do
            [[ -r $CUDA_HOME/include/cccl/$file || -r $CUDA_HOME/include/$file ]] ||
                die "Missing $file. Install CUDA 13 CCCL headers."
        done
    fi
    if [[ -z $model ]]; then
        if complete "$snapshot"; then model=$snapshot; else model=$local_model; fi
    fi
    if complete "$model"; then
        echo "Checkpoint: seven local files found (hashes checked during installation)."
    else
        echo 'Checkpoint missing or incomplete. Use --model-dir DIR or install with --download.' >&2
        status=1
    fi
    nano_capacity "$profile" "${NANO_SESSIONS:-$sessions}" || status=1
    exit "$status"
fi
if (( !binary )); then
    target=$root/target
    flags=(--locked --release)
    if [[ $profile == 512k ]]; then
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
nano_libraries "$engine"

cancel_model_transfer() {
    trap '' INT TERM
    if [[ $(jobs -pr) == "$1" ]]; then kill -TERM "$1" 2>/dev/null || :; fi
    wait "$1" 2>/dev/null || :
    exit "$2"
}

download_model_part() {
    local client status=0
    # Defer cancellation until we know curl's PID. Only the installer holds the locks.
    trap 'status=130' INT
    trap 'status=143' TERM
    curl -q --fail --location --proto '=https' --proto-redir '=https' \
        --retry 4 --connect-timeout 30 --progress-bar --continue-at - \
        --output "$1" "$2" 8<&- 9<&- &
    client=$!
    trap 'cancel_model_transfer "$client" 130' INT
    trap 'cancel_model_transfer "$client" 143' TERM
    (( status == 0 )) || cancel_model_transfer "$client" "$status"
    wait "$client" || status=$?
    trap - INT TERM
    return "$status"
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
    check_external_path "$local_model" 'the model'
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
            download_model_part "$part" "https://huggingface.co/$repo/resolve/$revision/$name"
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
check_external_path "$model" 'the model'
echo "Checking model SHA-256 ($model)…"
(cd "$model" && sha256sum --strict -c "$root/model.sha256") || die "Expected checkpoint $revision. Check --model-dir."
if [[ -v NANO_RELEASE_FROM ]]; then check_installation; fi
mkdir -p -- "$prefix/bin" "$prefix/lib"
stage=$(mktemp -d "$prefix/lib/.nosia-nano.XXXXXXXX")
pending=0 running=0 activating=0 new_cli=0 new_unit=0 start_client=''
start_candidate() {
    local status=0
    # Defer signals until we know the PID of the systemctl client itself.
    trap 'status=130' INT
    trap 'status=143' TERM
    systemctl --user start "$unit" >/dev/null &
    start_client=$!
    trap 'exit 130' INT
    trap 'exit 143' TERM
    (( status == 0 )) || exit "$status"

    # Bash can interrupt wait even when only the installer received the signal.
    wait "$start_client" || status=$?
    start_client=''
    (( status == 0 )) && nano_owned && url=$(nano_ready_url)
}
recover() {
    local reload=0 previous_url
    if [[ -n $start_client ]]; then
        kill -TERM "$start_client" 2>/dev/null || :
        wait "$start_client" 2>/dev/null || :
    fi
    # A client can exit while systemd is still starting or draining the engine.
    if (( activating )) || { (( running )) && nano_is ActiveState deactivating; }; then
        nano_owned && nano_ctl stop "$unit" || return 1
        nano_stopped && nano_owned || return 1
    fi
    if (( new_unit )) && nano_link_is "$unit_link" "$dest/$unit"; then rm -- "$unit_link" || return 1; fi
    if (( new_cli )) && nano_link_is "$cli" "$link"; then rm -- "$cli" || return 1; fi

    # Either rename could have completed just before a signal was delivered.
    (nano_check_prefix) || return 1
    if [[ ! -d $stage/new ]]; then
        # A reload can fail before activation. Check the files independently of the manager.
        if (( service )); then nano_pristine_unit || return 1; fi
        if (( registered )); then nano_link_is "$unit_link" "$dest/$unit" || return 1; fi
        mv -T "$dest" "$stage/new" || return 1
        reload=$service
    fi
    if [[ -d $stage/old ]]; then
        [[ ! -e $dest && ! -L $dest ]] && mv -T "$stage/old" "$dest" || return 1
        reload=$service
    fi
    if (( reload )); then nano_ctl daemon-reload || return 1; fi
    if (( registered )); then nano_owned || return 1; fi
    if (( running )); then
        if (( !reload )) && nano_is ActiveState active; then return 0; fi
        nano_stopped && previous_url=$(nano_start) && nano_owned || return 1
        echo "Previous service ready: $previous_url" >&2
    fi
}
cleanup() {
    trap '' INT TERM
    if (( pending )) && ! recover; then
        echo "nosia-nano: Recovery failed. Check $dest before retrying." >&2
        echo "Recovery files: $stage" >&2
        if [[ -d $stage/old ]]; then
            echo "Verify the engine has stopped before restoring $stage/old to $dest." >&2
        fi
        if (( service )); then
            echo "Check 'journalctl --user -u $unit' and run 'systemctl --user daemon-reload' after repairs." >&2
            if (( running )); then printf 'Restart with: %q start\n' "$cli" >&2; fi
        fi
        return
    fi
    rm -rf -- "$stage"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir "$stage/new"
install -m 755 "$engine" "$stage/new/engine"
install -m 755 "$root/scripts/nosia-nano" "$stage/new/nosia-nano"
install -m 644 "$root/scripts/"{host.sh,service.sh} "$root/model.sha256" "$stage/new/"
printf '%s\n' "$profile" > "$stage/new/profile"
printf '%s\n' "$sessions" > "$stage/new/sessions"
install -m 644 "$root"/{LICENSE,NOTICE,THIRD_PARTY_NOTICES.md,MODEL-LICENSE.md} "$stage/new/"
if [[ -f $root/COPYRIGHT-library.html ]]; then
    install -m 644 "$root/COPYRIGHT-library.html" "$stage/new/"
fi
printf '%s\n' "$model" > "$stage/new/model-dir"
printf '%s\n' "$CUDA_HOME" > "$stage/new/cuda-dir"
printf '%s\n' "$nano_layout" > "$stage/new/.nosia-install"
if (( service )); then
    install -m 644 "$root/scripts/release.sh" "$stage/new/"
    nano_unit > "$stage/new/$unit"
fi
"$stage/new/nosia-nano" inspect

check_installation
if (( registered )); then
    nano_owned || nano_fail "Registration changed while preparing $unit"
    state=$(nano_get ActiveState) || nano_fail "Cannot query $unit"
    case $state in
        active) running=1 ;;
        inactive|failed) nano_is MainPID 0 || nano_fail "Cannot confirm $unit has stopped" ;;
        *) nano_fail "Cannot update $unit in state '$state'" ;;
    esac
fi
pending=1
if (( running )); then
    nano_stop || nano_fail "Cannot stop $unit"
    # The drain can take minutes. Verify the package and registration again.
    check_installation
    if ! nano_owned || ! nano_stopped; then nano_fail "Service changed while stopping $unit"; fi
fi
if [[ -d $dest ]]; then mv -T "$dest" "$stage/old"; fi
mv -T "$stage/new" "$dest"
if ! nano_link_is "$cli" "$link"; then
    new_cli=1
    ln -sT -- "$link" "$cli"
fi
if (( service )); then
    if (( !registered )); then
        mkdir -p -- "${unit_link%/*}"
        [[ ! -e $unit_link && ! -L $unit_link ]] || die "Existing unit: $unit_link"
        new_unit=1
        ln -sT -- "$dest/$unit" "$unit_link"
    fi
    nano_ctl daemon-reload || die 'Cannot reload the systemd user manager'
    nano_owned || die "Cannot verify $unit"
    if (( new_unit )); then
        nano_disabled || die "Expected $unit to be disabled on first registration"
        nano_inactive || die "Expected $unit to be inactive on first registration"
    elif (( running )); then
        activating=1
        start_candidate || nano_fail "Cannot start the updated $unit"
    fi
fi
# A closed output pipe must not roll back a completed installation.
pending=0
echo "Installed $cli"
printf 'Check: %q doctor\n' "$cli"
if (( running )); then
    echo "Service ready: $url"
elif (( service )); then
    if [[ $(command -v nosia-nano) -ef $cli ]]; then
        echo 'Start: nosia-nano start'
    else
        printf 'Start: %q start\n' "$cli"
    fi
else
    printf 'Run: %q serve\n' "$cli"
fi
