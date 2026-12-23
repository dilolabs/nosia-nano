#!/usr/bin/env bash
# Standalone GitHub release bootstrap, also installed for `nosia-nano update`.
set -euo pipefail
base=https://github.com/dilolabs/nosia-nano/releases
version_pattern='[0-9]+\.[0-9]+\.[0-9]+'

die() { echo "nosia-nano: $*" >&2; exit 1; }
fetch() {
    curl -q --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
        --connect-timeout 15 --max-time 300 --retry 3 --retry-max-time 600 "$@"
}

check_layout() (
    local dest=$1 marker=$1/.nosia-install file
    [[ -d $dest && ! -L $dest && -f $marker && ! -L $marker ]] || die "Unmanaged installation: $dest"
    if [[ -s $marker ]]; then
        cmp -s "$marker" - <<< 'nosia-nano-v1' || die "Unknown installation layout: $dest"
    elif [[ -e $dest/service.sh || -e $dest/nosia-nano.service ]]; then
        die "Unexpected service files in legacy installation: $dest"
    fi
    [[ ! -e $dest/release.sh || -f $dest/nosia-nano.service ]] || die "Unmanaged file: $dest/release.sh"
    shopt -s dotglob nullglob
    for file in "$dest"/*; do
        [[ -f $file && ! -L $file ]] || die "Unexpected entry: $file"
    done
    [[ -x $dest/nosia-nano && -s $dest/profile && -s $dest/sessions &&
       -s $dest/model-dir && -s $dest/cuda-dir ]] || die "Incomplete installation: $dest"
)

download() {
    local url=$1 file=$2 hash
    fetch --output "$work/SHA256SUMS" "$url/SHA256SUMS"
    hash=$(LC_ALL=C awk -v file="$file" '
        $2 == file || $2 == "*" file {
            if (length($1) != 64 || $1 !~ /^[[:xdigit:]]+$/ ||
                ($0 != $1 "  " file && $0 != $1 " *" file)) exit 1
            sum = $1
            matches++
        }
        END { if (matches != 1) exit 1; print sum }
    ' "$work/SHA256SUMS") || die "Expected one SHA-256 checksum for $file"
    fetch --output "$work/$file" "$url/$file"
    (cd "$work" && printf '%s  %s\n' "$hash" "$file" | sha256sum --strict --status -c -) ||
        die "Checksum failed: $file"
}

unpack() {
    local archive=$work/$1.tar.gz
    unset TAR_OPTIONS
    LC_ALL=C tar --numeric-owner --quoting-style=escape --quote-chars=' ' -tvzf "$archive" |
        LC_ALL=C awk -v root="$1/" '
            NF != 6 || $1 !~ /^[-d]/ || index($6, root) != 1 ||
            $6 ~ /[^A-Za-z0-9_+.@\/-]/ || $6 ~ /\/\.\.?($|\/)|\/\// { exit 1 }
            { path = $6; sub(/\/$/, "", path); if (seen[path]++) exit 1 }
            END { if (!NR) exit 1 }
        ' || die 'Unsafe or invalid release archive'
    mkdir "$work/unpack"
    tar --no-same-owner --no-same-permissions -xzf "$archive" -C "$work/unpack"
}

check_release() {
    local root=$1 version=$2 flavor=$3 reported file
    for file in install.sh scripts/nosia-nano scripts/service.sh scripts/release.sh; do
        [[ -f $root/$file && -s $root/$file ]] || die "Expected a release with service and update support: missing $file"
    done
    [[ -x $root/install.sh && -x $root/scripts/nosia-nano ]] || die 'Expected an executable installer and launcher'
    if [[ $flavor == source ]]; then
        [[ -f $root/Cargo.toml && -f $root/Cargo.lock && ! -e $root/binary.sha256 &&
           ! -e $root/bin/nosia-nano ]] || die 'Expected a source release'
    else
        [[ -f $root/binary.sha256 && -s $root/binary.sha256 &&
           -f $root/bin/nosia-nano && -x $root/bin/nosia-nano ]] || die 'Expected a binary release'
    fi
    reported=$("$root/scripts/nosia-nano" --version)
    [[ $reported == "nosia-nano $version" ]] || die 'Release version mismatch'
}

cleanup() {
    trap '' INT TERM
    if [[ -n $installer ]]; then
        # A background job may ignore INT. Only signal our still-running installer.
        if [[ $(jobs -pr) == "$installer" ]]; then kill -TERM "$installer" 2>/dev/null || :; fi
        wait "$installer" 2>/dev/null || :
    fi
    rm -rf -- "$work"
}

main() {
    local prefix=$HOME/.local installed='' flavor=linux-aarch64 input=/dev/null
    local dest cli latest tag version newest name root
    if (( $# )); then
        [[ $# == 2 && $1 == --update && $2 == /* ]] || die 'Usage: release.sh [--update PREFIX]'
        prefix=$2
    fi
    IFS= read -r -d '' prefix < <(realpath -mz -- "$prefix")
    [[ $prefix != / && $prefix != *$'\n'* && ! -L $prefix/bin && ! -L $prefix/lib ]] ||
        die "Unsafe installation prefix: $prefix"
    dest=$prefix/lib/nosia-nano
    cli=$prefix/bin/nosia-nano
    local args=(--prefix "$prefix" --service)
    NANO_RELEASE_FROM=fresh
    if [[ -e $dest || -L $dest || -e $cli || -L $cli ]]; then
        readlink -- "$cli" | cmp -s - <(echo '../lib/nosia-nano/nosia-nano') ||
            die "Unrelated command: $cli"
        check_layout "$dest"
        NANO_RELEASE_FROM=$(stat -Lc '%d:%i' "$dest")
        unset MODEL_DIR CUDA_HOME NANO_SESSIONS
        export HF_HUB_OFFLINE=1
        # Both native launcher layouts use this exact line. Read it without running the file.
        installed=$(LC_ALL=C sed -nE "s/^    --version[|]-V[)] echo 'nosia-nano ($version_pattern)'; exit ;;$/\\1/p" \
            "$dest/nosia-nano")
        [[ $installed =~ ^$version_pattern$ ]] || die 'Unknown installed version'
        case $(<"$dest/profile") in
            270k) ;;
            512k) flavor=source ;;
            *) die 'Invalid installed profile' ;;
        esac
        args+=(--update)
    fi
    if (( $# )); then
        [[ -f $dest/nosia-nano.service ]] || die 'No installed service to update'
        # Release the prefix lock only after recording the installation identity.
        exec 9<&-
    fi

    latest=$(fetch --output /dev/null --write-out '%{url_effective}' "$base/latest")
    tag=${latest#"$base/tag/"}
    [[ $latest == "$base/tag/$tag" && $tag =~ ^v$version_pattern$ ]] || die 'Unexpected GitHub release URL'
    version=${tag#v}
    if [[ -n $installed ]]; then
        newest=$(printf '%s\n' "$version" "$installed" | LC_ALL=C sort -V | tail -n 1)
        # An equal-version foreground install still needs service registration.
        if [[ $newest != "$version" || ( $version == "$installed" && -f $dest/nosia-nano.service ) ]]; then
            echo "Keeping installed nosia-nano $installed (latest: $version)."
            return
        fi
    fi

    installer=''
    work=$(mktemp -d)
    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    name=nosia-nano-$version-$flavor
    download "$base/download/$tag" "$name.tar.gz"
    unpack "$name"
    root=$work/unpack/$name
    check_release "$root" "$version" "$flavor"
    # A piped script must never supply an answer to the model license prompt.
    if [[ -z $installed ]] && { : </dev/tty; } 2>/dev/null; then input=/dev/tty; fi
    export NANO_RELEASE_FROM

    # Keep the child in our terminal's foreground group, but make wait interruptible.
    set +m
    local status=0
    # Defer cancellation until cleanup knows the direct child's PID.
    trap 'status=130' INT
    trap 'status=143' TERM
    "$root/install.sh" "${args[@]}" < "$input" &
    installer=$!
    trap 'exit 130' INT
    trap 'exit 143' TERM
    (( status == 0 )) || exit "$status"
    wait "$installer" || status=$?
    installer=''
    return "$status"
}

main "$@" </dev/null
