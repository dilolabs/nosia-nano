#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --dist ]]; then
    cd "$(dirname "$(dirname "$(realpath "$0")")")"
    version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml)
    cmp scripts/release.sh dist/install.sh
    [[ -x dist/install.sh ]] || { echo 'dist/install.sh is not executable' >&2; exit 1; }
    expected_assets=(install.sh)
    for flavor in source linux-aarch64; do
        name=nosia-nano-$version-$flavor
        expected_assets+=("$name.tar.gz")
        tar -xOzf "dist/$name.tar.gz" "$name/install.sh" | cmp - install.sh
        for helper in service.sh release.sh; do
            tar -xOzf "dist/$name.tar.gz" "$name/scripts/$helper" | cmp - "scripts/$helper"
        done
    done
    awk '{print $2}' dist/SHA256SUMS | sort | diff -u <(printf '%s\n' "${expected_assets[@]}" | sort) -
    (cd dist && sha256sum --strict -c SHA256SUMS)
    exit
fi

# Only run the remaining checks with the disposable installation, model and user manager mocks.
pkg=$1 root=$2 tmp=${STATE%/*}
[[ $tmp == /* && $HOME == "$tmp/home" && $pkg == "$tmp/release copy" &&
   $FIXTURES == "$tmp/files" && $STATE == "$tmp/state" && $XDG_CONFIG_HOME == "$tmp/config" &&
   $PATH == "$STATE/bin:$tmp/mocks:"* && $(command -v systemctl) == "$STATE/bin/systemctl" &&
   $(command -v nvidia-smi) == "$tmp/mocks/nvidia-smi" && -s $FIXTURES/params.json ]]
script=$root/scripts/release.sh
[[ -f $script ]] || { echo "Missing release bootstrap: $script" >&2; exit 1; }
prefix=$HOME/.local
cli=$prefix/bin/nosia-nano
dest=$prefix/lib/nosia-nano
link=$XDG_CONFIG_HOME/systemd/user/nosia-nano.service
base=https://github.com/dilolabs/nosia-nano/releases
assets=$STATE/assets
export TMPDIR=$STATE/downloads
mkdir -m 700 "$assets" "$assets/bin" "$TMPDIR"
export PATH="$assets/bin:$prefix/bin:$PATH"
cat > "$assets/bin/curl" <<'EOF'
#!/bin/bash
set -euo pipefail
base=https://github.com/dilolabs/nosia-nano/releases
url=${!#}
if [[ $url == http://* ]]; then
    if [[ -e $STATE/client-cancelled && -n $(find "$TMPDIR" -name install.sh -print -quit) ]]; then
        touch "$STATE/download-during-recovery"
    fi
    exec "$STATE/bin/curl" "$@"
fi
echo "$url" >> "$STATE/requests"
if [[ $url == https://huggingface.co/* && -n ${MODEL_INTERRUPT:-} ]]; then
    part=${@: -2:1}
    [[ $* == *'--continue-at - --output '* && $part == "$STATE/model-cache"/nosia-nano/*/*.part ]]
    # Signal only the isolated bootstrap, the parent of this mock's installer.
    [[ $(awk '$1 == "PPid:" {print $2}' "/proc/$PPID/status") == "$BOOTSTRAP_PID" ]]
    echo partial > "$part"
    echo "$$ $PPID $part" > "$STATE/model-started"
    trap 'touch "$STATE/model-stopped"; exit 143' TERM
    kill -s "$MODEL_INTERRUPT" "$BOOTSTRAP_PID"
    read -r -t 5 _ <> "$STATE/stall-model" || :
    exit 28
fi
[[ $1 == -q && $* == *'--fail --silent --show-error --location'* &&
   $* == *'--proto =https --proto-redir =https'* && $* == *'--retry '* &&
   $* == *'--connect-timeout '* && $* == *'--max-time '* ]]
while (( $# )); do
    case $1 in
        --output) out=$2; shift ;;
        --write-out) format=$2; shift ;;
    esac
    shift
done
if [[ $url == "$base/latest" ]]; then
    [[ $out == /dev/null && $format == '%{url_effective}' ]]
    cat "$STATE/latest"
else
    path=${url#"$base/download/"}
    [[ $url == "$base/download/$path" && $out == "$TMPDIR/"* &&
       $path =~ ^v[0-9]+\.[0-9]+\.[0-9]+/(SHA256SUMS|nosia-nano-[0-9.]+-(linux-aarch64|source)\.tar\.gz)$ ]]
    cp "$STATE/assets/$path" "$out"
    if [[ $path == *.tar.gz ]]; then
        if [[ -e $STATE/interrupted ]]; then exit 18; fi
        if [[ -e $STATE/redirect ]]; then ln -sT "$STATE/external" "$(<"$STATE/redirect")"; fi
        if [[ -e $STATE/replace ]]; then
            dest=$HOME/.local/lib/nosia-nano
            mv "$dest" "$STATE/previous"
            cp -a "$STATE/previous" "$dest"
        fi
    fi
fi
EOF
chmod +x "$assets/bin/curl"
[[ $(command -v curl) == "$assets/bin/curl" ]]

make_release() (
    local name=nosia-nano-$1-linux-aarch64
    mkdir "$assets/v$1"
    cd "$assets/v$1"
    cp -r "$pkg" "$name"
    sed -i -E "s/(nosia-nano )[0-9]+\.[0-9]+\.[0-9]+/\1$1/" "$name/scripts/nosia-nano"
    tar -czf "$name.tar.gz" "$name"
    sha256sum "$name.tar.gz" > SHA256SUMS
)
reject() {
    if "$@" </dev/null > "$STATE/error" 2>&1; then
        echo "unexpected success: $*" >&2
        exit 1
    fi
}
reject_update() {
    reject "$cli" update
    if (( $# )) && ! grep -Fq "$1" "$STATE/error"; then cat "$STATE/error" >&2; exit 1; fi
    [[ -e $STATE/live && $("$cli" --version) == "nosia-nano $old" ]]
    if grep -qv '^show ' "$STATE/commands"; then cat "$STATE/commands" >&2; exit 1; fi
    [[ -z $(find "$TMPDIR" -mindepth 1 -print -quit) ]]
}
reject_package() {
    local reason=$1
    shift
    tar -czf "$archive" "$@"
    sha256sum "$archive" > SHA256SUMS
    reject_update "$reason"
}

old=91.0.0 new=100.0.0
make_release "$old"
make_release "$new"
echo "$base/tag/v$old" > "$STATE/latest"
if setsid --wait bash < "$script" > "$STATE/error" 2>&1; then exit 1; fi
grep -Fq 'Non-interactive install' "$STATE/error"
printf '%s\n' "$base/latest" "$base/download/v$old/SHA256SUMS" \
    "$base/download/v$old/nosia-nano-$old-linux-aarch64.tar.gz" | diff -u - "$STATE/requests"
[[ ! -e $dest && ! -L $link && ! -e $STATE/live ]]

# The piped bootstrap must still read a real terminal with job control enabled.
printf -v bootstrap 'cat %q | bash -m' "$script"
if printf 'n\n' | SHELL=/bin/bash timeout 10 script -qec "$bootstrap" /dev/null > "$STATE/tty"; then exit 1; fi
grep -Fq 'Download cancelled' "$STATE/tty"
[[ ! -e $dest && ! -L $link ]]

# Accept the prompt, then interrupt the bootstrap during a stalled model transfer.
mkfifo "$STATE/stall-model"
printf -v bootstrap "export BOOTSTRAP_PID=\$\$; exec bash < %q" "$script"
for signal in TERM INT; do
    rm -f "$STATE/model-started" "$STATE/model-stopped"
    status=0
    printf 'y\n' | SHELL=/bin/bash MODEL_INTERRUPT="$signal" XDG_CACHE_HOME="$STATE/model-cache" \
        timeout 10 script -qec "$bootstrap" /dev/null > "$STATE/tty" || status=$?
    read -r curl_pid installer_pid part < "$STATE/model-started"
    if [[ ! -e $STATE/model-stopped || -d /proc/$curl_pid || -d /proc/$installer_pid ]]; then
        echo "Bootstrap failed to cancel and reap the model download on $signal" >&2
        exit 1
    fi
    if [[ $signal == TERM ]]; then [[ $status == 143 ]]; else [[ $status == 130 ]]; fi
    grep -Fxq partial "$part"
    flock -n "${part%/*}" true
    flock -n "$prefix" true
    [[ ! -e ${part%.part} && ! -e $dest && ! -L $link && -z $(find "$TMPDIR" -mindepth 1 -print -quit) ]]
done

# The fresh-install decision must not authorize writes through a new symlink.
mkdir "$STATE/external"
for path in "$prefix/bin" "$prefix/lib" "$prefix"; do
    if [[ $path == "$prefix" ]]; then rmdir "$prefix"; fi
    echo "$path" > "$STATE/redirect"
    reject env MODEL_DIR="$FIXTURES" setsid --wait bash "$script"
    [[ -L $path && ! -L $link && -z $(find "$STATE/external" -mindepth 1 -print -quit) ]]
    rm "$path"
done
rm "$STATE/redirect"

cuda="$STATE/cuda toolkit"
# Exercise non-seekable stdin just like curl | bash.
# shellcheck disable=SC2002
cat "$script" | MODEL_DIR="$FIXTURES" CUDA_HOME="$cuda" setsid --wait bash > "$STATE/installed"
grep -Fxq 'Start: nosia-nano start' "$STATE/installed"
[[ -f $link && ! -e $STATE/live && ! -e $STATE/enabled ]]
cmp "$script" "$dest/release.sh"
"$cli" --help | grep -qw update
"$cli" start >/dev/null
: > "$STATE/commands"
: > "$STATE/requests"
reject "$cli" update extra
reject env DROP_INS=foreign.conf "$cli" update

# The systemd ownership queries can block while the updater is replaced or edited.
printf 'touch %q\n' "$STATE/untrusted" > "$STATE/foreign-helper"
for kind in link file copy rewrite; do
    case $kind in
        link) ln -s "$STATE/foreign-helper" "$STATE/next-helper" ;;
        copy) cp "$script" "$STATE/next-helper" ;;
        *) cp "$STATE/foreign-helper" "$STATE/next-helper" ;;
    esac
    inode=$(stat -c %i "$dest/release.sh")
    reject env HELPER_CHANGE="$kind" "$cli" update
    if [[ $kind == rewrite ]]; then [[ $(stat -c %i "$dest/release.sh") == "$inode" ]]; fi
    [[ ! -e $STATE/next-helper && ! -e $STATE/untrusted && ! -s $STATE/requests ]]
    rm "$dest/release.sh"
    cp "$script" "$dest/release.sh"
done

# Bootstrap must verify the installed layout before reading version metadata.
mv "$dest/nosia-nano" "$STATE/launcher"
printf '#!/bin/bash\ntouch %q\n' "$STATE/untrusted" > "$dest/nosia-nano"
chmod +x "$dest/nosia-nano"
echo unknown > "$dest/.nosia-install"
reject bash "$script"
echo nosia-nano-v1 > "$dest/.nosia-install"
mv "$dest/nosia-nano" "$STATE/unmanaged"
ln -s "$STATE/unmanaged" "$dest/nosia-nano"
reject bash "$script"
mv -T "$STATE/launcher" "$dest/nosia-nano"
[[ ! -e $STATE/untrusted && ! -s $STATE/requests ]]

"$cli" update >/dev/null
setsid --wait bash < "$script" >/dev/null
echo "$base/tag/v90.0.0" > "$STATE/latest"
"$cli" update >/dev/null
echo "$base/tag/v$new-rc1" > "$STATE/latest"
reject_update
echo "https://example.org/tag/v$new" > "$STATE/latest"
reject_update
for _ in {1..5}; do echo "$base/latest"; done | diff -u - "$STATE/requests"

echo "$base/tag/v$new" > "$STATE/latest"
cd "$assets/v$new"
name=nosia-nano-$new-linux-aarch64
archive=$name.tar.gz
cp SHA256SUMS sums
sed 's/  /  other-/' sums > SHA256SUMS
reject_update 'Expected one SHA-256 checksum'
sed 's/^./x/' sums > SHA256SUMS
reject_update 'Expected one SHA-256 checksum'
cat sums sums > SHA256SUMS
reject_update 'Expected one SHA-256 checksum'
cp sums SHA256SUMS
touch "$STATE/interrupted"
reject_update
rm "$STATE/interrupted"
cp "$archive" original
touch "$name/extra"
tar -czf "$archive" "$name"
reject_update 'Checksum failed'

# Even correctly hashed packages must be safe to unpack.
ln -s ../outside "$name/link"
reject_package 'Unsafe or invalid release archive' "$name"
rm "$name/link"
reject_package 'Unsafe or invalid release archive' --transform='s|/extra$|/../outside|' "$name"
reject_package 'Unsafe or invalid release archive' --hard-dereference "$name" "$name/install.sh"
reject_package 'Expected a binary release' --transform='s|/binary.sha256$|/missing|' "$name"
mv "$name/scripts/service.sh" helper
mkdir "$name/scripts/service.sh"
reject_package 'Expected a release with service' "$name"
rmdir "$name/scripts/service.sh"
mv helper "$name/scripts/service.sh"
mv "$name/scripts/nosia-nano" launcher
cp "$pkg/scripts/nosia-nano" "$name/scripts/"
reject_package 'Release version mismatch' "$name"
mv launcher "$name/scripts/nosia-nano"

echo 512k > "$dest/profile"
source_archive=nosia-nano-$new-source.tar.gz
echo invalid > "$source_archive"
sha256sum "$source_archive" > SHA256SUMS
reject_update
grep -Fxq "$base/download/v$new/$source_archive" "$STATE/requests"
echo 270k > "$dest/profile"
mv original "$archive"
mv sums SHA256SUMS

# A different installation can win the prefix lock during download.
touch "$STATE/replace"
reject_update 'Installation changed during download'
[[ -d $STATE/previous ]]
rm "$STATE/replace"
mv "$FIXTURES/params.json" "$STATE/saved"
: > "$STATE/requests"
reject_update
if grep -qv "^$base/" "$STATE/requests"; then exit 1; fi
mv "$STATE/saved" "$FIXTURES/params.json"

# Signal only the public command while its installer waits for the candidate.
for signal in TERM INT; do
    rm -f "$STATE/client-cancelled" "$STATE/download-during-recovery"
    mkfifo "$STATE/block-next"
    # Undo Bash's inherited SIGINT ignore for this isolated background command.
    env --default-signal=INT "$cli" update </dev/null > "$STATE/error" 2>&1 &
    wrapper=$!
    read -r -t 10 client <> "$STATE/client-ready"
    [[ $wrapper != "$$" && $wrapper != "$client" && -p $STATE/activating ]]
    kill -s "$signal" "$wrapper"
    status=0
    wait "$wrapper" || status=$?
    if [[ -e $STATE/client-timeout ]]; then echo "Update failed to forward $signal" >&2; exit 1; fi
    if [[ $signal == TERM ]]; then [[ $status == 143 ]]; else [[ $status == 130 ]]; fi
    [[ -e $STATE/client-cancelled && ! -d /proc/$client && ! -e $STATE/activating ]]
    [[ -e $STATE/live && $("$cli" --version) == "nosia-nano $old" ]]
    grep -Fxq 'Previous service ready: http://127.0.0.1:8888/v1' "$STATE/error"
    [[ -e $STATE/download-during-recovery && -z $(find "$TMPDIR" -mindepth 1 -print -quit) ]]
    [[ -z $(find "$prefix/lib" -maxdepth 1 -name '.nosia-nano.*' -print -quit) ]]
    awk '$1 != "show" {print $1}' "$STATE/commands" |
        diff -u <(printf '%s\n' stop daemon-reload start stop daemon-reload start) -
    : > "$STATE/commands"
done

echo 5 > "$dest/sessions"
MODEL_DIR=/missing CUDA_HOME=/wrong NANO_SESSIONS=2 "$cli" update > "$STATE/updated"
grep -Fxq 'Service ready: http://127.0.0.1:8888/v1' "$STATE/updated"
awk '$1 != "show" {print $1}' "$STATE/commands" | diff -u <(printf '%s\n' stop daemon-reload start) -
[[ $("$cli" --version) == "nosia-nano $new" && -e $STATE/live ]]
[[ $(<"$dest/model-dir") == "$FIXTURES" && $(<"$dest/cuda-dir") == "$cuda" &&
   $(<"$dest/profile") == 270k && $(<"$dest/sessions") == 5 ]]
"$cli" uninstall >/dev/null
[[ ! -e $dest && ! -L $cli && ! -L $link && ! -e $STATE/live ]]

# A foreground install at the same version still needs registration.
"$name/install.sh" --prefix "$prefix" --offline --model-dir "$FIXTURES" >/dev/null
reject "$cli" update
reject env NANO_RELEASE_FROM=fresh "$name/install.sh" --prefix "$prefix" --service --offline --model-dir "$FIXTURES"
echo keep > "$dest/release.sh"
reject "$cli" uninstall
reject "$name/install.sh" --prefix "$prefix" --update --service --offline
reject bash "$script"
grep -Fxq keep "$dest/release.sh"
rm "$dest/release.sh"

# Even a launcher with a valid version line must not run during discovery.
mv "$dest/nosia-nano" "$STATE/launcher"
printf '#!/bin/bash\ntouch %q\n' "$STATE/untrusted" > "$dest/nosia-nano"
cat "$STATE/launcher" >> "$dest/nosia-nano"
chmod +x "$dest/nosia-nano"
echo keep > "$dest/notes"
reject bash "$script"
grep -Fxq keep "$dest/notes"
[[ ! -e $STATE/untrusted ]] || { echo 'Bootstrap executed the installed launcher' >&2; exit 1; }
rm "$dest/notes"
[[ ! -L $link ]]
setsid --wait bash < "$script" > "$STATE/installed"
grep -Fxq 'Start: nosia-nano start' "$STATE/installed"
[[ -f $link && ! -e $STATE/live && ! -e $STATE/untrusted && $(<"$dest/model-dir") == "$FIXTURES" ]]
"$cli" uninstall >/dev/null
[[ ! -e $dest && ! -L $cli && ! -L $link && ! -e $STATE/live && -s $FIXTURES/params.json ]]

# A native v10.1 installation has an empty marker and no management helpers.
ln -s "$prefix" "$STATE/offline-prefix"
CUDA_HOME="$cuda" "$pkg/install.sh" --prefix "$STATE/offline-prefix" --offline --model-dir "$FIXTURES" >/dev/null
rm "$dest/service.sh" "$dest/.nosia-install"
echo 3 > "$dest/sessions"
cat > "$dest/nosia-nano" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
dir=$(dirname "$(realpath "$0")")
case ${1:-} in
    --version|-V) echo 'nosia-nano 10.1.0'; exit ;;
    ''|--help|-h) exit ;;
esac
EOF
reject bash "$script"
touch "$STATE/empty-marker"
ln -s "$STATE/empty-marker" "$dest/.nosia-install"
reject bash "$script"
mv -T "$STATE/empty-marker" "$dest/.nosia-install"
for file in service.sh release.sh nosia-nano.service; do
    echo keep > "$dest/$file"
    reject bash "$script"
    grep -Fxq keep "$dest/$file"
    rm "$dest/$file"
done
MODEL_DIR=/missing CUDA_HOME=/wrong NANO_SESSIONS=2 setsid --wait bash < "$script" >/dev/null
[[ -f $link && ! -e $STATE/live && $("$cli" --version) == "nosia-nano $new" ]]
[[ $(<"$dest/model-dir") == "$FIXTURES" && $(<"$dest/cuda-dir") == "$cuda" &&
   $(<"$dest/profile") == 270k && $(<"$dest/sessions") == 3 ]]
"$cli" uninstall >/dev/null

# The installed command can also update a stopped service outside ~/.local.
custom="$STATE/custom prefix"
"$assets/v$old/nosia-nano-$old-linux-aarch64/install.sh" --prefix "$custom" --service --offline --model-dir "$FIXTURES" >/dev/null
"$custom/bin/nosia-nano" update >/dev/null
[[ $("$custom/bin/nosia-nano" --version) == "nosia-nano $new" && ! -e $dest && ! -e $STATE/live ]]
"$custom/bin/nosia-nano" uninstall >/dev/null
[[ ! -L $link && ! -e $custom/lib/nosia-nano ]]
[[ -z $(find "$TMPDIR" -mindepth 1 -print -quit) ]]
