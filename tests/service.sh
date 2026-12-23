#!/usr/bin/env bash
# Run only inside the disposable release and home created by tests/install.sh.
set -euo pipefail
pkg=$1 tmp=$2 root=$3
[[ $HOME == "$tmp/home" && $FIXTURES == "$tmp/files" && $pkg == "$tmp/release copy" ]]
export XDG_CONFIG_HOME="$tmp/config" XDG_RUNTIME_DIR="$tmp/run" STATE="$tmp/state"
mkdir -m 700 "$XDG_CONFIG_HOME" "$XDG_RUNTIME_DIR" "$STATE" "$STATE/bin"
export PATH="$STATE/bin:$PATH"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
unset OWNER SOCKET NEXT_OWNER NEXT_SOCKET SHARED EXTRA_LISTENER HTTP_STATUS NANO_PORT READY_URL
unset LOAD_STATE DROP_INS FRAGMENT ACTIVE_STATE MAIN_PID UNIT_FILE_STATE
unset STOP_ADD STOP_SWAP RELOAD_SWAP

cat > "$STATE/bin/ss" <<'EOF'
#!/bin/bash
set -eu
[[ $LC_ALL == C && $* == '-H -4 -ltnp' ]]
owner=${OWNER:-42}
socket=${SOCKET:-127.0.0.1:8888}
if [[ -e $STATE/queried ]]; then
    owner=${NEXT_OWNER:-$owner}
    socket=${NEXT_SOCKET:-$socket}
fi
users="(\"engine\",pid=$owner,fd=5)"
if [[ ${SHARED:-} == 1 ]]; then users+=',("other",pid=43,fd=6)'; fi
echo "LISTEN 0 128 $socket 0.0.0.0:* users:($users)"
if [[ -n ${EXTRA_LISTENER:-} ]]; then echo "$EXTRA_LISTENER"; fi
EOF
cat > "$STATE/bin/curl" <<'EOF'
#!/bin/bash
set -eu
touch "$STATE/queried"
[[ $* == "-q -s --noproxy * --max-time 2 -o /dev/null -w %{http_code} ${READY_URL:-http://127.0.0.1:8888}/ready" ]]
if [[ -e $STATE/starting ]]; then
    rm "$STATE/starting"
    echo 503
else
    echo "${HTTP_STATUS:-200}"
fi
EOF
cat > "$STATE/bin/systemctl" <<'EOF'
#!/bin/bash
set -eu
[[ $1 == --user ]]
shift
echo "$*" >> "$STATE/commands"
[[ ! -e $STATE/no-manager ]]
unit=nosia-nano.service
link=$XDG_CONFIG_HOME/systemd/user/$unit
case $1 in
    show)
        [[ $# == 5 && $2 == -p && $4 == --value && $5 == "$unit" ]]
        if [[ $3 == DropInPaths && -e $STATE/next-helper ]]; then
            file=$(realpath -e -- "$link")
            if [[ ${HELPER_CHANGE:-} == rewrite ]]; then
                cat "$STATE/next-helper" > "${file%/*}/release.sh"
                rm "$STATE/next-helper"
            else
                mv -T "$STATE/next-helper" "${file%/*}/release.sh"
            fi
        fi
        case $3 in
            LoadState) if [[ -f $link ]]; then echo loaded; else echo "${LOAD_STATE-not-found}"; fi ;;
            FragmentPath) if [[ -f ${FRAGMENT:-$link} ]]; then realpath -e -- "${FRAGMENT:-$link}"; fi ;;
            DropInPaths) echo "${DROP_INS:-}" ;;
            MainPID) if [[ -e $STATE/live || -e $STATE/activating ]]; then echo 42; else echo "${MAIN_PID-0}"; fi ;;
            ActiveState)
                if [[ -e $STATE/activating ]]; then echo activating
                elif [[ -e $STATE/deactivating ]]; then echo deactivating
                elif [[ -e $STATE/live ]]; then echo active
                else echo "${ACTIVE_STATE-inactive}"; fi ;;
            UnitFileState)
                if [[ -e $STATE/enabled ]]; then echo enabled
                elif [[ -e $STATE/runtime ]]; then echo enabled-runtime
                else echo "${UNIT_FILE_STATE-linked}"; fi ;;
            Result) echo success ;;
            *) exit 1 ;;
        esac ;;
    start)
        [[ $* == "start $unit" && ! -e $STATE/activating ]]
        if [[ -p $STATE/block-next ]]; then
            mv "$STATE/block-next" "$STATE/activating"
            trap 'touch "$STATE/client-cancelled"; exit 143' TERM
            echo "$$" > "$STATE/client-ready"
            read -r -t 5 _ <> "$STATE/activating" || :
            touch "$STATE/client-timeout"
            exit 1
        fi
        if [[ -e $STATE/interrupt-next ]]; then
            mv "$STATE/interrupt-next" "$STATE/activating"
            exit 130
        fi
        if [[ -e $STATE/fail-next ]]; then rm "$STATE/fail-next"; exit 1; fi
        [[ ! -e $STATE/fail-start ]]
        if [[ ! -e $STATE/live ]]; then
            file=$(realpath -e -- "$link")
            MAINPID=42 timeout 5 bash "${file%/*}/service.sh" ready >/dev/null
            touch "$STATE/live"
        fi ;;
    stop)
        [[ $* == "stop $unit" ]]
        if [[ -e $STATE/interrupt-stop ]]; then
            mv "$STATE/interrupt-stop" "$STATE/deactivating"
            exit 130
        fi
        if [[ -n ${STOP_ADD:-} ]]; then echo keep > "$STOP_ADD"; fi
        if [[ -n ${STOP_SWAP:-} ]]; then ln -sfT "$STATE/settings" "$STOP_SWAP"; fi
        if [[ -e $STATE/activating ]]; then
            if [[ -e $STATE/refuse-cancel ]]; then exit 0; fi
            if [[ -e $STATE/edit-on-cancel ]]; then echo '# user edits' >> "$link"; fi
            if [[ -e $STATE/swap-on-cancel ]]; then ln -sfT "$STATE/settings" "$link"; fi
        fi
        if [[ ! -e $STATE/refuse-stop ]]; then rm -f "$STATE/live" "$STATE/activating" "$STATE/deactivating"; fi ;;
    disable)
        # A merely linked unit needs no disable. Persistent disable must come last.
        if [[ $* == "disable --runtime --no-reload $unit" ]]; then
            [[ -e $STATE/runtime || -e $STATE/enabled ]]
            rm -f "$STATE/runtime"
        else
            [[ $* == "disable --no-reload $unit" && ! -e $STATE/runtime ]]
            rm "$STATE/enabled"
            if [[ -e $STATE/disable-unlinks ]]; then rm "$link"; fi
        fi ;;
    daemon-reload)
        if [[ -e $STATE/fail-next-reload ]]; then rm "$STATE/fail-next-reload"; exit 1; fi
        [[ ! -e $STATE/fail-reload ]]
        if [[ -e $STATE/edit-on-reload ]]; then
            rm "$STATE/edit-on-reload"
            echo '# user edits' >> "$link"
        fi
        if [[ -n ${RELOAD_SWAP:-} ]]; then ln -sfT "$STATE/settings" "$RELOAD_SWAP"; fi ;;
    *) exit 1 ;;
esac
EOF
chmod +x "$STATE/bin/"{ss,curl,systemctl}
[[ $(command -v systemctl) == "$STATE/bin/systemctl" ]]

reject() {
    if "$@" </dev/null > "$STATE/error" 2>&1; then
        echo "unexpected success: $*" >&2
        exit 1
    fi
}

service=(bash "$pkg/scripts/service.sh")
probe=("${service[@]}" probe 42)
url=http://127.0.0.1:8888/v1
reject env OWNER=420 "${probe[@]}"
reject env OWNER=0 "${service[@]}" probe 0
reject env SHARED=1 "${probe[@]}"
foreign='LISTEN 0 128 127.0.0.1:8888 0.0.0.0:* users:(("other",pid=43,fd=6))'
reject env EXTRA_LISTENER="$foreign" "${probe[@]}"
reject env SOCKET=0.0.0.0:8888 EXTRA_LISTENER="$foreign" "${probe[@]}"
reject env EXTRA_LISTENER='LISTEN 0 128 127.0.0.1:9999 0.0.0.0:* users:(("engine",pid=42,fd=6))' "${probe[@]}"
reject env SOCKET=256.0.0.1:8888 "${probe[@]}"
reject env SOCKET=127.0.0.1:65536 "${probe[@]}"
[[ ! -e $STATE/queried ]]

# A successful response is stale if the owner or the original bind changed.
reject env NEXT_OWNER=43 "${probe[@]}"
rm "$STATE/queried"
reject env NEXT_SOCKET=0.0.0.0:8888 "${probe[@]}"
rm "$STATE/queried"
reject env HTTP_STATUS=503 "${probe[@]}"
actual=$("${probe[@]}")
[[ $actual == "$url" ]]
actual=$(SOCKET=0.0.0.0:8888 "${probe[@]}")
[[ $actual == "$url" ]]
actual=$(SOCKET=192.0.2.1:9000 READY_URL=http://192.0.2.1:9000 "${probe[@]}")
[[ $actual == http://192.0.2.1:9000/v1 ]]

touch "$STATE/starting"
MAINPID=$$ OWNER=$$ timeout 5 "${service[@]}" ready > /dev/null
[[ ! -e $STATE/starting ]]
# ExecStartPost must fail promptly if the main process already exited.
status=0
MAINPID=99999999 timeout 3 "${service[@]}" ready >/dev/null || status=$?
[[ $status == 1 ]] || { echo "Expected ready to exit 1, got $status" >&2; exit 1; }

# The launcher must inherit the PID systemd tracks.
cp "$root/scripts/service.sh" "$STATE/"
printf '%s\n' '#!/bin/bash' 'echo "$$ $*"' > "$STATE/nosia-nano"
chmod +x "$STATE/nosia-nano"
bash "$STATE/service.sh" run | grep -Eq '^[0-9]+ serve 8888$'
NANO_PORT=9000 bash "$STATE/service.sh" run > "$STATE/run" &
pid=$!
wait "$pid"
grep -Fxq "$pid serve 9000" "$STATE/run"

prefix="$tmp/service prefix"
dest=$prefix/lib/nosia-nano
cli=$prefix/bin/nosia-nano
unit=nosia-nano.service
link=$XDG_CONFIG_HOME/systemd/user/$unit
install=("$pkg/install.sh" --prefix "$prefix" --offline)
add=("${install[@]}" --service --model-dir "$FIXTURES")
"${add[@]}" --check >/dev/null
[[ ! -e $prefix && ! -e $XDG_CONFIG_HOME/systemd ]]
grep -Fxq "show -p LoadState --value $unit" "$STATE/commands"
touch "$STATE/no-manager"
reject "${add[@]}" --check
[[ ! -e $prefix && ! -e $XDG_CONFIG_HOME/systemd ]]
reject "${add[@]}"
rm "$STATE/no-manager"

# A service needs the launcher and unit to resolve to the same prefix.
mkdir -p "$prefix"/{bin,lib}
: > "$STATE/commands"
for dir in "$prefix/bin" "$prefix/lib"; do
    mv "$dir" "$dir.real"
    ln -s "$dir.real" "$dir"
    reject "${add[@]}" --check
    reject "${add[@]}"
    [[ ! -e $dest && ! -L $link ]]
    # Plain foreground installation remains independent of service restrictions.
    "${install[@]}" --model-dir "$FIXTURES" >/dev/null
    "$cli" inspect >/dev/null
    reject "${install[@]}" --update --service
    [[ ! -e $dest/$unit && ! -L $link && ! -s $STATE/commands ]]
    "${install[@]}" --uninstall >/dev/null
    rm "$dir"
    mv "$dir.real" "$dir"
done

reject env LOAD_STATE=loaded "${add[@]}"
reject env LOAD_STATE= "${add[@]}"
for char in '%' '$' '"' "\\" $'\n'; do reject "${add[@]}" --prefix "$prefix$char"; done
reject env XDG_CONFIG_HOME="$dest" "${add[@]}"
mkdir -p "${link%/*}"
echo unrelated > "$link"
reject "${add[@]}"
grep -Fxq unrelated "$link"
rm "$link"
ln -s missing "$link"
reject "${add[@]}"
[[ $(readlink "$link") == missing ]]
rm "$link"

# A failed reload or unexpected effective configuration must undo registration.
touch "$STATE/fail-reload"
reject "${add[@]}"
grep -Fxq daemon-reload "$STATE/commands"
[[ ! -e $dest && ! -L $cli && ! -L $link ]]
rm "$STATE/fail-reload"
reject env DROP_INS=override.conf "${add[@]}"
[[ ! -e $dest && ! -L $cli && ! -L $link ]]

# Registering the unit can make a stale enablement link valid again.
ln -s "$link" "$STATE/enabled"
reject "${add[@]}"
[[ $(readlink "$STATE/enabled") == "$link" && ! -e $dest && ! -L $cli && ! -L $link ]]
rm "$STATE/enabled"
touch "$STATE/live"
reject "${add[@]}"
[[ -e $STATE/live && ! -e $dest && ! -L $cli && ! -L $link ]]
rm "$STATE/live"
for override in ACTIVE_STATE=failed ACTIVE_STATE= MAIN_PID=42 MAIN_PID= UNIT_FILE_STATE=enabled-runtime UNIT_FILE_STATE=; do
    reject env "$override" "${add[@]}"
    [[ ! -e $dest && ! -L $cli && ! -L $link ]]
done

settings=$XDG_CONFIG_HOME/nosia-nano/service.env
mkdir -p "${settings%/*}"
printf "PRIVATE=\$(touch %q)\n" "$STATE/sourced" > "$STATE/settings"
install -m 600 "$STATE/settings" "$settings"
"${add[@]}" > "$STATE/installed"
grep -Fq "$(printf '%q start' "$cli")" "$STATE/installed"
[[ -x $cli && $(readlink "$link") == "$dest/$unit" && ! -e $STATE/live ]]
grep -Fxq 'TimeoutStartSec=240' "$link"
grep -Fxq 'TimeoutStopSec=660' "$link"
grep -Fxq 'EnvironmentFile=-%E/nosia-nano/service.env' "$link"
grep -Fxq "ExecStart=/bin/bash \"$dest/service.sh\" run" "$link"
grep -Fxq "ExecStartPost=/bin/bash \"$dest/service.sh\" ready" "$link"
if grep -Eq '^(enable|start|stop|disable) ' "$STATE/commands"; then exit 1; fi
reject "${add[@]}" --prefix "$tmp/second"
reject "${install[@]}" --model-dir "$FIXTURES"
reject "${add[@]}"
grep -Fq -- '--update' "$STATE/error"
"${add[@]}" --check >/dev/null
reject env FRAGMENT="$STATE/settings" "$cli" start
reject env DROP_INS=override.conf "$cli" start
cp "$link" "$STATE/unit"
echo '# user edits' >> "$link"
reject "$cli" start
reject "${install[@]}" --update
reject "${install[@]}" --uninstall
grep -Fxq '# user edits' "$link"
cp "$STATE/unit" "$link"
ln -sf "$dest/./$unit" "$link"
reject "$cli" start
reject "${install[@]}" --uninstall
ln -sf "$dest/$unit" "$link"
for cmd in start stop restart; do reject "$cli" "$cmd" extra; done
reject flock -n "$prefix" "$cli" start
reject env ACTIVE_STATE=activating "$cli" stop
[[ ! -e $STATE/live ]]

# A manual disable can remove the registration. Only explicit management repairs it.
rm "$link"
reject "${add[@]}" --check
[[ ! -L $link ]]
"$cli" stop
[[ $(readlink "$link") == "$dest/$unit" && ! -e $STATE/live ]]
rm "$link"
echo '# changed' >> "$dest/$unit"
reject "$cli" start
[[ ! -L $link ]]
cp "$STATE/unit" "$dest/$unit"
for override in LOAD_STATE=loaded FRAGMENT="$STATE/settings" DROP_INS=override.conf MAIN_PID=43 UNIT_FILE_STATE=enabled; do
    reject env "$override" "$cli" start
    [[ ! -L $link && ! -e $STATE/live ]]
done
touch "$STATE/live"
reject "$cli" uninstall
grep -Fq "systemctl --user status $unit" "$STATE/error"
[[ ! -L $link && -e $STATE/live && -x $cli ]]
rm "$STATE/live"
touch "$STATE/fail-reload"
reject "$cli" start
[[ ! -L $link && ! -e $STATE/live ]]
rm "$STATE/fail-reload"
reject env RELOAD_SWAP="$link" "$cli" start
[[ $(readlink "$link") == "$STATE/settings" && ! -e $STATE/live ]]
rm "$link"

# Another installation may have registered the name while this one was disabled.
"${add[@]}" --prefix "$tmp/second" >/dev/null
reject "$cli" start
reject "${install[@]}" --uninstall
[[ $(readlink "$link") == "$tmp/second/lib/nosia-nano/$unit" && -x $cli && ! -e $STATE/live ]]
"$tmp/second/bin/nosia-nano" uninstall >/dev/null
"${install[@]}" --update >/dev/null
[[ $(readlink "$link") == "$dest/$unit" ]]

"$cli" start | grep -Fq "$url"
"$cli" start | grep -Fq "$url"
reject env OWNER=43 "$cli" start
grep -Fq "journalctl --user -u $unit" "$STATE/error"
[[ -e $STATE/live ]]
"$cli" stop
"$cli" stop
[[ ! -e $STATE/live ]]
inode=$(stat -c %i "$link")
touch "$STATE/enabled" "$STATE/runtime"
"${install[@]}" --update >/dev/null
[[ $(stat -c %i "$link") == "$inode" && -f $link && ! -e $STATE/live && -e $STATE/enabled && -e $STATE/runtime ]]
"$cli" restart | grep -Fq "$url"
touch "$STATE/refuse-stop"
reject "$cli" uninstall
[[ -x $cli && -f $link && -e $STATE/live && -e $STATE/enabled ]]
rm "$STATE/refuse-stop"
# The stop can take minutes. Recheck the package and registration before disable.
reject env STOP_ADD="$dest/notes" "$cli" uninstall
grep -Fxq keep "$dest/notes"
[[ -x $cli && -e $STATE/enabled && -e $STATE/runtime && -f $link ]]
rm "$dest/notes"
"$cli" start >/dev/null
reject env STOP_SWAP="$link" "${install[@]}" --uninstall
[[ $(readlink "$link") == "$STATE/settings" && -e $STATE/enabled && -e $STATE/runtime && -x $cli ]]
ln -sfT "$dest/$unit" "$link"
"$cli" start >/dev/null
mv "$FIXTURES" "$tmp/saved-model"
mv "$pkg" "$tmp/saved-release"
(cd "$HOME" && GPU=none "$cli" uninstall)
mv "$tmp/saved-release" "$pkg"
mv "$tmp/saved-model" "$FIXTURES"
[[ ! -e $STATE/live && ! -e $STATE/enabled && ! -e $STATE/runtime && ! -L $cli && ! -L $link && ! -e $dest ]]
[[ -s $FIXTURES/params.json && ! -e $STATE/sourced ]]
cmp "$STATE/settings" "$settings"

# Foreground installs stay independent. Failed adoption restores the old files.
touch "$STATE/no-manager"
"${install[@]}" --model-dir "$FIXTURES" >/dev/null
"$cli" serve | grep -Fxq 8888
reject "$cli" start
rm "$STATE/no-manager"
mv "$dest/service.sh" "$STATE/helper"
mv "$dest/.nosia-install" "$STATE/marker"
touch "$dest/.nosia-install" "$dest/$unit"
reject "${install[@]}" --uninstall
[[ -f $dest/$unit ]]
rm "$dest/$unit"
mv "$STATE/marker" "$dest/.nosia-install"
mv "$STATE/helper" "$dest/service.sh"
touch "$STATE/fail-reload"
reject "${install[@]}" --update --service
[[ -x $cli && ! -L $link && ! -e $dest/$unit ]]
"$cli" inspect >/dev/null
rm "$STATE/fail-reload"
reject env UNIT_FILE_STATE=enabled "${install[@]}" --update --service
[[ -x $cli && ! -L $link && ! -e $dest/$unit ]]
UNIT_FILE_STATE=disabled PATH="$prefix/bin:$PATH" "${install[@]}" --update --service > "$STATE/installed"
grep -Fq 'nosia-nano start' "$STATE/installed"
[[ -f $link && ! -e $STATE/live ]]

# disable may remove the registration itself. Restore it on a failed reload.
touch "$STATE/enabled" "$STATE/disable-unlinks" "$STATE/fail-reload"
reject "${install[@]}" --uninstall
[[ -x $cli && ! -e $STATE/enabled && $(readlink "$link") == "$dest/$unit" ]]
rm "$STATE/fail-reload"
touch "$STATE/runtime"
"${install[@]}" --uninstall
[[ ! -e $STATE/runtime && ! -L $cli && ! -L $link && ! -e $dest && ! -e $STATE/sourced ]]
cmp "$STATE/settings" "$settings"
UNIT_FILE_STATE=linked-runtime "${add[@]}" >/dev/null

# Exercise updates against a running, enabled registration with distinct releases.
release() {
    cp "$STATE/$1" "$pkg/bin/nosia-nano"
    (cd "$pkg" && sha256sum bin/nosia-nano > binary.sha256)
}
expect_actions() {
    local action
    awk '$1 != "show" {print $1}' "$STATE/commands" |
        diff -u <(for action; do echo "$action"; done) -
    : > "$STATE/commands"
}
expect_previous_ready() {
    cmp "$STATE/old" "$dest/engine"
    [[ -e $STATE/live && -e $STATE/enabled && ! -e $STATE/activating && ! -e $STATE/deactivating ]]
    grep -Fxq "Previous service ready: $url" "$STATE/error"
}
expect_recovery_files() {
    local recovery
    if grep -Fq 'Previous service ready' "$STATE/error"; then exit 1; fi
    recovery=$(sed -n 's/^Recovery files: //p' "$STATE/error")
    [[ $recovery == "$prefix/lib/.nosia-nano."* && -d $recovery ]]
    cmp "$STATE/$1" "$recovery/$1/engine"
}

update=("${install[@]}" --update)
touch "$STATE/enabled"
"$cli" start >/dev/null
cp "$pkg/bin/nosia-nano" "$STATE/old"
cp "$STATE/old" "$STATE/new"
echo '# new engine' >> "$STATE/new"
release new
: > "$STATE/commands"
# An implicit service update must also reject a redirected bin or lib before downtime.
for dir in "$prefix/bin" "$prefix/lib"; do
    mv "$dir" "$dir.real"
    ln -s "$dir.real" "$dir"
    reject "${update[@]}"
    [[ -e $STATE/live && ! -s $STATE/commands ]]
    cmp "$STATE/old" "$dest/engine"
    rm "$dir"
    mv "$dir.real" "$dir"
done
reject env CONTEXT=524288 "${update[@]}"
grep -Fq 'Engine context does not match' "$STATE/error" || { cat "$STATE/error" >&2; exit 1; }
expect_actions
cmp "$STATE/old" "$dest/engine"
[[ -e $STATE/live && -e $STATE/enabled ]]

touch "$STATE/refuse-stop"
reject "${update[@]}"
expect_actions stop
cmp "$STATE/old" "$dest/engine"
[[ -e $STATE/live ]]
rm "$STATE/refuse-stop"

# A long drain can invalidate checks made before stopping.
reject env STOP_ADD="$dest/notes" "${update[@]}"
expect_actions stop
grep -Fxq keep "$dest/notes"
cmp "$STATE/old" "$dest/engine"
rm "$dest/notes"
"$cli" start >/dev/null
reject env STOP_SWAP="$link" "${update[@]}"
expect_actions start stop
[[ $(readlink "$link") == "$STATE/settings" ]]
cmp "$STATE/old" "$dest/engine"
ln -sfT "$dest/$unit" "$link"
"$cli" start >/dev/null
expect_actions start

# Terminate the installer immediately after each successful rename.
cat > "$STATE/bin/mv" <<'EOF'
#!/bin/bash
set -eu
/bin/mv "$@"
if [[ $1 == -T && ${2##*/} == "$INTERRUPT_MOVE" ]]; then kill -TERM "$PPID"; fi
EOF
chmod +x "$STATE/bin/mv"
for source in nosia-nano new; do
    reject env INTERRUPT_MOVE="$source" "${update[@]}"
    expect_actions stop daemon-reload start
    expect_previous_ready
done
rm "$STATE/bin/mv"

# Finish a pending stop before starting the previous engine again.
touch "$STATE/interrupt-stop"
reject "${update[@]}"
expect_actions stop stop start
expect_previous_ready

# A start client can exit before systemd has finished starting the engine.
for failure in fail-next interrupt-next fail-next-reload; do
    touch "$STATE/$failure"
    reject "${update[@]}"
    if [[ $failure == fail-next-reload ]]; then
        expect_actions stop daemon-reload daemon-reload start
    else
        expect_actions stop daemon-reload start stop daemon-reload start
    fi
    expect_previous_ready
done

# Signal only the installer once its client is waiting on the pending start.
mkfifo "$STATE/block-next" "$STATE/client-ready"
"${update[@]}" </dev/null > "$STATE/error" 2>&1 &
installer_pid=$!
read -r -t 10 client_pid <> "$STATE/client-ready"
[[ $installer_pid != "$$" && $installer_pid != "$client_pid" ]]
kill -TERM "$installer_pid"
status=0
wait "$installer_pid" || status=$?
if [[ -e $STATE/client-timeout ]]; then echo 'Installer waited for the start timeout' >&2; exit 1; fi
[[ $status == 143 && -e $STATE/client-cancelled && ! -d /proc/$client_pid ]]
expect_actions stop daemon-reload start stop daemon-reload start
expect_previous_ready

"${update[@]}" --service > "$STATE/installed"
expect_actions stop daemon-reload start
grep -Fxq "Service ready: $url" "$STATE/installed"
cmp "$STATE/new" "$dest/engine"
[[ -e $STATE/live && -e $STATE/enabled ]]
"$cli" stop
expect_actions stop
release old
for override in ACTIVE_STATE=activating ACTIVE_STATE=deactivating ACTIVE_STATE= MAIN_PID=42; do
    reject env "$override" "${update[@]}"
    expect_actions
    cmp "$STATE/new" "$dest/engine"
done
for state in failed inactive; do
    ACTIVE_STATE=$state "${update[@]}" >/dev/null
    expect_actions daemon-reload
    cmp "$STATE/old" "$dest/engine"
    [[ ! -e $STATE/live && -e $STATE/enabled ]]
done

# If even the old engine won't start, keep the failed release for diagnosis.
release new
"$cli" start >/dev/null
expect_actions start
touch "$STATE/fail-start"
reject "${update[@]}"
expect_actions stop daemon-reload start stop daemon-reload start
cmp "$STATE/old" "$dest/engine"
[[ ! -e $STATE/live && -e $STATE/enabled ]]
expect_recovery_files new
rm "$STATE/fail-start"

# A reload or a blocking stop can give someone time to change the candidate unit.
for change in edit-on-reload swap-on-reload edit-on-cancel swap-on-cancel; do
    "$cli" start >/dev/null
    expect_actions start
    if [[ $change == *-on-reload ]]; then
        if [[ $change == edit-on-reload ]]; then
            touch "$STATE/edit-on-reload"
            reject "${update[@]}"
        else
            reject env RELOAD_SWAP="$link" "${update[@]}"
        fi
        expect_actions stop daemon-reload
    else
        touch "$STATE/interrupt-next" "$STATE/$change"
        reject "${update[@]}"
        expect_actions stop daemon-reload start stop
        rm "$STATE/$change"
    fi
    [[ ! -e $STATE/activating && ! -e $STATE/live && -e $STATE/enabled ]]
    cmp "$STATE/new" "$dest/engine"
    expect_recovery_files old
    if [[ $change == edit-* ]]; then
        grep -Fxq '# user edits' "$link"
        cp "$STATE/unit" "$link"
    else
        [[ $(readlink "$link") == "$STATE/settings" ]]
        ln -sfT "$dest/$unit" "$link"
    fi
    cp "$STATE/old" "$dest/engine"
done

# Never put the old files back under an engine that could still be starting.
"$cli" start >/dev/null
expect_actions start
touch "$STATE/interrupt-next" "$STATE/refuse-cancel"
reject "${update[@]}"
expect_actions stop daemon-reload start stop
[[ -e $STATE/activating && -e $STATE/enabled ]]
cmp "$STATE/new" "$dest/engine"
expect_recovery_files old
rm "$STATE/refuse-cancel"
"$STATE/bin/systemctl" --user stop "$unit"
release old

# Refuse a command swapped even during the last reload.
reject env RELOAD_SWAP="$cli" "$cli" uninstall
[[ $(readlink "$cli") == "$STATE/settings" && -f $dest/$unit ]]
ln -sfT ../lib/nosia-nano/nosia-nano "$cli"
"$cli" uninstall >/dev/null

bash "$root/tests/release.sh" "$pkg" "$root"
