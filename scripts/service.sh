#!/usr/bin/env bash
# Shared by the installer and installed launcher. Callers set prefix and define die.
nano_layout=nosia-nano-v1

nano_paths() {
    [[ -n ${prefix:-} && $prefix != / && $prefix != *$'\n'* ]] || die 'Invalid installation prefix'
    cli=$prefix/bin/nosia-nano
    dest=$prefix/lib/nosia-nano
    link=../lib/nosia-nano/nosia-nano
    unit=nosia-nano.service
    unit_link=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$unit
}

nano_link_is() {
    [[ -L $1 ]] && readlink -- "$1" | cmp -s - <(printf '%s\n' "$2")
}

nano_check_prefix() {
    local marker=$dest/.nosia-install
    if [[ -e $cli || -L $cli ]]; then
        nano_link_is "$cli" "$link" || die "Unrelated command: $cli"
    fi
    if [[ -e $dest || -L $dest ]]; then
        [[ ! -L $dest && ! -L $marker && -f $marker ]] || die "Unmanaged installation: $dest"
        if [[ -s $marker ]]; then
            cmp -s "$marker" - <<< "$nano_layout" || die "Unknown installation layout: $dest"
        fi
        # Never discard user data that was added to the installation directory.
        (
            shopt -s dotglob nullglob
            for file in "$dest"/*; do
                [[ -f $file && ! -L $file ]] || die "Unexpected entry: $file"
                case ${file##*/} in
                    .nosia-install|engine|nosia-nano|host.sh|profile|sessions|model.sha256|model-dir|cuda-dir|LICENSE|NOTICE|MODEL-LICENSE.md|THIRD_PARTY_NOTICES.md|COPYRIGHT-library.html) ;;
                    service.sh|"$unit") [[ -s $marker ]] || die "Unmanaged file: $file" ;;
                    release.sh) nano_pristine_unit || die "Unmanaged file: $file" ;;
                    *) die "Unmanaged file: $file" ;;
                esac
            done
        )
    fi
}

nano_unit() {
    cat <<EOF
[Unit]
Description=Nosia Nano

[Service]
Type=exec
Environment=NANO_BIND=127.0.0.1 NANO_PORT=8888
EnvironmentFile=-%E/nosia-nano/service.env
ExecStart=/bin/bash "$dest/service.sh" run
ExecStartPost=/bin/bash "$dest/service.sh" ready
TimeoutStartSec=240
TimeoutStopSec=660
Restart=no

[Install]
WantedBy=default.target
EOF
}

nano_ctl() { systemctl --user "$@"; }
nano_get() { nano_ctl show -p "$1" --value "$unit"; }
nano_is() {
    local value
    value=$(nano_get "$1") && [[ $value == "$2" ]]
}
nano_fail() { die "$*. See: journalctl --user -u $unit"; }

nano_has_unit() {
    [[ -f $dest/$unit ]] || nano_link_is "$unit_link" "$dest/$unit"
}

nano_safe_unit_paths() {
    [[ $dest =~ ^/[-a-zA-Z0-9._+/\ ]+$ && $unit_link == /* &&
       ! -L $prefix/bin && ! -L $prefix/lib ]]
}

nano_pristine_unit() {
    nano_safe_unit_paths && [[ -f $dest/$unit && ! -L $dest/$unit ]] &&
        cmp -s "$dest/.nosia-install" - <<< "$nano_layout" &&
        nano_unit | cmp -s - "$dest/$unit"
}

nano_owned() {
    local fragment
    nano_link_is "$unit_link" "$dest/$unit" && nano_pristine_unit &&
        nano_is LoadState loaded &&
        fragment=$(nano_get FragmentPath) && [[ $fragment -ef $dest/$unit ]] &&
        nano_is DropInPaths ''
}

nano_disabled() {
    local state
    state=$(nano_get UnitFileState) &&
        [[ $state == disabled || $state == linked || $state == linked-runtime ]]
}

nano_inactive() { nano_is ActiveState inactive && nano_is MainPID 0; }

nano_require_unit() {
    nano_owned && return 0
    nano_pristine_unit || nano_fail "Missing or changed $dest/$unit; restore the installed unit before retrying"

    # A manual disable may have removed the registration. Never adopt a running unit.
    if [[ ! -e $unit_link && ! -L $unit_link ]] &&
        nano_is LoadState not-found && nano_is FragmentPath '' &&
        nano_is DropInPaths '' && nano_inactive &&
        ln -sT -- "$dest/$unit" "$unit_link"; then
        if nano_ctl daemon-reload && nano_owned && nano_disabled && nano_inactive; then return 0; fi
        if nano_link_is "$unit_link" "$dest/$unit"; then
            rm -- "$unit_link"
            nano_ctl daemon-reload || :
        fi
    fi
    nano_fail "Cannot verify $unit_link. Check 'systemctl --user status $unit' for a competing unit or overrides, resolve conflicts, then run 'systemctl --user daemon-reload' and retry"
}

nano_stopped() {
    local state
    state=$(nano_get ActiveState) && [[ $state == inactive || $state == failed ]] &&
        nano_is MainPID 0
}

nano_stop() {
    local state
    state=$(nano_get ActiveState) || return 1
    case $state in
        inactive|failed) nano_is MainPID 0 ;;
        active) nano_ctl stop "$unit" && nano_stopped && nano_is Result success ;;
        *) return 1 ;;
    esac
}

nano_ready_url() {
    local pid url
    pid=$(nano_get MainPID) && url=$(nano_probe "$pid") &&
        nano_is MainPID "$pid" && nano_is ActiveState active && echo "$url"
}

nano_start() { nano_ctl start "$unit" && nano_ready_url; }

nano_unregister() {
    local state
    state=$(nano_get UnitFileState) || return 1
    case $state in
        enabled|enabled-runtime)
            # Persistent enablement can hide runtime links. Keep the registration
            # available until both scopes have been cleaned up.
            nano_ctl disable --runtime --no-reload "$unit" || return 1
            if [[ $state == enabled ]]; then
                nano_owned || return 1
                nano_ctl disable --no-reload "$unit" || return 1
            fi ;;
        disabled|linked|linked-runtime) ;;
        *) return 1 ;;
    esac
    # disable can remove the registration along with the enablement links.
    if [[ -e $unit_link || -L $unit_link ]]; then
        nano_link_is "$unit_link" "$dest/$unit" || return 1
        rm -- "$unit_link" || return 1
    fi
    nano_ctl daemon-reload
}

nano_remove() {
    [[ -f $dest/.nosia-install ]] || die "No installation under $prefix"
    if nano_has_unit; then
        nano_require_unit
        nano_stop || nano_fail "Cannot stop $unit"
        # A long drain gives other programs time to change the installation.
        nano_check_prefix
        nano_owned || nano_fail "Registration changed while stopping $unit"
        if ! nano_unregister; then
            if [[ ! -e $unit_link && ! -L $unit_link ]] && ln -sT -- "$dest/$unit" "$unit_link"; then
                nano_ctl daemon-reload || :
            fi
            nano_fail "Cannot unregister $unit; installation kept"
        fi
    fi
    nano_check_prefix
    if nano_link_is "$cli" "$link"; then rm -- "$cli"; fi
    rm -rf -- "$dest"
    echo "Removed Nosia Nano from $prefix. Cached models were kept."
}

nano_socket() {
    # Reject shared sockets and other listeners bound to the same endpoint.
    LC_ALL=C ss -H -4 -ltnp | awk -v owner=",pid=$1," '
        $1 == "LISTEN" {
            listeners[$4]++
            if (index($0, owner)) {
                matches++
                socket = $4
                if (/,pid=.*,pid=/) shared = 1
            }
        }
        END {
            if (matches != 1 || shared || listeners[socket] != 1) exit 1
            # A more specific loopback listener would answer a wildcard probe.
            target = socket
            if (sub(/^0\.0\.0\.0:/, "127.0.0.1:", target) && listeners[target]) exit 1
            print socket
        }'
}

nano_probe() {
    local pid=${1:-} socket address port url status current
    local octet='([1-9]?[0-9]|1[0-9]{2}|2[0-4][0-9]|25[0-5])'
    [[ $pid =~ ^[1-9][0-9]*$ ]] || return 1
    socket=$(nano_socket "$pid") || return 1
    [[ $socket =~ ^($octet\.){3}$octet:[1-9][0-9]{0,4}$ ]] || return 1
    address=${socket%:*}
    port=${socket##*:}
    (( port <= 65535 )) || return 1
    if [[ $address == 0.0.0.0 ]]; then address=127.0.0.1; fi
    url=http://$address:$port
    status=$(curl -q -s --noproxy '*' --max-time 2 -o /dev/null -w '%{http_code}' "$url/ready") || return 1
    [[ $status == 200 ]] || return 1
    current=$(nano_socket "$pid") || return 1
    [[ $current == "$socket" ]] || return 1
    printf '%s/v1\n' "$url"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    set -euo pipefail
    case ${1:-}:$# in
        probe:2) nano_probe "$2" ;;
        ready:1)
            until nano_probe "${MAINPID:?}"; do
                kill -0 "$MAINPID" 2>/dev/null || exit 1
                sleep 1
            done ;;
        run:1) exec "$(dirname -- "$0")/nosia-nano" serve "${NANO_PORT:-8888}" ;;
        *) exit 2 ;;
    esac
fi
