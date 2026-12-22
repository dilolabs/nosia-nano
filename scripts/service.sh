#!/usr/bin/env bash
# Shared by the installer and installed launcher. Callers set prefix and define die.
nano_layout=nosia-nano-v1

nano_paths() {
    [[ -n ${prefix:-} && $prefix != / && $prefix != *$'\n'* ]] || die 'Invalid installation prefix'
    cli=$prefix/bin/nosia-nano
    dest=$prefix/lib/nosia-nano
    link=../lib/nosia-nano/nosia-nano
}

nano_check_prefix() {
    local marker=$dest/.nosia-install
    if [[ -e $cli || -L $cli ]]; then
        [[ -L $cli && $(readlink "$cli") == "$link" ]] || die "Unrelated command: $cli"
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
                    service.sh) [[ -s $marker ]] || die "Unmanaged file: $file" ;;
                    *) die "Unmanaged file: $file" ;;
                esac
            done
        )
    fi
}

nano_remove() {
    [[ -f $dest/.nosia-install ]] || die "No installation under $prefix"
    if [[ -L $cli ]]; then rm -- "$cli"; fi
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
        ready:1) until nano_probe "${MAINPID:?}"; do sleep 1; done ;;
        run:1) exec "$(dirname -- "$0")/nosia-nano" serve "${NANO_PORT:-8888}" ;;
        *) exit 2 ;;
    esac
fi
