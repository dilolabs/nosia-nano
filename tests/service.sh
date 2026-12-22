#!/usr/bin/env bash
# Run only inside the disposable release and home created by tests/install.sh.
set -euo pipefail
pkg=$1 tmp=$2 root=$3
[[ $HOME == "$tmp/home" && $FIXTURES == "$tmp/files" && $pkg == "$tmp/release copy" ]]
export XDG_CONFIG_HOME="$tmp/config" XDG_RUNTIME_DIR="$tmp/run" STATE="$tmp/state"
mkdir -m 700 "$XDG_CONFIG_HOME" "$XDG_RUNTIME_DIR" "$STATE" "$STATE/bin"
export PATH="$STATE/bin:$PATH"
unset OWNER SOCKET NEXT_OWNER NEXT_SOCKET SHARED EXTRA_LISTENER HTTP_STATUS NANO_PORT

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
[[ $* == '-q -s --noproxy * --max-time 2 -o /dev/null -w %{http_code} http://127.0.0.1:8888/ready' ]]
if [[ -e $STATE/starting ]]; then
    rm "$STATE/starting"
    echo 503
else
    echo "${HTTP_STATUS:-200}"
fi
EOF
cat > "$STATE/bin/systemctl" <<'EOF'
#!/bin/bash
echo "Unexpected systemctl: $*" >&2
exit 1
EOF
chmod +x "$STATE/bin/"{ss,curl,systemctl}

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

touch "$STATE/starting"
MAINPID=54 OWNER=54 timeout 5 "${service[@]}" ready > /dev/null
[[ ! -e $STATE/starting ]]

# The launcher must inherit the PID systemd tracks.
cp "$root/scripts/service.sh" "$STATE/"
printf '%s\n' '#!/bin/bash' 'echo "$$ $*"' > "$STATE/nosia-nano"
chmod +x "$STATE/nosia-nano"
bash "$STATE/service.sh" run | grep -Eq '^[0-9]+ serve 8888$'
NANO_PORT=9000 bash "$STATE/service.sh" run > "$STATE/run" &
pid=$!
wait "$pid"
grep -Fxq "$pid serve 9000" "$STATE/run"
