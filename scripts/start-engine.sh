#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/start-engine.sh [start|stop|restart|status|logs] [options]

Run the Nosia Nano CUDA engine directly on a GB10 host, without Docker.
With no action, start runs in the background and waits for GET /health.

Options:
  --port N            Listen port (default NANO_PORT or 8024)
  --bind ADDR         Listen address (default NANO_BIND or 0.0.0.0)
  --sessions N        Session count (default NANO_SESSIONS or 2)
  --kv-cache MODE     e4m3 or nvfp4 (default NANO_KV_CACHE or nvfp4)
  --model DIR         Checkpoint directory (default MODEL_DIR or the
                      nosia-nano cache copy of the pinned revision)
  --key-file FILE     API key file (default NANO_API_KEY_FILE or
                      $HOME/.config/nosia-nano/api-key)
  --engine FILE       Engine binary (default $NANO_ROOT/target/release/nosia-nano)
  --root DIR          Source directory for the engine (default $NANO_ROOT or
                      $HOME/nosia-nano)
  --cuda DIR          CUDA toolkit directory (default CUDA_HOME or /usr/local/cuda)
  --log FILE          Engine log (default $HOME/nosia-nano-engine.log)
  --pid-file FILE     PID file (default $HOME/nosia-nano-engine.pid)
  --foreground        Run in the foreground instead of starting in the background
  --no-wait           Do not wait for /health after starting
  -h, --help          Show this help

Examples:
  scripts/start-engine.sh
  scripts/start-engine.sh restart --kv-cache e4m3 --sessions 1 --port 8024
  scripts/start-engine.sh stop
  scripts/start-engine.sh status
EOF
}

die() { echo "start-engine: $*" >&2; exit 1; }

root=${NANO_ROOT:-"$HOME/nosia-nano"}
engine=${NANO_ENGINE:-}
port=${NANO_PORT:-8024}
bind=${NANO_BIND:-0.0.0.0}
sessions=${NANO_SESSIONS:-2}
kv=${NANO_KV_CACHE:-nvfp4}
model=${NANO_MODEL:-${MODEL_DIR:-}}
key=${NANO_API_KEY_FILE:-"$HOME/.config/nosia-nano/api-key"}
cuda=${CUDA_HOME:-/usr/local/cuda}
log=${NANO_ENGINE_LOG:-"$HOME/nosia-nano-engine.log"}
pidfile=${NANO_ENGINE_PID:-"$HOME/nosia-nano-engine.pid"}
action=start
foreground=0
wait_ready=1

while (( $# )); do
    case $1 in
        start|stop|restart|status|logs) action=$1; shift ;;
        --port|--bind|--sessions|--kv-cache|--model|--key-file|--engine|--root|--cuda|--log|--pid-file)
            [[ $# -ge 2 && -n $2 ]] || die "missing value after $1"
            case $1 in
                --port) port=$2 ;;
                --bind) bind=$2 ;;
                --sessions) sessions=$2 ;;
                --kv-cache) kv=$2 ;;
                --model) model=$2 ;;
                --key-file) key=$2 ;;
                --engine) engine=$2 ;;
                --root) root=$2 ;;
                --cuda) cuda=$2 ;;
                --log) log=$2 ;;
                --pid-file) pidfile=$2 ;;
            esac
            shift 2 ;;
        --foreground) foreground=1; shift ;;
        --no-wait) wait_ready=0; shift ;;
        --help|-h) usage; exit 0 ;;
        *) die "unknown option: $1 (see --help)" ;;
    esac
done

if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    die "invalid port: $port"
fi
[[ $sessions =~ ^[1-9][0-9]*$ ]] || die "invalid sessions: $sessions"
case $kv in e4m3|nvfp4) ;; *) die "invalid kv cache mode: $kv (expected e4m3 or nvfp4)" ;; esac
[[ -n $engine ]] || engine=$root/target/release/nosia-nano
[[ -n $model ]] || model=$HOME/.cache/nosia-nano/9cd610c3f4de49ebdaed5ca745acee74757713d6
if [[ ! -r $model/params.json ]]; then
    snapshot=${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6
    if [[ -r $snapshot/params.json ]]; then model=$snapshot; fi
fi

running_pid() {
    [[ -r $pidfile ]] || return 1
    local pid
    pid=$(<"$pidfile")
    [[ $pid =~ ^[0-9]+$ ]] || return 1
    kill -0 "$pid" 2>/dev/null || return 1
    local cmd
    cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
    [[ $cmd == *"nosia-nano"* && $cmd == *" serve "* ]] || return 1
    printf '%s\n' "$pid"
}

health_url="http://127.0.0.1:$port/health"

wait_for_health() {
    local pid=$1
    for _ in $(seq 1 120); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "start-engine: engine exited during startup" >&2
            tail -n 20 "$log" >&2 || true
            rm -f -- "$pidfile"
            return 1
        fi
        if curl -fsS -m 2 "$health_url" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    echo "start-engine: engine did not answer $health_url" >&2
    tail -n 20 "$log" >&2 || true
    return 1
}

start() {
    local pid
    if pid=$(running_pid); then
        echo "already running (pid $pid) on $health_url"
        return 0
    fi
    rm -f -- "$pidfile"
    [[ -x $engine ]] || die "engine binary is missing or not executable: $engine"
    [[ -r $model/params.json && -r $model/tekken.json ]] || die "missing model files in $model; pass --model DIR"
    [[ -r $key ]] || die "missing API key file: $key"
    model=$(realpath -e -- "$model")
    key=$(realpath -e -- "$key")
    log_dir=$(dirname -- "$log")
    mkdir -p -- "$log_dir" "$(dirname -- "$pidfile")"
    local ld_path="$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if (( foreground )); then
        exec env LD_LIBRARY_PATH="$ld_path" \
            NANO_KV_CACHE="$kv" NANO_SESSIONS="$sessions" NANO_BIND="$bind" \
            NANO_API_KEY_FILE="$key" \
            "$engine" "$model" serve "$port"
    fi
    (
        cd -- "$root" 2>/dev/null || true
        exec nohup env LD_LIBRARY_PATH="$ld_path" \
            NANO_KV_CACHE="$kv" NANO_SESSIONS="$sessions" NANO_BIND="$bind" \
            NANO_API_KEY_FILE="$key" \
            "$engine" "$model" serve "$port"
    ) >"$log" 2>&1 < /dev/null &
    pid=$!
    printf '%s\n' "$pid" > "$pidfile"
    if (( wait_ready )); then
        wait_for_health "$pid" || return 1
    fi
    echo "started pid $pid on $bind:$port (kv_cache=$kv, sessions=$sessions, model=$model)"
    echo "log: $log"
}

stop() {
    local pid
    if ! pid=$(running_pid); then
        rm -f -- "$pidfile"
        echo "not running"
        return 0
    fi
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 60); do
        if ! kill -0 "$pid" 2>/dev/null; then
            rm -f -- "$pidfile"
            echo "stopped pid $pid"
            return 0
        fi
        sleep 1
    done
    echo "start-engine: pid $pid did not exit after 60 seconds" >&2
    return 1
}

status() {
    local pid
    if ! pid=$(running_pid); then
        echo "not running"
        return 1
    fi
    ps -p "$pid" -o pid=,etime=,args= || true
    if curl -fsS -m 3 "$health_url" 2>/dev/null; then
        echo
    else
        echo "health probe failed: $health_url" >&2
    fi
}

case $action in
    start) start ;;
    stop) stop ;;
    restart) stop; start ;;
    status) status ;;
    logs) tail -n "${LINES:-50}" "$log" ;;
esac
