#!/usr/bin/env bash
set -euo pipefail

ROOT="${NANO_ROOT:-${HOME}/nosia-nano}"
ENGINE="${NANO_ENGINE:-${ROOT}/target/release/nosia-nano}"
MODEL="${NANO_MODEL:-${MODEL_DIR:-${HOME}/.cache/nosia-nano/9cd610c3f4de49ebdaed5ca745acee74757713d6}}"
BIND="${NANO_BIND:-0.0.0.0}"
PORT="${NANO_PORT:-8024}"
SESSIONS="${NANO_SESSIONS:-2}"
KV_CACHE="${NANO_KV_CACHE:-nvfp4}"
CUDA_DIR="${CUDA_HOME:-/usr/local/cuda}"
KEY_FILE="${NANO_API_KEY_FILE:-${HOME}/.config/nosia-nano/api-key}"
LOG="${NANO_ENGINE_LOG:-${HOME}/nosia-nano.log}"
PID_FILE="${NANO_ENGINE_PID:-${HOME}/nosia-nano.pid}"

# Best measured GB10 settings (Waves 1-4, NVFP4 KV cache, sparse W2)
unset NANO_GB10_EXPERT_REUSE
unset NANO_GB10_EXPERT_ROWS
unset NANO_CONSTRAINED_MTP
unset NANO_SPLIT_MTP
unset NANO_SPARSE_DRAFT
unset NANO_PARTIAL_TOP_K
unset NANO_FAST_TOP_K
unset NANO_GB10_FIRST_PAIR
unset NANO_PARALLEL_MASKS

export NANO_KV_CACHE="$KV_CACHE"
export NANO_NATIVE_EXPERT=1
export NANO_GB10_PROJECTIONS=1
export NANO_GB10_KERNELS=1
export NANO_SHARED_INT4=1
export NANO_GB10_PIPELINE=1
export NANO_GB10_FUSION=1
export NANO_GB10_DECODE_ATTENTION=1
export NANO_FUSED_PREFILL=1
export NANO_GB10_SPARSE_W2=1
export NANO_PDL=0

usage() {
    cat <<'EOF'
Usage: scripts/nosia-nano.sh [start|stop|restart|status|logs] [options]

Starts nosia-nano with NVFP4 KV cache, 2 sessions, and the optimized
GB10 Waves 1-4 flags.

Options:
  --max-prefill   Unset NANO_GB10_SPARSE_W2 for max prefill speed over decode speed.
  --bind ADDR     Listen address (default: 0.0.0.0, or NANO_BIND).
  --port N        Listen port (default: 8024, or NANO_PORT).
  --sessions N    Session count (default: 2, or NANO_SESSIONS).
  --kv-cache MODE e4m3 or nvfp4 (default: nvfp4, or NANO_KV_CACHE).
  --model DIR     Checkpoint directory (default: pinned nosia-nano cache dir).
  --engine FILE   Engine binary (default: $NANO_ROOT/target/release/nosia-nano).
  --key-file FILE API key file (default: $HOME/.config/nosia-nano/api-key).
  --log FILE      Log file (default: $HOME/nosia-nano.log).
  --pid-file FILE PID file (default: $HOME/nosia-nano.pid).
  --foreground    Run in the foreground instead of detached in the background.
  --no-wait       Do not wait for GET /health after starting.
  -h, --help      Show this help.
EOF
}

die() { echo "nosia-nano.sh: $*" >&2; exit 1; }

action="start"
max_prefill=0
foreground=0
wait_ready=1

while (( $# )); do
    case "$1" in
        start|stop|restart|status|logs)
            action="$1"
            shift
            ;;
        --max-prefill)
            max_prefill=1
            shift
            ;;
        --foreground)
            foreground=1
            shift
            ;;
        --no-wait)
            wait_ready=0
            shift
            ;;
        --bind|--port|--sessions|--kv-cache|--model|--engine|--key-file|--log|--pid-file)
            [[ $# -ge 2 && -n "$2" ]] || die "missing value after $1"
            case "$1" in
                --bind) BIND="$2" ;;
                --port) PORT="$2" ;;
                --sessions) SESSIONS="$2" ;;
                --kv-cache) KV_CACHE="$2" ;;
                --model) MODEL="$2" ;;
                --engine) ENGINE="$2" ;;
                --key-file) KEY_FILE="$2" ;;
                --log) LOG="$2" ;;
                --pid-file) PID_FILE="$2" ;;
            esac
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown option: $1 (see --help)"
            ;;
    esac
done

if (( max_prefill )); then
    unset NANO_GB10_SPARSE_W2
fi
export NANO_KV_CACHE="$KV_CACHE"

if [[ ! "$PORT" =~ ^[1-9][0-9]{0,4}$ ]] || (( PORT > 65535 )); then
    die "invalid port: $PORT"
fi
[[ "$SESSIONS" =~ ^[1-9][0-9]*$ ]] || die "invalid sessions: $SESSIONS"
case "$KV_CACHE" in
    e4m3|nvfp4) ;;
    *) die "invalid kv cache mode: $KV_CACHE (expected e4m3 or nvfp4)" ;;
esac

probe_host="$BIND"
if [[ "$BIND" == "0.0.0.0" || "$BIND" == "::" ]]; then
    probe_host="127.0.0.1"
fi
HEALTH_URL="http://${probe_host}:${PORT}/health"

running_pid() {
    [[ -r "$PID_FILE" ]] || return 1
    local pid
    pid=$(<"$PID_FILE")
    [[ "$pid" =~ ^[0-9]+$ ]] || return 1
    kill -0 "$pid" 2>/dev/null || return 1
    local cmd
    cmd=$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true)
    [[ "$cmd" == *"nosia-nano"* && "$cmd" == *" serve "* ]] || return 1
    printf '%s\n' "$pid"
}

wait_for_health() {
    local pid=$1
    for _ in $(seq 1 120); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "nosia-nano.sh: engine exited during startup" >&2
            tail -n 20 "$LOG" >&2 || true
            rm -f -- "$PID_FILE"
            return 1
        fi
        if curl -fsS -m 2 "$HEALTH_URL" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    echo "nosia-nano.sh: engine did not answer $HEALTH_URL" >&2
    tail -n 20 "$LOG" >&2 || true
    return 1
}

do_start() {
    local pid
    if pid=$(running_pid); then
        echo "already running (pid $pid) on $HEALTH_URL"
        return 0
    fi
    rm -f -- "$PID_FILE"
    if [[ ! -r "${MODEL}/params.json" ]]; then
        local snapshot="${HF_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/huggingface}/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6"
        if [[ -r "${snapshot}/params.json" ]]; then
            MODEL="$snapshot"
        fi
    fi
    [[ -x "$ENGINE" ]] || die "engine binary is missing or not executable: $ENGINE"
    [[ -r "${MODEL}/params.json" && -r "${MODEL}/tekken.json" ]] || die "missing model files in $MODEL"
    [[ -r "$KEY_FILE" ]] || die "missing API key file: $KEY_FILE"
    MODEL=$(realpath -e -- "$MODEL")
    KEY_FILE=$(realpath -e -- "$KEY_FILE")
    mkdir -p -- "$(dirname -- "$LOG")" "$(dirname -- "$PID_FILE")"
    local ld_path="${CUDA_DIR}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

    if (( foreground )); then
        exec env LD_LIBRARY_PATH="$ld_path" \
            NANO_KV_CACHE="$KV_CACHE" \
            NANO_SESSIONS="$SESSIONS" \
            NANO_BIND="$BIND" \
            NANO_API_KEY_FILE="$KEY_FILE" \
            "$ENGINE" "$MODEL" serve "$PORT"
    fi

    (
        cd -- "$ROOT" 2>/dev/null || true
        exec nohup env LD_LIBRARY_PATH="$ld_path" \
            NANO_KV_CACHE="$KV_CACHE" \
            NANO_SESSIONS="$SESSIONS" \
            NANO_BIND="$BIND" \
            NANO_API_KEY_FILE="$KEY_FILE" \
            "$ENGINE" "$MODEL" serve "$PORT"
    ) >"$LOG" 2>&1 < /dev/null &
    pid=$!
    printf '%s\n' "$pid" > "$PID_FILE"
    if (( wait_ready )); then
        wait_for_health "$pid" || return 1
    fi
    echo "started pid $pid on http://${BIND}:${PORT} (kv_cache=${KV_CACHE}, sessions=${SESSIONS}, sparse_w2=${NANO_GB10_SPARSE_W2:-0})"
    echo "log: $LOG"
}

do_stop() {
    local pid
    if ! pid=$(running_pid); then
        rm -f -- "$PID_FILE"
        echo "not running"
        return 0
    fi
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 60); do
        if ! kill -0 "$pid" 2>/dev/null; then
            rm -f -- "$PID_FILE"
            echo "stopped pid $pid"
            return 0
        fi
        sleep 1
    done
    echo "nosia-nano.sh: pid $pid did not exit after 60 seconds" >&2
    return 1
}

do_status() {
    local pid
    if ! pid=$(running_pid); then
        echo "not running"
        return 1
    fi
    ps -p "$pid" -o pid=,etime=,args= || true
    if curl -fsS -m 3 "$HEALTH_URL" 2>/dev/null; then
        echo
    else
        echo "health probe failed: $HEALTH_URL" >&2
        return 1
    fi
}

case "$action" in
    start) do_start ;;
    stop) do_stop ;;
    restart) do_stop; do_start ;;
    status) do_status ;;
    logs) tail -n "${LINES:-50}" "$LOG" ;;
esac
