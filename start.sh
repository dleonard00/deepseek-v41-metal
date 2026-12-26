#!/usr/bin/env bash
# Control script for DeepSeek-V4.1-Flash-1214 Bare-Metal Metal 4.1 + NAX + CED + DSpark Engine (Single-Mac).
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${PORT:-${DS41_PORT:-8118}}"
HOST="${HOST:-${DS41_HOST:-0.0.0.0}}"
MODEL_DIR="${MODEL_DIR:-${DS41_MODEL_DIR:-$HOME/models/deepseek/DeepSeek-V4.1-Flash-1214-MLX-Lossless}}"
MODEL_ID="${MODEL_ID:-${DS41_MODEL_ID:-deepseek-v4.1-flash-1214}}"
PYTHON_BIN="${DS41_PYTHON:-$DIR/.venv/bin/python}"

usage() {
    cat <<EOF
Usage: $0 {start|stop|restart|status|run} [options]

Commands:
  start       Start the deepseek-v41-metal HTTP server in the background
  stop        Stop the running server
  restart     Stop and start the server
  status      Show server status and /health output
  run         Run the server in the foreground

Options:
  --model PATH      Path to DeepSeek-V4.1-Flash-1214-MLX-Lossless directory (default: \$MODEL_DIR or \$HOME/models/deepseek/DeepSeek-V4.1-Flash-1214-MLX-Lossless)
  --model-id ID     Model ID advertised by /v1/models (default: $MODEL_ID)
  --host ADDR       Bind address (default: $HOST)
  --port PORT       HTTP listen port (default: $PORT)
  -h, --help        Show this help message

Environment variables:
  MODEL_DIR / DS41_MODEL_DIR   Model directory path
  MODEL_ID / DS41_MODEL_ID     Advertised model ID (default: deepseek-v4.1-flash-1214)
  HOST / DS41_HOST             Bind address (default: 0.0.0.0)
  PORT / DS41_PORT             HTTP listen port (default: 8118)
EOF
}

cmd="${1:-start}"
if [[ "$cmd" == "-h" || "$cmd" == "--help" || "$cmd" == "help" ]]; then
    usage
    exit 0
fi
if [[ $# -gt 0 ]]; then
    shift
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model|--model-dir) MODEL_DIR="$2"; shift 2 ;;
        --model-id) MODEL_ID="$2"; shift 2 ;;
        --host) HOST="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

PIDFILE="$DIR/logs/server-${PORT}.pid"
LOGFILE="$DIR/logs/server-${PORT}.log"
mkdir -p "$DIR/logs"

is_running() {
    if [[ -f "$PIDFILE" ]]; then
        local pid
        pid="$(cat "$PIDFILE" 2>/dev/null || true)"
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            return 0
        fi
    fi
    lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1
}

ensure_built() {
    if [[ ! -d "$MODEL_DIR" ]]; then
        echo "ERROR: Model directory not found: $MODEL_DIR" >&2
        echo "Set MODEL_DIR or pass --model /path/to/DeepSeek-V4.1-Flash-1214-MLX-Lossless" >&2
        return 1
    fi
    if [[ ! -f "$DIR/build/ds41-http" || ! -f "$DIR/build/ds41.metallib" ]]; then
        make -C "$DIR" -j4 build/ds41.metallib build/ds41-http
    fi
    if [[ ! -f "$DIR/build/engram_meta.bin" ]]; then
        if [[ ! -x "$PYTHON_BIN" ]]; then
            (cd "$DIR" && uv sync)
        fi
        "$PYTHON_BIN" -c "
import struct, numpy as np
from pathlib import Path
from server import build_engram_meta
from transformers import AutoTokenizer
m = Path('$MODEL_DIR')
tok = AutoTokenizer.from_pretrained(str(m))
em = build_engram_meta(m, tok, Path('$DIR/build/engram_meta.npz'))
with open('$DIR/build/engram_meta.bin', 'wb') as f:
    f.write(struct.pack('<4sIqq', b'ENGM', 1, len(em['token_map']), int(em['pad_id'])))
    f.write(em['token_map'].tobytes())
    f.write(em['primes'].tobytes())
    f.write(em['multipliers'].tobytes())
    f.write(em['offsets'].tobytes())
"
    fi
}

cmd_start() {
    if is_running; then
        echo "deepseek-v41-metal already running on port $PORT"
        return 0
    fi
    ensure_built
    if [[ "${DS41_SERVER:-native}" == "python" ]]; then
        nohup "$PYTHON_BIN" "$DIR/server.py" \
            --model-dir "$MODEL_DIR" \
            --model-id "$MODEL_ID" \
            --host "$HOST" \
            --port "$PORT" \
            >"$LOGFILE" 2>&1 &
    else
        local launch_prefix=()
        if command -v taskpolicy >/dev/null 2>&1; then
            launch_prefix=(taskpolicy -a -t 0 -l 0)
        fi
        nohup "${launch_prefix[@]}" "$DIR/build/ds41-http" \
            --model-dir "$MODEL_DIR" \
            --metallib "$DIR/build/ds41.metallib" \
            --engram-bin "$DIR/build/engram_meta.bin" \
            --model-id "$MODEL_ID" \
            --host "$HOST" \
            --port "$PORT" \
            >"$LOGFILE" 2>&1 &
    fi
    echo $! >"$PIDFILE"
    for _ in $(seq 1 300); do
        if curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
            echo "deepseek-v41-metal ready on http://127.0.0.1:$PORT (pid $(cat "$PIDFILE"))"
            return 0
        fi
        if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
            echo "deepseek-v41-metal exited during startup! Log tail:" >&2
            tail -n 40 "$LOGFILE" >&2
            rm -f "$PIDFILE"
            return 1
        fi
        sleep 0.5
    done
    echo "Timed out waiting for deepseek-v41-metal on port $PORT" >&2
    if [[ -s "$LOGFILE" ]]; then
        echo "Log tail ($LOGFILE):" >&2
        tail -n 40 "$LOGFILE" >&2
    fi
    cmd_stop >/dev/null 2>&1 || true
    return 1
}

cmd_stop() {
    if [[ -f "$PIDFILE" ]]; then
        local pid
        pid="$(cat "$PIDFILE" 2>/dev/null || true)"
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
            for _ in $(seq 1 30); do
                kill -0 "$pid" 2>/dev/null || break
                sleep 0.2
            done
            kill -9 "$pid" 2>/dev/null || true
        fi
        rm -f "$PIDFILE"
    fi
    local lpids
    lpids="$(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)"
    if [[ -n "$lpids" ]]; then
        kill $lpids 2>/dev/null || true
        sleep 0.5
        kill -9 $lpids 2>/dev/null || true
    fi
    echo "deepseek-v41-metal stopped"
}

cmd_status() {
    if is_running; then
        curl -s "http://127.0.0.1:$PORT/health" && echo ""
        return 0
    else
        echo "deepseek-v41-metal not running"
        return 1
    fi
}

case "$cmd" in
    start)   cmd_start ;;
    stop)    cmd_stop ;;
    restart) cmd_stop; sleep 2; cmd_start ;;
    status)  cmd_status ;;
    run)     ensure_built && exec "$DIR/build/ds41-http" --model-dir "$MODEL_DIR" --metallib "$DIR/build/ds41.metallib" --engram-bin "$DIR/build/engram_meta.bin" --model-id "$MODEL_ID" --host "$HOST" --port "$PORT" ;;
    *)       usage >&2; exit 2 ;;
esac
