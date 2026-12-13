#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${GEO3D_PYTHON:-/pfs/slfan/SIDAZHU/envs/Lingbot3D/bin/python}"
CKPT="${GEO3D_CHECKPOINT_PATH:-/pfs/slfan/SIDAZHU/models/VGGT-1B/model.pt}"
HOST="$(hostname -s)"
LOGDIR="$ROOT/logs"
NOPROXY=(env -u HTTPS_PROXY -u HTTP_PROXY -u https_proxy -u http_proxy -u ALL_PROXY -u all_proxy)

GPU="${1:-0}"
PORT="${2:-18310}"
LOG="$LOGDIR/geo3d_${HOST}_${PORT}.log"
PIDF="$LOGDIR/geo3d_${HOST}_${PORT}.pid"
mkdir -p "$LOGDIR"

if [[ -f "$PIDF" ]] && kill -0 "$(tr -dc '0-9' < "$PIDF")" 2>/dev/null; then
  echo "already running: pid $(cat "$PIDF"), port $PORT"
  exit 0
fi

echo "=== $(date '+%F %T') start Geo3D on GPU $GPU, port $PORT ===" >> "$LOG"
"${NOPROXY[@]}" CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=4 \
  setsid nohup "$PY" "$ROOT/services/geo3d_server.py" \
  --port "$PORT" --checkpoint "$CKPT" --pid-file "$PIDF" \
  >> "$LOG" 2>&1 < /dev/null &

for i in $(seq 1 120); do
  if "${NOPROXY[@]}" curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "Geo3D ready: pid $(cat "$PIDF"), GPU $GPU, port $PORT, log $LOG"
    exit 0
  fi
  sleep 1
done
echo "Geo3D failed to start; tail $LOG:" >&2
tail -n 20 "$LOG" >&2
exit 1
