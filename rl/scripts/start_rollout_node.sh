#!/usr/bin/env bash
# One node-local SAM3 on a GPU shared with vLLM, then the Fast-RUA rollout node.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
: "${WORK_DIR:?Fast-RUA installation directory}"
source "$ROOT/rl/scripts/env_paths.sh"
: "${SAM3_PYTHON:?SAM3 Python installed on this node}"
: "${SAM3_CHECKPOINT_PATH:?SAM3 checkpoint accessible on this node}"
SAM3_GPU=${SAM3_GPU:-7}
SAM3_PORT=${SAM3_PORT:-18300}
# Explicit variables are authoritative; do not silently source another machine's paths.
export RUA_HARNESS_ENV=${RUA_HARNESS_ENV:-/dev/null}
if [[ ! "$SAM3_GPU" =~ ^[0-7]$ ]] || [[ ! "$SAM3_PORT" =~ ^[0-9]+$ ]] || (( SAM3_PORT < 1 || SAM3_PORT > 65535 )); then
  echo 'Expected SAM3_GPU=0..7 and SAM3_PORT=1..65535' >&2
  exit 1
fi
if { [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] && [[ "$CUDA_VISIBLE_DEVICES" != '0,1,2,3,4,5,6,7' ]]; } || [[ $(nvidia-smi -L | wc -l) -ne 8 ]]; then
  echo 'This B200 recipe requires all eight physical GPUs visible to each node launcher' >&2
  exit 1
fi
# A minimal cloud image may lack libGL; SAM's vision dependencies use the shared
# Mesa libraries. Scope this to SAM so GPU policy workers keep their own library search.
LD_LIBRARY_PATH="$WORK_DIR/envs/mesa/lib:${RUA_HARNESS_HOST_LIB:-$WORK_DIR/envs/rua-harness-host/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  bash "$RUA_HARNESS_ROOT/scripts/sam3_service.sh" start "$SAM3_GPU" "$SAM3_PORT"
# Refuse an existing service on the wrong GPU/checkpoint instead of stopping somebody else's service.
curl --noproxy '*' -fsS --max-time 10 "http://127.0.0.1:$SAM3_PORT/health" | \
  "$SAM3_PYTHON" -c '
import json, pathlib, sys
h = json.load(sys.stdin)
if not h.get("ok") or str(h.get("gpu")) != sys.argv[1] or pathlib.Path(h.get("checkpoint", "")).resolve() != pathlib.Path(sys.argv[2]).resolve():
    raise SystemExit("SAM3 health/GPU/checkpoint mismatch: " + repr(h))
print("Local SAM3 ready on GPU " + sys.argv[1])
' "$SAM3_GPU" "$SAM3_CHECKPOINT_PATH"
role=${RUA_HARNESS_RAY_ROLE:-rollout}
if [[ $role != rollout && $role != hybrid ]]; then
  echo 'RUA_HARNESS_RAY_ROLE must be rollout or hybrid' >&2
  exit 1
fi
HEAD_ADDR=${1:-${RAY_HEAD_IP:+${RAY_HEAD_IP}:6379}}
if [[ $role == rollout && -z $HEAD_ADDR ]]; then
  echo 'Standalone rollout nodes require a Ray head address (<head-ip>:6379 or RAY_HEAD_IP)' >&2
  exit 1
fi
if [[ ${RUA_HARNESS_BENCH:-libero} == robolab && ${ROBOLAB_PLACEMENT:-external} == colocated ]]; then
  role=rollout_robolab
fi
exec bash "$ROOT/scripts/start_ray_node.sh" "$role" "$HEAD_ADDR"
