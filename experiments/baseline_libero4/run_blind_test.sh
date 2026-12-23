#!/usr/bin/env bash
set -euo pipefail

# Official LIBERO 4-suite blind test launcher (TEST_SEEDS=20..29, 400 eps/model).
# Uses GPU 4 (vLLM 49K) + GPU 6 (2x SAM3). Never touches GPUs 0-3, 5, 7.

ROOT="/pfs/slfan/SIDAZHU/MiniRUA"
SCRIPT_DIR="${ROOT}/experiments/baseline_libero4"
MODEL_PATH="${MODEL_PATH:-${ROOT}/work/models/Fast-RUA-4B-SFT}"
RUN_DIR="${ROOT}/work/runs/baseline_libero4/baseline_libero4_official"
OUT_DIR="${OUT_DIR:-${RUN_DIR}/blind_test_s20_29}"

VLLM_GPU="${VLLM_GPU:-4}"
SAM3_GPU="${SAM3_GPU:-6}"
SAM3_PORT="${SAM3_PORT:-18310}"
SAM3_PORT_2="${SAM3_PORT_2:-18311}"
VLLM_PORT="${VLLM_PORT:-18090}"
GW_PORT="${GW_PORT:-48720}"
WORKERS="${WORKERS:-8}"

mkdir -p "${OUT_DIR}" /tmp/minirua_triton /tmp/minirua_flashinfer "${ROOT}/work/tmp/vllm_cache"
source "${ROOT}/harness/config/env.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRITON_CACHE_DIR=/tmp/minirua_triton
export VLLM_CACHE_ROOT="${ROOT}/work/tmp/vllm_cache"
export FLASHINFER_WORKSPACE_BASE=/tmp/minirua_flashinfer
export VLLM_NO_USAGE_STATS=1
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    kill -TERM "${pid}" 2>/dev/null || true
  done
  sleep 2
  for pid in "${PIDS[@]:-}"; do
    kill -KILL "${pid}" 2>/dev/null || true
  done
}
trap cleanup EXIT

echo "=== Starting LIBERO 4-Suite Official Blind Test (TEST_SEEDS=20..29) ==="
echo "  OUT_DIR=${OUT_DIR} | VLLM_GPU=${VLLM_GPU} | SAM3_GPU=${SAM3_GPU} (2x) | WORKERS=${WORKERS}"

echo "[1/4] Starting SAM3 #1 on GPU ${SAM3_GPU} (port ${SAM3_PORT})..."
CUDA_VISIBLE_DEVICES="${SAM3_GPU}" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 MALLOC_ARENA_MAX=4 \
  "${SAM3_PYTHON}" "${ROOT}/harness/services/sam3_server.py" \
  --port "${SAM3_PORT}" --checkpoint "${SAM3_CHECKPOINT_PATH}" \
  > "${OUT_DIR}/sam3.log" 2>&1 &
PIDS+=($!)

echo "[1b/4] Starting SAM3 #2 on GPU ${SAM3_GPU} (port ${SAM3_PORT_2})..."
CUDA_VISIBLE_DEVICES="${SAM3_GPU}" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 MALLOC_ARENA_MAX=4 \
  "${SAM3_PYTHON}" "${ROOT}/harness/services/sam3_server.py" \
  --port "${SAM3_PORT_2}" --checkpoint "${SAM3_CHECKPOINT_PATH}" \
  > "${OUT_DIR}/sam3_2.log" 2>&1 &
PIDS+=($!)

echo "[2/4] Starting vLLM (49K, LoRA enabled) on GPU ${VLLM_GPU} (port ${VLLM_PORT})..."
MODEL_PATH="${MODEL_PATH}" \
SERVED_NAME="fast-rua-4b" \
CUDA_VISIBLE_DEVICES="${VLLM_GPU}" TP_SIZE=1 HOST="127.0.0.1" PORT="${VLLM_PORT}" \
GPU_MEM_UTIL=0.75 MAX_MODEL_LEN=49152 MAX_NEW_TOKENS=2048 MAX_NUM_SEQS=16 \
PYTHON_BIN="${ROOT}/work/envs/server/bin/python" \
  bash "${ROOT}/serving/serve_vllm.sh" \
  --attention-config '{"backend":"TRITON_ATTN"}' \
  --mm-encoder-attn-backend TORCH_SDPA \
  --enable-lora --max-lora-rank 16 \
  > "${OUT_DIR}/vllm.log" 2>&1 &
PIDS+=($!)

echo "Waiting for SAM3 (2x) and vLLM..."
for i in $(seq 1 360); do
  s1=0; s2=0; v=0
  curl -sf --max-time 2 "http://127.0.0.1:${SAM3_PORT}/health" >/dev/null 2>&1 && s1=1
  curl -sf --max-time 2 "http://127.0.0.1:${SAM3_PORT_2}/health" >/dev/null 2>&1 && s2=1
  curl -sf --max-time 2 "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1 && v=1
  if [[ $s1 -eq 1 && $s2 -eq 1 && $v -eq 1 ]]; then
    echo "All inference services READY after ${i}s!"
    break
  fi
  if (( i % 30 == 0 )); then
    echo "  waiting... ${i}s (sam3_1=$s1, sam3_2=$s2, vllm=$v)"
  fi
  sleep 1
done
curl -sf --max-time 5 "http://127.0.0.1:${SAM3_PORT}/health" >/dev/null || { echo "SAM3 #1 failed!"; tail -n 30 "${OUT_DIR}/sam3.log"; exit 1; }
curl -sf --max-time 5 "http://127.0.0.1:${SAM3_PORT_2}/health" >/dev/null || { echo "SAM3 #2 failed!"; tail -n 30 "${OUT_DIR}/sam3_2.log"; exit 1; }
curl -sf --max-time 5 "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null || { echo "vLLM failed!"; tail -n 30 "${OUT_DIR}/vllm.log"; exit 1; }

echo "[3/4] Starting rl_gateway.py on port ${GW_PORT}..."
PYTHONUNBUFFERED=1 "${ROOT}/work/envs/harness/bin/python" "${ROOT}/work/runs/rl_4b_spatial/rl_gateway.py" \
  --port "${GW_PORT}" --model "fast-rua-4b" \
  --upstream "http://127.0.0.1:${VLLM_PORT}/v1/chat/completions" \
  --records-dir "${OUT_DIR}/init_gw" \
  > "${OUT_DIR}/gateway.log" 2>&1 &
PIDS+=($!)
gw_ok=0
for i in $(seq 1 20); do
  if curl -sf --max-time 2 "http://127.0.0.1:${GW_PORT}/" >/dev/null 2>&1; then
    gw_ok=1
    echo "Gateway READY after ${i}s!"
    break
  fi
  sleep 1
done
[[ $gw_ok -eq 1 ]] || { echo "Gateway failed!"; tail -n 20 "${OUT_DIR}/gateway.log"; exit 1; }

echo "[4/4] Running sequential 400-ep blind tests: base -> step_0015 -> step_0040..."
PYTHONUNBUFFERED=1 "${ROOT}/work/envs/server/bin/python" "${SCRIPT_DIR}/eval_blind_test.py" \
  --out-dir "${OUT_DIR}" \
  --models \
    "base" \
    "step_0015=${RUN_DIR}/ckpt/step_0015" \
    "step_0040=${RUN_DIR}/ckpt/step_0040" \
  --vllm-url "http://127.0.0.1:${VLLM_PORT}" \
  --gw-url "http://127.0.0.1:${GW_PORT}" \
  --sam3-url "http://127.0.0.1:${SAM3_PORT},http://127.0.0.1:${SAM3_PORT_2}" \
  --seed-start 20 \
  --seed-end 30 \
  --workers "${WORKERS}" \
  --max-turns 40 \
  --max-tokens 2048 \
  2>&1 | tee -a "${OUT_DIR}/eval.log"
