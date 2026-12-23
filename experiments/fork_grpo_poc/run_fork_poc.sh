#!/usr/bin/env bash
set -euo pipefail

ROOT="/pfs/slfan/SIDAZHU/MiniRUA"
POC_DIR="${ROOT}/experiments/fork_grpo_poc"
LOG_DIR="${ROOT}/work/runs/fork_grpo_poc"

MODEL_PATH="${MODEL_PATH:-${ROOT}/work/models/Fast-RUA-4B-SFT}"
DEFAULT_LORA="${ROOT}/work/runs/baseline_libero4/baseline_libero4_official/ckpt/step_0020"
if [[ ! -d "${DEFAULT_LORA}" ]]; then
  DEFAULT_LORA="${ROOT}/work/runs/rl_dual_memory_vs_baseline/baseline_nomem_rl/ckpt/step_0020"
fi
LORA_PATH="${LORA_PATH:-${DEFAULT_LORA}}"
LORA_NAME="${LORA_NAME:-lora_step_0020}"
SERVE_MODEL="${SERVE_MODEL:-${LORA_NAME}}"

TASK="${TASK:-libero_10_t6}"
SEED="${SEED:-20}"
K="${K:-4}"
TEMP="${TEMP:-0.7}"
FORK_STRATEGY="${FORK_STRATEGY:-auto}"
FORK_TEMP="${FORK_TEMP:-}"
MIN_REM="${MIN_REM:-150}"
REQUIRE_SUBGOAL="${REQUIRE_SUBGOAL:-0}"

VLLM_GPU="${VLLM_GPU:-4}"
SAM3_GPU="${SAM3_GPU:-6}"
VLLM_PORT="${VLLM_PORT:-18082}"
SAM3_PORT="${SAM3_PORT:-18312}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.75}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-49152}"

REUSE_SAM3_URL="${REUSE_SAM3_URL:-}"
REUSE_VLLM_URL="${REUSE_VLLM_URL:-}"

OUT_DIR="${OUT_DIR:-${LOG_DIR}/results_${TASK}_s${SEED}_${FORK_STRATEGY}}"
LOG_FILE="${LOG_FILE:-${OUT_DIR}/poc.log}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}" /tmp/minirua_triton /tmp/minirua_flashinfer "${ROOT}/work/tmp/vllm_cache"
source "${ROOT}/harness/config/env.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRITON_CACHE_DIR=/tmp/minirua_triton
export VLLM_CACHE_ROOT="${ROOT}/work/tmp/vllm_cache"
export FLASHINFER_WORKSPACE_BASE=/tmp/minirua_flashinfer
export VLLM_NO_USAGE_STATS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PIDS=()
cleanup() {
  if (( ${#PIDS[@]} > 0 )); then
    echo "Cleaning up started services..."
    for pid in "${PIDS[@]:-}"; do
      kill -TERM "${pid}" 2>/dev/null || true
    done
    sleep 2
    for pid in "${PIDS[@]:-}"; do
      kill -KILL "${pid}" 2>/dev/null || true
    done
  fi
}
trap cleanup EXIT

if [[ -n "${REUSE_SAM3_URL}" ]]; then
  SAM3_URL="${REUSE_SAM3_URL}"
  echo "[1/3] Reusing existing SAM3 at ${SAM3_URL}"
else
  SAM3_URL="http://127.0.0.1:${SAM3_PORT}"
  echo "[1/3] Starting SAM3 on GPU ${SAM3_GPU} (port ${SAM3_PORT})..."
  CUDA_VISIBLE_DEVICES="${SAM3_GPU}" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 MALLOC_ARENA_MAX=4 \
    "${SAM3_PYTHON}" "${ROOT}/harness/services/sam3_server.py" \
    --port "${SAM3_PORT}" --checkpoint "${SAM3_CHECKPOINT_PATH}" \
    > "${LOG_DIR}/sam3.log" 2>&1 &
  PIDS+=($!)
fi

if [[ -n "${REUSE_VLLM_URL}" ]]; then
  VLLM_URL="${REUSE_VLLM_URL}"
  echo "[2/3] Reusing existing vLLM at ${VLLM_URL}"
else
  VLLM_URL="http://127.0.0.1:${VLLM_PORT}/v1"
  echo "[2/3] Starting vLLM (${MODEL_PATH} + ${LORA_NAME}) on GPU ${VLLM_GPU} (port ${VLLM_PORT})..."
  LORA_ARGS=()
  if [[ -n "${LORA_PATH}" && -d "${LORA_PATH}" ]]; then
    LORA_ARGS=(--enable-lora --max-lora-rank 16 --lora-modules "${LORA_NAME}=${LORA_PATH}")
  fi
  MODEL_PATH="${MODEL_PATH}" \
  SERVED_NAME="fast-rua-4b" \
  CUDA_VISIBLE_DEVICES="${VLLM_GPU}" TP_SIZE=1 HOST="127.0.0.1" PORT="${VLLM_PORT}" \
  GPU_MEM_UTIL="${GPU_MEM_UTIL}" MAX_MODEL_LEN="${MAX_MODEL_LEN}" MAX_NEW_TOKENS=2048 MAX_NUM_SEQS=8 \
  PYTHON_BIN="${ROOT}/work/envs/server/bin/python" \
    bash "${ROOT}/serving/serve_vllm.sh" \
    --attention-config '{"backend":"TRITON_ATTN"}' \
    --mm-encoder-attn-backend TORCH_SDPA \
    "${LORA_ARGS[@]}" \
    > "${LOG_DIR}/vllm.log" 2>&1 &
  PIDS+=($!)
fi

VLLM_HEALTH_URL="${VLLM_URL%/v1}/health"
echo "Waiting for SAM3 (${SAM3_URL}) and vLLM (${VLLM_HEALTH_URL})..."
for i in $(seq 1 360); do
  s_ok=0; v_ok=0
  curl -sf --max-time 2 "${SAM3_URL}/health" >/dev/null 2>&1 && s_ok=1
  curl -sf --max-time 2 "${VLLM_HEALTH_URL}" >/dev/null 2>&1 && v_ok=1
  if [[ $s_ok -eq 1 && $v_ok -eq 1 ]]; then
    echo "SAM3 and vLLM READY after ${i}s!"
    break
  fi
  if (( i % 30 == 0 )); then
    echo "  waiting... ${i}s (sam3=$s_ok, vllm=$v_ok)"
  fi
  sleep 1
done
curl -sf --max-time 5 "${SAM3_URL}/health" >/dev/null || { echo "SAM3 failed!"; [[ -z "${REUSE_SAM3_URL}" ]] && tail -n 30 "${LOG_DIR}/sam3.log"; exit 1; }
curl -sf --max-time 5 "${VLLM_HEALTH_URL}" >/dev/null || { echo "vLLM failed!"; [[ -z "${REUSE_VLLM_URL}" ]] && tail -n 30 "${LOG_DIR}/vllm.log"; exit 1; }

EXTRA_ARGS=(--fork-strategy "${FORK_STRATEGY}")
if [[ -n "${FORK_TEMP}" ]]; then
  EXTRA_ARGS+=(--fork-temp "${FORK_TEMP}")
fi
if [[ "${REQUIRE_SUBGOAL}" == "1" ]]; then
  EXTRA_ARGS+=(--require-subgoal)
fi

echo "[3/3] Running Fork-GRPO PoC on ${TASK} (model=${SERVE_MODEL}, K=${K}, temp=${TEMP}, strategy=${FORK_STRATEGY}, min_rem=${MIN_REM}, max_model_len=${MAX_MODEL_LEN})..."
MESA="${ROOT}/work/envs/mesa"
CUDA_VISIBLE_DEVICES="" \
MUJOCO_EGL_DEVICE_ID=0 \
LD_LIBRARY_PATH="${MESA}/lib" \
RUA_HARNESS_CPU_RENDER=1 \
__EGL_VENDOR_LIBRARY_FILENAMES="${MESA}/share/glvnd/egl_vendor.d/50_mesa.json" \
LIBGL_DRIVERS_PATH="${MESA}/lib/dri" \
GALLIUM_DRIVER=llvmpipe \
LIBGL_ALWAYS_SOFTWARE=1 \
LIBERO_CONFIG_PATH="${ROOT}/work/envs/libero/etc/libero" \
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONNOUSERSITE=1 \
PYTHONPATH="${ROOT}:${ROOT}/harness/src" \
OPENAI_API_KEY="dummy" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
  "${ROOT}/work/envs/harness/bin/python" "${POC_DIR}/fork_poc.py" \
  --task "${TASK}" --seed "${SEED}" --k "${K}" --temp "${TEMP}" --min-remaining-steps "${MIN_REM}" \
  --model "${SERVE_MODEL}" \
  --vllm-url "${VLLM_URL}" \
  --sam3-url "${SAM3_URL}" \
  --out-dir "${OUT_DIR}" \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee "${LOG_FILE}"
