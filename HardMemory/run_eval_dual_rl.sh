#!/usr/bin/env bash
set -euo pipefail

ROOT="/pfs/slfan/SIDAZHU/MiniRUA"
OUT_DIR="${ROOT}/HardMemory/results/dual_memory_rl_step0010"
mkdir -p "${OUT_DIR}" /tmp/minirua_triton /tmp/minirua_flashinfer "${ROOT}/work/tmp/vllm_cache"

source "${ROOT}/harness/config/env.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRITON_CACHE_DIR=/tmp/minirua_triton
export VLLM_CACHE_ROOT="${ROOT}/work/tmp/vllm_cache"
export FLASHINFER_WORKSPACE_BASE=/tmp/minirua_flashinfer
export VLLM_NO_USAGE_STATS=1
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SAM3_GPU=6
VLLM_GPU=4
SAM3_PORT=18325
VLLM_PORT=18195

PIDS=()
cleanup() {
  echo "[cleanup] Stopping temporary SAM3/vLLM services..."
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill -TERM -"${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  sleep 3
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill -KILL -"${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
    fi
  done
  echo "[cleanup] Done."
}
trap cleanup EXIT

echo "[1/3] Starting SAM3 on GPU ${SAM3_GPU} (port ${SAM3_PORT})..."
setsid bash -c "CUDA_VISIBLE_DEVICES=${SAM3_GPU} PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 MALLOC_ARENA_MAX=4 '${SAM3_PYTHON}' '${ROOT}/harness/services/sam3_server.py' --port ${SAM3_PORT} --checkpoint '${SAM3_CHECKPOINT_PATH}'" \
  > "${OUT_DIR}/sam3.log" 2>&1 &
PIDS+=($!)

echo "[2/3] Starting vLLM on GPU ${VLLM_GPU} (port ${VLLM_PORT}) with dual_step0010 & dual_step0009 LoRA..."
setsid bash -c "MODEL_PATH='${ROOT}/work/runs/sft_dual_memory/checkpoints/full_4b_sft_dual_memory' SERVED_NAME='dual-sft-base' CUDA_VISIBLE_DEVICES=${VLLM_GPU} TP_SIZE=1 HOST='127.0.0.1' PORT=${VLLM_PORT} GPU_MEM_UTIL=0.48 MAX_MODEL_LEN=32768 MAX_NEW_TOKENS=2048 MAX_NUM_SEQS=4 PYTHON_BIN='${ROOT}/work/envs/server/bin/python' bash '${ROOT}/serving/serve_vllm.sh' --attention-config '{\"backend\":\"TRITON_ATTN\"}' --mm-encoder-attn-backend TORCH_SDPA --enable-lora --max-lora-rank 16 --lora-modules dual_step0010='${ROOT}/work/runs/rl_dual_memory_vs_baseline/dual_memory_rl/ckpt/step_0010' dual_step0009='${ROOT}/work/runs/rl_dual_memory_vs_baseline/dual_memory_rl/ckpt/step_0009'" \
  > "${OUT_DIR}/vllm.log" 2>&1 &
PIDS+=($!)

echo "Waiting for SAM3 (${SAM3_PORT}) and vLLM (${VLLM_PORT})..."
for i in $(seq 1 300); do
  s_ok=0
  v_ok=0
  curl -sf --max-time 2 "http://127.0.0.1:${SAM3_PORT}/health" >/dev/null 2>&1 && s_ok=1
  curl -sf --max-time 2 "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1 && v_ok=1
  if [[ ${s_ok} -eq 1 && ${v_ok} -eq 1 ]]; then
    echo "SAM3 and vLLM READY after ${i}s!"
    break
  fi
  if (( i % 30 == 0 )); then
    echo "  waiting... ${i}s (sam3=${s_ok}, vllm=${v_ok})"
  fi
  sleep 1
done

curl -sf --max-time 5 "http://127.0.0.1:${SAM3_PORT}/health" >/dev/null || {
  echo "SAM3 failed to start!"; tail -n 40 "${OUT_DIR}/sam3.log"; exit 1;
}
curl -sf --max-time 5 "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null || {
  echo "vLLM failed to start!"; tail -n 40 "${OUT_DIR}/vllm.log"; exit 1;
}

echo "Checking /v1/models..."
MODELS_JSON="$(curl -sf --max-time 5 "http://127.0.0.1:${VLLM_PORT}/v1/models")"
echo "${MODELS_JSON}"
echo "${MODELS_JSON}" | grep -q "dual_step0010" || {
  echo "ERROR: dual_step0010 not listed in /v1/models!"
  exit 1
}

echo "[3/3] Running HardMemory eval_batch.py (hm_swap_soup_sauce, full_dual + k2_dual, seeds 0 1 2)..."
PYTHONPATH="${ROOT}:${ROOT}/harness/src" PYTHONUNBUFFERED=1 \
  "${ROOT}/work/envs/harness/bin/python" "${ROOT}/HardMemory/eval_batch.py" \
  --task hm_swap_soup_sauce \
  --seeds 0 1 2 \
  --conditions full_dual k2_dual \
  --model dual_step0010 \
  --api-base "http://127.0.0.1:${VLLM_PORT}/v1" \
  --sam3-url "http://127.0.0.1:${SAM3_PORT}" \
  --out-dir "${OUT_DIR}" \
  --workers 3
