#!/usr/bin/env bash
set -euo pipefail

ROOT="/pfs/slfan/SIDAZHU/MiniRUA"
POC_DIR="${ROOT}/work/runs/fork_grpo_poc"
OUT_DIR="${POC_DIR}/results_t1"
MODEL_PATH="${ROOT}/work/models/Fast-RUA-4B-SFT"
VLLM_GPU=4
SAM3_GPU=6
VLLM_PORT=18082
SAM3_PORT=18312

mkdir -p "${OUT_DIR}" /tmp/minirua_triton /tmp/minirua_flashinfer "${ROOT}/work/tmp/vllm_cache"
source "${ROOT}/harness/config/env.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRITON_CACHE_DIR=/tmp/minirua_triton
export VLLM_CACHE_ROOT="${ROOT}/work/tmp/vllm_cache"
export FLASHINFER_WORKSPACE_BASE=/tmp/minirua_flashinfer
export VLLM_NO_USAGE_STATS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PIDS=()
cleanup() {
  echo "Cleaning up SAM3 and vLLM..."
  for pid in "${PIDS[@]:-}"; do
    kill -TERM "${pid}" 2>/dev/null || true
  done
  sleep 2
  for pid in "${PIDS[@]:-}"; do
    kill -KILL "${pid}" 2>/dev/null || true
  done
}
trap cleanup EXIT

echo "[1/3] Starting SAM3 on GPU ${SAM3_GPU} (port ${SAM3_PORT})..."
CUDA_VISIBLE_DEVICES="${SAM3_GPU}" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 MALLOC_ARENA_MAX=4 \
  "${SAM3_PYTHON}" "${ROOT}/harness/services/sam3_server.py" \
  --port "${SAM3_PORT}" --checkpoint "${SAM3_CHECKPOINT_PATH}" \
  > "${POC_DIR}/sam3.log" 2>&1 &
PIDS+=($!)

echo "[2/3] Starting vLLM (Fast-RUA-4B-SFT) on GPU ${VLLM_GPU} (port ${VLLM_PORT})..."
MODEL_PATH="${MODEL_PATH}" \
SERVED_NAME="fast-rua-4b" \
CUDA_VISIBLE_DEVICES="${VLLM_GPU}" TP_SIZE=1 HOST="127.0.0.1" PORT="${VLLM_PORT}" \
GPU_MEM_UTIL=0.65 MAX_MODEL_LEN=32768 MAX_NEW_TOKENS=2048 MAX_NUM_SEQS=8 \
PYTHON_BIN="${ROOT}/work/envs/server/bin/python" \
  bash "${ROOT}/serving/serve_vllm.sh" \
  --attention-config '{"backend":"TRITON_ATTN"}' \
  --mm-encoder-attn-backend TORCH_SDPA \
  > "${POC_DIR}/vllm.log" 2>&1 &
PIDS+=($!)

echo "Waiting for SAM3 and vLLM..."
for i in $(seq 1 360); do
  s_ok=0; v_ok=0
  curl -sf --max-time 2 "http://127.0.0.1:${SAM3_PORT}/health" >/dev/null 2>&1 && s_ok=1
  curl -sf --max-time 2 "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1 && v_ok=1
  if [[ $s_ok -eq 1 && $v_ok -eq 1 ]]; then
    echo "SAM3 and vLLM READY after ${i}s!"
    break
  fi
  if (( i % 30 == 0 )); then
    echo "  waiting... ${i}s (sam3=$s_ok, vllm=$v_ok)"
  fi
  sleep 1
done
curl -sf --max-time 5 "http://127.0.0.1:${SAM3_PORT}/health" >/dev/null || { echo "SAM3 failed!"; tail -n 30 "${POC_DIR}/sam3.log"; exit 1; }
curl -sf --max-time 5 "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null || { echo "vLLM failed!"; tail -n 30 "${POC_DIR}/vllm.log"; exit 1; }

echo "[3/3] Running Fork-GRPO PoC on libero_10_t8 (K=6, temp=0.8)..."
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
  --task libero_10_t1 --seed 20 --k 4 --temp 0.7 \
  --vllm-url "http://127.0.0.1:${VLLM_PORT}/v1" \
  --sam3-url "http://127.0.0.1:${SAM3_PORT}" \
  --out-dir "${OUT_DIR}" \
  2>&1 | tee "${POC_DIR}/poc.log"
