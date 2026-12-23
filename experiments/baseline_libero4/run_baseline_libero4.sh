#!/usr/bin/env bash
set -euo pipefail

# Official-spec clean LIBERO 4-suite Online GRPO launcher (Full-Parameter FSDP, no LoRA).
# Recommended A100-80GB 3-GPU layout (default):
#   - GPU 0: vLLM (65536 ctx, managed & reloaded per step by Rank 0) + 2x SAM3
#   - GPU 1,2: Trainer (PyTorch FSDP ZeRO-2 SHARD_GRAD_OP + fp32 master weights / bf16 compute)
#
# Usage:
#   bash experiments/baseline_libero4/run_baseline_libero4.sh [RUN_NAME] [MODEL_PATH]
# Env overrides:
#   VLLM_GPU=0 SAM3_GPU=0 SAM3_GPU_2=0 TRAINER_GPUS=1,2 SAM3_INSTANCES=2
#   FSDP_SHARDING=shard_grad_op|full_shard FREEZE_VISION=0 LR=2e-6 KEEP_LAST_CKPTS=3 MASTER_PORT=29510
#   STEPS=40 EVAL_EVERY=5 GROUP_SIZE=8 ROLLOUT_WORKERS=8
#   MAX_MODEL_LEN=65536 GPU_MEM_UTIL=0.75 MAX_TOKENS=2048 MAX_SEQ_LEN=63488
#   SUITES="libero_spatial,libero_object,libero_goal,libero_10"
#   TRAIN_SEEDS=10 VAL_SEED=10 EVAL_FULL_ONLY=1 MIX_K2=0 RESUME=0  # LEARN=0..9, VAL=10..19, TEST=20..29
#   ENABLE_FORK=0|1 FORK_STRATEGY=auto FORK_GROUP_SIZE=8 FORK_TEMP="" FORK_ON_SPARSE=1 FORK_DENSE_REWARD=0

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
SCRIPT_DIR="${ROOT}/experiments/baseline_libero4"
RUN_NAME="${1:-baseline_libero4_full}"
MODEL_PATH="${2:-${ROOT}/work/models/Fast-RUA-4B-SFT}"
RUN_DIR="${RUN_DIR:-${ROOT}/work/runs/baseline_libero4/${RUN_NAME}}"

mkdir -p "${RUN_DIR}/ckpt" "${RUN_DIR}/rollouts" "${RUN_DIR}/eval"
mkdir -p /tmp/minirua_triton /tmp/minirua_flashinfer "${ROOT}/work/tmp/vllm_cache"

SAM3_INSTANCES="${SAM3_INSTANCES:-2}"
VLLM_GPU="${VLLM_GPU:-0}"
SAM3_GPU="${SAM3_GPU:-${VLLM_GPU}}"
SAM3_GPU_2="${SAM3_GPU_2:-${SAM3_GPU}}"
TRAINER_GPUS="${TRAINER_GPUS:-${TRAINER_GPU:-1,2}}"

# Count trainer GPUs from comma-separated list
IFS=',' read -r -a _TGPU_ARR <<< "${TRAINER_GPUS}"
NPROC="${#_TGPU_ARR[@]}"
if [[ "${NPROC}" -lt 1 ]]; then
  echo "Error: TRAINER_GPUS must specify at least one GPU (got '${TRAINER_GPUS}')" >&2
  exit 1
fi

SAM3_PORT="${SAM3_PORT:-18310}"
SAM3_PORT_2="${SAM3_PORT_2:-$((SAM3_PORT + 1))}"
VLLM_PORT="${VLLM_PORT:-18090}"
GW_PORT="${GW_PORT:-48720}"
MASTER_PORT="${MASTER_PORT:-29510}"
SERVED_NAME="${SERVED_NAME:-fast-rua-4b}"

MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.75}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
MAX_TOKENS="${MAX_TOKENS:-2048}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-63488}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"

LR="${LR:-2e-6}"
FSDP_SHARDING="${FSDP_SHARDING:-shard_grad_op}"
FREEZE_VISION="${FREEZE_VISION:-0}"
KEEP_LAST_CKPTS="${KEEP_LAST_CKPTS:-3}"

SUITES="${SUITES:-libero_spatial,libero_object,libero_goal,libero_10}"
TRAIN_SEEDS="${TRAIN_SEEDS:-10}"   # official LEARN_SEEDS = 0..9
VAL_SEED="${VAL_SEED:-10}"         # official VALIDATION_SEEDS = 10..19 (keep TEST_SEEDS = 20..29 untouched!)
EVAL_FULL_ONLY="${EVAL_FULL_ONLY:-1}"
MIX_K2="${MIX_K2:-0}"
RESUME="${RESUME:-0}"

# One-switch Fork-GRPO configuration (ENABLE_FORK=0 keeps exact official baseline)
ENABLE_FORK="${ENABLE_FORK:-0}"
FORK_STRATEGY="${FORK_STRATEGY:-auto}"
FORK_GROUP_SIZE="${FORK_GROUP_SIZE:-${GROUP_SIZE:-8}}"
FORK_TEMP="${FORK_TEMP:-}"
FORK_ON_SPARSE="${FORK_ON_SPARSE:-1}"
FORK_DENSE_REWARD="${FORK_DENSE_REWARD:-0}"

source "${ROOT}/harness/config/env.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRITON_CACHE_DIR=/tmp/minirua_triton
export VLLM_CACHE_ROOT="${ROOT}/work/tmp/vllm_cache"
export FLASHINFER_WORKSPACE_BASE=/tmp/minirua_flashinfer
export VLLM_NO_USAGE_STATS=1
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

echo "=== [${RUN_NAME}] LIBERO 4-Suite Full-Parameter Online GRPO ==="
echo "  MODEL_PATH=${MODEL_PATH}"
echo "  SUITES=${SUITES} | TRAIN_SEEDS=${TRAIN_SEEDS} | VAL_SEED=${VAL_SEED}"
echo "  MAX_MODEL_LEN=${MAX_MODEL_LEN} | MAX_TOKENS=${MAX_TOKENS} | MAX_SEQ_LEN=${MAX_SEQ_LEN} | GPU_MEM_UTIL=${GPU_MEM_UTIL}"
echo "  LR=${LR} | FSDP_SHARDING=${FSDP_SHARDING} | FREEZE_VISION=${FREEZE_VISION} | KEEP_LAST_CKPTS=${KEEP_LAST_CKPTS}"
echo "  SAM3_INSTANCES=${SAM3_INSTANCES} (GPUs ${SAM3_GPU}/${SAM3_GPU_2}) | VLLM_GPU=${VLLM_GPU} | TRAINER_GPUS=${TRAINER_GPUS} (nproc=${NPROC})"

echo "[1/3] Starting SAM3 #1 on GPU ${SAM3_GPU} (port ${SAM3_PORT})..."
CUDA_VISIBLE_DEVICES="${SAM3_GPU}" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 MALLOC_ARENA_MAX=4 \
  "${SAM3_PYTHON}" "${ROOT}/harness/services/sam3_server.py" \
  --port "${SAM3_PORT}" --checkpoint "${SAM3_CHECKPOINT_PATH}" \
  > "${RUN_DIR}/sam3.log" 2>&1 &
PIDS+=($!)
SAM3_URLS="http://127.0.0.1:${SAM3_PORT}"

if [[ "${SAM3_INSTANCES}" -ge 2 ]]; then
  echo "[1b/3] Starting SAM3 #2 on GPU ${SAM3_GPU_2} (port ${SAM3_PORT_2})..."
  CUDA_VISIBLE_DEVICES="${SAM3_GPU_2}" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 MALLOC_ARENA_MAX=4 \
    "${SAM3_PYTHON}" "${ROOT}/harness/services/sam3_server.py" \
    --port "${SAM3_PORT_2}" --checkpoint "${SAM3_CHECKPOINT_PATH}" \
    > "${RUN_DIR}/sam3_2.log" 2>&1 &
  PIDS+=($!)
  SAM3_URLS="${SAM3_URLS},http://127.0.0.1:${SAM3_PORT_2}"
fi

echo "Waiting for SAM3 (${SAM3_URLS})..."
for i in $(seq 1 180); do
  s_ok=0; s2_ok=1
  curl -sf --max-time 2 "http://127.0.0.1:${SAM3_PORT}/health" >/dev/null 2>&1 && s_ok=1
  if [[ "${SAM3_INSTANCES}" -ge 2 ]]; then
    s2_ok=0
    curl -sf --max-time 2 "http://127.0.0.1:${SAM3_PORT_2}/health" >/dev/null 2>&1 && s2_ok=1
  fi
  if [[ $s_ok -eq 1 && $s2_ok -eq 1 ]]; then
    echo "SAM3 (${SAM3_INSTANCES}x) READY after ${i}s!"
    break
  fi
  if (( i % 30 == 0 )); then
    echo "  waiting... ${i}s (sam3=$s_ok, sam3_2=$s2_ok)"
  fi
  sleep 1
done

curl -sf --max-time 5 "http://127.0.0.1:${SAM3_PORT}/health" >/dev/null || { echo "SAM3 #1 failed!"; tail -n 30 "${RUN_DIR}/sam3.log"; exit 1; }
if [[ "${SAM3_INSTANCES}" -ge 2 ]]; then
  curl -sf --max-time 5 "http://127.0.0.1:${SAM3_PORT_2}/health" >/dev/null || { echo "SAM3 #2 failed!"; tail -n 30 "${RUN_DIR}/sam3_2.log"; exit 1; }
fi

echo "[2/3] Starting rl_gateway.py on port ${GW_PORT}..."
PYTHONUNBUFFERED=1 "${ROOT}/work/envs/harness/bin/python" "${SCRIPT_DIR}/rl_gateway.py" \
  --port "${GW_PORT}" --model "${SERVED_NAME}" \
  --upstream "http://127.0.0.1:${VLLM_PORT}/v1/chat/completions" \
  --records-dir "${RUN_DIR}/rollouts/init_gw" \
  > "${RUN_DIR}/gateway.log" 2>&1 &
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
if [[ $gw_ok -ne 1 ]]; then
  echo "Gateway failed!"
  tail -n 20 "${RUN_DIR}/gateway.log"
  exit 1
fi

EXTRA_FLAGS=()
if [[ "${EVAL_FULL_ONLY}" == "1" ]]; then EXTRA_FLAGS+=("--eval-full-only"); fi
if [[ "${MIX_K2}" == "1" ]]; then EXTRA_FLAGS+=("--mix-k2"); fi
if [[ "${RESUME}" == "1" ]]; then EXTRA_FLAGS+=("--resume"); fi
if [[ "${FREEZE_VISION}" == "1" ]]; then EXTRA_FLAGS+=("--freeze-vision"); fi

RUN_TAG="Baseline-Full"
if [[ "${ENABLE_FORK}" == "1" ]]; then
  RUN_TAG="Fork-GRPO-Full"
  EXTRA_FLAGS+=("--enable-fork" "--fork-strategy" "${FORK_STRATEGY}" "--fork-group-size" "${FORK_GROUP_SIZE}")
  if [[ -n "${FORK_TEMP}" ]]; then EXTRA_FLAGS+=("--fork-temp" "${FORK_TEMP}"); fi
  if [[ "${FORK_ON_SPARSE}" == "0" ]]; then EXTRA_FLAGS+=("--no-fork-on-sparse"); fi
  if [[ "${FORK_DENSE_REWARD}" == "1" ]]; then EXTRA_FLAGS+=("--fork-dense-reward"); fi
fi

TEE_FLAGS=()
if [[ "${RESUME}" == "1" ]]; then TEE_FLAGS+=("-a"); fi

TRAINER_ARGS=(
  --run-dir "${RUN_DIR}"
  --model-path "${MODEL_PATH}"
  --run-title "LIBERO 4-Suite [${RUN_TAG}] (${RUN_NAME})"
  --suites "${SUITES}"
  --train-seeds "${TRAIN_SEEDS}"
  --val-seed "${VAL_SEED}"
  --vllm-url "http://127.0.0.1:${VLLM_PORT}"
  --vllm-gpu "${VLLM_GPU}"
  --vllm-port "${VLLM_PORT}"
  --vllm-served-name "${SERVED_NAME}"
  --vllm-max-model-len "${MAX_MODEL_LEN}"
  --vllm-gpu-mem-util "${GPU_MEM_UTIL}"
  --vllm-max-new-tokens "${MAX_NEW_TOKENS}"
  --vllm-max-num-seqs "${MAX_NUM_SEQS}"
  --gw-url "http://127.0.0.1:${GW_PORT}"
  --sam3-url "${SAM3_URLS}"
  --depth-source sim
  --memory-mode none
  --steps "${STEPS:-40}"
  --groups-per-step "${GROUPS_PER_STEP:-2}"
  --target-valid-groups "${TARGET_VALID_GROUPS:-3}"
  --max-gen-batches "${MAX_GEN_BATCHES:-4}"
  --initial-state-sampling
  --skip-prob 0.8
  --group-size "${GROUP_SIZE:-8}"
  --rollout-workers "${ROLLOUT_WORKERS:-8}"
  --eval-every "${EVAL_EVERY:-5}"
  --max-turns "${MAX_TURNS:-35}"
  --max-tokens "${MAX_TOKENS}"
  --max-seq-len "${MAX_SEQ_LEN}"
  --lr "${LR}"
  --fsdp-sharding "${FSDP_SHARDING}"
  --keep-last-ckpts "${KEEP_LAST_CKPTS}"
  --seed 42
  "${EXTRA_FLAGS[@]}"
)

echo "[3/3] Starting Full-Parameter Online GRPO Trainer [${RUN_TAG}] on GPUs ${TRAINER_GPUS} (nproc=${NPROC}, vLLM GPU=${VLLM_GPU}, ENABLE_FORK=${ENABLE_FORK})..."
if [[ "${NPROC}" -gt 1 ]]; then
  MINIRUA_ROOT="${ROOT}" CUDA_VISIBLE_DEVICES="${TRAINER_GPUS}" PYTHONUNBUFFERED=1 \
    "${ROOT}/work/envs/server/bin/torchrun" \
    --standalone --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
    "${SCRIPT_DIR}/online_grpo_libero4.py" "${TRAINER_ARGS[@]}" \
    2>&1 | tee "${TEE_FLAGS[@]}" "${RUN_DIR}/train.log"
else
  MINIRUA_ROOT="${ROOT}" CUDA_VISIBLE_DEVICES="${TRAINER_GPUS}" PYTHONUNBUFFERED=1 \
    "${ROOT}/work/envs/server/bin/python" \
    "${SCRIPT_DIR}/online_grpo_libero4.py" "${TRAINER_ARGS[@]}" \
    2>&1 | tee "${TEE_FLAGS[@]}" "${RUN_DIR}/train.log"
fi
