#!/usr/bin/env bash
set -euo pipefail

# Detached overnight watcher + Fork-GRPO PoC runner.
# Phase 1: Wait until the active blind test on GPUs 4 & 6 finishes cleanly (zero interference).
# Phase 2: Start 1x SAM3 (GPU 6, :18312) and 1x vLLM (GPU 4, :18082) with lora_step_0020 & lora_step_0040.
# Phase 3: Run 5 sequential Fork-GRPO PoC experiments on CPU-rendered MuJoCo.
# Phase 4: Generate OVERNIGHT_REPORT.md with summary table of all completed runs.

ROOT="/pfs/slfan/SIDAZHU/MiniRUA"
POC_PY="${ROOT}/experiments/fork_grpo_poc/fork_poc.py"
RUN_DIR="${ROOT}/work/runs/baseline_libero4/baseline_libero4_official"
MODEL_PATH="${ROOT}/work/models/Fast-RUA-4B-SFT"
LORA_20="${RUN_DIR}/ckpt/step_0020"
LORA_40="${RUN_DIR}/ckpt/step_0040"
OUT_ROOT="${ROOT}/work/runs/fork_grpo_poc/overnight_20261222"
WATCHER_LOG="${OUT_ROOT}/watcher.log"

VLLM_GPU=4
SAM3_GPU=6
VLLM_PORT=18082
SAM3_PORT=18312
GPU_MEM_UTIL=0.70
MAX_MODEL_LEN=49152

MIN_FREE_GPU4_MIB=32000
MIN_FREE_GPU6_MIB=8000
WATCH_PIDS=(610534 619182 610539 613616)

mkdir -p "${OUT_ROOT}" /tmp/minirua_triton /tmp/minirua_flashinfer "${ROOT}/work/tmp/vllm_cache"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${WATCHER_LOG}"
}

free_vram_mib() {
  local gpu_id="$1"
  local val
  val=$(nvidia-smi --id="${gpu_id}" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ')
  if [[ -z "${val}" || ! "${val}" =~ ^[0-9]+$ ]]; then
    echo 0
  else
    echo "${val}"
  fi
}

watched_alive() {
  for pid in "${WATCH_PIDS[@]}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      return 0
    fi
  done
  if pgrep -f '[r]un_blind_test.sh|[e]val_blind_test.py' >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

# ---- Phase 1: Safe Watcher Loop ------------------------------------------------------------------
log "=== Overnight Fork-GRPO Watcher Started (pid=$$) ==="
log "Waiting for blind test PIDs (${WATCH_PIDS[*]}) and GPUs (GPU${VLLM_GPU}>=${MIN_FREE_GPU4_MIB}MiB, GPU${SAM3_GPU}>=${MIN_FREE_GPU6_MIB}MiB)..."

poll_count=0
while true; do
  alive=0
  watched_alive && alive=1
  f4=$(free_vram_mib "${VLLM_GPU}")
  f6=$(free_vram_mib "${SAM3_GPU}")

  if [[ "${alive}" -eq 0 && "${f4}" -ge "${MIN_FREE_GPU4_MIB}" && "${f6}" -ge "${MIN_FREE_GPU6_MIB}" ]]; then
    log "Detected blind test finished and VRAM clear (free GPU4=${f4} MiB, GPU6=${f6} MiB). Waiting 20s grace period..."
    sleep 20
    alive2=0
    watched_alive && alive2=1
    f4b=$(free_vram_mib "${VLLM_GPU}")
    f6b=$(free_vram_mib "${SAM3_GPU}")
    if [[ "${alive2}" -eq 0 && "${f4b}" -ge "${MIN_FREE_GPU4_MIB}" && "${f6b}" -ge "${MIN_FREE_GPU6_MIB}" ]]; then
      log "Grace period confirmed (free GPU4=${f4b} MiB, GPU6=${f6b} MiB). Proceeding to Phase 2!"
      break
    fi
    log "State changed during grace period (alive=${alive2}, free GPU4=${f4b}, GPU6=${f6b}); continuing watch."
  elif (( poll_count % 10 == 0 )); then
    log "Waiting for blind_test... alive=${alive} | free GPU4=${f4} MiB | free GPU6=${f6} MiB"
  fi

  poll_count=$((poll_count + 1))
  sleep 60
done

# ---- Phase 2: Warm Service Startup ---------------------------------------------------------------
source "${ROOT}/harness/config/env.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRITON_CACHE_DIR=/tmp/minirua_triton
export VLLM_CACHE_ROOT="${ROOT}/work/tmp/vllm_cache"
export FLASHINFER_WORKSPACE_BASE=/tmp/minirua_flashinfer
export VLLM_NO_USAGE_STATS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PIDS=()
cleanup() {
  log "Cleaning up overnight services..."
  for pid in "${PIDS[@]:-}"; do
    kill -TERM "${pid}" 2>/dev/null || true
  done
  sleep 3
  for pid in "${PIDS[@]:-}"; do
    kill -KILL "${pid}" 2>/dev/null || true
  done
  log "Cleanup done."
}
trap cleanup EXIT

log "[Phase 2] Starting 1x SAM3 on GPU ${SAM3_GPU} (port ${SAM3_PORT})..."
CUDA_VISIBLE_DEVICES="${SAM3_GPU}" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 MALLOC_ARENA_MAX=4 \
  "${SAM3_PYTHON}" "${ROOT}/harness/services/sam3_server.py" \
  --port "${SAM3_PORT}" --checkpoint "${SAM3_CHECKPOINT_PATH}" \
  > "${OUT_ROOT}/sam3.log" 2>&1 &
PIDS+=($!)

log "[Phase 2] Starting 1x vLLM on GPU ${VLLM_GPU} (port ${VLLM_PORT}, max_model_len=${MAX_MODEL_LEN})..."
MODEL_PATH="${MODEL_PATH}" \
SERVED_NAME="fast-rua-4b" \
CUDA_VISIBLE_DEVICES="${VLLM_GPU}" TP_SIZE=1 HOST="127.0.0.1" PORT="${VLLM_PORT}" \
GPU_MEM_UTIL="${GPU_MEM_UTIL}" MAX_MODEL_LEN="${MAX_MODEL_LEN}" MAX_NEW_TOKENS=2048 MAX_NUM_SEQS=8 \
PYTHON_BIN="${ROOT}/work/envs/server/bin/python" \
  bash "${ROOT}/serving/serve_vllm.sh" \
  --attention-config '{"backend":"TRITON_ATTN"}' \
  --mm-encoder-attn-backend TORCH_SDPA \
  --enable-lora --max-loras 2 --max-lora-rank 16 \
  --lora-modules "lora_step_0020=${LORA_20}" "lora_step_0040=${LORA_40}" \
  > "${OUT_ROOT}/vllm.log" 2>&1 &
PIDS+=($!)

log "Waiting for SAM3 (:${SAM3_PORT}) and vLLM (:${VLLM_PORT})..."
s_ok=0
v_ok=0
for i in $(seq 1 360); do
  s_ok=0; v_ok=0
  curl -sf --max-time 2 "http://127.0.0.1:${SAM3_PORT}/health" >/dev/null 2>&1 && s_ok=1
  curl -sf --max-time 2 "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1 && v_ok=1
  if [[ "${s_ok}" -eq 1 && "${v_ok}" -eq 1 ]]; then
    log "SAM3 and vLLM READY after ${i}s!"
    break
  fi
  if (( i % 30 == 0 )); then
    log "  waiting for services... ${i}s (sam3=${s_ok}, vllm=${v_ok})"
  fi
  sleep 1
done

if [[ "${s_ok}" -ne 1 ]]; then
  log "ERROR: SAM3 failed to start!"
  tail -n 30 "${OUT_ROOT}/sam3.log" >> "${WATCHER_LOG}" 2>&1 || true
  exit 1
fi
if [[ "${v_ok}" -ne 1 ]]; then
  log "ERROR: vLLM failed to start!"
  tail -n 30 "${OUT_ROOT}/vllm.log" >> "${WATCHER_LOG}" 2>&1 || true
  exit 1
fi

# ---- Phase 3: Sequential Fork-GRPO PoC Matrix ----------------------------------------------------
MESA="${ROOT}/work/envs/mesa"
run_job() {
  local name="$1"
  local task="$2"
  local seed="$3"
  local k="$4"
  local temp="$5"
  local strategy="$6"
  local model="$7"
  local job_dir="${OUT_ROOT}/${name}"
  mkdir -p "${job_dir}"
  log "[Phase 3] START ${name}: task=${task} seed=${seed} k=${k} temp=${temp} strategy=${strategy} model=${model}"
  set +e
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
    "${ROOT}/work/envs/harness/bin/python" "${POC_PY}" \
    --task "${task}" --seed "${seed}" --k "${k}" --temp "${temp}" \
    --fork-strategy "${strategy}" \
    --model "${model}" \
    --vllm-url "http://127.0.0.1:${VLLM_PORT}/v1" \
    --sam3-url "http://127.0.0.1:${SAM3_PORT}" \
    --out-dir "${job_dir}" \
    > "${job_dir}/run.log" 2>&1
  local rc=$?
  set -e
  log "[Phase 3] END ${name}: rc=${rc}"
}

run_job "01_spatial_t8_s10_step0020_k4" "libero_spatial_t8" 10 4 0.7 "both" "lora_step_0020"
run_job "02_spatial_t8_s10_step0020_k8" "libero_spatial_t8" 10 8 0.7 "both" "lora_step_0020"
run_job "03_goal_t3_s10_step0040_k6"    "libero_goal_t3"    10 6 0.7 "both" "lora_step_0040"
run_job "04_libero10_t5_s10_step0040_k4" "libero_10_t5"     10 4 0.7 "both" "lora_step_0040"
run_job "05_libero10_t6_s20_step0040_k4" "libero_10_t6"     20 4 0.7 "both" "lora_step_0040"

# ---- Phase 4: Morning Summary Report -------------------------------------------------------------
log "[Phase 4] Generating ${OUT_ROOT}/OVERNIGHT_REPORT.md..."
python3 - "${OUT_ROOT}" <<'PY'
import datetime
import json
import sys
from pathlib import Path

out_root = Path(sys.argv[1])
report_path = out_root / "OVERNIGHT_REPORT.md"

run_dirs = sorted(p for p in out_root.iterdir() if p.is_dir() and (p / "summary.json").exists())
lines = [
    "# Overnight Fork-GRPO PoC Report",
    "",
    f"- Generated: `{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
    f"- Output Root: `{out_root}`",
    f"- Completed Runs: `{len(run_dirs)}` / 5",
    "",
    "| Run | Task | Seed | Group | Turn/Step/Rem | Temp | Success | `valid_group` | `dense_valid_group` | `reward_std` | `blk/stl/slp/empty/nf` |",
    "| :-- | :-- | --: | :-- | :-- | --: | --: | :-: | :-: | --: | :-- |",
]

for rdir in run_dirs:
    data = json.loads((rdir / "summary.json").read_text())
    task = data.get("task", "?")
    seed = data.get("seed", "?")
    horizon = int(data.get("horizon", 520))
    for s in data.get("summaries", []):
        label = s.get("label", "?")
        ft = int(s.get("fork_turn", 0))
        fs = int(s.get("fork_step", 0))
        rem = horizon - fs
        temp = s.get("temperature", data.get("temp", "?"))
        succ = int(s.get("success", 0))
        n = int(s.get("n", 0))
        pct = 100.0 * succ / max(n, 1)
        vg = s.get("valid_group", False)
        dvg = s.get("dense_valid_group", False)
        rstd = float(s.get("reward_std", 0.0))
        counts = f"{s.get('blocked', 0)}/{s.get('stalled', 0)}/{s.get('slipped', 0)}/{s.get('empty_close', 0)}/{s.get('not_found', 0)}"
        lines.append(
            f"| `{rdir.name}` | `{task}` | {seed} | `{label}` | {ft}/{fs}/{rem} | {temp} | "
            f"{pct:.1f}% ({succ}/{n}) | {vg} | {dvg} | {rstd:.4f} | {counts} |"
        )

missing = sorted(
    p.name for p in out_root.iterdir()
    if p.is_dir() and p.name[0:2].isdigit() and not (p / "summary.json").exists()
)
if missing:
    lines += ["", "## Incomplete / Failed Runs", ""]
    for name in missing:
        lines.append(f"- `{name}` (no `summary.json`; see `{out_root / name / 'run.log'}`)")

report_path.write_text("\n".join(lines) + "\n")
print(report_path.read_text())
PY

log "=== Overnight Fork-GRPO PoC Suite COMPLETED ==="
