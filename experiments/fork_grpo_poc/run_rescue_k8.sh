#!/usr/bin/env bash
set -euo pipefail

# Targeted clean-prefix K=8 Fork-GRPO PoC on GPUs 4 & 5.
# Uses --fork-strategy auto with net-subgoal progress (sg_done > sg_init) and poison-free hindsight anchors.

ROOT="/pfs/slfan/SIDAZHU/MiniRUA"
POC_PY="${ROOT}/experiments/fork_grpo_poc/fork_poc.py"
RUN_DIR="${ROOT}/work/runs/baseline_libero4/baseline_libero4_official"
MODEL_PATH="${ROOT}/work/models/Fast-RUA-4B-SFT"
LORA_40="${RUN_DIR}/ckpt/step_0040"
OUT_ROOT="${ROOT}/work/runs/fork_grpo_poc/clean_fork_k8_20261223"

VLLM_GPU=4
SAM3_GPU=5
VLLM_PORT=18082
SAM3_PORT=18312
GPU_MEM_UTIL=0.75
MAX_MODEL_LEN=49152

mkdir -p "${OUT_ROOT}" /tmp/minirua_triton /tmp/minirua_flashinfer "${ROOT}/work/tmp/vllm_cache"
source "${ROOT}/harness/config/env.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRITON_CACHE_DIR=/tmp/minirua_triton
export VLLM_CACHE_ROOT="${ROOT}/work/tmp/vllm_cache"
export FLASHINFER_WORKSPACE_BASE=/tmp/minirua_flashinfer
export VLLM_NO_USAGE_STATS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${OUT_ROOT}/batch.log"
}

PIDS=()
cleanup() {
  log "Cleaning up SAM3 and vLLM..."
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

log "=== K=8 Rescue Fork-GRPO PoC Started ==="
log "Starting 1x SAM3 on GPU ${SAM3_GPU} (port ${SAM3_PORT})..."
CUDA_VISIBLE_DEVICES="${SAM3_GPU}" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 MALLOC_ARENA_MAX=4 \
  "${SAM3_PYTHON}" "${ROOT}/harness/services/sam3_server.py" \
  --port "${SAM3_PORT}" --checkpoint "${SAM3_CHECKPOINT_PATH}" \
  > "${OUT_ROOT}/sam3.log" 2>&1 &
PIDS+=($!)

log "Starting 1x vLLM on GPU ${VLLM_GPU} (port ${VLLM_PORT}, max_model_len=${MAX_MODEL_LEN})..."
MODEL_PATH="${MODEL_PATH}" \
SERVED_NAME="fast-rua-4b" \
CUDA_VISIBLE_DEVICES="${VLLM_GPU}" TP_SIZE=1 HOST="127.0.0.1" PORT="${VLLM_PORT}" \
GPU_MEM_UTIL="${GPU_MEM_UTIL}" MAX_MODEL_LEN="${MAX_MODEL_LEN}" MAX_NEW_TOKENS=2048 MAX_NUM_SEQS=8 \
PYTHON_BIN="${ROOT}/work/envs/server/bin/python" \
  bash "${ROOT}/serving/serve_vllm.sh" \
  --attention-config '{"backend":"TRITON_ATTN"}' \
  --mm-encoder-attn-backend TORCH_SDPA \
  --enable-lora --max-loras 1 --max-lora-rank 16 \
  --lora-modules "lora_step_0040=${LORA_40}" \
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
    log "  waiting... ${i}s (sam3=${s_ok}, vllm=${v_ok})"
  fi
  sleep 1
done

[[ "${s_ok}" -eq 1 ]] || { log "ERROR: SAM3 failed!"; tail -n 30 "${OUT_ROOT}/sam3.log"; exit 1; }
[[ "${v_ok}" -eq 1 ]] || { log "ERROR: vLLM failed!"; tail -n 30 "${OUT_ROOT}/vllm.log"; exit 1; }

MESA="${ROOT}/work/envs/mesa"
run_job() {
  local name="$1" task="$2" seed="$3" k="$4" temp="$5" strategy="$6" model="$7"
  local job_dir="${OUT_ROOT}/${name}"
  mkdir -p "${job_dir}"
  log "START ${name}: task=${task} seed=${seed} k=${k} temp=${temp} strategy=${strategy} model=${model} profile=libero"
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
    --task "${task}" --profile libero --seed "${seed}" --k "${k}" --temp "${temp}" \
    --fork-strategy "${strategy}" \
    --model "${model}" \
    --vllm-url "http://127.0.0.1:${VLLM_PORT}/v1" \
    --sam3-url "http://127.0.0.1:${SAM3_PORT}" \
    --out-dir "${job_dir}" \
    > "${job_dir}/run.log" 2>&1
  local rc=$?
  set -e
  log "END ${name}: rc=${rc}"
}

JOB_PIDS=()
run_job "01_libero10_t8_s20_base_k8"     "libero_10_t8"     20 8 0.7 "auto" "fast-rua-4b" & JOB_PIDS+=($!)
run_job "02_libero10_t5_s20_base_k8"     "libero_10_t5"     20 8 0.7 "auto" "fast-rua-4b" & JOB_PIDS+=($!)
run_job "03_spatial_t4_s20_base_k8"      "libero_spatial_t4" 20 8 0.7 "auto" "fast-rua-4b" & JOB_PIDS+=($!)
run_job "04_libero10_t8_s22_step0040_k8" "libero_10_t8"     22 8 0.7 "auto" "lora_step_0040" & JOB_PIDS+=($!)

log "Launched 4 parallel K=8 jobs (PIDs: ${JOB_PIDS[*]}). Waiting..."
for jpid in "${JOB_PIDS[@]}"; do
  wait "${jpid}" || true
done

log "Generating ${OUT_ROOT}/REPORT.md..."
python3 - "${OUT_ROOT}" <<'PY'
import datetime, json, sys
from pathlib import Path

out_root = Path(sys.argv[1])
report_path = out_root / "REPORT.md"
run_dirs = sorted(p for p in out_root.iterdir() if p.is_dir() and (p / "summary.json").exists())
lines = [
    "# K=8 Rescue Fork-GRPO PoC Report",
    "",
    f"- Generated: `{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
    f"- Completed Runs: `{len(run_dirs)}` / 4",
    "",
    "| Run | Task | Seed | Group | Turn/Step/Rem | Temp | Success | `valid_group` | `dense_valid` | `reward_std` | `blk/stl/slp/empty/nf` |",
    "| :-- | :-- | --: | :-- | :-- | --: | --: | :-: | :-: | --: | :-- |",
]
rescues = []
for rdir in run_dirs:
    data = json.loads((rdir / "summary.json").read_text())
    horizon = int(data.get("horizon", 520))
    sums = data.get("summaries", [])
    root_vg = bool(sums[0].get("valid_group", False)) if sums else False
    root_succ = int(sums[0].get("success", 0)) if sums else 0
    for idx, s in enumerate(sums):
        ft, fs = int(s.get("fork_turn", 0)), int(s.get("fork_step", 0))
        succ, n = int(s.get("success", 0)), int(s.get("n", 0))
        pct = 100.0 * succ / max(n, 1)
        counts = f"{s.get('blocked', 0)}/{s.get('stalled', 0)}/{s.get('slipped', 0)}/{s.get('empty_close', 0)}/{s.get('not_found', 0)}"
        lines.append(
            f"| `{rdir.name}` | `{data.get('task')}` | {data.get('seed')} | `{s.get('label')}` | "
            f"{ft}/{fs}/{horizon - fs} | {s.get('temperature')} | {pct:.1f}% ({succ}/{n}) | "
            f"{s.get('valid_group')} | {s.get('dense_valid_group')} | {float(s.get('reward_std', 0.0)):.4f} | {counts} |"
        )
        if idx > 0 and root_succ == 0 and not root_vg and s.get("valid_group"):
            rescues.append(f"- **`{rdir.name}`**: ROOT `0/{sums[0].get('n')}` (`valid_group=False`) → `{s.get('label')}` **`{succ}/{n}` (`valid_group=True`)**")

lines += ["", "## Dead-Group Rescue Check (`ROOT 0/K -> FORK valid_group=True`)", ""]
if rescues:
    lines += rescues
else:
    lines.append("- None triggered `0/K -> valid_group=True` in this batch.")

report_path.write_text("\n".join(lines) + "\n")
print(report_path.read_text())
PY
log "=== ALL DONE ==="
