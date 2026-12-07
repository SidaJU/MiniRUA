#!/usr/bin/env bash
# Evaluate a Fast-RUA checkpoint on LIBERO or LIBERO-Robotiq with the 3D harness.
set -euo pipefail
: "${MODEL:?Export MODEL to the HuggingFace checkpoint directory to evaluate}"
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
source "$ROOT/rl/scripts/env_paths.sh"
export RUA_HARNESS_BENCH=${RUA_HARNESS_BENCH:-libero_robotiq}
source "$ROOT/rl/scripts/libero_profile.sh"

export GPU=${GPU:-b200}
export ROLLOUT_NNODES=${ROLLOUT_NNODES:-1}
export RUN=${RUN:-$ROOT/runs/eval_${RUA_HARNESS_BENCH}_$(date -u +%Y%m%dT%H%M%SZ)}
export EVAL_STEP=${EVAL_STEP:-0}
export N=${N:-1}
export MAX_PROMPT=${MAX_PROMPT:-16384}
export MAX_RESPONSE=${MAX_RESPONSE:-160000}
if [[ ${RUA_HARNESS_BENCH:-libero} == libero_robotiq ]]; then
  default_episodes=$ROOT/src/fast_rua/envs/rua_harness/configs/libero_robotiq_val.json
  default_tool=$ROOT/src/fast_rua/envs/rua_harness/configs/tool_config_libero_robotiq_concise_prompt.yaml
else
  default_episodes=$ROOT/src/fast_rua/envs/rua_harness/configs/libero_all_val.json
  default_tool=$ROOT/src/fast_rua/envs/rua_harness/configs/tool_config_libero_gso_concise_prompt.yaml
fi
export EPISODES=${EPISODES:-$default_episodes}
export TOOL_CONFIG=${TOOL_CONFIG:-$default_tool}
export EXTRA_MODULES=fast_rua.envs.rua_harness.tool_parser

if [[ $RUA_HARNESS_LIBERO_CAMERA_CONFIG != native ]]; then
  read -r IMAGE_WIDTH IMAGE_HEIGHT < <("$RUA_HARNESS_PYTHON" -c \
    'import json,sys; c=json.load(open(sys.argv[1]))["cameras"]; print(max(x["image_size"][0] for x in c), max(x["image_size"][1] for x in c))' \
    "$RUA_HARNESS_LIBERO_CAMERA_CONFIG")
  export IMAGE_WIDTH IMAGE_HEIGHT
fi

export RUA_HARNESS_SERVER_N=${RUA_HARNESS_SERVER_N:-$((ROLLOUT_NNODES * ${LIBERO_SERVERS_PER_NODE:-16}))}
export RUA_HARNESS_SAM3_URL=${RUA_HARNESS_SAM3_URL:-http://127.0.0.1:${SAM3_PORT:-18300}}
ENV_VAR=+ray_kwargs.ray_init.runtime_env.env_vars
ARGS=(
  actor_rollout_ref.rollout.agent.default_agent_loop=rua_harness_native
  actor_rollout_ref.rollout.multi_turn.format=rua_harness_native
  actor_rollout_ref.rollout.standalone_gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.80}
  '~data.apply_chat_template_kwargs.reasoning_effort'
  ++data.apply_chat_template_kwargs.enable_thinking=false
)
for name in RUA_HARNESS_ROOT RUA_HARNESS_PYTHON RUA_HARNESS_LIBERO_PYTHON RUA_HARNESS_LIBERO_ENV RUA_HARNESS_HOST_LIB \
            RUA_HARNESS_SERVER_N RUA_HARNESS_SAM3_URL RUA_HARNESS_LIBERO_ROBOT RUA_HARNESS_LIBERO_CAMERA_CONFIG \
            RUA_HARNESS_LIBERO_CAMERA_VIEW RUA_HARNESS_LIBERO_CAMERA_SEED; do
  ARGS+=("$ENV_VAR.$name='${!name}'")
done
if [[ ${RUA_HARNESS_BENCH:-libero} == libero_robotiq ]]; then
  for name in RUA_HARNESS_LIBERO_ROBOTIQ_CAMERA_CONFIG RUA_HARNESS_LIBERO_ROBOTIQ_CAMERA_VIEW RUA_HARNESS_LIBERO_ROBOTIQ_SEED; do
    ARGS+=("$ENV_VAR.$name='${!name}'")
  done
fi

exec bash "$ROOT/examples/eval/eval_libero.sh" "${ARGS[@]}" "$@"
