#!/usr/bin/env bash
# Fast-RUA Online GRPO Reinforcement Learning across all four LIBERO suites
# (Spatial, Object, Goal, Long / libero_10) with the 3D Perception & Control Harness.
#
# Supports two environment profiles via RUA_HARNESS_BENCH:
#   - libero (default): standard LIBERO Panda gripper + native 512x512 cameras (libero_all_train.json)
#   - libero_robotiq:   mixed Panda / Robotiq 2F-85 + calibrated FR3 1280x720 cameras (libero_robotiq_all_train.json)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
source "$ROOT/rl/scripts/env_paths.sh"
source "$ROOT/rl/scripts/libero_profile.sh"

export GPU=${GPU:-b200}
export RUN=${RUN:-$ROOT/runs/rl_${RUA_HARNESS_BENCH:-libero}_$(date -u +%Y%m%dT%H%M%SZ)}
export TRAINER_NNODES=${TRAINER_NNODES:-2}
export ROLLOUT_NNODES=${ROLLOUT_NNODES:-3}
export BATCH=${BATCH:-128}
export N=${N:-8}
export MAX_PROMPT=${MAX_PROMPT:-16384}
export RUA_HARNESS_SERVER_N=${RUA_HARNESS_SERVER_N:-$((ROLLOUT_NNODES * ${LIBERO_SERVERS_PER_NODE:-32}))}
export INITIAL_STATE_SAMPLING=${INITIAL_STATE_SAMPLING:-true}

if [[ ${RUA_HARNESS_BENCH:-libero} == libero_robotiq ]]; then
  default_episodes=$ROOT/src/fast_rua/envs/rua_harness/configs/libero_robotiq_all_train.json
  default_val=$ROOT/src/fast_rua/envs/rua_harness/configs/libero_robotiq_val.json
  default_tool=$ROOT/src/fast_rua/envs/rua_harness/configs/tool_config_libero_robotiq_concise_prompt.yaml
else
  default_episodes=$ROOT/src/fast_rua/envs/rua_harness/configs/libero_all_train.json
  default_val=$ROOT/src/fast_rua/envs/rua_harness/configs/libero_all_val.json
  default_tool=$ROOT/src/fast_rua/envs/rua_harness/configs/tool_config_libero_gso_concise_prompt.yaml
fi

export EPISODES=${EPISODES:-$default_episodes}
export VAL_EPISODES=${VAL_EPISODES:-$default_val}
export TOOL_CONFIG=${TOOL_CONFIG:-$default_tool}
export EXTRA_MODULES=fast_rua.envs.rua_harness.tool_parser

: "${RUA_HARNESS_PYTHON:?Set RUA_HARNESS_PYTHON to a Python environment with harness dependencies}"
if [[ $RUA_HARNESS_LIBERO_CAMERA_CONFIG != native ]]; then
  read -r IMAGE_WIDTH IMAGE_HEIGHT < <("$RUA_HARNESS_PYTHON" -c \
    'import json,sys; c=json.load(open(sys.argv[1]))["cameras"]; print(max(x["image_size"][0] for x in c), max(x["image_size"][1] for x in c))' \
    "$RUA_HARNESS_LIBERO_CAMERA_CONFIG")
  export IMAGE_WIDTH IMAGE_HEIGHT
fi

export RUA_HARNESS_SAM3_URL=${RUA_HARNESS_SAM3_URL:-http://127.0.0.1:${SAM3_PORT:-18300}}
ENV_VAR=+ray_kwargs.ray_init.runtime_env.env_vars
ARGS=(
  actor_rollout_ref.rollout.agent.default_agent_loop=rua_harness_native
  actor_rollout_ref.rollout.multi_turn.format=rua_harness_native
  actor_rollout_ref.rollout.standalone_gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.80}
  '~data.apply_chat_template_kwargs.reasoning_effort'
  ++data.apply_chat_template_kwargs.enable_thinking=false
  trainer.v1.sampler.initial_state_sampling.enable=${INITIAL_STATE_SAMPLING}
  trainer.v1.sampler.initial_state_sampling.skip_probability=${INITIAL_STATE_SKIP_PROB:-0.8}
  trainer.v1.sampler.initial_state_sampling.recovery_groups=${INITIAL_STATE_RECOVERY_GROUPS:-1}
  trainer.v1.sampler.initial_state_sampling.recovery_min_failures=${INITIAL_STATE_RECOVERY_MIN_FAILURES:-2}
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

exec bash "$ROOT/examples/models/qwen3_8_27b/train/run_stage1.sh" "${ARGS[@]}" "$@"
