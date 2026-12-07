# shellcheck shell=bash
# Default environment paths for Fast-RUA online RL and simulation evaluation.
# Override any variable via your shell environment before running rl/scripts/*.sh.
FAST_RUA_ROOT=${FAST_RUA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
export WORK_DIR=${WORK_DIR:-$FAST_RUA_ROOT/work}
export VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
export RUA_HARNESS_ROOT=${RUA_HARNESS_ROOT:-$FAST_RUA_ROOT/harness}
export RUA_HARNESS_PYTHON=${RUA_HARNESS_PYTHON:-$WORK_DIR/envs/rua_harness/bin/python}
export RUA_HARNESS_LIBERO_PYTHON=${RUA_HARNESS_LIBERO_PYTHON:-$RUA_HARNESS_ROOT/.venvs/bench-libero/bin/python}
export RUA_HARNESS_LIBERO_ENV=${RUA_HARNESS_LIBERO_ENV:-$RUA_HARNESS_ROOT/.bench-data/libero-pro/env.sh}
export RUA_HARNESS_HOST_LIB=${RUA_HARNESS_HOST_LIB:-$WORK_DIR/envs/rua-harness-host/lib}
export SAM3_PYTHON=${SAM3_PYTHON:-$WORK_DIR/envs/sam3/bin/python}
export SAM3_CHECKPOINT_PATH=${SAM3_CHECKPOINT_PATH:-$WORK_DIR/models/sam3/sam3.pt}
export MODEL=${MODEL:-Qwen/Qwen3.8-27B}
export PYTHONPATH="$FAST_RUA_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
