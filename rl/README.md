# Fast-RUA Online Reinforcement Learning (`rl/`)

Online GRPO RL (`N=8` rollouts per initial state, terminal `1`/`0` completion reward) across all four LIBERO suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`) over the `src/fast_rua/` RL engine and `harness/` 3D perception & control interface.

## Supported Profiles (`RUA_HARNESS_BENCH`)
- `RUA_HARNESS_BENCH=libero` (default): Standard LIBERO Panda gripper with native `512x512` external + wrist cameras (`libero_all_train.json`, `tool_config_libero_gso_concise_prompt.yaml`).
- `RUA_HARNESS_BENCH=libero_robotiq`: Mixed Panda / Robotiq 2F-85 gripper with calibrated FR3 `1280x720` multi-view cameras (`libero_robotiq_all_train.json`, `tool_config_libero_robotiq_concise_prompt.yaml`).

## Paper-Aligned Defaults in `scripts/run_rl_libero.sh`
- **4 LIBERO suites**: `libero_all_train.json` / `libero_robotiq_all_train.json`
- **GRPO group size**: `N=8`, `BATCH=128`
- **Non-thinking concise mode**: `enable_thinking=false`, `format=rua_harness_native`, concise SFT-aligned prompt (`max_turns=60`)
- **Adaptive initial-state downweighting**: enabled by default (`INITIAL_STATE_SAMPLING=true`, `skip_probability=0.8`, `recovery_groups=1`, `recovery_min_failures=2`); set `INITIAL_STATE_SAMPLING=false` to disable.

## Scripts
- `scripts/env_paths.sh`: Parameterized environment defaults (`RUA_HARNESS_ROOT` defaults to `$FAST_RUA_ROOT/harness`).
- `scripts/libero_profile.sh`: Switches between `libero` and `libero_robotiq`.
- `scripts/start_rollout_node.sh`: Starts node-local SAM3 (`harness/scripts/sam3_service.sh`) and joins the Ray rollout cluster.
- `scripts/run_rl_libero.sh`: Launches Qwen3.8-27B online GRPO training.
- `scripts/eval_libero.sh`: Evaluates a checkpoint on LIBERO / LIBERO-Robotiq.
