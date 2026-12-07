# Fast-RUA Harness Environment Integration (`fast_rua.envs.rua_harness`)

This package integrates the 3D perception and control harness (`harness/src/rua_harness/`) with the Fast-RUA online GRPO RL engine.

## Profiles
- `libero`: Standard LIBERO Panda robot with native external + wrist cameras (`512x512`).
- `libero_robotiq`: Mixed Panda / Robotiq 2F-85 gripper with calibrated FR3 multi-view cameras (`1280x720`).
- `libero_concise` / `libero_gso_concise`: Concise SFT-aligned system prompt profiles for low-latency non-thinking RL.

## Launching RL & Evaluation
See [`rl/scripts/run_rl_libero.sh`](../../../../rl/scripts/run_rl_libero.sh) and [`rl/scripts/eval_libero.sh`](../../../../rl/scripts/eval_libero.sh).
