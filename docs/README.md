# Fast-RUA Documentation

Welcome to the **Fast-RUA** documentation.

- **[Installation](getting_started/installation.md)**: Environment setup for the 3D perception & control harness (`harness/`), SFT (`sft/`), online GRPO RL (`rl/` + `src/fast_rua/`), and local vLLM / optional DFlash2 serving (`serving/`).
- **[Quick Start](getting_started/quickstart.md)**: End-to-end walkthrough from starting SAM3 and running SFT + VQA co-training, to online LIBERO GRPO RL, local serving, and zero-shot RoboLab / real-robot FR3 evaluation.
- **[Real-Robot Deployment (Franka FR3)](real_robot.md)**: Physical FR3 + Robotiq 2F-85 deployment guide, `Fast-RUA-27B-Real` custom SFT simulation environments (11 task families), and the 7 paper real-world task skills.

## Module Guides

- **[`sft/README.md`](../sft/README.md)**: Concise robot-use SFT + 50:50 VQA co-training data format, teacher filtering, and DeepSpeed ZeRO-2 training.
- **[`rl/README.md`](../rl/README.md)**: Multi-node online GRPO RL on LIBERO suites and held-out evaluation.
- **[`serving/README.md`](../serving/README.md)**: Local standard vLLM (default) and optional `<1 s` DFlash2 speculative serving and local capture gateway.
- **[`examples/README.md`](../examples/README.md)**: Additional benchmark evaluation examples.
