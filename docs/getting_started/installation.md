# Installation

Fast-RUA provides four modular components that can be installed together or independently depending on whether you are running **evaluation/serving**, **SFT**, or **online simulation RL**.

## System Requirements

- **OS**: Linux (`x86_64`)
- **GPU**:
  - **Local Serving & Evaluation**: NVIDIA B200 / H200 / H100 (or RTX 5090 for simulator rendering & SAM3) with CUDA 12.8+ / 13 driver.
  - **SFT (`Qwen3.8-27B`)**: Multi-node or 8× GPU node (80 GB+ VRAM per GPU, DeepSpeed ZeRO-2).
  - **Online GRPO RL (`rl/` + `src/fast_rua/`)**: Multi-node GPU cluster with a shared filesystem (`WORK_DIR`) visible to all trainer and rollout nodes.
- **Tools**: `bash >= 4.4`, `git`, `curl`, `tar`, `patch`, `gcc`, `g++`

## 1. Clone the Repository

```bash
git clone https://github.com/roboterax/Fast-RUA.git
cd Fast-RUA
```

## 2. 3D Perception & Control Harness (`harness/`)

Install the harness Python dependencies and download the SAM3 checkpoint (`facebook/sam3`):

```bash
pip install -r harness/requirements.txt
```

Start the local SAM3 segmentation server on a dedicated GPU:

```bash
export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt
bash harness/scripts/sam3_service.sh start 0 18300
```

Verify SAM3 health:

```bash
curl -s http://127.0.0.1:18300/health
```

## 3. Online RL & Simulator Environments (`scripts/install.sh`)

For online GRPO RL and pinned simulator runtimes (`verl`, `LMCache`, `LIBERO`, `RoboLab`, `RoboDojo`), use the unified installer under a shared `WORK_DIR`:

```bash
export WORK_DIR=/path/to/fast-rua-work

# Install RL runtime + LIBERO simulator environment
bash scripts/install.sh libero_run

# Optional: install RoboLab / RoboDojo evaluation environments
bash scripts/install.sh robolab
```

All pinned versions and third-party patches (`verl`, `LMCache`) live in `scripts/install/versions.env` and `3rdparty/`.

## 4. SFT + 50:50 VQA Co-Training (`sft/`)

The SFT trainer requires PyTorch, Transformers, DeepSpeed, and Qwen3.8-27B support:

```bash
# Dry-run dataset & supervision-boundary check (CPU-only)
MODEL_PATH=/path/to/Qwen3.8-27B DATA_DIR=/path/to/action-sft-dataset \
  bash sft/scripts/run_sft_qwen27b.sh --check-data
```

## 5. Local Serving (`serving/`)

- **Default (Standard vLLM)**: Uses vLLM with `qwen3_xml` tool-call parsing and non-thinking mode (`enable_thinking=false`). Included in the RL/serving environment installed above.
- **Optional (`<1 s` DFlash2 Speculative Decoding)**: Requires a vLLM build with DFlash2 support and the `Qwen3.8-27B-DFlash2` draft model weights.
