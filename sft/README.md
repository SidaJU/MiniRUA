# Fast-RUA Supervised Fine-Tuning (`sft/`)

Trains **Qwen3.8-27B** (and smaller **Qwen3.5-4B / Qwen3.5-9B** scaling backbones) on concise non-thinking robot-use tool-call demonstrations, optionally co-trained 50:50 with thinking-mode VQA teacher responses (FineVision & LLaVA-OneVision-1.5).

## Modules
- `train.py`: Main HuggingFace + DeepSpeed ZeRO-2 trainer (`DecisionTrainer`) with separate token-mean loss normalization across action and VQA sources (`0.5 * action_loss + 0.5 * teacher_loss`), half-epoch checkpointing, and optional `--micro-batch {1,2,4}` / `--reference-processor`.
- `batched_sft.py`: Mixed-source multi-row micro-batching (`Qwen3_5ForConditionalGeneration`, `MixedBatchLoss`, `make_collator`) with chunked checkpointed `lm_head` cross-entropy so `micro_batch = 2` or `4` (used for Qwen3.5-4B/9B) preserves exact per-source global token means.
- `data.py`: `Decisions` dataset and `RandomLengthGroupSampler` for balanced distributed sequence lengths.
- `cotrain.py`: `CotrainDataset` and `CotrainSampler` mixing robot-use decisions and VQA examples at a configurable ratio (`--teacher-sample-percent 50`).
- `trainer_utils.py`: `AssistantTrainer` with selective supervision over final assistant turns only (`assistant_spans`), gradient-accumulation-exact token weighting, and JSONL metrics logging.
- `vqa_distill.py`, `vqa_grounding.py`, `prepare_onevision*.py`, `prepare_vqa_mix.py`, `vqa_native_index.py`, `vqa_rollout.py`, `filter_teacher_answers.py`: VQA teacher bank construction, rollout, and `<=8192` token filtering.
- `scripts/run_sft_qwen27b.sh`: Single-node / multi-node `torchrun` launcher for **Qwen3.8-27B** (`mb=1, ga=2, gbs=64`).
- `scripts/run_sft_qwen35.sh`: Multi-node `torchrun` launcher for **Qwen3.5-4B** (`2x8 GPUs, mb=4, ga=1, gbs=64`) and **Qwen3.5-9B** (`4x8 GPUs, mb=2, ga=1, gbs=64`).
- `scripts/export_episodes_to_sft.py`: Unified exporter converting collected `rua_harness` episode records (LIBERO, RoboCasa, RoboTwin 2.0, RoboDojo, RoboLab) into `train.jsonl`, `val.jsonl`, and deduplicated `images/`.
- `scripts/prepare_action_dataset.py`: Dataset validation and length-index (`train.index.jsonl`) builder.

## Paper-Aligned Training Defaults
- `teacher-sample-percent=50` (50% robot-use decisions, 50% thinking-mode VQA teacher responses)
- Separate per-source token-mean loss normalization: `0.5 * loss_action + 0.5 * loss_teacher`
- Global batch size `64`, `epochs=2`, `lr=1e-5`, `max-length=139264`, DeepSpeed ZeRO-2 (`configs/zero2_qwen27b.json`)
- The vision encoder (`model.model.visual`) is frozen during SFT (`requires_grad=False`).

## Supported Model Scales (4B / 9B / 27B)

All three backbones share the same SFT dataset, 50:50 VQA co-training objective, `global_batch=64`, `epochs=2`, and `lr=1e-5`:

| Backbone | SFT Launch Script | Default Cluster / Batch Layout |
| :--- | :--- | :--- |
| **Qwen3.5-4B** | `bash sft/scripts/run_sft_qwen35.sh 4B` | 2×8 GPUs (`mb=4, ga=1, gbs=64`) |
| **Qwen3.5-9B** | `bash sft/scripts/run_sft_qwen35.sh 9B` | 4×8 GPUs (`mb=2, ga=1, gbs=64`) |
| **Qwen3.8-27B** | `bash sft/scripts/run_sft_qwen27b.sh` | 4×8 GPUs (`mb=1, ga=2, gbs=64`) |

### Launching Qwen3.5-4B / 9B SFT

```bash
# Qwen3.5-4B (2 nodes x 8 GPUs, micro_batch=4, ga=1, gbs=64)
MODEL_PATH=/path/to/Qwen3.5-4B \
REFERENCE_PROCESSOR=/path/to/Qwen3.8-27B \
DATA_DIR=/path/to/action-sft-dataset \
TEACHER_DATA=/path/to/vqa-teacher-answer8k \
OUTPUT_DIR=./runs/fast-rua-qwen35-4b-sft \
NNODES=2 NODE_RANK=0 MASTER_ADDR=<node0-ip> \
  bash sft/scripts/run_sft_qwen35.sh 4B

# Qwen3.5-9B (4 nodes x 8 GPUs, micro_batch=2, ga=1, gbs=64)
MODEL_PATH=/path/to/Qwen3.5-9B \
REFERENCE_PROCESSOR=/path/to/Qwen3.8-27B \
DATA_DIR=/path/to/action-sft-dataset \
TEACHER_DATA=/path/to/vqa-teacher-answer8k \
OUTPUT_DIR=./runs/fast-rua-qwen35-9b-sft \
NNODES=4 NODE_RANK=0 MASTER_ADDR=<node0-ip> \
  bash sft/scripts/run_sft_qwen35.sh 9B
```

### Serving & Evaluating 4B / 9B Checkpoints on RoboLab-120

4B and 9B checkpoints fit on a single GPU (`TP=1`) with standard vLLM and evaluate directly through the same `harness` RoboLab runner:

```bash
# 1. Serve a 4B or 9B SFT checkpoint on 1 GPU
MODEL_PATH=./runs/fast-rua-qwen35-9b-sft/checkpoint-<step> \
SERVED_NAME=fast-rua-qwen35-9b \
CUDA_VISIBLE_DEVICES=0 TP_SIZE=1 PORT=18080 \
  bash serving/serve_vllm.sh

# 2. Evaluate on held-out RoboLab tasks (with SAM3 running on :18300)
PYTHONPATH=harness/src python3 -m rua_harness.benches.run \
  --bench robolab --task BowlInBinTask --seed 0 \
  --python /path/to/robolab-env/bin/python \
  --config path/to/settings.yml \
  --out ./results/robolab_qwen35_9b
```

## Action Dataset Format (`train.jsonl` / `val.jsonl`)
Each line is one decision turn with:
- `id`: unique decision identifier
- `images`: list of image paths (relative to dataset dir or absolute)
- `tools`: OpenAI-format tool schema (`[python]`)
- `messages`: conversation history ending in a single `assistant` turn (non-thinking mode)

### Exporting Collected Episodes to SFT Format

Any episodes collected with `rua_harness` (`harness/scripts/collect_libero.py`, `harness/scripts/collect_robodojo.py`, `harness/scripts/bench_batch.sh`, or `python -m rua_harness.benches.run`) can be exported directly into an SFT-ready dataset:

```bash
# 1. Export successful episodes from one or more simulation benchmarks
python3 sft/scripts/export_episodes_to_sft.py \
  --episodes-dir ./results/libero \
  --episodes-dir ./results/robocasa \
  --episodes-dir ./results/robodojo \
  --output-dir ./datasets/my_action_sft \
  --val-ratio 0.05

# 2. Build the Qwen3.8-27B token length index (train.index.jsonl)
python3 sft/scripts/prepare_action_dataset.py \
  --data-dir ./datasets/my_action_sft \
  --model /path/to/Qwen3.8-27B
```

We also release our sanitized simulation Action SFT dataset (**`Fast-RUA-SFT-Action`**, 33,932 train + 255 val turns across LIBERO/LIBERO-PRO, RoboCasa, RoboTwin 2.0, and RoboDojo) on [Hugging Face](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action) and [ModelScope](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-Action).
