#!/usr/bin/env bash
# Fast-RUA Qwen3.8-27B Supervised Fine-Tuning (SFT) with 50:50 VQA Co-Training.
#
# Required environment variables:
#   MODEL_PATH    Path to local HuggingFace Qwen3.8-27B checkpoint
#   DATA_DIR      Directory containing train.jsonl, val.jsonl, and train.index.jsonl
#   OUTPUT_DIR    Directory for checkpoints and metrics
#
# Optional environment variables:
#   TEACHER_DATA            Filtered VQA teacher snapshot (answers.jsonl + answers.index + source.json)
#   TRAIN_LENGTH_INDEX      Path to train.index.jsonl (default: $DATA_DIR/train.index.jsonl)
#   DS_CONFIG               DeepSpeed config (default: sft/configs/zero2_qwen27b.json)
#   NNODES                  Number of nodes (default: ${WORLD_SIZE:-1})
#   NODE_RANK               Zero-based node index (default: ${RANK:-0})
#   NPROC_PER_NODE          GPUs per node (default: 8)
#   MASTER_ADDR             Head node address (default: 127.0.0.1)
#   MASTER_PORT             Rendezvous port (default: 29500)
#   GRAD_ACCUM              Gradient accumulation steps (default: 2)
#   EPOCHS                  Number of epochs (default: 2)
#   MAX_LENGTH              Max sequence length (default: 139264)
#   TEACHER_SAMPLE_PERCENT  VQA teacher share per update (default: 50)
#   PYTHON_BIN              Python executable with transformers/deepspeed/torch (default: python3)
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd -P)
SFT_DIR=$(cd "$SCRIPT_DIR/.." && pwd -P)

: "${MODEL_PATH:?Set MODEL_PATH to a local Qwen3.8-27B checkpoint directory}"
: "${DATA_DIR:?Set DATA_DIR to the prepared action SFT dataset directory}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the training output directory}"

PYTHON_BIN=${PYTHON_BIN:-python3}
DS_CONFIG=${DS_CONFIG:-$SFT_DIR/configs/zero2_qwen27b.json}
LENGTH_INDEX=${TRAIN_LENGTH_INDEX:-$DATA_DIR/train.index.jsonl}
NNODES=${NNODES:-${WORLD_SIZE:-1}}
NODE_RANK=${NODE_RANK:-${RANK:-0}}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}
GRAD_ACCUM=${GRAD_ACCUM:-2}
EPOCHS=${EPOCHS:-2}
MAX_LENGTH=${MAX_LENGTH:-139264}
TEACHER_SAMPLE_PERCENT=${TEACHER_SAMPLE_PERCENT:-50}

[[ -s "$DATA_DIR/train.jsonl" && -s "$DATA_DIR/val.jsonl" ]] || {
    echo "Missing train.jsonl or val.jsonl in DATA_DIR=$DATA_DIR" >&2
    exit 1
}

export PYTHONPATH="$SFT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}

cmd=(
    "$SFT_DIR/train.py"
    --model "$MODEL_PATH"
    --model-family qwen27b
    --data "$DATA_DIR"
    --output "$OUTPUT_DIR"
    --deepspeed "$DS_CONFIG"
    --max-length "$MAX_LENGTH"
    --gradient-accumulation-steps "$GRAD_ACCUM"
    --no-activation-offload
    --epochs "$EPOCHS"
)

if [[ -s "$LENGTH_INDEX" ]]; then
    cmd+=(--train-length-index "$LENGTH_INDEX")
fi

if [[ -n "${TEACHER_DATA:-}" ]]; then
    cmd+=(--onevision "$TEACHER_DATA" --teacher-sample-percent "$TEACHER_SAMPLE_PERCENT")
fi

cmd+=("$@")

for arg in "$@"; do
    if [[ "$arg" == --check-data ]]; then
        exec "$PYTHON_BIN" "${cmd[@]}"
    fi
done

mkdir -p "$OUTPUT_DIR"
exec "$PYTHON_BIN" -m torch.distributed.run \
    --nnodes="$NNODES" \
    --node_rank="$NODE_RANK" \
    --nproc_per_node="$NPROC_PER_NODE" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    "${cmd[@]}"
