#!/usr/bin/env bash
# Multi-node DeepSpeed ZeRO-2 SFT launcher for Qwen3.5-4B / Qwen3.5-9B model-scaling ablations.
# Keeps global_batch=64, 50:50 VQA co-training, lr=1e-5, epochs=2, max_length=139264.
#
# Examples:
#   # Qwen3.5-4B on 2x8 GPUs (micro_batch=4, ga=1, gbs=64)
#   MODEL_PATH=/path/to/Qwen3.5-4B DATA_DIR=/path/to/action-sft TEACHER_DATA=/path/to/vqa \
#   OUTPUT_DIR=./runs/qwen35-4b-sft NNODES=2 NODE_RANK=0 MASTER_ADDR=<ip> \
#     bash sft/scripts/run_sft_qwen35.sh 4B
#
#   # Qwen3.5-9B on 4x8 GPUs (micro_batch=2, ga=1, gbs=64)
#   MODEL_PATH=/path/to/Qwen3.5-9B DATA_DIR=/path/to/action-sft TEACHER_DATA=/path/to/vqa \
#   OUTPUT_DIR=./runs/qwen35-9b-sft NNODES=4 NODE_RANK=0 MASTER_ADDR=<ip> \
#     bash sft/scripts/run_sft_qwen35.sh 9B
#
#   # Dry-run config or data check (no GPU required)
#   bash sft/scripts/run_sft_qwen35.sh 9B --print-config
#   bash sft/scripts/run_sft_qwen35.sh 4B --check-data
set -euo pipefail

SIZE=${1:?usage: run_sft_qwen35.sh 4B|9B [--check-data|--print-config]}
shift
case "$SIZE" in
    4B|9B) ;;
    *) echo "Error: model size must be 4B or 9B (got: $SIZE)" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SFT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

: "${MODEL_PATH:?Set MODEL_PATH to local Qwen3.5-4B or Qwen3.5-9B weights}"
: "${DATA_DIR:?Set DATA_DIR to action SFT dataset directory (containing train.jsonl, val.jsonl)}"
OUTPUT_DIR=${OUTPUT_DIR:-"$PWD/runs/fast-rua-qwen35-${SIZE}-sft"}
REFERENCE_PROCESSOR=${REFERENCE_PROCESSOR:-"$MODEL_PATH"}
TEACHER_DATA=${TEACHER_DATA:-}
TRAIN_INDEX=${TRAIN_INDEX:-"$DATA_DIR/train.index.jsonl"}
DEEPSPEED_CFG=${DEEPSPEED_CFG:-"$SFT_DIR/configs/zero2_qwen27b.json"}
PYTHON_BIN=${PYTHON_BIN:-python3}

NNODES=${NNODES:-$([[ "$SIZE" == "9B" ]] && echo 4 || echo 2)}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MICRO_BATCH=${MICRO_BATCH:-$((8 / NNODES))}
GLOBAL_BATCH=${GLOBAL_BATCH:-64}
EPOCHS=${EPOCHS:-2}
LR=${LR:-1e-5}
MAX_LENGTH=${MAX_LENGTH:-139264}
TEACHER_PERCENT=${TEACHER_PERCENT:-50}

BATCH_PER_FORWARD=$((NNODES * NPROC_PER_NODE * MICRO_BATCH))
if (( BATCH_PER_FORWARD > GLOBAL_BATCH || GLOBAL_BATCH % BATCH_PER_FORWARD != 0 )); then
    echo "Error: NNODES*NPROC_PER_NODE*MICRO_BATCH ($BATCH_PER_FORWARD) must divide GLOBAL_BATCH ($GLOBAL_BATCH)" >&2
    exit 2
fi
GRAD_ACCUM=$((GLOBAL_BATCH / BATCH_PER_FORWARD))

export PYTHONPATH="$SFT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export USE_HUB_KERNELS=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export DS_SKIP_CUDA_CHECK=1

ARGS=(
    "$SFT_DIR/train.py"
    --model-family qwen27b
    --model "$MODEL_PATH"
    --reference-processor "$REFERENCE_PROCESSOR"
    --data "$DATA_DIR"
    --deepspeed "$DEEPSPEED_CFG"
    --output "$OUTPUT_DIR"
    --micro-batch "$MICRO_BATCH"
    --gradient-accumulation-steps "$GRAD_ACCUM"
    --no-activation-offload
    --max-length "$MAX_LENGTH"
    --epochs "$EPOCHS"
    --lr "$LR"
    --teacher-sample-percent "$TEACHER_PERCENT"
)
if [[ -f "$TRAIN_INDEX" ]]; then
    ARGS+=(--train-length-index "$TRAIN_INDEX")
fi
if [[ -n "$TEACHER_DATA" ]]; then
    ARGS+=(--onevision "$TEACHER_DATA")
fi

if [[ "${1:-}" == "--print-config" ]]; then
    printf 'size=%s\nmodel=%s\nreference_processor=%s\nnodes=%s\ngpus_per_node=%s\nmicro_batch=%s\ngradient_accumulation=%s\nglobal_batch=%s\noutput=%s\n' \
        "$SIZE" "$MODEL_PATH" "$REFERENCE_PROCESSOR" "$NNODES" "$NPROC_PER_NODE" "$MICRO_BATCH" "$GRAD_ACCUM" "$GLOBAL_BATCH" "$OUTPUT_DIR"
    exit 0
fi
if [[ "${1:-}" == "--check-data" ]]; then
    exec "$PYTHON_BIN" "${ARGS[@]}" --check-data
fi

NODE_RANK=${NODE_RANK:-${RANK:-0}}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
DEFAULT_PORT=$([[ "$SIZE" == "9B" ]] && echo 29595 || echo 29545)
MASTER_PORT=${MASTER_PORT:-$DEFAULT_PORT}

mkdir -p "$OUTPUT_DIR"
exec "$PYTHON_BIN" -m torch.distributed.run \
    --nnodes="$NNODES" \
    --nproc_per_node="$NPROC_PER_NODE" \
    --node_rank="$NODE_RANK" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    "${ARGS[@]}" \
    "$@"
