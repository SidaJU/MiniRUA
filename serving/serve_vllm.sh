#!/usr/bin/env bash
# Serve a Fast-RUA Qwen3.8-27B checkpoint with standard vLLM (default) in non-thinking
# tool-calling mode, with optional DFlash2 speculative decoding (set DRAFT_MODEL).
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to a local HuggingFace checkpoint directory}"
SERVED_NAME=${SERVED_NAME:-fast-rua-qwen27b}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-18080}
TP_SIZE=${TP_SIZE:-2}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-48}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.85}
MAX_IMAGES=${MAX_IMAGES:-100}
TEMPERATURE=${TEMPERATURE:-0.0}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-8192}
ENABLE_THINKING=${ENABLE_THINKING:-false}
DRAFT_MODEL=${DRAFT_MODEL:-}
NUM_SPECULATIVE_TOKENS=${NUM_SPECULATIVE_TOKENS:-7}
PYTHON_BIN=${PYTHON_BIN:-python3}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

EXTRA_ARGS=()
if [[ -n "$DRAFT_MODEL" ]]; then
    if [[ ! -d "$DRAFT_MODEL" ]]; then
        echo "Error: DRAFT_MODEL directory not found: $DRAFT_MODEL" >&2
        exit 1
    fi
    EXTRA_ARGS+=(
        --mamba-cache-mode align
        --block-size 128
        --safetensors-load-strategy prefetch
        --enable-prefix-caching
        --enable-chunked-prefill
        --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,4,8,256,512,768,1024,1536,2048,3072,4096]}'
        --speculative-config "{\"method\":\"dflash\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS},\"draft_sample_method\":\"probabilistic\",\"model\":\"${DRAFT_MODEL}\"}"
    )
fi

exec "$PYTHON_BIN" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
    --served-model-name "$SERVED_NAME" \
    --host "$HOST" \
    --port "$PORT" \
    --tensor-parallel-size "$TP_SIZE" \
    --dtype bfloat16 \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --limit-mm-per-prompt "{\"image\":${MAX_IMAGES}}" \
    --skip-mm-profiling \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 \
    --default-chat-template-kwargs "{\"enable_thinking\":${ENABLE_THINKING}}" \
    --generation-config vllm \
    --override-generation-config "{\"temperature\":${TEMPERATURE},\"max_new_tokens\":${MAX_NEW_TOKENS}}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
