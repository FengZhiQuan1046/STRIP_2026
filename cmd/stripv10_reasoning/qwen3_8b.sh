#!/usr/bin/env bash
# Qwen3-8B, BF16 LoRA r32 -> ver10 INT8+; full dimensions, no pruning/recovery.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export GPU_ID="${GPU_ID:-1}"
export MODEL_NAME_OR_PATH=Qwen/Qwen3-8B
export VERSION="${VERSION:-stripv10_qwen3_8b_reasoning_bf16_r32_int8plus_no_pruning}"
export STRIP_SCORES_ONLY="${STRIP_SCORES_ONLY:-1}"
export TQDM_DISABLE="${TQDM_DISABLE:-1}"
exec bash "$root/ver10.sh" reasoning --cache_dir "${QWEN3_MODEL_CACHE:-/workspace/P78123011/cache}" "$@"
