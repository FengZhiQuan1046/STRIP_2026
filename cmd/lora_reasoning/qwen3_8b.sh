#!/usr/bin/env bash
# Qwen3-8B BF16 LoRA baseline, using the ver10 reasoning training schedule.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export GPU_ID="${GPU_ID:-1}"
export MODEL_NAME_OR_PATH=Qwen/Qwen3-8B
export STRIP_PRUNING_MODE=lora
export SUMMARY_SUITE=lora_reasoning
export VERSION="${VERSION:-lora_qwen3_8b_reasoning_bf16_r32}"
export STRIP_SCORES_ONLY=0
exec bash "$root/cmd/common/strip_reasoning.sh" \
    --cache_dir "${QWEN3_MODEL_CACHE:-/workspace/P78123011/cache}" \
    --target_modules q_proj k_proj v_proj o_proj up_proj down_proj "$@"
