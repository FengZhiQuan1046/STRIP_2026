#!/usr/bin/env bash
set -euo pipefail
export MODEL_NAME=Qwen3-4B
export EVAL_BATCH="${EVAL_BATCH:-8}"
exec bash "$(dirname "$0")/progressive_model_gpu0.sh" "$@"
