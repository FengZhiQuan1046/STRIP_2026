#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export GPU_ID="${GPU_ID:-1}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-Qwen/Qwen3-4B}"
export VERSION="${VERSION:-stripv6_prompt_qwen3_4b_reasoning}"
export STRIPV4_CACHE="${STRIPV4_CACHE:-/workspace/P78123011/cache}"
export STRIP_RAW_DATA_DIR="$PWD/cache/stripv6_reasoning_matched_raw"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHON_BIN="${PYTHON_BIN:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}"
export TASKS="${TASKS:-arcc arce boolq hellaswag obqa piqa siqa winogrande}"
read -r -a task_list <<< "$TASKS"
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "$PYTHON_BIN" cmd/stripv6_reasoning/prepare_matched_data.py \
    --directory "$STRIP_RAW_DATA_DIR" "${task_list[@]}"
exec bash cmd/stripv6_prompt_reasoning/run.sh --reasoning_input_format prompt_response "$@"
