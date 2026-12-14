#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export GPU_ID="${GPU_ID:-1}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-Qwen/Qwen3-4B}"
export VERSION="${VERSION:-stripv6_prompt_qwen3_4b_nlg}"
export STRIPV4_CACHE="${STRIPV4_CACHE:-/workspace/P78123011/cache}"
export STRIP_GENERATION_DATA_DIR="$PWD/cache/stripv6_generation_qwen3_4b_raw"
export PYTHON_BIN="${PYTHON_BIN:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export TASKS="${TASKS:-natural_question gsm8k mbpp}"
read -r -a tasks <<< "$TASKS"
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}" "$PYTHON_BIN" cmd/stripv6_generation/prepare_cache.py \
    --cache "$STRIPV4_CACHE" --manifest outputs/stripv6_prompt/qwen3_4b_nlg_source_manifest.json "${tasks[@]}"
exec bash cmd/stripv6_prompt_generation/run.sh "$@"
