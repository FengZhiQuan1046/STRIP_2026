#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${GPU_ID:-1}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export MPLCONFIGDIR="/tmp/mediatek-the-attention-mpl-$UID"
python_bin="${PYTHON_BIN:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}"
out="${OUT:-$PWD/preliminary/results/$(TZ=Asia/Taipei date +%Y%m%d_%H%M%S)_the_token_attention_v1}"
mkdir -p "$out"
printf '%s\n' "$out" > preliminary/the_token_attention_latest.txt
exec "$python_bin" -u preliminary/analyze_other_format_attention.py --query_set the --out "$out" "$@" > "$out/console.log" 2>&1
