#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${GPU_ID:-1}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export MPLCONFIGDIR="/tmp/mediatek-input-cluster-energy-mpl-$UID"
python_bin="${PYTHON_BIN:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}"
out="${OUT:-$PWD/preliminary/results/$(TZ=Asia/Taipei date +%Y%m%d_%H%M%S)_input_cluster_energy_score_depth_v1}"
mkdir -p "$out"
printf '%s\n' "$out" > preliminary/input_cluster_energy_score_latest.txt
exec "$python_bin" -u preliminary/plot_input_cluster_energy_by_deu_score.py --out "$out" "$@" > "$out/console.log" 2>&1
