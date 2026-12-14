#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(nvidia-smi --id=1 --query-gpu=uuid --format=csv,noheader)
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
python_bin=${NANA_PYTHON:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}
out=preliminary/results/20261209_150633_input_token_projection_v1
mkdir -p "$out"
exec >> "$out/console.log" 2>&1
trap 'code=$?; if ((code)); then printf "%s\n" "$code" > "$out/run_failed"; "$python_bin" preliminary/input_token_direct_projection.py --report || true; fi' EXIT
"$python_bin" preliminary/input_token_direct_projection.py --self-test
"$python_bin" preliminary/input_token_direct_projection.py --report
"$python_bin" -u preliminary/input_token_direct_projection.py
