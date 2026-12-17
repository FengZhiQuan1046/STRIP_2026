#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec "${PYTHON_BIN:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}" -u run_stripv14.py "$@"
