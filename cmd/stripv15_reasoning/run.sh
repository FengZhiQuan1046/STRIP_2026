#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES="${GPU_ID:-1}"
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 HF_DATASETS_TRUST_REMOTE_CODE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TZ=Asia/Taipei
exec "${PYTHON_BIN:-/workspace/P78123011/miniconda3/envs/py31014/bin/python}" -u run_stripv15.py "$@"
