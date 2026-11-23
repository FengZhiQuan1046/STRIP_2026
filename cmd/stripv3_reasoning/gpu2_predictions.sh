#!/usr/bin/env bash
set -euo pipefail
cd /workspace/P78123011/Interpretable_LoRA
export GPU_ID=2 CUDA_VISIBLE_DEVICES=2
export MODEL_NAME_OR_PATH=meta-llama/Meta-Llama-3-8B
export TASKS='arcc arce boolq obqa piqa siqa winogrande hellaswag'
export STAGE=kv_cache RANKS=32 SEEDS=25252
export VERSION="${VERSION:-stripv3_taskgrad_fp32_proxy_predictions}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
unset TQDM_DISABLE HF_HUB_DISABLE_PROGRESS_BARS
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export MPLCONFIGDIR=/tmp/stripv3_gpu2_mpl
mkdir -p "$MPLCONFIGDIR"
/dataspace/P78123011/miniconda3/envs/py31014/bin/python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "GPU 2 must be the only visible GPU"'
bash cmd/stripv3_reasoning/run.sh --stripv3_predictions_only \
  --stripv3_gain_selection task_gradient --stripv3_screening proxy "$@"
