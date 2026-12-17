#!/usr/bin/env bash
set -euo pipefail
cd /workspace/P78123011/MediaTek_2026_LoRA
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export MPLCONFIGDIR=/tmp/v14-qwen3_14b
exec /dataspace/P78123011/miniconda3/envs/py31014/bin/python -u run_stripv14.py --model Qwen/Qwen3-14B --savings 0.2 0.3 0.4 0.5 --run v14_qwen3_history_20261218_010407 --device cuda --batch 4 --baseline-history-run v13_gisp_accel_20261217_153430 >logs/launches/stripv14/v14_qwen3_history_20261218_010407/qwen3_14b.log 2>&1
