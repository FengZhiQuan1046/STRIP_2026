#!/usr/bin/env bash
set -euo pipefail
cd /workspace/P78123011/MediaTek_2026_LoRA
exec env CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLCONFIGDIR=/tmp/v14-obqa-v14 /dataspace/P78123011/miniconda3/envs/py31014/bin/python -u run_stripv14.py --model Qwen/Qwen3-4B --tasks obqa --calibration-protocol gisp_obqa --gisp-max-tokens 73142 --seed 0 --savings 0.2 0.3 --run v14_obqa_gisp_exact_qwen3_4b_20261218_093617 --device cuda --batch 4 >logs/launches/stripv14/v14_obqa_gisp_exact_qwen3_4b_20261218_093617/v14.log 2>&1
