#!/usr/bin/env bash
set -euo pipefail
cd /workspace/P78123011/MediaTek_2026_LoRA
exec env CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLCONFIGDIR=/tmp/v14-obqa-baselines /dataspace/P78123011/miniconda3/envs/py31014/bin/python -u cmd/stripv14_reasoning/obqa_gisp.py --role baseline_queue --run v14_obqa_gisp_exact_qwen3_4b_20261218_093617 >logs/launches/stripv14/v14_obqa_gisp_exact_qwen3_4b_20261218_093617/baselines.log 2>&1
