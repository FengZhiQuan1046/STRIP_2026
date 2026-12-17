#!/usr/bin/env bash
set -euo pipefail
cd /workspace/P78123011/MediaTek_2026_LoRA
exec /dataspace/P78123011/miniconda3/envs/py31014/bin/python -u cmd/stripv13_reasoning/worker.py --run v13_gisp_accel_20261217_153430 --lane llama31_gpu0 --gpu 0 --models meta-llama/Llama-3.1-8B-Instruct --ratios 0.1 0.3 0.5 0.7 0.9 --methods baselinebf16 baseline8bit baseline4bit activation semantic sensitivity >logs/launches/stripv13/v13_gisp_accel_20261217_153430/llama31_gpu0.log 2>&1
