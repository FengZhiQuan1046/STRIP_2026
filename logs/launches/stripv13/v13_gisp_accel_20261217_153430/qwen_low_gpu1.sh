#!/usr/bin/env bash
set -euo pipefail
cd /workspace/P78123011/MediaTek_2026_LoRA
exec /dataspace/P78123011/miniconda3/envs/py31014/bin/python -u cmd/stripv13_reasoning/worker.py --run v13_gisp_accel_20261217_153430 --lane qwen_low_gpu1 --gpu 1 --models Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B --ratios 0.1 0.3 --methods baselinebf16 baseline8bit baseline4bit >logs/launches/stripv13/v13_gisp_accel_20261217_153430/qwen_low_gpu1.log 2>&1
