#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-23328861-537a-ca8b-0f85-6c91476a9e15
exec /workspace/P78123011/miniconda3/envs/py31014/bin/python -u "$ROOT/judge_directions.py" --watch --workers 8 >> "$ROOT/results/interpretable_directions/judge.log" 2>&1
