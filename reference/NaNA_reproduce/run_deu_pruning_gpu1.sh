#!/usr/bin/env bash
set -euo pipefail

TASK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON_BIN=${NANA_PYTHON:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}
CACHE_DIR=${NANA_CACHE:-/workspace/P78123011/cache}
GPU_UUID=$(nvidia-smi --id=1 --query-gpu=uuid --format=csv,noheader)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_UUID"
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false MPLCONFIGDIR=/tmp/nana_deu_pruning_mpl
OUTPUT="$TASK_ROOT/results/deu_pruning/${NANA_RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUTPUT"
exec >> "$OUTPUT/console.log" 2>&1
trap 'code=$?; if ((code)); then printf "failed (%s)\n" "$code" > "$OUTPUT/runner_state.txt"; fi' EXIT
printf 'GPU 1 (%s)\n' "$GPU_UUID"
for model in Qwen3-4B Qwen3-8B Qwen3-14B; do
    printf 'running %s\n' "$model" > "$OUTPUT/runner_state.txt"
    "$PYTHON_BIN" -u "$TASK_ROOT/deu_pruning.py" --model "$model" --cache-dir "$CACHE_DIR" --root "$OUTPUT" "$@"
done
printf 'complete\n' > "$OUTPUT/runner_state.txt"
