#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export GPU_ID=1 CUDA_VISIBLE_DEVICES=1
export PYTHON_BIN="${PYTHON_BIN:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}"
export TASKS="arcc arce boolq hellaswag obqa piqa siqa winogrande"
for size in 4B 8B 14B; do
    export MODEL_NAME_OR_PATH="Qwen/Qwen3-$size"
    export VERSION="stripv6_layer_pure_prompt_qwen3_${size,,}"
    needed=20000
    if [[ "$size" == 8B ]]; then needed=35000; fi
    if [[ "$size" == 14B ]]; then needed=60000; fi
    # Share GPU1 with the existing task without interrupting it.
    while (( $(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits) < needed )); do
        printf '%s Waiting for GPU1 memory for %s\n' "$(TZ=Asia/Taipei date -Iseconds)" "$size"
        sleep 30
    done
    bash cmd/stripv6_layer_reasoning/qwen3_4b.sh --stripv6_layer_prompt_only --per_device_eval_batch_size 1
 done
