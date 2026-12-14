#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export GPU_ID=1 CUDA_VISIBLE_DEVICES=1
export TASKS='arcc arce boolq hellaswag obqa piqa siqa winogrande'
batch_code=0
for size in 4B 8B 14B; do
    export MODEL_NAME_OR_PATH="Qwen/Qwen3-$size"
    export VERSION="stripv11_two_mlps_global_half_qwen3-${size,,}"
    log_root="$PWD/logs/launches/stripv11/Qwen3-$size"
    mkdir -p "$log_root"
    launch_log="$log_root/$(TZ=Asia/Taipei date +%Y%m%d_%H%M%S)_reasoning.log"
    needed=20000
    if [[ "$size" == 8B ]]; then needed=35000; fi
    if [[ "$size" == 14B ]]; then needed=60000; fi
    while (( $(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits) < needed )); do
        printf '%s Waiting for GPU1 memory for Qwen3-%s\n' "$(TZ=Asia/Taipei date -Iseconds)" "$size"
        sleep 30
    done
    printf '%s START Qwen3-%s reasoning; console: %s\n' "$(TZ=Asia/Taipei date -Iseconds)" "$size" "$launch_log"
    # Only the evaluation microbatch changes for memory. No training is performed.
    if bash cmd/stripv11_reasoning/qwen3_4b.sh --stripv11_global_int4_fraction 0.5 --per_device_eval_batch_size 1 > "$launch_log" 2>&1; then
        printf '%s COMPLETE Qwen3-%s\n' "$(TZ=Asia/Taipei date -Iseconds)" "$size"
    else
        result=$?
        printf '%s FAILED Qwen3-%s (exit %s); inspect %s\n' "$(TZ=Asia/Taipei date -Iseconds)" "$size" "$result" "$launch_log"
        batch_code=1
    fi
done
exit "$batch_code"
