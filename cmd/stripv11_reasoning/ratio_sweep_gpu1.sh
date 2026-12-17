#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export GPU_ID=1 CUDA_VISIBLE_DEVICES=1 TZ=Asia/Taipei
sweep="ratio_sweep_$(date +%Y%m%d_%H%M%S)_$$"
root="logs/launches/stripv11/$sweep"
mkdir -p "$root"
exec > >(tee -a "$root/queue.log") 2>&1
echo "$(date -Iseconds) START ratio sweep; sharing GPU 1 with existing jobs"
status=0
for ratio in 0.1 0.3 0.7 0.9; do
    tag="${ratio/./p}"
    for size in 4B 8B 14B; do
        export MODEL_NAME_OR_PATH="Qwen/Qwen3-$size"
        export VERSION="stripv11_two_mlps_global_int4_${tag}_qwen3-${size,,}_$sweep"
        case "$size" in
            4B) needed=20000 ;;
            8B) needed=35000 ;;
            14B) needed=60000 ;;
        esac
        for task in arcc arce boolq hellaswag obqa piqa siqa winogrande; do
            until available=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits) && [[ $available =~ ^[0-9]+$ ]] && ((available >= needed)); do sleep 30; done
            log="$root/${size}_int4_${tag}_$task.log"
            echo "$(date -Iseconds) START $size fraction=$ratio $task $log"
            if TASKS="$task" bash cmd/stripv11_reasoning/qwen3_4b.sh --stripv11_global_int4_fraction "$ratio" --stripv11_round_global_budget --per_device_eval_batch_size 1 >"$log" 2>&1; then
                echo "$(date -Iseconds) COMPLETE $size fraction=$ratio $task"
            else
                code=$?
                echo "$(date -Iseconds) FAILED $size fraction=$ratio $task exit=$code"
                tail -4 "$log"
                status=1
            fi
        done
    done
done
echo "$(date -Iseconds) END status=$status"
exit "$status"
