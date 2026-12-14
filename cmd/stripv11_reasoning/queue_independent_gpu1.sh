#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export GPU_ID=1 CUDA_VISIBLE_DEVICES=1 TZ=Asia/Taipei
root="logs/launches/stripv11/queue_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$root"
exec > >(tee -a "$root/queue.log") 2>&1
echo "$root"
status=0
for size in 4B 8B 14B; do
    export MODEL_NAME_OR_PATH="Qwen/Qwen3-$size"
    case "$size" in
        4B) needed=20000 ;;
        8B) needed=35000 ;;
        14B) needed=60000 ;;
    esac
    for task in arcc arce boolq hellaswag obqa piqa siqa winogrande; do
        until free=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits) && [[ $free =~ ^[0-9]+$ ]] && (( free >= needed )); do
            echo "$(date -Iseconds) Waiting for GPU 1 ($needed MiB)"
            sleep 30
        done
        log="$root/${size}_$task.log"
        echo "$(date -Iseconds) START $size $task $log"
        if TASKS="$task" bash cmd/stripv11_reasoning/qwen3_4b.sh --stripv11_global_int4_fraction 0.5 --per_device_eval_batch_size 1 >"$log" 2>&1; then
            echo "$(date -Iseconds) COMPLETE $size $task"
        else
            result=$?
            echo "$(date -Iseconds) FAILED $size $task exit=$result"
            tail -n 3 "$log"
            status=1
        fi
    done
done
echo "$(date -Iseconds) END status=$status"
exit "$status"
