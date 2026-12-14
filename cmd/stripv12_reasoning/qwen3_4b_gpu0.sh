#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TZ=Asia/Taipei
mode=$1
case "$mode" in stripv12_activation|stripv12_semantic|stripv12_sensitivity) ;; *) exit 2;; esac
root="logs/launches/stripv12/$mode/Qwen3-4B/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$root"
exec > >(tee -a "$root/queue.log") 2>&1
echo "$root"
status=0
for task in arcc arce boolq hellaswag obqa piqa siqa winogrande; do
    echo "$(date -Iseconds) START $mode $task"
    if /dataspace/P78123011/miniconda3/envs/py31014/bin/python -u run_reasoning.py --mode "$mode" --task_name "$task" --model_name_or_path Qwen/Qwen3-4B --cache_dir /workspace/P78123011/cache --seed 25252 --stripv12_samples 16 --stripv12_lambda 1 --per_device_eval_batch_size 8 >"$root/$task.log" 2>&1; then
        echo "$(date -Iseconds) COMPLETE $task"
        /dataspace/P78123011/miniconda3/envs/py31014/bin/python stripv12_plots.py Qwen3-4B || echo "Plot update failed for $task"
    else
        code=$?
        echo "$(date -Iseconds) FAILED $task exit=$code"
        tail -6 "$root/$task.log"
        status=1
    fi
done
exit "$status"
