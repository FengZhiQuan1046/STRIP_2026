#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES="${GPU_ID:-1}" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 TZ=Asia/Taipei
run="$(date +%Y%m%d_%H%M%S)_$$"
root="logs/launches/mlp_baselines/$run"
mkdir -p "$root"
exec > >(tee -a "$root/queue.log") 2>&1
echo "$root"
status=0
for size in 4B 8B 14B; do
    for mode in baseline4bit baseline8bit baselinebf16; do
        echo "$(date -Iseconds) $size $mode"
        if ! /dataspace/P78123011/miniconda3/envs/py31014/bin/python -u mlp_baselines.py --model "Qwen/Qwen3-$size" --mode "$mode" --run "$run" 2>&1 | tee "$root/${size}_$mode.log"; then
            echo "FAILED $size $mode"
            status=1
        fi
    done
done
echo "END status=$status"
exit "$status"
