#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 HF_DATASETS_TRUST_REMOTE_CODE=1 OMP_NUM_THREADS=8 TZ=Asia/Taipei
python_bin="${PYTHON_BIN:-/workspace/P78123011/miniconda3/envs/py31014/bin/python}"
run="${BASELINE_RUN:-$(date +%Y%m%d_%H%M%S)_$$}"
root="logs/launches/mlp_baselines/$run"
mkdir -p "$root"
exec > >(tee -a "$root/queue.log") 2>&1
echo "run=$run gpu=0 model=Qwen/Qwen3-4B"
for mode in baseline2bit baseline1bit; do
    echo "$(date -Iseconds) START $mode"
    "$python_bin" -u mlp_baselines.py --model Qwen/Qwen3-4B --mode "$mode" --run "$run" \
        2>&1 | tee "$root/${mode}.log"
    echo "$(date -Iseconds) END $mode"
done
