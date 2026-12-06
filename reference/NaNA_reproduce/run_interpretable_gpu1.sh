#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Physical device minor 1, PCI 0000:c1:00.0 (CUDA indices differ with PCI ordering).
export CUDA_VISIBLE_DEVICES=GPU-23328861-537a-ca8b-0f85-6c91476a9e15
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
PYTHON=/workspace/P78123011/miniconda3/envs/py31014/bin/python
OUT="$TASK_ROOT/results/interpretable_directions"
mkdir -p "$OUT"
exec >> "$OUT/console.log" 2>&1
trap 'code=$?; printf "Runner exit code: %s\n" "$code"; if ((code != 0)); then printf "failed: %s\n" "$code" > "$OUT/runner_state.txt"; fi' EXIT
printf 'Started %s; GPU UUID %s\n' "$(date -Is)" "$CUDA_VISIBLE_DEVICES"
printf 'exporting\n' > "$OUT/runner_state.txt"
"$PYTHON" -u -c 'import torch; print("GPU:",torch.cuda.get_device_name(0)); print("free/total bytes:",torch.cuda.mem_get_info()); torch.ones(1,device="cuda")'
for size in 14B 8B 4B; do
    "$PYTHON" -u "$TASK_ROOT/export_all_directions.py" --model "Qwen/Qwen3-$size" --cache-dir /dev/shm/nana_interpretable_P78123011/cache --output "$OUT/Qwen3-$size"
done
printf 'tokens_complete_awaiting_judging\n' > "$OUT/runner_state.txt"

if [[ -n "${OPENAI_API_KEY:-}" ]]; then
    "$PYTHON" -u "$TASK_ROOT/judge_directions.py" --root "$OUT"
    printf "complete\n" > "$OUT/runner_state.txt"
fi
