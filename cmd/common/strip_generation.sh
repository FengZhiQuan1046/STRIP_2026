#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
pruning_mode="${STRIP_PRUNING_MODE:-stripv4}"
source cmd/common/result_paths.sh
lora_rank=32
if [[ "$pruning_mode" == stripv8 || "$pruning_mode" == stripv9 || "$pruning_mode" == stripv10 ]]; then lora_rank=16; fi
project_dir="$PWD"
if [[ "$pruning_mode" == stripv10 ]]; then
    export SUMMARY_SUBDIR="$result_subdir/"
fi
cache="${STRIPV5_CACHE:-${STRIPV4_CACHE:-/dataspace/P78123011/cache}}"
python_bin="${PYTHON_BIN:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-1}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mediatek-stripv4-mpl-$UID}"
data_dir="$(mktemp -d)"
trap 'rm -r -- "$data_dir"' EXIT
run_id="${VERSION:-stripv4_generation}_$(date +%Y%m%d_%H%M%S)_$$"
if [[ ( "$pruning_mode" == stripv8 || "$pruning_mode" == stripv9 || "$pruning_mode" == stripv10 ) && "${STRIP_SCORES_ONLY:-0}" == 1 ]]; then
    run_task=command
else
    source cmd/common/summary.sh
    run_task=run_with_summary
fi
read -r -a tasks <<< "${TASKS:-natural_question gsm8k mbpp}"
for task in "${tasks[@]}"; do
    PYTHONPATH="$project_dir${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" cmd/common/prepare_strip_generation.py "$cache" "$data_dir" "$task"
    tokens=256
    if [[ "$task" == natural_question ]]; then tokens=32; fi
    PYTHONUNBUFFERED=1 "$run_task" "$python_bin" run_generation.py \
        --mode "$pruning_mode" --task_name "$task" --version "${VERSION:-stripv4_generation}" \
        --model_name_or_path "${MODEL_NAME_OR_PATH:-meta-llama/Meta-Llama-3-8B}" \
        --train_file "$data_dir/train.jsonl" --validation_file "$data_dir/eval.jsonl" \
        --lora_rank "$lora_rank" --lora_alpha 64 --seed 25252 --torch_dtype bfloat16 \
        --per_device_train_batch_size 1 --per_device_eval_batch_size 8 --gradient_accumulation_steps 8 \
        --max_train_steps 2000 --num_warmup_steps 100 --eval_steps 500 --learning_rate 2e-4 \
        --max_source_length 512 --max_target_length "$tokens" --max_new_tokens "$tokens" \
        --cache_dir "$cache" --skip_plot --log_dir "$PWD/logs/$result_subdir/generation/$task/$run_id" \
        --output_dir "$PWD/outputs/$result_subdir/generation/$task/r$lora_rank/seed_25252/$run_id" "$@"
done
