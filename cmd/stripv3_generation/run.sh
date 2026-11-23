#!/usr/bin/env bash
set -euo pipefail

declare -A lr max_length target_length batch_size warmup_steps steps
lr=([gsm8k]=2e-4 [mbpp]=2e-4 [humaneval]=2e-4 [math]=2e-4 [natural_question]=2e-4 [e2e]=2e-4 [cnn_dailymail]=2e-4 [mtbench]=2e-4)
max_length=([gsm8k]=512 [mbpp]=512 [humaneval]=512 [math]=512 [natural_question]=512 [e2e]=512 [cnn_dailymail]=1024 [mtbench]=512)
target_length=([gsm8k]=256 [mbpp]=256 [humaneval]=256 [math]=512 [natural_question]=128 [e2e]=128 [cnn_dailymail]=256 [mtbench]=256)
batch_size=([gsm8k]=1 [mbpp]=1 [humaneval]=1 [math]=1 [natural_question]=1 [e2e]=1 [cnn_dailymail]=1 [mtbench]=1)
warmup_steps=([gsm8k]=100 [mbpp]=100 [humaneval]=100 [math]=100 [natural_question]=100 [e2e]=100 [cnn_dailymail]=100 [mtbench]=100)
steps=([gsm8k]=2000 [mbpp]=2000 [humaneval]=2000 [math]=2000 [natural_question]=2000 [e2e]=2000 [cnn_dailymail]=2000 [mtbench]=2000)

project_dir="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
env_dir="${ENV_DIR:-/dataspace/P78123011}"
python_bin="${PYTHON_BIN:-$env_dir/miniconda3/envs/py31014/bin/python}"
if [[ ! -x "$python_bin" ]]; then python_bin="python"; fi
export HF_ENABLE_PARALLEL_LOADING=true
read -r -a tasks <<< "${TASKS:-gsm8k}"
read -r -a seeds <<< "${SEEDS:-25252}"
read -r -a ranks <<< "${RANKS:-16}"
data_root="${DATA_ROOT:-$project_dir/data/stripv3}"

source "$project_dir/cmd/common/summary.sh"

for seed in "${seeds[@]}"; do
    for rank in "${ranks[@]}"; do
        for task in "${tasks[@]}"; do
            if [[ -z "${lr[$task]+present}" ]]; then
                echo "Unknown STRIPv3 task: $task" >&2; exit 1
            fi
            # Training is internally split into fit/guide/search/audit.
            # HumanEval/MTBench require external training examples.
            for split in train eval; do
                if [[ ! -f "$data_root/$task/$split.jsonl" ]]; then
                    echo "Missing $data_root/$task/$split.jsonl (see version_record/STRIPv3.md)" >&2
                    exit 1
                fi
            done
            run_id="${VERSION:-stripv3}_$(date +%Y%m%d_%H%M%S)"
            CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" run_with_summary "$python_bin" "$project_dir/run_generation.py" \
                --mode stripv3 --stripv3_stage "${STAGE:-kv_cache}" --action train --task_name "$task" \
                --model_name_or_path "${MODEL_NAME_OR_PATH:-meta-llama/Llama-3.2-1B}" \
                --train_file "$data_root/$task/train.jsonl" \
                --validation_file "$data_root/$task/eval.jsonl" \
                --stripv3_scale_rank "$rank" --seed "$seed" \
                --learning_rate "${lr[$task]}" --weight_decay 0 \
                --max_source_length "${max_length[$task]}" --max_target_length "${target_length[$task]}" \
                --per_device_train_batch_size "${batch_size[$task]}" --gradient_accumulation_steps 8 \
                --max_train_steps "${steps[$task]}" --num_warmup_steps "${warmup_steps[$task]}" \
                --stripv3_recovery_steps 20 --stripv3_rounds 8 \
                --max_new_tokens "${target_length[$task]}" --torch_dtype bfloat16 --skip_plot \
                --cache_dir "$env_dir/cache" --log_dir "$project_dir/logs/stripv3/${STAGE:-kv_cache}/$task/$seed/$run_id" \
                --output_dir "$project_dir/outputs/stripv3/${STAGE:-kv_cache}/$task/r${rank}/seed_${seed}/$run_id" \
                --statistics_dir "$project_dir/outputs/statistics/stripv3" "$@"
        done
    done
done
