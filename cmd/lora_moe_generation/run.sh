#!/usr/bin/env bash
set -euo pipefail

declare -A lr
declare -A max_length
declare -A batch_size
declare -A warmup_steps
declare -A eval_steps
declare -A epochs

# Starting settings for this family; reasoning retains the user-provided table.
tasks=(gsm8k cnn_dailymail)
lr=(["gsm8k"]=2e-4 ["cnn_dailymail"]=2e-4)
max_length=(["gsm8k"]=512 ["cnn_dailymail"]=512)
batch_size=(["gsm8k"]=2 ["cnn_dailymail"]=2)
warmup_steps=(["gsm8k"]=0 ["cnn_dailymail"]=0)
eval_steps=(["gsm8k"]=1000 ["cnn_dailymail"]=1000)
epochs=(["gsm8k"]=3 ["cnn_dailymail"]=3)

export root="${ROOT_DIR:-/workspace/P78123011}"
export env_dir="${ENV_DIR:-/dataspace/P78123011}"
if [[ -z "${ENV_DIR:-}" && ! -x "$env_dir/miniconda3/envs/py31014/bin/python" ]]; then env_dir="$root"; fi
export project_dir="${PROJECT_DIR:-$root/Interpretable_LoRA}"
export rank="${RANK:-32}"
python_bin="${PYTHON_BIN:-$env_dir/miniconda3/envs/py31014/bin/python}"
read -r -a seeds <<< "${SEEDS:-25252}"
if [[ -n "${TASKS:-}" ]]; then read -r -a tasks <<< "$TASKS"; fi
run_stamp="$(date +%Y%m%d_%H%M%S)_$$"
for task in "${tasks[@]}"; do
    [[ -v "lr[$task]" ]] || { echo "Unknown task: $task" >&2; exit 2; }
done
source "$project_dir/cmd/common/summary.sh"

for seed in "${seeds[@]}"; do
    for task in "${tasks[@]}"; do
        echo "Running task: $task with epoch: ${epochs[$task]} and eval_steps: ${eval_steps[$task]}"
        CUDA_VISIBLE_DEVICES="${GPU_ID:-1}" run_with_summary "$python_bin" "$project_dir/run_generation.py" \
            --model_name_or_path "${MODEL_NAME_OR_PATH:-meta-llama/Meta-Llama-3-8B}" \
            --mode molora \
            --version "${VERSION:-ver1}" \
            --dataset_name "$task" \
            --per_device_train_batch_size "${batch_size[$task]}" \
            --per_device_eval_batch_size "${batch_size[$task]}" \
            --num_train_epochs "${epochs[$task]}" \
            --num_warmup_steps "${warmup_steps[$task]}" \
            --seed "$seed" \
            --weight_decay 0.1 \
            --eval_steps "${eval_steps[$task]}" \
            --learning_rate "${lr[$task]}" \
            --max_source_length "${max_length[$task]}" --max_target_length "${max_length[$task]}" \
            --data_num 256 \
            --lora_rank "$rank" \
            --lora_alpha "$((2 * rank))" \
            --num_experts 8 --topk 2 \
            --cache_dir "$env_dir/cache/" \
            --log_dir "$project_dir/logs/lora_moe_generation/" \
            --output_dir "$project_dir/outputs/lora_moe_generation/${task}_r${rank}_seed${seed}_${run_stamp}" \
            --statistics_dir "$project_dir/outputs/statistics/" \
            "$@"
    done
done
