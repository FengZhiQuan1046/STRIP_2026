#!/usr/bin/env bash
set -euo pipefail

declare -A lr
declare -A max_length
declare -A batch_size
declare -A warmup_steps
declare -A eval_steps
declare -A epochs

# tasks=(arcc arce boolq hellaswag obqa piqa siqa winogrande)
tasks=(hellaswag obqa piqa siqa winogrande)
lr=(["arcc"]=0.8e-4 ["arce"]=0.8e-4 ["boolq"]=1e-4 ["hellaswag"]=0.8e-4 ["obqa"]=1e-4 ["piqa"]=0.8e-4 ["siqa"]=0.9e-4 ["winogrande"]=0.8e-4)
max_length=(["arcc"]=200 ["arce"]=200 ["boolq"]=900 ["hellaswag"]=360 ["obqa"]=128 ["piqa"]=240 ["siqa"]=128 ["winogrande"]=240)
batch_size=(["arcc"]=8 ["arce"]=8 ["boolq"]=8 ["hellaswag"]=4 ["obqa"]=8 ["piqa"]=4 ["siqa"]=8 ["winogrande"]=8)
warmup_steps=(["arcc"]=200 ["arce"]=200 ["boolq"]=800 ["hellaswag"]=2000 ["obqa"]=500 ["piqa"]=400 ["siqa"]=500 ["winogrande"]=500)
eval_steps=(["arcc"]=100 ["arce"]=100 ["boolq"]=100 ["hellaswag"]=2000 ["obqa"]=300 ["piqa"]=1000 ["siqa"]=1000 ["winogrande"]=500)
epochs=(["arcc"]=14 ["arce"]=5 ["boolq"]=4 ["hellaswag"]=3 ["obqa"]=12 ["piqa"]=5 ["siqa"]=3 ["winogrande"]=3)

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
        CUDA_VISIBLE_DEVICES="${GPU_ID:-1}" run_with_summary "$python_bin" "$project_dir/run_reasoning.py" \
            --model_name_or_path "${MODEL_NAME_OR_PATH:-meta-llama/Meta-Llama-3-8B}" \
            --mode molora \
            --version "${VERSION:-param}" \
            --task_name "$task" \
            --per_device_train_batch_size "${batch_size[$task]}" \
            --per_device_eval_batch_size "${batch_size[$task]}" \
            --num_train_epochs "${epochs[$task]}" \
            --num_warmup_steps "${warmup_steps[$task]}" \
            --seed "$seed" \
            --weight_decay 0.1 \
            --eval_steps "${eval_steps[$task]}" \
            --learning_rate "${lr[$task]}" \
            --max_length "${max_length[$task]}" \
            --data_num 256 \
            --lora_rank "$rank" \
            --lora_alpha "$((2 * rank))" \
            --num_experts 8 --topk 2 \
            --cache_dir "$env_dir/cache/" \
            --log_dir "$project_dir/logs/lora_moe_reasoning/" \
            --output_dir "$project_dir/outputs/lora_moe_reasoning/${task}_r${rank}_seed${seed}_${run_stamp}" \
            --statistics_dir "$project_dir/outputs/statistics/" \
            --time 0 "$@"
    done
done
