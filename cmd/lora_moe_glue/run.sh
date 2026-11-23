#!/usr/bin/env bash
set -euo pipefail

declare -A lr
declare -A max_length
declare -A batch_size
declare -A warmup_steps
declare -A eval_steps
declare -A epochs

# Starting settings for this family; reasoning retains the user-provided table.
tasks=(cola sst2 mrpc qqp stsb mnli qnli rte wnli)
lr=(["cola"]=2e-4 ["sst2"]=2e-4 ["mrpc"]=2e-4 ["qqp"]=2e-4 ["stsb"]=2e-4 ["mnli"]=2e-4 ["qnli"]=2e-4 ["rte"]=2e-4 ["wnli"]=2e-4)
max_length=(["cola"]=512 ["sst2"]=512 ["mrpc"]=512 ["qqp"]=512 ["stsb"]=512 ["mnli"]=512 ["qnli"]=512 ["rte"]=512 ["wnli"]=512)
batch_size=(["cola"]=2 ["sst2"]=2 ["mrpc"]=2 ["qqp"]=2 ["stsb"]=2 ["mnli"]=2 ["qnli"]=2 ["rte"]=2 ["wnli"]=2)
warmup_steps=(["cola"]=0 ["sst2"]=0 ["mrpc"]=0 ["qqp"]=0 ["stsb"]=0 ["mnli"]=0 ["qnli"]=0 ["rte"]=0 ["wnli"]=0)
eval_steps=(["cola"]=1000 ["sst2"]=1000 ["mrpc"]=1000 ["qqp"]=1000 ["stsb"]=1000 ["mnli"]=1000 ["qnli"]=1000 ["rte"]=1000 ["wnli"]=1000)
epochs=(["cola"]=3 ["sst2"]=3 ["mrpc"]=3 ["qqp"]=3 ["stsb"]=3 ["mnli"]=3 ["qnli"]=3 ["rte"]=3 ["wnli"]=3)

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
        CUDA_VISIBLE_DEVICES="${GPU_ID:-1}" run_with_summary "$python_bin" "$project_dir/run_glue.py" \
            --model_name_or_path "${MODEL_NAME_OR_PATH:-meta-llama/Meta-Llama-3-8B}" \
            --mode molora \
            --version "${VERSION:-ver1}" \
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
            --log_dir "$project_dir/logs/lora_moe_glue/" \
            --output_dir "$project_dir/outputs/lora_moe_glue/${task}_r${rank}_seed${seed}_${run_stamp}" \
            --statistics_dir "$project_dir/outputs/statistics/" \
            --time 0 "$@"
    done
done
