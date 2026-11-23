#!/usr/bin/env bash
set -euo pipefail

declare -A lr max_length batch_size warmup_steps epochs eval_steps
lr=([arcc]=0.8e-4 [arce]=0.8e-4 [boolq]=1e-4 [hellaswag]=0.6e-4 [obqa]=1e-4 [piqa]=0.8e-4 [siqa]=0.9e-4 [winogrande]=0.8e-4)
max_length=([arcc]=200 [arce]=200 [boolq]=900 [hellaswag]=360 [obqa]=128 [piqa]=240 [siqa]=128 [winogrande]=240)
batch_size=([arcc]=8 [arce]=8 [boolq]=8 [hellaswag]=4 [obqa]=8 [piqa]=4 [siqa]=8 [winogrande]=8)
warmup_steps=([arcc]=200 [arce]=200 [boolq]=400 [hellaswag]=1000 [obqa]=500 [piqa]=400 [siqa]=500 [winogrande]=500)
eval_steps=([arcc]=100 [arce]=100 [boolq]=100 [hellaswag]=2000 [obqa]=300 [piqa]=1000 [siqa]=1000 [winogrande]=500)
epochs=([arcc]=14 [arce]=5 [boolq]=4 [hellaswag]=3 [obqa]=12 [piqa]=5 [siqa]=3 [winogrande]=3)

project_dir="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
env_dir="${ENV_DIR:-/dataspace/P78123011}"
python_bin="${PYTHON_BIN:-$env_dir/miniconda3/envs/py31014/bin/python}"
if [[ ! -x "$python_bin" ]]; then python_bin=python; fi
export HF_ENABLE_PARALLEL_LOADING=true
read -r -a tasks <<< "${TASKS:-arcc arce boolq obqa piqa siqa winogrande hellaswag}"
read -r -a seeds <<< "${SEEDS:-25252}"
read -r -a ranks <<< "${RANKS:-16}"
stage="${STAGE:-kv_cache}"
data_root="${DATA_ROOT:-$project_dir/data/stripv3}"
source "$project_dir/cmd/common/summary.sh"

for seed in "${seeds[@]}"; do
    for rank in "${ranks[@]}"; do
        for task in "${tasks[@]}"; do
            if [[ -z "${lr[$task]+present}" ]]; then echo "Unknown task: $task" >&2; exit 1; fi
            for split in train eval; do
                if [[ ! -f "$data_root/$task/$split.jsonl" ]]; then echo "Missing $data_root/$task/$split.jsonl" >&2; exit 1; fi
            done
            run_id="${VERSION:-stripv3}_$(date +%Y%m%d_%H%M%S)"
            CUDA_VISIBLE_DEVICES="${GPU_ID:-1}" run_with_summary "$python_bin" "$project_dir/run_reasoning.py" \
                --mode stripv3 --stripv3_stage "$stage" --torch_dtype bfloat16 \
                --model_name_or_path "${MODEL_NAME_OR_PATH:-meta-llama/Llama-3.2-1B}" \
                --task_name "$task" --seed "$seed" --stripv3_scale_rank "$rank" \
                --train_file "$data_root/$task/train.jsonl" --validation_file "$data_root/$task/eval.jsonl" \
                --max_length "${max_length[$task]}" --max_target_length 32 --max_new_tokens 8 \
                --per_device_train_batch_size "${batch_size[$task]}" \
                --eval_steps "${eval_steps[$task]}" --num_train_epochs "${epochs[$task]}" --num_warmup_steps "${warmup_steps[$task]}" \
                --learning_rate "${lr[$task]}" --weight_decay 0 \
                --stripv3_recovery_steps 20 --stripv3_rounds 8 \
                --cache_dir "$env_dir/cache" --log_dir "$project_dir/logs/stripv3/$stage/$task/$run_id" \
                --output_dir "$project_dir/outputs/stripv3/$stage/$task/r${rank}/seed_${seed}/$run_id" \
                --statistics_dir "$project_dir/outputs/statistics/stripv3" "$@"
        done
    done
done
