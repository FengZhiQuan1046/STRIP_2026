#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
pruning_mode="${STRIP_PRUNING_MODE:-stripv4}"
source cmd/common/result_paths.sh
export CUDA_VISIBLE_DEVICES="${GPU_ID:-1}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/tmp/mediatek-stripv4-datasets-$UID}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mediatek-stripv4-mpl-$UID}"
python_bin="${PYTHON_BIN:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}"
declare -A lr
declare -A max_length
declare -A batch_size
declare -A warmup_steps
declare -A eval_steps
declare -A epochs

lr=(["arcc"]=0.8e-4 ["arce"]=0.8e-4 ["boolq"]=0.8e-4 ["hellaswag"]=0.8e-4 ["obqa"]=1e-4 ["piqa"]=0.8e-4 ["siqa"]=0.9e-4 ["winogrande"]=0.8e-4)
max_length=(["arcc"]=200 ["arce"]=200 ["boolq"]=900 ["hellaswag"]=360 ["obqa"]=128 ["piqa"]=240 ["siqa"]=128 ["winogrande"]=240)
batch_size=(["arcc"]=8 ["arce"]=8 ["boolq"]=8 ["hellaswag"]=4 ["obqa"]=8 ["piqa"]=4 ["siqa"]=8 ["winogrande"]=8)
warmup_steps=(["arcc"]=200 ["arce"]=200 ["boolq"]=800 ["hellaswag"]=2000 ["obqa"]=500 ["piqa"]=400 ["siqa"]=500 ["winogrande"]=500)
eval_steps=(["arcc"]=100 ["arce"]=100 ["boolq"]=100 ["hellaswag"]=2000 ["obqa"]=300 ["piqa"]=1000 ["siqa"]=1000 ["winogrande"]=500)
epochs=(["arcc"]=14 ["arce"]=5 ["boolq"]=4 ["hellaswag"]=3 ["obqa"]=12 ["piqa"]=5 ["siqa"]=3 ["winogrande"]=3)

read -r -a tasks <<< "${TASKS:-arcc arce boolq hellaswag obqa piqa siqa winogrande}"
run_id="${VERSION:-stripv4_lora_rotation}_$(date +%Y%m%d_%H%M%S)_$$"
cache="${STRIPV5_CACHE:-${STRIPV4_CACHE:-/dataspace/P78123011/cache}}"
if [[ -n "${STRIP_RAW_DATA_DIR:-}" ]]; then
    data_dir="$STRIP_RAW_DATA_DIR"
    for task in "${tasks[@]}"; do
        test -s "$data_dir/$task-train.jsonl"
        test -s "$data_dir/$task-eval.jsonl"
    done
else
data_dir="$(mktemp -d)"
trap 'rm -r -- "$data_dir"' EXIT
"$python_bin" - "$cache" "$data_dir" "${tasks[@]}" <<'PY'
from pathlib import Path
import sys
from datasets import Dataset
from run_reasoning import task_to_info

cache, directory = map(Path, sys.argv[1:3])
for task in sys.argv[3:]:
    repository, subset, train, evaluation, _ = task_to_info[task]
    org, name = repository.split('/')
    folder = cache / f'{org}___{name.lower()}' / (subset or 'default')
    for split, filename in ((train, 'train'), (evaluation, 'eval')):
        matches = list(folder.glob(f'*/*/*-{split}.arrow'))
        if len(matches) != 1:
            raise ValueError(f'Expected one cached Arrow split for {task}/{split}: {matches}')
        dataset = Dataset.from_file(str(matches[0]))
        print(f'{task}/{split}: {repository} ({len(dataset)} rows)', flush=True)
        dataset.to_json(str(directory / f'{task}-{filename}.jsonl'))
PY
fi
project_dir="$PWD"
export SUMMARY_SUBDIR="$result_subdir/"
source cmd/common/summary.sh
run_task=run_with_summary
if [[ "${STRIP_SCORES_ONLY:-0}" == 1 ]]; then
    run_task=command
fi
adaptation_dir=r32
for task in "${tasks[@]}"; do
    out="$PWD/outputs/$result_subdir/backbone/$task/$adaptation_dir/seed_25252/$run_id"
    logs="$PWD/logs/$result_subdir/$task/$run_id"
    printf 'Dataset %s\nLogs %s\nOutputs %s\n' "$task" "$logs" "$out"
    PYTHONUNBUFFERED=1 "$run_task" "$python_bin" run_reasoning.py --mode "$pruning_mode" --task_name "$task" \
        --model_name_or_path "${MODEL_NAME_OR_PATH:-meta-llama/Meta-Llama-3-8B}" \
        --train_file "$data_dir/$task-train.jsonl" --validation_file "$data_dir/$task-eval.jsonl" \
        --lora_rank 32 --lora_alpha 64 --seed 25252 --max_length "${max_length[$task]}" \
        --per_device_train_batch_size "${batch_size[$task]}" --per_device_eval_batch_size "${batch_size[$task]}" \
        --eval_steps "${eval_steps[$task]}" --num_train_epochs "${epochs[$task]}" --num_warmup_steps "${warmup_steps[$task]}" \
        --learning_rate "${lr[$task]}" --weight_decay 0.1 --torch_dtype bfloat16 \
        --cache_dir "$cache" --log_dir "$logs" --output_dir "$out" \
        --statistics_dir "$out" --version "${VERSION:-stripv4_lora_rotation}" --skip_plot "$@"
done
