#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$project_dir"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-1}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mediatek_lora_deu_mpl
mkdir -p "$MPLCONFIGDIR"
python_bin="${PYTHON_BIN:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}"
run_id="arcc_r32_seed25252_$(date +%Y%m%d_%H%M%S)"
run_dir="$project_dir/analysis/lora_deu/outputs/$run_id"
log_dir="$project_dir/logs/analysis/lora_deu/$run_id"
mkdir -p "$run_dir" "$log_dir"
export EXPERIMENT_RUN_DIR="$run_dir"
"$python_bin" - <<'PY'
from pathlib import Path
import os
from datasets import Dataset
root=Path('/dataspace/P78123011/cache/ibragim-bad___arc_challenge/default')
output=Path(os.environ['EXPERIMENT_RUN_DIR'])/'data';output.mkdir()
for split in ('train','test'):
    files=list(root.glob(f'*/*/arc_challenge-{split}.arrow'))
    if len(files)!=1: raise ValueError((split,files))
    Dataset.from_file(str(files[0])).to_json(str(output/f'{split}.jsonl'))
PY
"$python_bin" -c '
import os, sys
from pathlib import Path
from run_reasoning import main
from analysis.lora_deu.project import project_state

def analyze(model, args):
    state = {name: weight.detach().cpu() for name, weight in model.named_parameters()
             if ".lora_A." in name or ".lora_B." in name}
    project_state(vars(args), state, Path(os.environ["EXPERIMENT_RUN_DIR"]) / "projection")

main(sys.argv[1:], after_training=analyze)
'  \
    --model_name_or_path "${MODEL_NAME_OR_PATH:-meta-llama/Meta-Llama-3-8B}" \
    --mode lora --version analysis_deu --task_name arcc --torch_dtype bfloat16 \
    --target_modules q_proj k_proj v_proj o_proj up_proj down_proj \
    --lora_rank 32 --lora_alpha 64 --seed 25252 \
    --train_file "$run_dir/data/train.jsonl" --validation_file "$run_dir/data/test.jsonl" \
    --per_device_train_batch_size 8 --per_device_eval_batch_size 8 \
    --num_train_epochs 14 --num_warmup_steps 200 --eval_steps 100 \
    --learning_rate 0.8e-4 --weight_decay 0.1 --max_length 200 --time 0 --skip_plot \
    --cache_dir /dataspace/P78123011/cache --log_dir "$log_dir" \
    --output_dir "$run_dir/results" --statistics_dir "$run_dir/statistics" \
    > "$log_dir/console.log" 2>&1
printf 'Completed. Results: %s\n' "$run_dir"
