#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(nvidia-smi --id=1 --query-gpu=uuid --format=csv,noheader)
python_bin=${NANA_PYTHON:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}
out=preliminary/results/20261207_201758_graph_interpretability
mkdir -p "$out"
exec >> "$out/console.log" 2>&1
trap 'code=$?; if ((code)); then printf "%s\n" "$code" > "$out/run_failed"; "$python_bin" preliminary/report_graph_interpretability.py "$out" || true; fi' EXIT
"$python_bin" preliminary/report_graph_interpretability.py "$out"
for model in Qwen3-4B Qwen3-8B Qwen3-14B; do
    if [[ ! -f "$out/$model/status.json" ]]; then
        "$python_bin" -u preliminary/validate_graph_interpretability.py --model "$model" --out "$out"
    fi
    "$python_bin" preliminary/report_graph_interpretability.py "$out"
done
"$python_bin" -u preliminary/validate_graph_interpretability.py --judge-only --out "$out"
"$python_bin" preliminary/report_graph_interpretability.py "$out"
touch "$out/report_complete"
