#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(nvidia-smi --id=1 --query-gpu=uuid --format=csv,noheader)
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
python_bin=${NANA_PYTHON:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}
out=preliminary/results/20261207_222202_multidimensional_deu_v1/semantic_comparison
mkdir -p "$out"
exec >> "$out/console.log" 2>&1
trap 'code=$?; if ((code)); then printf "%s\n" "$code" > "$out/run_failed"; "$python_bin" preliminary/compare_multidimensional_semantics.py --report || true; fi' EXIT
"$python_bin" preliminary/compare_multidimensional_semantics.py --report
for model in Qwen3-4B Qwen3-8B Qwen3-14B; do
    "$python_bin" -u preliminary/compare_multidimensional_semantics.py --model "$model"
    "$python_bin" preliminary/compare_multidimensional_semantics.py --report
done
"$python_bin" preliminary/compare_multidimensional_semantics.py --report
touch "$out/report_complete"
