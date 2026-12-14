#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(nvidia-smi --id=1 --query-gpu=uuid --format=csv,noheader)
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
python_bin=${NANA_PYTHON:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}
out=preliminary/results/20261208_001139_deu_dependency_mechanisms_v1
mkdir -p "$out"
exec >> "$out/console.log" 2>&1
trap 'code=$?; if ((code)); then printf "%s\n" "$code" > "$out/run_failed"; "$python_bin" preliminary/validate_dependency_mechanisms.py --report || true; fi' EXIT
"$python_bin" preliminary/validate_dependency_mechanisms.py --self-test
"$python_bin" preliminary/validate_dependency_mechanisms.py --report
for model in Qwen3-4B Qwen3-8B Qwen3-14B; do
    case "$model" in Qwen3-4B) required_mb=15000;; Qwen3-8B) required_mb=25000;; Qwen3-14B) required_mb=40000;; esac
    while true; do
        free_mb=$(nvidia-smi --id=1 --query-gpu=memory.free --format=csv,noheader,nounits)
        if (( free_mb >= required_mb )); then break; fi
        printf 'Waiting for GPU1 memory: %s MiB available; %s MiB required for %s\n' "$free_mb" "$required_mb" "$model"
        sleep 30
    done
    "$python_bin" -u preliminary/validate_dependency_mechanisms.py --model "$model"
    "$python_bin" preliminary/validate_dependency_mechanisms.py --report
done
"$python_bin" preliminary/validate_dependency_mechanisms.py --report
touch "$out/report_complete"
