#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(nvidia-smi --id=1 --query-gpu=uuid --format=csv,noheader)
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_DATASETS_CACHE=/workspace/P78123011/cache/stripv6_datasets
export MPLCONFIGDIR=/tmp/stripv6-qwen3-4b-mpl
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TQDM_MININTERVAL=30
python_bin=${NANA_PYTHON:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}
out=preliminary/results/stripv6_qwen3_4b_full_test_v1
mkdir -p "$out"
exec >> "$out/console.log" 2>&1
"$python_bin" -u preliminary/run_stripv6_qwen3_full_test.py --prepare
if [[ ! -f "$out/preflight.json" ]]; then
    "$python_bin" -u preliminary/run_stripv6_qwen3_full_test.py --preflight
fi
for task in arcc arce boolq hellaswag obqa piqa siqa winogrande; do
    mkdir -p "$out/$task"
    if "$python_bin" -u preliminary/run_stripv6_qwen3_full_test.py --task "$task" >> "$out/$task/console.log" 2>&1; then
        printf '%s completed\n' "$task"
    else
        printf '%s failed; see task console and traceback\n' "$task"
    fi
    "$python_bin" preliminary/run_stripv6_qwen3_full_test.py --report
done
"$python_bin" - <<'PY'
import json
from pathlib import Path
r=Path('preliminary/results/stripv6_qwen3_4b_full_test_v1')
tasks=['arcc','arce','boolq','hellaswag','obqa','piqa','siqa','winogrande']
states={t:json.loads((r/t/'status.json').read_text())['state'] for t in tasks}
(r/'status.json').write_text(json.dumps({'state':'complete' if all(v=='complete' for v in states.values()) else 'finished_with_failures','tasks':states},indent=2)+'\n')
PY
