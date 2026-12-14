#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
python_bin=${NANA_PYTHON:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}
scope=${NANA_PROJECTION_SCOPE:-all}
case "$scope" in
    all) default_out=preliminary/results/20261207_013906_reasoning_deu_circuits ;;
    up-down) default_out=preliminary/results/20261207_033628_reasoning_deu_circuits_up_down ;;
    *) printf 'Unknown projection scope: %s\n' "$scope" >&2; exit 2 ;;
esac
out=${NANA_CIRCUIT_OUT:-$default_out}
mkdir -p "$out"
export PYTHONPATH="$repo" TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(nvidia-smi --id=1 --query-gpu=uuid --format=csv,noheader)
exec >> "$out/console.log" 2>&1
"$python_bin" - "$out" "$scope" <<'PY'
import json
from pathlib import Path
import sys

root, scope = Path(sys.argv[1]), sys.argv[2]
manifest = root / 'projection_scope.txt'
if manifest.exists() and manifest.read_text().strip() != scope:
    raise SystemExit(f'Output directory already uses a different projection scope: {root}')
for path in root.glob('Qwen3-*/inventory.json'):
    sites = {row['module'] for row in json.loads(path.read_text())}
    prior = 'up-down' if sites == {'up_proj', 'down_proj'} else 'all'
    if prior != scope:
        raise SystemExit(f'Output directory already contains {prior} results: {root}')
manifest.write_text(scope + '\n')
PY
rm -f "$out/run_failed" "$out/report_complete"
trap 'code=$?; if ((code)); then printf "%s\n" "$code" > "$out/run_failed"; "$python_bin" preliminary/report_deu_circuits.py "$out" || true; fi' EXIT
printf 'Running %s reasoning DEU circuits on physical GPU 1 (%s)\n' "$scope" "$CUDA_VISIBLE_DEVICES"
"$python_bin" preliminary/report_deu_circuits.py "$out"
for model in Qwen3-4B Qwen3-8B Qwen3-14B; do
    if [[ ! -f "$out/$model/status.json" ]]; then
        "$python_bin" -u preliminary/deu_circuits.py --model "$model" --out "$out" --projection-scope "$scope" "$@"
        "$python_bin" preliminary/report_deu_circuits.py "$out"
    fi
done
touch "$out/complete"
"$python_bin" -u preliminary/deu_circuit_semantics.py "$out"
touch "$out/semantic_complete"
"$python_bin" -u preliminary/report_deu_circuits.py "$out"
touch "$out/report_complete"
