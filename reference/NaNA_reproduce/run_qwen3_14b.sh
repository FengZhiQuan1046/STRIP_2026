#!/usr/bin/env bash
set -euo pipefail

TASK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON_BIN=${NANA_PYTHON:-/dataspace/P78123011/miniconda3/envs/py31014/bin/python}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-fea1dbad-2a39-2b23-1885-7828cad7c807
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export MPLCONFIGDIR=/tmp/nana_matplotlib

RUN_ID=${NANA_RUN_ID:-qwen3_14b_bf16_$(date +%Y%m%d_%H%M%S)}
OUTPUT_DIR="$TASK_ROOT/results/Qwen--Qwen3-14B/$RUN_ID"
mkdir -p "$OUTPUT_DIR"
ln -sfn "Qwen--Qwen3-14B/$RUN_ID" "$TASK_ROOT/results/latest"
exec > >(tee -a "$OUTPUT_DIR/console.log") 2>&1
trap 'status=$?; if (( status != 0 )); then printf "FAILED with exit code %s\n" "$status"; fi' EXIT

printf 'NaNA Qwen3-14B on physical GPU0\nOutput %s\n' "$OUTPUT_DIR"
"$PYTHON_BIN" -u -m unittest discover -s "$TASK_ROOT" -p test_reproduction.py -v
"$PYTHON_BIN" -u - "$OUTPUT_DIR" <<'PY'
import json
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

output = Path(sys.argv[1])
snapshot = snapshot_download(
    "Qwen/Qwen3-14B", revision="40c069824f4251a91eefaf281ebe4c544efd3e18",
    cache_dir="/workspace/P78123011/cache",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"], max_workers=4,
)
index = json.loads((Path(snapshot) / "model.safetensors.index.json").read_text())
for name in set(index["weight_map"].values()):
    path = Path(snapshot) / name
    if not path.is_file():
        raise FileNotFoundError(path)
(output / "model_snapshot.txt").write_text(snapshot + "\n")
print("Model snapshot ready", snapshot, flush=True)
PY
"$PYTHON_BIN" -u "$TASK_ROOT/reproduce.py" \
    --revision 40c069824f4251a91eefaf281ebe4c544efd3e18 \
    --output "$OUTPUT_DIR" "$@"
