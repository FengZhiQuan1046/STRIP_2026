#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python_bin=/dataspace/P78123011/miniconda3/envs/py31014/bin/python
"$python_bin" -m unittest discover -s tests -p test_stripv6_prompt.py > outputs/stripv6_prompt/stability_v2/unit_tests.log 2>&1
"$python_bin" -u scripts/smoke_stripv6_prompt.py > outputs/stripv6_prompt/stability_v2/integration_tests.log 2>&1

printf "VALIDATION COMPLETE\n" > outputs/stripv6_prompt/stability_v2/validation_complete.txt
