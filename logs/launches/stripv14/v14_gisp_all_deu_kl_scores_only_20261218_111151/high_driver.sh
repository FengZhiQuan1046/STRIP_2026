#!/usr/bin/env bash
set -euo pipefail
cd /workspace/P78123011/MediaTek_2026_LoRA
exec /dataspace/P78123011/miniconda3/envs/py31014/bin/python -u cmd/stripv14_reasoning/grouped_qwen3_gpu0.py --run v14_gisp_all_deu_kl_scores_only_20261218_111151 --group high >logs/launches/stripv14/v14_gisp_all_deu_kl_scores_only_20261218_111151/high_driver.log 2>&1
