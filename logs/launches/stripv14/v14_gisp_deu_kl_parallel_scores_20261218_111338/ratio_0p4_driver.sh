#!/usr/bin/env bash
set -euo pipefail
cd /workspace/P78123011/MediaTek_2026_LoRA
exec /dataspace/P78123011/miniconda3/envs/py31014/bin/python -u cmd/stripv14_reasoning/grouped_qwen3_gpu0.py --run v14_gisp_deu_kl_parallel_scores_20261218_111338 --group ratio_0p4 >logs/launches/stripv14/v14_gisp_deu_kl_parallel_scores_20261218_111338/ratio_0p4_driver.log 2>&1
