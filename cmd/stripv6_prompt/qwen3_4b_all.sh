#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export GPU_ID=1
export CUDA_VISIBLE_DEVICES=1
export TOKENIZERS_PARALLELISM=false
unset TASKS VERSION
status_file="${STRIPV6_PROMPT_STATUS_FILE:-outputs/stripv6_prompt/qwen3_4b_batch_status.txt}"
record() { printf '%s %s\n' "$(TZ=Asia/Taipei date -Iseconds)" "$*" | tee -a "$status_file"; }
record 'BATCH START: Qwen3-4B, physical GPU1, soft prompt tuning, native v6 pruning'
record 'REASONING START: arcc arce boolq hellaswag obqa piqa siqa winogrande'
reasoning_code=0
bash cmd/stripv6_prompt_reasoning/qwen3_4b.sh || reasoning_code=$?
record "REASONING EXIT: $reasoning_code"
record 'NLG START: natural_question gsm8k mbpp'
generation_code=0
bash cmd/stripv6_prompt_generation/qwen3_4b.sh || generation_code=$?
record "NLG EXIT: $generation_code"
if [[ "$reasoning_code" == 0 && "$generation_code" == 0 ]]; then
    record 'BATCH COMPLETE'
else
    record 'BATCH FAILED: inspect the launch log and per-dataset logs'
    exit 1
fi
