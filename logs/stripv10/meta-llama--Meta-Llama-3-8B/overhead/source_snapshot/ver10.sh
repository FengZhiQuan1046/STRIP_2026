#!/usr/bin/env bash
# GEPQ ver8-INT8+ (M2--M8, no pruning or recovery).
# BF16 LoRA fit -> fold -> calibrated INT8 Gate/Up/Down -> INT8 Q/K/V/O + embeddings.
# Usage: GPU_ID=1 TASKS=arcc bash ver10.sh
#        GPU_ID=1 TASKS=mbpp bash ver10.sh generation
# Remaining arguments are forwarded to run_reasoning.py / run_generation.py.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
suite=reasoning
if [[ "${1:-}" == reasoning || "${1:-}" == generation ]]; then
    suite="$1"
    shift
fi
export STRIP_SCORES_ONLY="${STRIP_SCORES_ONLY:-1}"
exec bash "$root/cmd/stripv10_${suite}/run.sh" "$@"
