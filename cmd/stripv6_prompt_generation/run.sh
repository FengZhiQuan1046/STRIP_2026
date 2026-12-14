#!/usr/bin/env bash
set -euo pipefail
export STRIP_PRUNING_MODE=stripv6_prompt
export SUMMARY_SUBDIR=stripv6_prompt/
export SUMMARY_SUITE=stripv6_prompt_generation
export VERSION="${VERSION:-stripv6_prompt_generation}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_generation.sh" --learning_rate "${PROMPT_LEARNING_RATE:-0.001}" --weight_decay 0 "$@"
