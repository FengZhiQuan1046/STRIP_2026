#!/usr/bin/env bash
set -euo pipefail
export STRIP_PRUNING_MODE=stripv6_prompt
export SUMMARY_SUBDIR=stripv6_prompt/
export SUMMARY_SUITE=stripv6_prompt_reasoning
export VERSION="${VERSION:-stripv6_prompt_reasoning}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_reasoning.sh" --learning_rate "${PROMPT_LEARNING_RATE:-0.001}" --weight_decay 0 "$@"
