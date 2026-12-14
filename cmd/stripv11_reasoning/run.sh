#!/usr/bin/env bash
set -euo pipefail
export STRIP_PRUNING_MODE=stripv11
export SUMMARY_SUBDIR=stripv11/
export SUMMARY_SUITE=stripv11_reasoning
export VERSION="${VERSION:-stripv11_mlp_only}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_reasoning.sh" --reasoning_input_format prompt_response "$@"
