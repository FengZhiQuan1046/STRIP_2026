#!/usr/bin/env bash
set -euo pipefail
export STRIP_PRUNING_MODE=stripv5
export SUMMARY_SUBDIR=stripv5/
export SUMMARY_SUITE=stripv5_reasoning
export VERSION="${VERSION:-stripv5_reasoning}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_reasoning.sh" "$@"
