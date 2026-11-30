#!/usr/bin/env bash
set -euo pipefail
export STRIP_PRUNING_MODE=stripv7
export SUMMARY_SUBDIR=stripv7/
export SUMMARY_SUITE=stripv7_reasoning
export VERSION="${VERSION:-stripv7_reasoning}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_reasoning.sh" "$@"
