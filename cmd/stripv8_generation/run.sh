#!/usr/bin/env bash
set -euo pipefail
export STRIP_PRUNING_MODE=stripv8
export SUMMARY_SUBDIR=stripv8/
export SUMMARY_SUITE=stripv8_generation
export VERSION="${VERSION:-stripv8_generation}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_generation.sh" "$@"
