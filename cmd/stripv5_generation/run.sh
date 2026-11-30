#!/usr/bin/env bash
set -euo pipefail
export STRIP_PRUNING_MODE=stripv5
export SUMMARY_SUBDIR=stripv5/
export SUMMARY_SUITE=stripv5_generation
export VERSION="${VERSION:-stripv5_generation}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_generation.sh" "$@"
