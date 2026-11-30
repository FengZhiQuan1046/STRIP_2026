#!/usr/bin/env bash
set -euo pipefail
export STRIP_PRUNING_MODE=stripv6
export SUMMARY_SUBDIR=stripv6/
export SUMMARY_SUITE=stripv6_generation
export VERSION="${VERSION:-stripv6_generation}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_generation.sh" "$@"
