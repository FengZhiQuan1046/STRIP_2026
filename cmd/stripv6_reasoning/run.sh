#!/usr/bin/env bash
set -euo pipefail
export STRIP_PRUNING_MODE=stripv6
export SUMMARY_SUBDIR=stripv6/
export SUMMARY_SUITE=stripv6_reasoning
export VERSION="${VERSION:-stripv6_reasoning}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_reasoning.sh" "$@"
