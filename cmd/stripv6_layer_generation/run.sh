#!/usr/bin/env bash
set -euo pipefail
export STRIP_PRUNING_MODE=stripv6_layer
export SUMMARY_SUBDIR=stripv6_layer/
export SUMMARY_SUITE=stripv6_layer_generation
export VERSION="${VERSION:-stripv6_layer_generation}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_generation.sh" "$@"
