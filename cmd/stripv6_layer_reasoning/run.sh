#!/usr/bin/env bash
set -euo pipefail
export STRIP_PRUNING_MODE=stripv6_layer
export SUMMARY_SUBDIR=stripv6_layer/
export SUMMARY_SUITE=stripv6_layer_reasoning
export VERSION="${VERSION:-stripv6_layer_reasoning}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_reasoning.sh" "$@"
