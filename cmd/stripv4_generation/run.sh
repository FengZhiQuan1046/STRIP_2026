#!/usr/bin/env bash
set -euo pipefail
export SUMMARY_SUITE="${SUMMARY_SUITE:-stripv4_generation}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_generation.sh" "$@"
