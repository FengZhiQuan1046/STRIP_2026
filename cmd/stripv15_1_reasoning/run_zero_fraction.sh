#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec bash cmd/stripv15_1_reasoning/run_zero.sh --match-parameter-fraction "$@"
