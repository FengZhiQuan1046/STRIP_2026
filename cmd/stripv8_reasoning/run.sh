#!/usr/bin/env bash
set -euo pipefail
export STRIP_PRUNING_MODE=stripv8
export SUMMARY_SUBDIR=stripv8/
export SUMMARY_SUITE=stripv8_reasoning
export VERSION="${VERSION:-stripv8_reasoning}"
if [[ "${STRIP_SCORES_ONLY:-0}" == 1 ]]; then
    diagnostic="$(mktemp)"
    trap 'rm -f -- "$diagnostic"' EXIT
    if bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_reasoning.sh" --stripv8_scores_only "$@" 2>&1 |
        awk -v diagnostic="$diagnostic" '
            match($0, /STRIPV8_SCORE /) {print substr($0, RSTART + RLENGTH); fflush(); next}
            {print >> diagnostic}
        '; then
        exit 0
    else
        rc=$?
        tail -n 25 "$diagnostic" >&2
        exit "$rc"
    fi
fi
exec bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_reasoning.sh" "$@"
