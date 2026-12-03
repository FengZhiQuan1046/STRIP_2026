#!/usr/bin/env bash
set -euo pipefail
export STRIP_PRUNING_MODE=stripv10
export SUMMARY_SUBDIR=stripv10/
export SUMMARY_SUITE=stripv10_generation
export VERSION="${VERSION:-stripv10_generation}"
if [[ "${STRIP_SCORES_ONLY:-0}" == 1 ]]; then
    diagnostic="$(mktemp)"
    trap 'rm -f -- "$diagnostic"' EXIT
    if bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_generation.sh" --stripv10_scores_only "$@" 2>&1 |
        while IFS= read -r line; do
            case "$line" in
                *'STRIPV10_SCORE '*) printf '%s\n' "${line#*STRIPV10_SCORE }" ;;
                *) printf '%s\n' "$line" >> "$diagnostic" ;;
            esac
        done; then
        exit 0
    else
        rc=$?
        tail -n 25 "$diagnostic" >&2
        exit "$rc"
    fi
fi
exec bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_generation.sh" "$@"
