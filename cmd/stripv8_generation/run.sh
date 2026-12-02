#!/usr/bin/env bash
set -euo pipefail
export STRIP_PRUNING_MODE=stripv8
export SUMMARY_SUBDIR=stripv8/
export SUMMARY_SUITE=stripv8_generation
export VERSION="${VERSION:-stripv8_generation}"
if [[ "${STRIP_SCORES_ONLY:-0}" == 1 ]]; then
    diagnostic="$(mktemp)"
    trap 'rm -f -- "$diagnostic"' EXIT
    if bash "$(dirname "${BASH_SOURCE[0]}")/../common/strip_generation.sh" --stripv8_scores_only "$@" 2>&1 |
        while IFS= read -r line; do
            case "$line" in
                *'STRIPV8_SCORE '*) printf '%s\n' "${line#*STRIPV8_SCORE }" ;;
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
