# Shared batch reporting. Source after project_dir/python_bin are initialized.
summary_batch_id="$(date +%Y%m%d_%H%M%S)_$$"
summary_suite="$(basename "$(dirname "${BASH_SOURCE[1]}")")"
summary_report="${SUMMARY_MD:-$project_dir/outputs/summaries/${VERSION:-$summary_suite}_${summary_batch_id}.md}"
summary_records="$project_dir/logs/summaries/${summary_suite}_${summary_batch_id}.json"
run_with_summary() {
    local experiment_python="$1"
    shift
    "$experiment_python" "$project_dir/scripts/experiment_summary.py" \
        --report "$summary_report" --records "$summary_records" --suite "$summary_suite" -- "$experiment_python" "$@"
}
