# Shared batch reporting. Source after project_dir/python_bin are initialized.
summary_batch_id="$(date +%Y%m%d_%H%M%S)_$$"
summary_suite="${SUMMARY_SUITE:-$(basename "$(dirname "${BASH_SOURCE[1]}")")}"
summary_report="${SUMMARY_MD:-$project_dir/outputs/${SUMMARY_SUBDIR:-}summaries/${VERSION:-$summary_suite}_${summary_batch_id}.md}"
summary_records="$project_dir/logs/${SUMMARY_SUBDIR:-}summaries/${summary_suite}_${summary_batch_id}.json"
if [[ "${pruning_mode:-}" == stripv* ]]; then
    summary_report="${SUMMARY_MD:-$project_dir/logs/summaries/${result_subdir}/${VERSION:-$summary_suite}_${summary_batch_id}.md}"
    summary_records="$project_dir/logs/summaries/${result_subdir}/${summary_suite}_${summary_batch_id}.json"
fi
run_with_summary() {
    local experiment_python="$1"
    shift
    "$experiment_python" "$project_dir/scripts/experiment_summary.py" \
        --report "$summary_report" --records "$summary_records" --suite "$summary_suite" -- "$experiment_python" "$@"
}
