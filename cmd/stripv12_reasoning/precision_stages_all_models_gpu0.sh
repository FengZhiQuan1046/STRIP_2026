#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
export TZ=Asia/Taipei
export V12_RUN="${V12_RUN:-v12-v5_global_thirds_$(date +%Y%m%d_%H%M%S)}"
modes=(stripv12_activation stripv12_semantic stripv12_sensitivity)
pids=()
status=0
printf '%s START whole-model precision stages; run=%s\n' "$(date -Iseconds)" "$V12_RUN"
# Three 4B variants retain the previous GPU0 parallel execution policy.
for mode in "${modes[@]}"; do
    root="logs/launches/stripv12/Qwen3-4B/$mode/$V12_RUN"
    mkdir -p "$root"
    bash cmd/stripv12_reasoning/qwen3_4b_gpu0.sh "$mode" > "$root/driver.log" 2>&1 &
    pids+=("$!")
    printf '%s START Qwen3-4B %s pid=%s\n' "$(date -Iseconds)" "$mode" "${pids[-1]}"
done
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        printf '%s COMPLETE Qwen3-4B %s\n' "$(date -Iseconds)" "${modes[$i]}"
    else
        code=$?;status=1
        printf '%s FAILED Qwen3-4B %s exit=%s\n' "$(date -Iseconds)" "${modes[$i]}" "$code"
    fi
done
for model in Qwen3-8B Qwen3-14B; do
    for mode in "${modes[@]}"; do
        root="logs/launches/stripv12/$model/$mode/$V12_RUN"
        mkdir -p "$root"
        printf '%s START %s %s\n' "$(date -Iseconds)" "$model" "$mode"
        if MODEL_NAME="$model" EVAL_BATCH=1 bash cmd/stripv12_reasoning/progressive_model_gpu0.sh "$mode" > "$root/driver.log" 2>&1; then
            printf '%s COMPLETE %s %s\n' "$(date -Iseconds)" "$model" "$mode"
        else
            code=$?;status=1
            printf '%s FAILED %s %s exit=%s\n' "$(date -Iseconds)" "$model" "$mode" "$code"
        fi
    done
done
printf '%s FINISHED precision-stage batch, exit=%s\n' "$(date -Iseconds)" "$status"
exit "$status"
