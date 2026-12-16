#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
export TZ=Asia/Taipei
export V12_RUN="${V12_RUN:?}"
mkdir -p logs/launches/stripv12
exec > >(tee -a "logs/launches/stripv12/${V12_RUN}_after4b.log") 2>&1
echo "$(date -Iseconds) Waiting for all three Qwen3-4B jobs"
while kill -0 1668001 2>/dev/null || kill -0 1668010 2>/dev/null || kill -0 1668020 2>/dev/null; do sleep 30; done
for model in Qwen3-8B Qwen3-14B; do
    for mode in stripv12_activation stripv12_semantic stripv12_sensitivity; do
        echo "$(date -Iseconds) START $model $mode"
        MODEL_NAME="$model" EVAL_BATCH=1 bash cmd/stripv12_reasoning/progressive_model_gpu0.sh "$mode"
        code=$?
        echo "$(date -Iseconds) END $model $mode exit=$code"
    done
done
echo "$(date -Iseconds) Queue finished"
