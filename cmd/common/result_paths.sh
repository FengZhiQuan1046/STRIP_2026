#!/usr/bin/env bash
# All STRIP versions: version/model/dataset logs and version/model outputs.
result_subdir="$pruning_mode"
if [[ "$pruning_mode" == stripv* || "$pruning_mode" == lora ]]; then
    result_model="${MODEL_NAME_OR_PATH:-meta-llama/Meta-Llama-3-8B}"
    result_args=("$@")
    for ((result_i=0; result_i<${#result_args[@]}; result_i++)); do
        case "${result_args[$result_i]}" in
            --model_name_or_path)
                result_model="${result_args[$((result_i+1))]:?missing model path}"
                ;;
            --model_name_or_path=*) result_model="${result_args[$result_i]#*=}" ;;
        esac
    done
    result_model="${result_model%/}"
    if [[ "$pruning_mode" == stripv* || "$result_model" == /* || "$result_model" == ./* || "$result_model" == ../* ]]; then
        result_model="${result_model##*/}"
    fi
    result_model="${result_model//\//--}"
    result_model="${result_model//[^a-zA-Z0-9._-]/_}"
    [[ -n "$result_model" && "$result_model" != . && "$result_model" != .. ]]
    result_subdir="$pruning_mode/$result_model"
fi
