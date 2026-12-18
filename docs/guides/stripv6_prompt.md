# STRIPv6 Prompt

`stripv6_prompt` uses soft prompt tuning instead of LoRA and runs the original v6 pruning procedure. The original dataset files, input format, train/guide/search/verification split, model checkpoints, classification setup and pruning rule are retained. There is no additional validation split or checkpoint selection. Pruning uses the final trained prompt.

Defaults: 32 virtual tokens, prompt learning rate 0.001, classifier head learning rate 0.0001, weight decay 0, gradient norm limit 1.0. Trainable adaptation parameters and optimizer states use FP32; the frozen transformer uses BF16. Gradient checkpointing and per-device batch size control memory. The original reasoning classifier head remains trainable; there are no LoRA parameters.

## Outputs

The directory layout matches STRIPv6:

```text
outputs/stripv6_prompt/
  backbone/
    arcc/r32/seed_25252/<run>/
    arce/r32/seed_25252/<run>/
    boolq/r32/seed_25252/<run>/
    hellaswag/r32/seed_25252/<run>/
    obqa/r32/seed_25252/<run>/
    piqa/r32/seed_25252/<run>/
    siqa/r32/seed_25252/<run>/
    winogrande/r32/seed_25252/<run>/
  generation/<dataset>/r32/seed_25252/<run>/
  summaries/
```

`r32` is retained for directory compatibility; this mode has 32 prompt tokens and zero LoRA parameters. Run names identify the model. Requested 13B follows the prior checkpoint mapping to actual **Qwen3-14B**.

Each task preserves complete test/labeled-validation evaluation scores, all pruning trials, final predictions, CSV/JSON, an English report, and the two figures `cumulative_pruning_accuracy.png` and `pruning_projection_mix.png`. Each accuracy-curve point evaluates the complete supplied labeled split. Both plots explain the axes and legend below the plot. NLG metrics are unchanged: NQ normalized answer exact match, GSM8K numeric answer exact match, MBPP Python AST exact match.

No prompt, model or optimizer checkpoints are saved. Only run settings, result data, figures and reports are written.

## Launch

The three-model batch runner is `cmd/stripv6_prompt/run_three_models_gpu1.py`. It runs on physical GPU1, first ARC-Easy for each model, then the remaining reasoning and NLG tasks. Logs and live batch status are under `logs/stripv6_prompt/launches/`; the batch report is under `outputs/stripv6_prompt/summaries/`.

Individual launchers are `cmd/stripv6_prompt_reasoning/qwen3_4b.sh` and `cmd/stripv6_prompt_generation/qwen3_4b.sh`; `MODEL_NAME_OR_PATH` can select the model. Set `PROMPT_LEARNING_RATE` or pass CLI hyperparameters to change tuning settings.
