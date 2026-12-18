# STRIPv6 Layer

`stripv6_layer` changes the pruning schedule of the original `stripv6`:

```text
layer 0: Q → K → V → O → Up → Down
layer 1: Q → K → V → O → Up → Down
...
last layer: Q → K → V → O → Up → Down
```

Each round processes **one matrix**. Q, K and V are processed separately. Layer indices are sorted numerically. Matrices are not selected by global energy ranking, and there are no 16-matrix cohorts. Earlier committed pruning remains active when processing the next matrix. Guide activations are recollected for the next matrix under the current pruned model.

The original model, dataset inputs, training/guide/search/verification splits, rank-32 LoRA adaptation and direction energy calculation are retained. Each matrix searches the same 95%, 90%, …, 5% retained-rank candidates using the v6 selection rule. Gate projections are not pruned. No prompt, model, adapter or optimizer checkpoint is saved. This variant derives from `stripv6`; `stripv6_prompt` remains a separate mode.

Both `run_reasoning.py --mode stripv6_layer` and `run_generation.py --mode stripv6_layer` are supported. Existing `--stripv6_*` arguments configure guide/search/verification sizes and bases.

Outputs use the same dataset directory layout:

```text
outputs/stripv6_layer/backbone/<task>/r32/seed_25252/<run>/
outputs/stripv6_layer/generation/<task>/r32/seed_25252/<run>/
```

Run names identify the model. Each task preserves `curve_points.csv/json`, `projection_mix.csv`, `round_details.json`, final complete-split predictions, `stripv6_metrics.json`, and an English report. Every curve point evaluates the complete labeled test/validation split after one matrix is committed. The two figures are retained:

- `cumulative_pruning_accuracy.png`: x = cumulative processed matrices; y = complete evaluation score (%). X=0 is the trained unpruned baseline. For L layers, a complete run has 6L rounds and 6L+1 points.
- `pruning_projection_mix.png`: x = pruning round; y = fraction of newly processed matrices. Each round contains one matrix, so each bar has one projection color at 100%. Colors follow Q/K/V/O/Up/Down and repeat once per layer.

Figures include English axes, legends and explanatory footers. Ticks and retention annotations are thinned for readability; raw data retain every point. Search and verification subset scores are never substituted for the complete evaluation curve.

GPU1 tmux launch commands, from the repository root:

```bash
tmux new-session -d -s stripv6_layer_reasoning_gpu1 \
  'bash cmd/stripv6_layer_reasoning/qwen3_4b.sh'

tmux new-session -d -s stripv6_layer_nlg_gpu1 \
  'bash cmd/stripv6_layer_generation/qwen3_4b.sh'
```

Set `MODEL_NAME_OR_PATH` to select another model. The generic launchers are `cmd/stripv6_layer_reasoning/run.sh` and `cmd/stripv6_layer_generation/run.sh`. The training schedule and evaluation metrics remain those of the original v6 launchers.

## Pure prompt reasoning (zero training)

`run_reasoning.py --mode stripv6_layer --stripv6_layer_prompt_only --reasoning_input_format prompt_response` skips fitting entirely. It uses the original pretrained causal LM and LM head to score answer labels at the final visible input position. No random classifier, LoRA, learned soft prompt, optimizer or checkpoint is used. The next-token probabilities of single-token spaced/unspaced representations of each answer label are summed; labels unavailable for that question are masked. BoolQ uses no/yes. Input prompt text and the original guide/search/verification splitting procedure are retained; the remaining fit partition is unused.

Use `bash cmd/stripv6_layer_reasoning/pure_prompt_gpu1.sh` for all eight reasoning datasets on Qwen3-4B, 8B and 14B (the prior requested 13B label). Models run sequentially in one GPU1 session. It waits for memory when sharing GPU1 with another job.

Outputs remain under `outputs/stripv6_layer/backbone/<task>/r32/seed_25252/<run>/` for compatibility, with `pure_prompt` and the model size in the run name. The compatibility `r32` directory does not imply a trained rank-32 adapter in this mode. Task logs use the same structured hyperparameter/evaluation records as v6, including baseline, search, verification and every complete-split pruning score. `optimization_steps=0` and `trainable_parameters=0` are explicit. Both original figures and raw CSV/JSON are retained.
