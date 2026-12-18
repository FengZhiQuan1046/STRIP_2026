# STRIPv14 implementation

V14 constructs one compressed student per model and global byte target. Its revised default jointly selects independent QK/VO dimensions and MLP precision assignments one complete layer at a time. Candidate actions compete on incremental original-teacher response KL; saved bytes constrain the target and do not divide the selection score. Existing V13 modes are unchanged.

The current CLI/launcher default is `hybrid_qkvo_w4`: QK and VO are structurally reduced in BF16; MLP channels are retained and partitioned into coupled Gate/Up/Down BF16/INT4 branches. `--compression structural` and `--compression mixed_w4a16` preserve the earlier methods.

The revised hybrid default uses `--hybrid-attention-policy protected` and reports `hybrid_output_error_teacher_kl_v3`. Attention coordinates are proposed from projected SVD-DEU importance and remove original row/column coordinates. MLP channels with the smallest measured quantization-output perturbation are proposed for INT4 first; DEU association is diagnostic and does not weight their ranking. Layer allocation also uses measured low-error quantization capacity. Finalists run through the same remaining model and compete on incremental original-teacher response KL, with storage used only as a hard constraint. Separate attention-output/map and MLP-quantization checks remain visible. The original source singular components are not deleted.

Attention width removal is capped at 25% per layer. Its global storage-saving allowance is the minimum needed after maximum MLP quantization plus 2% of original Attention bytes, bounded by available widths. These are protective experimental defaults, not proven optimal values. `--hybrid-attention-policy legacy` reproduces the previous action-selection path. Existing active runs are not modified.

## Dataset protocol defaults

`--calibration-protocol gisp` and public `data.prepare` now use native all-option GISP builders for all seven available tasks. SIQA is an explicitly labeled task-derived three-choice extension; the native source has no SIQA calibration builder. BoolQ retains its passage; HellaSwag keeps the native cleaning; Winogrande normalizes its string answer for the native integer comparison. Variable ARC choices, two/three-option tasks and whole-question fit/selection splits are supported.

Default seed is 0 and total token budget is 512000 across selected tasks; `--gisp-max-tokens` is a per-task override. The historical positive-only sampler requires `--calibration-protocol balanced`. `mlp_baselines.py` defaults to GISP evaluation, with explicit legacy answer-letter mode. Native metric availability, YAML/source hashes, corrections and actual split/sample counts are recorded. Both acc and acc_norm are retained when the native task defines them; the display-primary metric is identified separately.

Audit all official inputs/labels and sample scoring with `python tests/check_stripv14_gisp_all.py`. Results are in `logs/verification/stripv14/gisp_all_datasets/dataset_protocol_audit.csv`. These checks do not launch pretrained experiments or rewrite historical results.

Run `python tests/check_stripv14_gisp_calibration_all.py` to check all eight tasks together through calibration, feature capture, whole-question fit/selection splitting and compression with a small random model. Readable calibration and evaluation input examples are saved beside the audit CSV; token arrays are stored under `npz_artifacts`.

## Run

From the project root:

```bash
GPU_ID=0 bash cmd/stripv14_reasoning/run.sh \
  --model Qwen/Qwen3-4B --savings 0.2 0.3 0.4 0.5 \
  --run v14_joint_progressive_qwen4b --baseline-history-run v13_gisp_accel_20261217_153430
```

The existing reasoning entry point also dispatches V14:

```bash
python run_reasoning.py --mode stripv14 \
  --model_name_or_path Qwen/Qwen3-4B --savings 0.2 --run v14_example
```

Models are loaded from `/workspace/P78123011/cache` using local-only checkpoint loading. The model argument can also name a local checkpoint. Datasets use the GISP cache through the corrected V14 task loader.

`--tasks` selects a task subset. The default uses all eight tasks, balances training calibration across them, and evaluates the same student on all eight full official splits. `--task_name` is an alias for a single-task run.

`--require-fused-attention` rejects a CUDA shape/mask that cannot use Flash or Efficient SDPA. Without it, a reference fallback is warned and counted in `attention_backends`. QK and VO widths are independent by default; `--couple-score-value` constrains them. `--independent-value-dim` remains a compatibility alias.

`--no-refresh`, `--no-coupled-refinement`, `--no-refit-down`, and `--no-temperature` expose the corresponding ablations. `--skip-quality-check` explicitly marks results unverified. No quality failure is silently promoted to an accepted result.

Use `--resume` only with the identical run settings and source fingerprint. Completed targets are skipped; incomplete targets are rebuilt and reevaluated. A changed implementation requires a new run identifier.

## Algorithm

1. Estimate adaptive layer byte shares using training-only output-contribution sensitivity.
2. Capture one original block under the already compressed prefix.
3. Search QK and VO widths independently. Allocate the remaining local saving to matched Gate/Up/Down channel deletions; compare joint candidates at matched bytes using actual block-output error.
4. Compare O and Down residual ridge corrections around the retained pretrained weights. Fit on the first half of probe examples and select on the second half, when available. Retain unrefitted candidates as fallbacks.
5. Commit both sublayers before capturing the next layer; enforce measured global storage bounds.
6. Evaluate the unchanged GISP likelihood protocol and profile the same final student. Official evaluation data never select compression candidates.

The algorithm identifier is `joint_progressive_block_reconstruction_v2`. There is no separate mandatory source-SVD deletion quota: double truncation is avoided. Reported removal counts describe executable per-head dimensions. `--legacy-compression` explicitly restores the earlier attention-first method. Source/algorithm changes require a fresh run. Local reconstruction selection does not guarantee higher test accuracy.

The current two-lane GPU0 launcher is `cmd/stripv14_reasoning/grouped_qwen3_gpu0.py`: low ratios 0.2 then 0.3 and high ratios 0.4 then 0.5, with a barrier between 4B, 8B and 14B. Historical baselines are imported without rerunning their official datasets.

## Current hybrid method

`hybrid.py` finalizes Attention and MLP together one layer at a time. Independent aligned QK/VO widths compete with MLP INT4 channel counts at matched whole-model bytes. Adaptive layer shares use a training-only output-contribution heuristic; exact packed codes/scales/padding determine the MLP remainder. A two-probe pilot screens candidates, the best three receive full selection-probe evaluation, and optional O correction retains an unrefitted fallback. Unsupported fused SDPA shapes are skipped on CUDA.

There is no INT4 attention or MLP channel deletion in this method. All original MLP channels remain, and each INT4 channel uses quantized Gate/Up rows and Down columns. `HybridMLP` executes packed CUDA GEMMs directly using `accel.w4a16`, with no persistent dequantized copy. Whole-model storage targets remain 20/30/40/50%, with the existing 0.005 tolerance; actual latency/peak memory are measured separately.

Launch with `--compression hybrid_qkvo_w4` (now the default). Results use the `hybrid_qkvo_w4` method directory. The two-lane GPU0 launcher and model barriers are unchanged. `hybrid_budget_allocation.png` / `.csv` show adaptive per-layer attention-vs-MLP savings; numeric membership/search arrays remain in `npz_artifacts`.

## Full-width BF16 / INT4 alternative

Use `--compression mixed_w4a16` to quantize selected rows of Q/K/V/O and Gate/Up/Down while preserving every original dimension. QK, VO and MLP precision shares compete using actual block-output error during progressive layerwise compression. The same whole-model savings targets include scales, row indices and unchanged tensors; they are not INT4 weight fractions.

CUDA executes packed rows through `accel.w4a16`; `--reference-int4` selects the dequantization reference. `--quant-group-size` defaults to 64. The resulting method paths are `outputs/stripv14/{model}/save_{target}/mixed_w4a16/{run}` and `logs/summaries/stripv14/{model}/mixed_w4a16/{run}`. It does not modify structural results. Generic mixed rows in the MLP differ from V11's coupled channel branches.

The two-lane launcher accepts `--compression mixed_w4a16`. Do not start it with the same tmux session names while another campaign is active. Accuracy, latency, memory and precision-allocation graphs are produced automatically. Real-model score/latency improvements require measurements.

## Checkpoints

No weights are written by default. `--save-checkpoint` explicitly writes a deployable student and tokenizer. Heterogeneous dimensions need the custom loader:

```python
from stripv14.checkpoint import load_student
model = load_student('outputs/stripv14/.../checkpoint', device='cuda')
```

The loader restores reduced modules, tied weights, and nonpersistent original-frequency RoPE state. `DynamicCache` is supported. Ordinary HF `StaticCache` is rejected because its original global head dimension does not describe the student.

## Outputs

```text
outputs/stripv14/{model}/save_{target}/structural/{run}/
  budget.json
  architecture.json
  run_config.json
  heldout_quality.json
  forward_profile.json
  metrics.json
  {dataset}/metrics.json
  {dataset}/predictions.jsonl
logs/stripv14/{model}/save_{target}/structural/{run}/
logs/summaries/stripv14/{model}/structural/{run}/
npz_artifacts/stripv14/{model}/save_{target}/structural/{run}/memberships.npz
```

Summary curves use actual whole-model byte savings. Forward prefill/decode timing and complete likelihood-loop timing are separate. Baseline/target comparison plots, per-layer dimensions/MLP widths, DEU allocation and byte decomposition are generated automatically.

## Verification

```bash
PYTHONPATH=. python tests/test_stripv14.py
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  PYTHONPATH=. python tests/check_stripv14_evaluation.py
python run_stripv14.py --smoke-test --device cpu --run v14_cpu_check
```

The smoke mode uses a small random Qwen3 model and synthetic tokens. Its results validate execution/budget invariants and are not pretrained-model accuracy or performance measurements.


## Reuse baselines without rerunning their datasets

```bash
python cmd/stripv14_reasoning/launch_qwen3_gpu0.py
```

This launches three tmux lanes on GPU0, one each for Qwen3-4B/8B/14B. Each lane executes whole-model savings 0.2, 0.3, 0.4, 0.5 in that order. `--baseline-history-run` imports existing V13 BF16/INT8/INT4 results and available mixed-precision results. It is mutually exclusive with `--evaluate-baseline`. Training-only teacher search/verification forwards are still necessary for V14 quality checks; they do not repeat the baseline official evaluation datasets.

Historical data are recorded in `historical_baselines.json/csv` with source paths, hashes, availability and protocol flags. Missing controls stay missing. Older answer-letter scores are retained as provenance/storage references and omitted from comparable accuracy plots. Historical SIQA placeholders are also omitted. Existing GPU1 jobs may finish additional results, which later plot updates can read without scheduling new baseline computations.

`accuracy_comparison.png`, `latency_comparison.png`, `memory_comparison.png` and `vs_historical_baselines.csv` compare the new students with these historical controls. Each model's directory is `logs/summaries/stripv14/{model}/structural/{run}`. Curves use actual deployed storage savings. Warm forward timing is separate from likelihood-loop timing; historical concurrency/compilation conditions differ, so raw latency differences are not isolated speedup claims.
