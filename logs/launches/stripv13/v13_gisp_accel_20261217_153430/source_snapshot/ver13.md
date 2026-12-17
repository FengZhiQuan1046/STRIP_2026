# STRIPv13: GISP-aligned evaluation with accelerated inference

V13 is a separate experiment series. V11 and V12 results remain unchanged.

## Evaluation

`stripv13_eval.py` imports the local GISP `lm-evaluation-harness` (0.4.2), its task YAML files and task functions. It uses `ConfigurableTask.fewshot_context`, `construct_requests`, `HFLM.loglikelihood`, and `process_results` directly, with zero demonstrations and no chat template. Canonical datasets are downloaded to `/workspace/P78123011/cache/gisp_datasets`. Model checkpoints are reused from `/workspace/P78123011/cache`.

All official evaluation documents are retained, including duplicates. Test splits are used when specified by the GISP task; otherwise validation splits are used. Dataset sizes and example requests are recorded in `logs/launches/stripv13/dataset_manifest.json`. Evaluation uses the context length inferred by GISP's HFLM, not the legacy per-task prompt truncation limit.

HellaSwag includes activity labels, the GISP cleanup rules, and candidate ending likelihoods. WinoGrande compares the common suffix likelihood conditioned on each candidate-filled prefix. Other tasks use the corresponding GISP task definitions, including the BoolQ passage.

Both `acc` and `acc_norm` are retained whenever the task defines them. The comparison chart uses HellaSwag `acc_norm` and `acc` for other datasets. This choice is explicitly recorded as `primary_metric`. This GISP checkout normalizes `acc_norm` by the number of characters in each choice, not its token count.

## Methods

- `ratio`: the V11 global adaptive channel allocation policy, with INT4 fractions 0.1, 0.3, 0.5, 0.7 and 0.9. Two complete BF16/INT4 MLP branches are used; attention is unchanged. The full official split is evaluated after all layers have been converted.
- `activation`, `semantic`, `sensitivity`: the three V12 SVD allocation policies, using progressive 16-to-8-to-4-bit conversion. Final component counts are divided globally into equal thirds; layer allocations remain adaptive and INT2 remains disabled. Each complete-model stage is evaluated.
- `baselinebf16`, `baseline8bit`, `baseline4bit`: unchanged attention with dense BF16, groupwise INT8, or packed INT4 MLP weights. No training is performed.

Calibration uses seeded training documents in the GISP format, with the correct continuation teacher-forced. Ratio allocation uses 16 guide examples, followed by disjoint training subsets of 512 search and 128 verification examples. Search and verification use the same GISP likelihood evaluator as the official split. V12 policies use the first 16 guide examples. Evaluation documents are never used for calibration or acceptance decisions.

## Acceleration

`accel/integration.py` temporarily substitutes accelerated modules during likelihood evaluation and restores the reference representation afterward:

- V11-style split MLPs: existing fused Gate/Up and packed W4 kernels.
- INT4 baselines: existing packed W4 dequantization/GEMM.
- INT8 baselines: fused groupwise INT8 dequantization/GEMM.
- SVD projections: fused row dequantization/GEMM for 4/8/16-bit factors, including transposed left factors.
- Dense BF16: standard PyTorch GEMM.

Persistent quantization formats and allocation policies are preserved. Kernel reduction order can cause small floating-point differences. Per-evaluation metrics record the actual adapter counts. Timing includes first-use compilation and concurrent GPU activity; it is not an isolated acceleration benchmark.

## Outputs and execution

Entry point: `run_stripv13.py`. Launch all queues with `python cmd/stripv13_reasoning/launch.py`.

```text
outputs/stripv13/{model}/{dataset}/{method}/{run}/
  metrics.json
  predictions.jsonl
  run_config.json
logs/stripv13/{model}/{dataset}/{method}/{run}/
logs/launches/stripv13/{run}/
logs/summaries/stripv13/ratio_comparison/{run}/
  accuracy_comparison.png
  accuracy_comparison.csv
  {model}/accuracy_comparison.png
logs/summaries/stripv13/method_comparison/{run}/{model}/
```

The launcher starts three model queues on GPU0 (LLaMA 3.1, LLaMA 2, Mistral) and two queues on GPU1 (Qwen ratios 0.1/0.3 and 0.5/0.7/0.9). Baselines and SVD methods are included in these queues. Model loading is staggered and memory-gated. Completed V13 jobs are skipped only within the same run; legacy scores are never reused. Failed jobs remain visible in each queue's `failures.json`.

## Validation

- `tests/check_stripv13_gisp.py`: compare V13 `acc` and `acc_norm` with GISP's own evaluator for all eight tasks on the same deterministic small model.
- `python -m accel.check`: check existing W4 and split MLP adapters.
- `tests/check_stripv13_accel.py`: check INT8, mixed-precision SVD, transposed factors, and padded dimensions against reference execution.

## Resource comparisons against pure quantization

`stripv13_resources.py` updates comparisons whenever a dataset finishes. Each ratio/SVD method is compared with all three pure-quantization baselines for the same model and dataset. Differences are computed only when request hashes, evaluated sample counts and evaluation batch sizes match.

Recorded quantities:

- Full-split evaluation latency in milliseconds per example, including harness work and first-use kernel compilation.
- Registered model tensor storage, with shared storage deduplicated. This includes unchanged attention and embeddings as well as the quantized MLPs.
- Peak process-local CUDA allocated and reserved memory during evaluation. These include live calibration references, temporary acceleration adapters and workspaces; they are not equivalent to model weight storage.
- Actual accelerated-module tensor storage and additional evaluation peak allocation, when recorded by the evaluator.

Positive differences mean higher latency or memory than the baseline; negative differences mean lower values. Measurements run concurrently with other experiments and do not establish isolated hardware speedups.

```text
logs/summaries/stripv13/resources_by_dataset_run/{run}/
  resources_by_dataset_run.csv
  vs_pure_quantization.csv
  {model}/
    resources_by_dataset_run.csv
    latency_comparison.png
    model_memory_comparison.png
    memory_comparison.png
```

Pure-quantization model tensor storage is independent of the dataset. If an early result lacks its byte count, the resource table can use the exact count recorded by another dataset for the same baseline/model/run. Latency and evaluation peak memory are never copied between datasets.
