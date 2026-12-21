# Original GISP pruning on Qwen3-4B

Run the original local GISP `obtain_info_iterative` and `prune_oneshot` functions, extracted without changing their AST. The shared Qwen3 calibration adapter supplies native seven-task CMQA data and weighted positive/negative cross-entropy gradients. The actual pruning function zeros Gate/Up rows, Down columns, and Q/O head structures. Shared GQA K/V parameters stay unchanged, matching upstream masking. All projections remain ordinary BF16 `nn.Linear` modules; no quantized branch executes.

Keep native Qwen3 SDPA attention, explicit head dimensions, q/k norms and RoPE. Zeroing selected O columns makes native outputs equivalent to explicitly gating the corresponding repeated K/V heads in upstream GQA. Focused CUDA tests verify identical logits and structural scores under explicit head gating, native threshold/mask identity, preserved complementary weights, refreshed scores, nested masks and exact mask restoration. The compatibility adapter uses one-sequence gradient microbatches with the native length-bucket batch token weights; BF16 reduction order can differ from upstream.

Defaults: `Qwen/Qwen3-4B`, seed 0, 512,000-token calibration budget split across the original seven datasets, first-order global Attention+MLP importance, 112-step linear structural schedule from 0 to 0.7, first 10% and final decoder layer protected, no rollback or fine-tuning. Evaluate the first states crossing measured decoder sparsities 0.2/0.3/0.4/0.5, then stop. The original decoder sparsity denominator excludes embeddings and LM head. SIQA is an eighth evaluation-only task. Dense zero masks do not reduce registered BF16 storage.

Public entry: `run_gisp_pruning.py`. GPU1 launcher: `cmd/gisp_pruning_reasoning/run.sh`. Start production runs in tmux. Results and predictions use `outputs/baselines/GISP_pruning/`; dynamic English reports use `docs/reports/`; logs and source snapshots use `logs/baselines/GISP_pruning/`; calibration arrays and committed masks/scores use `npz_artifacts/GISP_pruning/`.

The original pretrained model plus the latest mask reconstructs the current student exactly. `--resume` validates configuration, source hashes and calibration manifests before resuming the next step or an interrupted evaluation. Each task score is persisted immediately. No completed accuracy result is assumed by implementation tests.

```bash
RUN_GISP_CUDA_TEST=1 CUDA_VISIBLE_DEVICES=1 python -m unittest tests.test_gisp_pruning -v
bash cmd/gisp_pruning_reasoning/run.sh --run RUN_ID
```
