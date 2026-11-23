# STRIPv3 scaling revision — usage

The October 30 revision of [ver3.md](ver3.md) replaces free LoRA recovery with **native DEU deletion and sparse gain training**. The mode remains `stripv3`; export schema is now `stripv3-scaling-v2`.

## What runs

- All blocks' **Q/K/V/O/Up/Down** are adapted and considered for compression by default. Gate, embeddings, normalization, and LM head stay frozen.
- Only a fixed subset of DEU gains is trained. No free LoRA A/B parameters remain after model construction.
- QK, VO, and Up–Down have individual and paired deletion proposals, with independent indices and ranks.
- `--stripv3_stage kv_cache` (new default) jointly searches weight compression and post-RoPE K-cache compression. Compressed V stores one shared native detector-coordinate vector per token across KV heads.
- `--stripv3_stage backbone` searches the same six projection types without custom cache compression.
- Every module is eligible, but the search budget and loss constraints can leave some or all projections uncompressed.

The layer/model files retain the copied local LoRA source and target-matching infrastructure. `SpectralLinear` replaces injected LoRA layers before fitting; the copied tuner is not used to train a free residual branch. The normal `lora` and `strip` modes are independent.

## Train

```bash
python run_reasoning.py --mode stripv3 --torch_dtype bfloat16 \
  --stripv3_stage kv_cache \
  --model_name_or_path meta-llama/Llama-3.2-1B --task_name boolq \
  --train_file data/stripv3/boolq/train.jsonl \
  --validation_file data/stripv3/boolq/eval.jsonl \
  --max_length 900 --max_target_length 32 --max_new_tokens 8 \
  --stripv3_scale_rank 16 --max_train_steps 2000 \
  --learning_rate 2e-4 --num_warmup_steps 100 --weight_decay 0 \
  --stripv3_rank_multiple 64 --stripv3_kv_rank_multiple 16 \
  --stripv3_recovery_steps 20 --stripv3_rounds 8 \
  --stripv3_objective memory --stripv3_cache_length 2048 \
  --output_dir outputs/stripv3/boolq/scaling_run1
```

`run_code.py` and `run_generation.py` accept the same mode; use `--max_source_length` instead of reasoning's `--max_length`. `run_glue.py` remains unsupported because this workflow requires a causal LM.

`stripv3_scale_rank` is the maximum number of trainable gains per matrix, not the retained compression rank. It defaults to `lora_rank` only for command compatibility. `lora_alpha` has no effect: the native gain is exactly `1 + alpha_i`, not LoRA's alpha/r scaling. New scripts use the explicit gain-count option.

Use `--stripv3_layers 3 7 11 15` to run on selected blocks. Full-model SVD banks and repeated candidate evaluations can be expensive; this changes the experimental scope and should be reported. Do not pass arbitrary target modules or `strip_calibration_file`.

Training data are automatically split into 80% fit, 8% guide, 6% search, and 6% audit. Local JSON/JSONL can contain prompt/response or supported task fields. Evaluation prompts must be disjoint from all internal training splits. Optional `--stripv3_retention_file` adds disjoint retention guidance; otherwise retention is disabled and recorded. HumanEval/MTBench require external training examples.

The default local/cumulative task NLL tolerances are 0.01/0.02. `stripv3_rounds` caps accepted changes; increase it deliberately to search further. Rejection and rollback are valid outcomes. The runtime does not automatically guarantee that every candidate module is eventually compressed.

## Deployment objectives

- Backbone + latency: compare batch-one prefill and cached decode timing.
- Backbone + memory: compare exported model-state bytes.
- Integrated KV + memory: compare model-state bytes **plus** cache bytes for `stripv3_cache_length` tokens at batch one. Fixed key bases count in model-state bytes.
- Integrated KV + latency: use actual reference-kernel timing; it may reject changes that reduce bytes but do not accelerate the workload.

KV uses eager attention with DynamicCache. It is a correctness and memory reference implementation, not an optimized fused kernel. Score-matrix workspace can dominate peak prefill memory. Model-plus-cache accounting is not a claim about measured peak GPU memory or speedup.

## Predict and load

```bash
python run_generation.py --mode stripv3 --action predict --torch_dtype bfloat16 \
  --task_name boolq --adapter_path outputs/stripv3/boolq/scaling_run1 \
  --validation_file data/stripv3/boolq/eval.jsonl --max_new_tokens 8 \
  --output_dir outputs/stripv3/boolq/scaling_predictions
```

The path accepts a run directory or `export/`. It loads a self-contained compressed checkpoint through `models.stripv3_model.load_export`, not a standard PEFT adapter. Scaling is absorbed into exported factors, and dropped directions are absent. Uncompressed projections are dense merged weights.

Old `stripv3-v1` free-A/B exports are rejected. `--action profile`, partial resume, and treating ordinary LoRA weights as a native-gain checkpoint are unsupported. Start a fresh run with a new output directory.

## Scripts

```bash
TASKS="boolq winogrande" STAGE=kv_cache GPU_ID=1 \
  DATA_ROOT=/path/to/data PYTHON_BIN=/path/to/python \
  bash cmd/stripv3_reasoning/run.sh

TASKS="gsm8k e2e" STAGE=kv_cache GPU_ID=1 \
  DATA_ROOT=/path/to/data PYTHON_BIN=/path/to/python \
  bash cmd/stripv3_generation/run.sh

TASKS="mbpp" STAGE=kv_cache GPU_ID=1 \
  DATA_ROOT=/path/to/data PYTHON_BIN=/path/to/python \
  bash cmd/stripv3_code/run.sh
```

Each task directory contains `train.jsonl` and disjoint `eval.jsonl`. The scripts retain associative task hyperparameters and seed/gain-count loops. `RANKS` specifies gain counts; it no longer adds a rank-r residual branch. Extra flags are passed through. Hyperparameters are starting settings, not tuned results.

## Validation and limits

All model tests use BF16. Offline decomposition may use FP64 and statistics/loss accumulation FP32. Tests cover scaling-only gradients, deleted directions, factor export, grouped rollback, post-RoPE K algebra, shared V cache under GQA (including V bias), cache/full-prefix consistency, positional offsets, padding, reorder, save/load, and both runner stages.

```bash
PYTHONPATH=/tmp/interpretable_test_deps:$PWD python -m unittest discover -s tests -v
```

The temporary path is only needed for the current shared environment's existing fsspec metadata issue. No installed package is modified.

Supported: full-attention upstream Llama/Qwen2/Mistral, single process, BF16, greedy decoding. Unsupported: quantized weights, sliding-window attention, arbitrary custom architectures, beam search, DDP, dynamic basis changes during a request, and MLA conversion. Keep caches fresh after any model/basis/rank change. A live inference model should be immutable.

No large-model compression ratio, improved task accuracy, or inference speedup is established by the tiny-model tests. See ver3 for research controls and artifact requirements.
