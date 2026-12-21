# STRIPv15.3 implementation

The sole algorithmic addition to V15.2 is layer-mean normalization of each raw task/DEU neuron-score family before existing global family normalization and global sorting. Both score families use FP64 reductions and a denominator floor of 1e-30. Raw scores, layer means, zero/floor flags, normalized arrays, and final global ranks are retained.

Calibration, original-teacher gradients, DEU relevance, quantization, exact byte budgets, global-prefix initialization, and the bounded KL exchange policy use the unchanged V15.2 implementation. The initial low-bit selection favors globally lowest normalized scores; KL exchanges can change the final membership. Layer counts are not fixed. Native FP32 RoPE buffers are preserved during checkpoint reload.

```bash
bash cmd/stripv15_3_reasoning/run_1bit.sh --run RUN_ID --statistics-run SOURCE_V152_RUN
```

The launcher fixes physical GPU 0; use tmux. The optional source run provides compatible original-teacher statistics and raw per-neuron scores after matching extraction fingerprints, calibration manifests, complete token tensors, and model revision. New normalization, memberships, packed checkpoints, and evaluations are recomputed. Missing per-dataset caches are computed from the original teacher.

Default settings are Qwen3-4B, one-bit MLP groups, all eight reasoning datasets, storage savings 0.2/0.3/0.4/0.5, and full target/transfer evaluation. Live English reports appear under `docs/reports/`; summaries, artifacts, and outputs use the `stripv15_3_1bit` family. Keep source caches available for later resumes that use `--statistics-run`.
