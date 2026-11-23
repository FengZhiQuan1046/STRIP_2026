# Signed LoRA projections onto native DEUs

Run ARC-Challenge supervised sequence classification with Meta-Llama-3-8B,
rank 32, alpha 64, seed 25252, BF16, and adapters on Q/K/V/O/Up/Down only.
The classification head is also trained, as in the existing reasoning runner.
Uses the complete cached ARC-Challenge train/test splits and the existing
14-epoch recipe (batch 8, learning rate 8e-5, warmup 200, evaluation every
100 optimizer steps). Test scores are diagnostic; no additional hyperparameter
search is performed. The analysis uses the **final** trained adapter in memory.

```bash
GPU_ID=1 bash analysis/lora_deu/run.sh
```

Outputs are isolated in `analysis/lora_deu/outputs/<run_id>/`; logs are in
`logs/analysis/lora_deu/<run_id>/`.

- `results/run_config.json`: training configuration.
- `projection/deu_coefficients.npz`: every native DEU's signed coefficient and singular value.
- `projection/module_summary.csv`: sign counts and projection-energy fractions per matrix.
- `projection/signed_deu_projection.png` and `.pdf`: one figure containing six heatmaps.
- `projection/analysis_config.json`: projection convention and base snapshot identity.

For W0 = U diag(sigma) V^T, use unit-Frobenius atoms D_i = u_i v_i^T.
Project the effective LoRA update Delta = (alpha/r) B A:

    c_i = <D_i, Delta>_F = u_i^T Delta v_i.

Positive/negative c_i strengthens/weakens that original singular component;
a sufficiently negative update can reverse its sign. These are signed
coefficients, not percentages or singular values of Delta. Paired U/V sign
ambiguity does not change c_i. Nearly degenerate singular subspaces can have
basis-dependent individual coefficients.

Native paired atoms do not span the entire matrix space. Off-diagonal updates
u_i v_j^T (i != j), and rectangular-complement directions, are outside this
projection. Report sum(c_i^2)/||Delta||_F^2 and its complement to quantify this.
Do not interpret projected coefficients as a complete decomposition of LoRA.

The analysis processes one pretrained matrix at a time with GPU FP32 SVD;
no full SVD banks or full delta matrices are retained. All coefficients are
stored without binning; plot color limits are symmetric and shared across panels.
