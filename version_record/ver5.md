# STRIPv5 — Sensitivity-Tracked Rank allocation for Inference Pruning

> Historical subversions: [v5.1–v5.1](revision_index.md#v5). This base document retains its original scope; related branches are recorded separately.

**Project:** MediaTek_2026_LoRA  
**Status:** Reference implementation for reasoning and generation. Full-scale matched-budget validation is pending.

## 1. Train LoRA, then prune every target projection

Train ordinary rank-32 LoRA on the intact backbone. Freeze the trained adapter during compression and keep it active throughout calibration and evaluation. For Meta-Llama-3-8B, the pruning scope is all 192 Q, K, V, O, Up, and Down projection matrices across 32 transformer blocks.

Each target matrix must be replaced by a factorization that removes backbone directions and reduces storage. For an output-by-input matrix $W_m\in\mathbb R^{o_m\times i_m}$, enforce

$$
1\le k_m\le k_m^{\max}
=\min\left(\operatorname{rank}(W_m)-1,
\left\lceil\frac{o_m i_m}{o_m+i_m}\right\rceil-1\right).
$$

This requires strictly fewer factor scalars than the dense matrix and an actual reduction in backbone rank. It assumes the matrix admits a positive integer rank under both constraints. Verify the constraints for each target matrix before searching. The compressed weight applied at inference is

$$
\widehat W_m^{\mathrm{eff}}=L_{m,S_m}H_{m,S_m}^{\top}+\Delta W_m^{\mathrm{LoRA}},
\qquad |S_m|=k_m.
$$

All 192 factorizations are active together whenever evaluating a feasible compression candidate. Each matrix has its own rank. Report the deployed backbone factor bytes and adapter bytes, and include unchanged weights when reporting whole-model storage savings.

## 2. What the existing runs suggest

| Task | Selected basis | Matrices pruned | Per-matrix retention | Intact → pruned |
|---|---|---:|---:|---:|
| ARC-C | Random | 16 | 25% | 80.89% → 80.03% |
| ARC-E | Native | 16 | 25% | 93.35% → 93.27% |
| Natural Questions Open | Native | 16 | 25% | 33.55% → 32.52% |
| BoolQ | Native | 64 | 40% | 75.69% → 67.06% |

Natural Questions Open uses normalized answer exact match. The other rows report accuracy. These runs support keeping the native basis as the starting point and testing local rotations as alternatives. Basis, matrix selection, and rank varied across the selected runs, so the results do not identify a universally optimal basis. For BoolQ, accuracy rose from 67.19% to 68.75% on the 64-example search split for the selected model, then fell by approximately 8.6 percentage points against the intact baseline on full evaluation. This motivates larger search and verification splits and direct evaluation of the jointly pruned model.

## 3. Rank directions by activation and task sensitivity

For each matrix, begin with its native right singular basis. A direction $h_{mi}$ has detector $h_{mi}^{\top}x_m$ and effector $l_{mi}=W_mh_{mi}$. For any orthonormal basis $H_m$ spanning the row space of $W_m$, $W_m=(W_mH_m)H_m^\top$ before pruning. The default implementation uses the thin SVD and rotates within its right singular subspace.

Use the intact LoRA model on held-out calibration examples to estimate two quantities:

$$
a_{mi}=\sqrt{\mathbb E[(h_{mi}^\top x_m)^2]}\,\|l_{mi}\|_2,
\qquad
t_{mi}=\sqrt{\mathbb E_b\left[
\left(\sum_{p}\,(h_{mi}^\top x_{mp})(g_{mp}^\top l_{mi})\right)^2
\right]}.
$$

Here $g_{mp}$ is the gradient of the per-example task loss with respect to the projection output at token position $p$. Sum across tokens within each example $b$ before squaring. Use the supervised classification loss or response-only teacher-forced negative log-likelihood, as appropriate. The term $t_{mi}$ estimates the magnitude of loss sensitivity to gating the backbone DEU. It is a first-order estimate. The term $a_{mi}$ tracks the size of the component's local output.

For each matrix and basis, divide $a_{mi}$ and $t_{mi}$ by their respective root-sum-of-squares norms across directions, treating a zero norm as a zero term. Rank by the sum of the two squared normalized values. Reuse matrix activations and output gradients across basis candidates and compute the projections in blocks. Keep the activation-only ranking as an ablation. Use full-model measurements to verify proposed reductions because correlated directions and changes across layers can invalidate an additive proxy.

## 4. Allocate a global budget with every matrix active

1. **Start at the all-matrix ceiling.** Set every rank to $k_m^{\max}$ and use the highest-scoring native directions. Evaluate the entire factorized model against the intact LoRA baseline. This establishes the damage at the least aggressive rank budget allowed by the storage constraint.
2. **Improve sensitive matrices first.** At fixed rank, compare local basis swaps in the highest-damage matrices. Try the native basis, seeded blockwise rotations, and optional low-dimensional LoRA-guided rotations. For the LoRA option, restrict the rotation to the span of a small native block and a few projected LoRA anchors. Keep a swap only if it improves the joint model on the search split at the same factor bytes. Use the existing full LoRA alignment as a comparison. Score and compare candidate bases using the same examples and ranks.
3. **Reduce ranks where each saved byte costs least.** Use a nested rank grid per matrix. For a proposed move from rank $k$ to the next lower rank $k'$, estimate damage by summing the scores of the removed directions and divide by $(k-k')(o_m+i_m)$ times bytes per scalar. Propose batches of low-cost moves. Check the task metric and loss on the entire compressed model after each batch. When a batch exceeds the damage budget, roll it back and split it into smaller batches to identify harmful reductions.
4. **Reallocate ranks at the same budget.** Restore directions to sensitive matrices and compensate with reductions in more tolerant matrices, keeping every rank within its per-matrix bounds. Accept moves that improve the joint search result at equal or lower storage. A future search variant can re-estimate sensitivities on the current compressed model when the rank search stalls. The default implementation uses the original calibration scores throughout. Preserve explicit indices for every candidate so rollback restores the exact previous model.
5. **Select a joint operating point.** Keep the evaluated storage–quality frontier. Select the smallest all-matrix candidate that satisfies the prespecified task-quality tolerance on search and passes a separate held-out verification check. If none qualifies, report the strongest feasible all-matrix point and its measured loss alongside the quality constraint it missed. Keep the intact LoRA model as the reference point at 100% retention.

If the initial ceiling configuration misses the quality target, first run the fixed-rank repair step. Lower-budget candidates can still be characterized, with joint evaluations tracked separately from the quality-constrained frontier.

## 5. Evaluation protocol

Reserve disjoint fit, calibration, search, and verification subsets from training data. Use a search split of up to 512 examples, stratify classification splits by label, and reserve 128 examples for verification by default. For generation datasets with small training sets, reduce the search and verification sizes to preserve at least half the data for fitting. Track paired metric changes against the intact LoRA model on the same examples. For BoolQ, also report balanced accuracy and both label recalls to detect failures that aggregate accuracy can hide. For generation, use teacher-forced loss as a search signal and verify candidates with the actual decoded task metric.

Compare the following at matched factor bytes and with all target matrices compressed:

- Native basis, activation-only scoring, and uniform proportional retention across matrices.
- Native basis with sensitivity scoring and adaptive ranks.
- Mixed bases with the same scoring and adaptive allocation.
- Full LoRA alignment and multiple seeded blockwise random controls.

Evaluate the selected operating point and a prespecified storage curve on the official split after the search. Use actual achieved factor bytes on the horizontal axis. Keep each matrix's selected basis and ranking fixed for the curve, and vary the ranks jointly. Include the intact point as the reference. A global target above the feasible all-matrix ceiling must be marked infeasible under the storage rule. Report ranks and basis choices by layer and projection type, paired metric deltas, and the total search cost. Basis comparisons should also include a matched-rank check with the exact same rank assigned to each matrix, which isolates basis effects from rank allocation.

## 6. Run the reference implementation

Both Python entry points accept `--mode stripv5`. The batch launchers run the
eight reasoning datasets and the three generation datasets, respectively:

```bash
GPU_ID=1 bash cmd/stripv5_reasoning/run.sh
GPU_ID=0 bash cmd/stripv5_generation/run.sh
```

The generation order is Natural Questions Open, GSM8K, and MBPP.
Both runners store the selected official predictions and metrics under
`outputs/stripv5`. The structured evaluation log and the joint storage curve go
under `logs/stripv5`. LoRA and backbone factors stay in memory during the run.

Use `--stripv5_basis_trials 0` for a native-only run and
`--stripv5_activation_only` for the activation-score ablation. The default
basis search tests eight matrices and the rank search allows 32 joint rank
evaluations before a bounded rank-reallocation pass. The uniform-retention
and full LoRA-alignment comparisons above describe experimental controls.
The curve uses the selected bases and DEU orderings, includes the exact
selected ranks, and reports actual target-backbone factor bytes.
