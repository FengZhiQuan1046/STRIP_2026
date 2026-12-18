# STRIPv6 — Iterative 16-Matrix Backbone Pruning

> Historical subversions: [v6.1–v6.7](revision_index.md#v6). This base document retains its original scope; related branches are recorded separately.

**Project:** MediaTek_2026_LoRA
**Status:** Reference implementation for reasoning and generation. Full-scale validation is pending.

## 1. Train LoRA on the intact model

Train ordinary rank-32 LoRA on Q, K, V, O, Up, and Down. Freeze the trained
adapter and keep it active during calibration, search, and evaluation. The
pruning pool consists of the pretrained backbone matrices $W_m^0$.
Meta-Llama-3-8B has 192 target matrices across 32 transformer blocks.

Prune 16 previously untouched matrices per round. Keep all pruning decisions
from earlier rounds active. Commit one candidate per round until all target
matrices have been processed. Meta-Llama-3-8B therefore takes 12 rounds, with
16, 32, …, 192 matrices pruned in the successive committed models.

## 2. Select the next 16 matrices

At the start of each round, run the current model on the guide split and
measure detector activity for the remaining dense matrices. Given a backbone
projection $W_m^0$ and an orthonormal input direction $h_{mi}$, use the STRIPv4 score

$$
s_{mi}=\sqrt{\mathbb E[(h_{mi}^{\top}x_m)^2]}\,\|W_m^0 h_{mi}\|_2.
$$

Use the native SVD basis and a **50% retention reference** to choose the
cohort. For each remaining matrix, sort its DEUs by score, then compute the
fraction of squared score discarded if it retained the top 50% of its DEUs.
Choose the 16 matrices with the lowest discarded fractions, breaking ties by
matrix name. Recompute these scores each round because earlier pruning can
change the activations entering the remaining matrices.

Freeze the cohort before testing retention ratios. The 50% reference controls
which matrices enter the round. Their committed retention ratio is chosen by
evaluation.

## 3. Search the retention ratio and commit the winner

For the 16 new matrices, test **95%, 90%, 85%, …, 5% retention**. Include
50% in the sweep and measure the previous committed model as the round's
100% reference. Use $k_m=\max(1,\lfloor \rho d_m\rfloor)$, where $d_m$ is
the number of directions in the thin SVD of the backbone projection and $\rho$
is the candidate retention ratio. All 16 new matrices share $\rho$. Earlier
cohorts retain their committed settings.

Start with the native basis. The STRIPv4 seeded blockwise random and
LoRA-aligned bases can also be evaluated on the **same 16 matrices**. Score
and order DEUs separately for each basis using the current round's guide
activations. For each basis and ratio pair, install the 16 proposed
factorizations on top of the earlier commitments and evaluate the resulting
model on the same search examples. Restore the previous committed model
between trials. For a selected direction set $S_m$, the deployed projection
adds the unchanged adapter update to the retained backbone factors:

$$
\widehat W_m^{\mathrm{eff}}
=\sum_{i\in S_m}(W_m^0h_{mi})h_{mi}^{\top}
 + \frac{\alpha}{r}B_m A_m.
$$

Commit the candidate with the highest task score among the reduced-rank
trials. Break score ties by smaller factor bytes, then by lower supervised
loss when available (reasoning), then by a fixed basis order. The 100% point is a reference. If every
pruned candidate scores below that reference, commit the highest-scoring
pruned candidate and record its measured drop. This ensures the procedure
reaches all 192 matrices.

The motivation for including 50% is the observed improvement in some
16-matrix trials. Each round measures the best ratio under the current
pruning history. The procedure is greedy and makes no global optimality
claim.

## 4. Measure both direction retention and storage

For a matrix of shape $o_m\times i_m$, storing $k_m$ directions in two
factors uses $k_m(o_m+i_m)$ scalars, compared with $o_m i_m$ dense scalars.
A square matrix retaining exactly 50% of its directions uses the same
number of scalars as the dense backbone matrix. Reported factor bytes
refer to the backbone; the fixed adapter remains active. A higher-retention trial can preserve
quality while increasing storage. Allow these trials in the quality-first
search, and report actual storage for each trial and commitment. Claim
storage compression only when the measured factor bytes are lower.

## 5. Log the complete multi-round experiment

Keep the LoRA fit, guide, search, verification, and official evaluation
splits disjoint. Use a larger search split than the original 64-example
configuration where data permits, and stratify classification splits by
label. Use accuracy for reasoning and the same decoded task metric used by
the generation runner for generation.

For each dataset:

- Log the round, basis, retention, cumulative matrix count, and search score
  for each candidate. Store summary scores and storage totals in the metrics
  JSON. Matrix names and per-matrix ranks stay in memory.
- Log the committed configuration and its verification score after every
  round. Use verification to measure the accumulated effect across rounds.
- Plot one full official evaluation point per committed model versus cumulative matrices
  pruned, beginning at zero. Annotate each point with that round’s retention
  percentage and mark the unpruned baseline at 100%. Candidate scores at different retention ratios
  are recorded in the log and metrics JSON.
- Evaluate the intact model and each committed model on the complete official
  split. Save the final predictions and score. Keep the adapter and
  temporary factors in memory.

## 6. Run the reference implementation

Both Python entry points accept `--mode stripv6`. The batch launchers run
the eight reasoning datasets and the three generation datasets, respectively.

```bash
GPU_ID=1 bash cmd/stripv6_reasoning/run.sh
GPU_ID=0 bash cmd/stripv6_generation/run.sh
```

The default comparison tests the native basis. Pass
`--stripv6_bases native random lora` to compare all three bases on the same
cohort. The plot `cumulative_pruning_accuracy.png` and structured evaluations
are written under the corresponding `logs/stripv6` dataset directory.
`outputs/stripv6` contains the final predictions, metrics, and batch summary.

The companion figure `pruning_projection_mix.png` shows the proportion of
Q, K, V, O, Up, and Down projections in each round's newly pruned cohort.
The denominator is the number of projections selected in that round.
The metrics JSON records aggregate counts by projection type.
