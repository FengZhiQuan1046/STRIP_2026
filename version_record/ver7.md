# STRIPv7 — Two-Stage Backbone DEU Pruning

> Historical subversions: [v7.1–v7.1](revision_index.md#v7). This base document retains its original scope; related branches are recorded separately.

**Project** MediaTek_2026_LoRA

**Status** Reasoning implementation. The initial thresholds are proposed defaults.

## 1. LoRA warm-up on the intact backbone

Train ordinary rank-32 LoRA on the Q, K, V, O, Up, and Down projections.
Freeze the pretrained weights. Run the first **100 optimizer updates** on the
intact backbone. Count updates after gradient accumulation and require a
training budget greater than 100 updates. At step 100, pause training and
keep the current LoRA weights, task head, optimizer state, and learning-rate
schedule in memory.

For each target projection, compute and cache a thin FP32 SVD of its
pretrained weight. Use the right singular vectors as detectors and the scaled
left singular vectors as effectors. The adapter stays active throughout
calibration and pruning.

$$
\begin{aligned}
W_m^0 &= \sum_{i=1}^{d_m}\sigma_{m,i}u_{m,i}v_{m,i}^{\top}, \\
h_{m,i} &= v_{m,i}, \qquad
\ell_{m,i}=W_m^0h_{m,i}=\sigma_{m,i}u_{m,i}, \\
W_m^{\mathrm{eff}}(S_m) &=
  \sum_{i\in S_m}\ell_{m,i}h_{m,i}^{\top}
  + \Delta W_m^{\mathrm{LoRA}}, \qquad
\Delta W_m^{\mathrm{LoRA}}=\frac{\alpha}{r}B_mA_m.
\end{aligned}
$$

## 2. Measure DEU importance at step 100

Use a dedicated guide split with LoRA enabled. For each active DEU, estimate
its output energy and task-loss sensitivity. Let $x_{m,p}(z)$ be the input to
projection $m$ at non-padding token position $p$ in guide example $z$. Let
$g_{m,p}(z)=\partial\mathcal L(z)/\partial y_{m,p}(z)$ be the gradient of the
per-example task loss with respect to the projection output.

$$
\begin{aligned}
e_{m,i}
  &= \|\ell_{m,i}\|_2^2\,
     \mathbb E_{z,p}\!\left[(h_{m,i}^{\top}x_{m,p}(z))^2\right], \\
q_{m,i}
  &= \mathbb E_z\!\left[
     \left(\sum_p (h_{m,i}^{\top}x_{m,p}(z))
                   (g_{m,p}(z)^{\top}\ell_{m,i})\right)^2
     \right], \\
s_{m,i}
  &= \frac{e_{m,i}}{\max(\sum_{j\in S_m}e_{m,j},\epsilon)}
   + \frac{q_{m,i}}{\max(\sum_{j\in S_m}q_{m,j},\epsilon)}.
\end{aligned}
$$

The energy term combines detector usage and effector strength. The sensitivity
term is the mean squared derivative of the task loss with respect to a scalar
gate on the DEU. Sum the token derivatives within each example before
squaring. The LoRA update influences both the activations and the gradients.
Use the task classification loss for reasoning and response-token
negative log-likelihood for generation. Calibration leaves the optimizer
untouched and clears any temporary gradients before training resumes.

## 3. Apply a conservative initial prune

Rank DEUs within each projection by $s_{m,i}$ and propose dropping the
lowest-scoring directions. Use these starting limits:

- Touch at most **16 projections**. Rank projections by the sum of the
  scores of the directions proposed for removal, from smallest to largest.
- Remove at most **5% of the directions per selected projection** and at
  most **1% of the total DEUs across all target projections**. Round
  removal counts down when applying either cap.
- Evaluate the entire proposed model on a held-out search split against
  the same step-100 model with its intact backbone. Accept a candidate
  only if its task metric drops by at most **0.5 percentage points**.
  Use a larger search split than 128 examples when available.

Try the allowed batch first. If it fails, halve the number of proposed
direction removals and retest against the same baseline. If no nonempty
proposal passes, resume with the intact backbone. Keep an accepted initial
mask fixed during the remaining training and materialize the masked
backbone at its original dense shape so the adapter and optimizer state can
continue unchanged. The early mask changes the active backbone directions.
Report storage savings only when the deployed representation actually uses
fewer bytes.

## 4. Continue fine-tuning, then prune once more

Resume training at optimizer step 101. Continue updating the LoRA weights
and any trainable task head with the existing schedule. After the final
optimizer update, freeze the trained parameters and recalibrate the
**surviving DEUs** with the same scoring equations. Reuse the cached SVD
basis and recompute activations and gradients from the final fine-tuned
model. Early-removed directions remain masked.

Use the model immediately after fine-tuning as the reference for the final
search. At each candidate storage budget, build a joint mask across target
projections by retaining higher-scoring directions. Materialize a
projection as two factors when the resulting storage is smaller than its
dense representation. Compare end-to-end task scores and select the
smallest candidate within a prespecified tolerance, initially **2 percentage
points** relative to the reference. When no candidate passes, retain the
fine-tuned model with its accepted early mask.

## 5. Evaluate the two stages

Keep fit, guide, search, and official evaluation samples disjoint. Use the
search split for pruning decisions and report full official-split scores
for the intact-LoRA control, the model after fine-tuning with the early
mask, and the final pruned model. Use a matched control that trains LoRA
on the intact backbone and performs only the final pruning pass to measure
the effect of early pruning. Report each stage’s retained DEU fraction,
deployed weight bytes, and task-score change. Record the actual step number
and whether the early pruning proposal passed.

## 6. Run and read the reasoning experiment

```bash
GPU_ID=1 bash cmd/stripv7_reasoning/run.sh
```

The launcher runs the eight reasoning datasets with BF16 training and FP32
SVD. For the matched final-pruning-only control, pass
`--stripv7_skip_initial_prune` in a separate run. The final search targets
5%, 10%, 20%, 30%, and 40% savings in target backbone weight bytes.
Report the actual retained DEU fraction against the initial direction count,
independently of the deployment byte savings.

The stage and final candidate curves use full official evaluation scores.
The first panel labels the retained DEU fraction at step 100, after the
initial prune, at the end of fine-tuning, and after final selection. The
second panel shows final candidate scores and highlights the search-selected
model. Figures and evaluation logs go under `logs/stripv7`. Only summary
scores and selected predictions are written under `outputs/stripv7`.
