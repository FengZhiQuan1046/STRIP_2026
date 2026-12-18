# ver4 — LoRA-Guided Basis Rotation for Backbone Pruning

> Historical subversions: [v4.1–v4.7](revision_index.md#v4). This base document retains its original scope; related branches are recorded separately.

**Project:** MediaTek_2026_LoRA  
**Status:** Reasoning reference implementation. Large-model pruning results and semantic selectivity remain to be evaluated.

## 1. Research question

Can a trained LoRA update identify a decomposition of the frozen backbone in which fewer rank-one components preserve downstream task behavior?

The method first trains LoRA on the intact model. It then uses the learned update to rotate the factors of each target backbone matrix. The rotation leaves the backbone weight unchanged in exact arithmetic. Temporary interventions test the function of the new components and estimate how much of the decomposition the task needs. Only the pruning stage changes the effective weight.

## 2. Extract the LoRA update

For each target matrix, recover the effective update from the trained factors:

$$
\Delta W = \frac{\alpha}{r}BA
= U_\Delta\Sigma_\Delta V_\Delta^\top,
\qquad W_{\mathrm{eff}}=W_0+\Delta W.
$$

Compute the compact SVD with thin QR factorizations of $B$ and $A^\top$ followed by an SVD of the resulting $r\times r$ core. The initial experiment uses the existing [ARC-Challenge rank-32 LoRA run](../analysis/lora_deu/README.md) on Meta-Llama-3-8B and the Q/K/V/O/Up/Down projections. Keep the trained adapter and classification head fixed when comparing backbone decompositions.

## 3. Align orthogonal detectors to LoRA

Start from the complete right singular basis of the pretrained weight. The
leading nonzero right singular vectors of the trained LoRA update replace the
first detector directions. Successive Householder reflections align these
columns and complete the remaining orthonormal basis $H$. The default anchor
budget is 32 directions per projection. Define each effector from the original
weight as $l_i=W_0 h_i$, so

$$
W_0 = (W_0H)H^\top = \sum_i l_i h_i^\top.
$$

This preserves the original weight before any component is removed. The
detectors are orthogonal and the effectors generally are not. The LoRA update
defines the detector anchors. The frozen backbone defines their effectors.
The controls use the native detector basis and a seeded blockwise random
rotation. The full input basis includes the right nullspace for wide matrices.

## 4. Score each DEU

For each direction, measure its RMS output contribution over non-padding
tokens on the guide split:

$$
s_i=\sqrt{\mathbb E[(h_i^\top x)^2]}\,\|W_0h_i\|_2.
$$

The first factor measures detector activity and the second measures effector
strength. Components are ranked by this score. Optional interventions remove
individual components and record the signed change in the correct-label
margin. Those interventions measure a separate task effect.

## 5. Progressive pruning search

At each predeclared retention ratio, keep the highest-scoring components of
a candidate matrix. Order matrices by the fraction of squared component
scores removed, starting with the smallest fraction. Evaluate prefixes of
1, 4, 16, 64, and all eligible matrices. Unselected matrices remain dense.
Only factorized matrices whose storage is smaller than the original are
eligible. Select the smallest candidate passing the search accuracy threshold
and evaluate it on the official split. If the search rejects every candidate,
retain the intact LoRA model.

## 6. Reasoning reference implementation

`run_reasoning.py --mode stripv4` trains ordinary LoRA and then compares native,
random, and LoRA-guided backbone factors at predeclared retention ratios.
The implementation is in `stripv4_runtime.py`. Supply `--adapter_path` to
analyze an existing standard LoRA checkpoint instead of fitting a new adapter.

```bash
python run_reasoning.py --mode stripv4 --task_name arcc \
  --model_name_or_path meta-llama/Meta-Llama-3-8B \
  --lora_rank 32 --lora_alpha 64 --skip_plot \
  --output_dir outputs/stripv4/arcc
```

The runner reserves separate guide and search examples from the training split.
Guide examples rank components by detector activity times effector strength. Search examples
screen pruning candidates against the intact LoRA model. The default tolerance
is a loss of at most 2 percentage points of search accuracy. Among candidates
that pass and reduce factor size, the runner selects the smallest, breaking ties
by search accuracy. If none passes, it retains the intact LoRA model. Official
evaluation reports the intact model and the selected configuration.

`predictions.json` stores the selected model's predictions.
`stripv4_metrics.json` stores evaluation scores and pruning search results.
The structured log records each scheduled LoRA evaluation, guide intervention
evaluation, search evaluation, and final evaluation. Training and pruning share
the LoRA weights in memory.

`GPU_ID=1 bash cmd/stripv4_reasoning/run.sh` runs all eight cached reasoning
datasets. Each dataset starts with fresh rank-32 LoRA training before pruning.
Logs and outputs follow the STRIP directory structure. `predictions.json`
contains official evaluation predictions from the selected configuration, and
the batch summary under `outputs/summaries/` reports that accuracy.

## 7. Generation experiment

The launcher runs Natural Questions Open, GSM8K, and MBPP in that order. Launch the batch from the project root.

```bash
GPU_ID=1 bash cmd/stripv4_generation/run.sh
```

The launcher reads local Arrow caches for NQ-Open train/validation, GSM8K main train/test, and MBPP full train/test. It uses
Meta-Llama-3-8B, rank-32 ordinary LoRA on Q/K/V/O/Up/Down, and response-only
next-token training. The training split provides separate fit, guide, and
search examples. Periodic evaluation generates responses greedily from
prompt-only inputs. The log identifies the metric used for each task. NQ-Open scores normalized
exact match against any reference alias. GSM8K scores numeric final-answer
exact match using the last number after the final `####` delimiter, or the
last number of the continuation if the delimiter is absent. MBPP scores an
exact match of the parsed Python syntax tree against the reference solution.
It is a strict structural proxy and can reject functionally equivalent code.

Generation reuses the backbone rotation, DEU scoring, candidate search, and
quality gate from reasoning. The search gate uses the dataset's exact-match metric.
LoRA stays in memory between training and pruning. Outputs contain
`predictions.json` and `stripv4_metrics.json`. The batch summary reports the
selected model's official score. Logs and the retention plot are stored in
`logs/stripv4/generation/<dataset>/<run_id>/`.

For reasoning and generation, the retention plot fixes the final selected
basis and set of pruned matrices. It varies the retention ratio from 100%
to 5%, and reuses the official selected score at its corresponding ratio.
When the intact model is selected, the plot contains the 100% point.
