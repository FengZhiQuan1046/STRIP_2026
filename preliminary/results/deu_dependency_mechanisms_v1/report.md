# Interventional validation of multi-DEU dependency mechanisms

## Claim and scope

This experiment tests whether small, readable dependency rules predict unseen combinations of interventions. It does not use token-list semantic consistency or an LLM judge. Predictive fidelity is evidence about a proposed mechanism, not by itself a certificate of human interpretability or safe pruning.

## Equal-information follow-up

The best_single predictor uses fewer input variables than multi-source predictors. Its win counts do not establish that the dependency grouping itself is special. [Training-free conditional sufficiency, necessity, exhaustive minimality and same-size controls](../deu_group_sufficiency_v2/report.md) directly address that confound.

## Fixed design

- Use the existing adaptive Up/Down task graphs for Qwen3-4B, Qwen3-8B and Qwen3-14B (the existing proxy for requested 13B), across eight reasoning datasets. Choose up to six motifs per task: Up/Down target anchors across early/middle/late depth bands, ranked only by original discovery calibration edge strengths. Each motif has up to four upstream DEUs and up to three next-layer target DEUs. This is local motif validation, not validation of every member or the whole cross-layer graph. Omitted incoming edges are recorded.
- New prompts use the same run_reasoning stripv3 loader; exclude graph-discovery and earlier graph-interpretability case IDs. Per task: 16 training, 8 validation and 16 test prompts. These evaluation prompts are not used to select graphs or rules.
- Ablate upstream DEU contributions at all token positions by strengths in [0,1], retaining normal attention and gate computation. Record signed final-token and masked context-mean coefficients, downstream detector changes, answer margins and accuracy.
- Train on all single-source and pair-source binary ablations; select ridge regularization on separate validation prompts with those intervention masks. Test unseen triple/full-group masks and two partial-strength patterns on new test prompts. Separately test seen masks on new prompts. No higher-order/partial-strength outcomes fit rules.
- Candidate rules are mask_i, mask_i times clean normalized source coefficient (last/context mean), and pair products of these features. At most eight terms per predicted endpoint; forward feature selection uses training only. No intercept: the clean intervention predicts zero change. Store every equation, coefficient, scaling factor and validation-selected alpha. Rules describe responses under tested ablations, not complete natural-language semantics.
- dependency_pair permits only discovered parents per downstream target and pair terms among those parents; dependency_additive drops pair terms. independent_additive permits all parents but only additive terms. dense_pair permits all parents and pair terms. best_single chooses one source per endpoint by validation error. Three shuffled models preserve target indegree but randomize parent identity; dense rows may be unchanged, limiting topology conclusions. Each method uses the same eight-term cap and regularization grid; actual term counts are retained.
- Direct answer-margin rules use all parents for every multi-parent method: their equality across graph and shuffled variants is expected. They cannot establish graph-mediated output effects. downstream_bottleneck instead predicts answer change from the dependency model's predicted target changes, with a separate linear readout fit on observed training deltas. This bottleneck and selected-target patch-back are distinct mediation diagnostics.
- Patch-back restores the selected downstream final-token output coefficients during full parent ablation, on up to eight test prompts. It cannot restore unmeasured positions or pathways; recovery is not guaranteed and is not automatically a complete mediation estimate.
- Normalize target coefficient changes by clean training RMS; normalize margin changes by max(clean training RMS,1). relative RMSE divides prediction RMSE by zero-change prediction RMSE (below 1 is better than zero). Near-zero outcomes are flagged with null ratios. Paired 95% bootstrap intervals resample test prompts, keeping all masks within a prompt together. These are exploratory pointwise intervals without multiple-testing adjustment.
- Model complexity is bounded but rules remain empirical approximations. Stronger effects alone are not the score; held-out prediction and same-budget controls are the evidence. Clean task accuracy and raw margins remain available so functional fidelity is not confused with task correctness.
- Raw NPZ arrays are stored centrally under npz_artifacts/preliminary/results/deu_dependency_mechanisms_v1 and ignored by Git. JSON rules, per-prompt errors, figures and reports remain visible.

## Results

### Qwen3-4B

Status: `{'state': 'complete', 'motifs': 48}`

Completed 48 local motifs. [Rules and per-prompt errors](Qwen3-4B/summary.json).

![Held-out prediction](Qwen3-4B/heldout_prediction.png)

![Dependency controls](Qwen3-4B/dependency_controls.png)

![Downstream patch back](Qwen3-4B/downstream_patch_back.png)

| Comparator | Motifs where dependency rules have positive error-reduction CI |
|---|---:|
| independent_additive | 11/48 |
| dependency_additive | 12/48 |
| dense_pair | 1/48 |
| best_single | 38/48 |
| shuffled_0 | 34/48 |
| shuffled_1 | 40/48 |
| shuffled_2 | 30/48 |

| Motif | Shuffled changed edges (three seeds) | Fitted mechanism |
|---|---|---|
| arcc_up_proj_band0_L7 | {'shuffled_0': 4, 'shuffled_1': 0, 'shuffled_2': 4} | [equations](Qwen3-4B/arcc_up_proj_band0_L7/mechanism.md) |
| arcc_up_proj_band1_L23 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-4B/arcc_up_proj_band1_L23/mechanism.md) |
| arcc_up_proj_band2_L27 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 0} | [equations](Qwen3-4B/arcc_up_proj_band2_L27/mechanism.md) |
| arcc_down_proj_band0_L6 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 0} | [equations](Qwen3-4B/arcc_down_proj_band0_L6/mechanism.md) |
| arcc_down_proj_band1_L17 | {'shuffled_0': 4, 'shuffled_1': 4, 'shuffled_2': 2} | [equations](Qwen3-4B/arcc_down_proj_band1_L17/mechanism.md) |
| arcc_down_proj_band2_L34 | {'shuffled_0': 6, 'shuffled_1': 6, 'shuffled_2': 4} | [equations](Qwen3-4B/arcc_down_proj_band2_L34/mechanism.md) |
| arce_up_proj_band0_L1 | {'shuffled_0': 2, 'shuffled_1': 6, 'shuffled_2': 2} | [equations](Qwen3-4B/arce_up_proj_band0_L1/mechanism.md) |
| arce_up_proj_band1_L18 | {'shuffled_0': 0, 'shuffled_1': 6, 'shuffled_2': 4} | [equations](Qwen3-4B/arce_up_proj_band1_L18/mechanism.md) |
| arce_up_proj_band2_L30 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-4B/arce_up_proj_band2_L30/mechanism.md) |
| arce_down_proj_band0_L7 | {'shuffled_0': 8, 'shuffled_1': 2, 'shuffled_2': 4} | [equations](Qwen3-4B/arce_down_proj_band0_L7/mechanism.md) |
| arce_down_proj_band1_L21 | {'shuffled_0': 4, 'shuffled_1': 6, 'shuffled_2': 6} | [equations](Qwen3-4B/arce_down_proj_band1_L21/mechanism.md) |
| arce_down_proj_band2_L34 | {'shuffled_0': 4, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-4B/arce_down_proj_band2_L34/mechanism.md) |
| boolq_up_proj_band0_L7 | {'shuffled_0': 4, 'shuffled_1': 4, 'shuffled_2': 2} | [equations](Qwen3-4B/boolq_up_proj_band0_L7/mechanism.md) |
| boolq_up_proj_band1_L19 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-4B/boolq_up_proj_band1_L19/mechanism.md) |
| boolq_up_proj_band2_L34 | {'shuffled_0': 4, 'shuffled_1': 2, 'shuffled_2': 6} | [equations](Qwen3-4B/boolq_up_proj_band2_L34/mechanism.md) |
| boolq_down_proj_band0_L1 | {'shuffled_0': 6, 'shuffled_1': 8, 'shuffled_2': 6} | [equations](Qwen3-4B/boolq_down_proj_band0_L1/mechanism.md) |
| boolq_down_proj_band1_L23 | {'shuffled_0': 4, 'shuffled_1': 2, 'shuffled_2': 4} | [equations](Qwen3-4B/boolq_down_proj_band1_L23/mechanism.md) |
| boolq_down_proj_band2_L35 | {'shuffled_0': 4, 'shuffled_1': 6, 'shuffled_2': 6} | [equations](Qwen3-4B/boolq_down_proj_band2_L35/mechanism.md) |
| obqa_up_proj_band0_L7 | {'shuffled_0': 4, 'shuffled_1': 2, 'shuffled_2': 4} | [equations](Qwen3-4B/obqa_up_proj_band0_L7/mechanism.md) |
| obqa_up_proj_band1_L18 | {'shuffled_0': 2, 'shuffled_1': 6, 'shuffled_2': 6} | [equations](Qwen3-4B/obqa_up_proj_band1_L18/mechanism.md) |
| obqa_up_proj_band2_L35 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 0} | [equations](Qwen3-4B/obqa_up_proj_band2_L35/mechanism.md) |
| obqa_down_proj_band0_L6 | {'shuffled_0': 2, 'shuffled_1': 6, 'shuffled_2': 2} | [equations](Qwen3-4B/obqa_down_proj_band0_L6/mechanism.md) |
| obqa_down_proj_band1_L18 | {'shuffled_0': 2, 'shuffled_1': 8, 'shuffled_2': 4} | [equations](Qwen3-4B/obqa_down_proj_band1_L18/mechanism.md) |
| obqa_down_proj_band2_L30 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 0} | [equations](Qwen3-4B/obqa_down_proj_band2_L30/mechanism.md) |
| piqa_up_proj_band0_L1 | {'shuffled_0': 4, 'shuffled_1': 10, 'shuffled_2': 4} | [equations](Qwen3-4B/piqa_up_proj_band0_L1/mechanism.md) |
| piqa_up_proj_band1_L13 | {'shuffled_0': 2, 'shuffled_1': 0, 'shuffled_2': 4} | [equations](Qwen3-4B/piqa_up_proj_band1_L13/mechanism.md) |
| piqa_up_proj_band2_L33 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 2} | [equations](Qwen3-4B/piqa_up_proj_band2_L33/mechanism.md) |
| piqa_down_proj_band0_L7 | {'shuffled_0': 4, 'shuffled_1': 2, 'shuffled_2': 4} | [equations](Qwen3-4B/piqa_down_proj_band0_L7/mechanism.md) |
| piqa_down_proj_band1_L23 | {'shuffled_0': 4, 'shuffled_1': 2, 'shuffled_2': 4} | [equations](Qwen3-4B/piqa_down_proj_band1_L23/mechanism.md) |
| piqa_down_proj_band2_L24 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 0} | [equations](Qwen3-4B/piqa_down_proj_band2_L24/mechanism.md) |
| siqa_up_proj_band0_L7 | {'shuffled_0': 6, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-4B/siqa_up_proj_band0_L7/mechanism.md) |
| siqa_up_proj_band1_L23 | {'shuffled_0': 4, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-4B/siqa_up_proj_band1_L23/mechanism.md) |
| siqa_up_proj_band2_L25 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-4B/siqa_up_proj_band2_L25/mechanism.md) |
| siqa_down_proj_band0_L2 | {'shuffled_0': 0, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-4B/siqa_down_proj_band0_L2/mechanism.md) |
| siqa_down_proj_band1_L16 | {'shuffled_0': 2, 'shuffled_1': 6, 'shuffled_2': 4} | [equations](Qwen3-4B/siqa_down_proj_band1_L16/mechanism.md) |
| siqa_down_proj_band2_L35 | {'shuffled_0': 0, 'shuffled_1': 0, 'shuffled_2': 0} | [equations](Qwen3-4B/siqa_down_proj_band2_L35/mechanism.md) |
| winogrande_up_proj_band0_L7 | {'shuffled_0': 4, 'shuffled_1': 8, 'shuffled_2': 6} | [equations](Qwen3-4B/winogrande_up_proj_band0_L7/mechanism.md) |
| winogrande_up_proj_band1_L16 | {'shuffled_0': 4, 'shuffled_1': 2, 'shuffled_2': 4} | [equations](Qwen3-4B/winogrande_up_proj_band1_L16/mechanism.md) |
| winogrande_up_proj_band2_L34 | {'shuffled_0': 4, 'shuffled_1': 6, 'shuffled_2': 4} | [equations](Qwen3-4B/winogrande_up_proj_band2_L34/mechanism.md) |
| winogrande_down_proj_band0_L2 | {'shuffled_0': 2, 'shuffled_1': 6, 'shuffled_2': 4} | [equations](Qwen3-4B/winogrande_down_proj_band0_L2/mechanism.md) |
| winogrande_down_proj_band1_L23 | {'shuffled_0': 2, 'shuffled_1': 6, 'shuffled_2': 2} | [equations](Qwen3-4B/winogrande_down_proj_band1_L23/mechanism.md) |
| winogrande_down_proj_band2_L35 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 0} | [equations](Qwen3-4B/winogrande_down_proj_band2_L35/mechanism.md) |
| hellaswag_up_proj_band0_L7 | {'shuffled_0': 0, 'shuffled_1': 6, 'shuffled_2': 4} | [equations](Qwen3-4B/hellaswag_up_proj_band0_L7/mechanism.md) |
| hellaswag_up_proj_band1_L17 | {'shuffled_0': 0, 'shuffled_1': 4, 'shuffled_2': 2} | [equations](Qwen3-4B/hellaswag_up_proj_band1_L17/mechanism.md) |
| hellaswag_up_proj_band2_L35 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 2} | [equations](Qwen3-4B/hellaswag_up_proj_band2_L35/mechanism.md) |
| hellaswag_down_proj_band0_L2 | {'shuffled_0': 4, 'shuffled_1': 6, 'shuffled_2': 2} | [equations](Qwen3-4B/hellaswag_down_proj_band0_L2/mechanism.md) |
| hellaswag_down_proj_band1_L17 | {'shuffled_0': 4, 'shuffled_1': 2, 'shuffled_2': 4} | [equations](Qwen3-4B/hellaswag_down_proj_band1_L17/mechanism.md) |
| hellaswag_down_proj_band2_L24 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 0} | [equations](Qwen3-4B/hellaswag_down_proj_band2_L24/mechanism.md) |

These local pointwise comparisons do not establish that an entire graph is interpretable. Read the stored rules and failure cases, and check whether shuffled controls actually changed parent identities.

### Qwen3-8B

Status: `{'state': 'complete', 'motifs': 48}`

Completed 48 local motifs. [Rules and per-prompt errors](Qwen3-8B/summary.json).

![Held-out prediction](Qwen3-8B/heldout_prediction.png)

![Dependency controls](Qwen3-8B/dependency_controls.png)

![Downstream patch back](Qwen3-8B/downstream_patch_back.png)

| Comparator | Motifs where dependency rules have positive error-reduction CI |
|---|---:|
| independent_additive | 15/48 |
| dependency_additive | 16/48 |
| dense_pair | 3/48 |
| best_single | 37/48 |
| shuffled_0 | 24/48 |
| shuffled_1 | 41/48 |
| shuffled_2 | 23/48 |

| Motif | Shuffled changed edges (three seeds) | Fitted mechanism |
|---|---|---|
| arcc_up_proj_band0_L3 | {'shuffled_0': 0, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-8B/arcc_up_proj_band0_L3/mechanism.md) |
| arcc_up_proj_band1_L18 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-8B/arcc_up_proj_band1_L18/mechanism.md) |
| arcc_up_proj_band2_L35 | {'shuffled_0': 2, 'shuffled_1': 6, 'shuffled_2': 2} | [equations](Qwen3-8B/arcc_up_proj_band2_L35/mechanism.md) |
| arcc_down_proj_band0_L1 | {'shuffled_0': 4, 'shuffled_1': 8, 'shuffled_2': 6} | [equations](Qwen3-8B/arcc_down_proj_band0_L1/mechanism.md) |
| arcc_down_proj_band1_L22 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-8B/arcc_down_proj_band1_L22/mechanism.md) |
| arcc_down_proj_band2_L31 | {'shuffled_0': 0, 'shuffled_1': 2, 'shuffled_2': 0} | [equations](Qwen3-8B/arcc_down_proj_band2_L31/mechanism.md) |
| arce_up_proj_band0_L7 | {'shuffled_0': 6, 'shuffled_1': 4, 'shuffled_2': 2} | [equations](Qwen3-8B/arce_up_proj_band0_L7/mechanism.md) |
| arce_up_proj_band1_L16 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-8B/arce_up_proj_band1_L16/mechanism.md) |
| arce_up_proj_band2_L35 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 0} | [equations](Qwen3-8B/arce_up_proj_band2_L35/mechanism.md) |
| arce_down_proj_band0_L1 | {'shuffled_0': 4, 'shuffled_1': 6, 'shuffled_2': 2} | [equations](Qwen3-8B/arce_down_proj_band0_L1/mechanism.md) |
| arce_down_proj_band1_L15 | {'shuffled_0': 0, 'shuffled_1': 0, 'shuffled_2': 0} | [equations](Qwen3-8B/arce_down_proj_band1_L15/mechanism.md) |
| arce_down_proj_band2_L31 | {'shuffled_0': 0, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-8B/arce_down_proj_band2_L31/mechanism.md) |
| boolq_up_proj_band0_L7 | {'shuffled_0': 2, 'shuffled_1': 6, 'shuffled_2': 4} | [equations](Qwen3-8B/boolq_up_proj_band0_L7/mechanism.md) |
| boolq_up_proj_band1_L12 | {'shuffled_0': 6, 'shuffled_1': 2, 'shuffled_2': 6} | [equations](Qwen3-8B/boolq_up_proj_band1_L12/mechanism.md) |
| boolq_up_proj_band2_L24 | {'shuffled_0': 4, 'shuffled_1': 2, 'shuffled_2': 4} | [equations](Qwen3-8B/boolq_up_proj_band2_L24/mechanism.md) |
| boolq_down_proj_band0_L2 | {'shuffled_0': 4, 'shuffled_1': 6, 'shuffled_2': 2} | [equations](Qwen3-8B/boolq_down_proj_band0_L2/mechanism.md) |
| boolq_down_proj_band1_L17 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-8B/boolq_down_proj_band1_L17/mechanism.md) |
| boolq_down_proj_band2_L35 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 2} | [equations](Qwen3-8B/boolq_down_proj_band2_L35/mechanism.md) |
| obqa_up_proj_band0_L3 | {'shuffled_0': 0, 'shuffled_1': 0, 'shuffled_2': 0} | [equations](Qwen3-8B/obqa_up_proj_band0_L3/mechanism.md) |
| obqa_up_proj_band1_L20 | {'shuffled_0': 6, 'shuffled_1': 4, 'shuffled_2': 6} | [equations](Qwen3-8B/obqa_up_proj_band1_L20/mechanism.md) |
| obqa_up_proj_band2_L35 | {'shuffled_0': 2, 'shuffled_1': 6, 'shuffled_2': 4} | [equations](Qwen3-8B/obqa_up_proj_band2_L35/mechanism.md) |
| obqa_down_proj_band0_L3 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-8B/obqa_down_proj_band0_L3/mechanism.md) |
| obqa_down_proj_band1_L19 | {'shuffled_0': 0, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-8B/obqa_down_proj_band1_L19/mechanism.md) |
| obqa_down_proj_band2_L35 | {'shuffled_0': 0, 'shuffled_1': 2, 'shuffled_2': 0} | [equations](Qwen3-8B/obqa_down_proj_band2_L35/mechanism.md) |
| piqa_up_proj_band0_L3 | {'shuffled_0': 4, 'shuffled_1': 2, 'shuffled_2': 6} | [equations](Qwen3-8B/piqa_up_proj_band0_L3/mechanism.md) |
| piqa_up_proj_band1_L17 | {'shuffled_0': 4, 'shuffled_1': 6, 'shuffled_2': 4} | [equations](Qwen3-8B/piqa_up_proj_band1_L17/mechanism.md) |
| piqa_up_proj_band2_L24 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-8B/piqa_up_proj_band2_L24/mechanism.md) |
| piqa_down_proj_band0_L2 | {'shuffled_0': 4, 'shuffled_1': 4, 'shuffled_2': 0} | [equations](Qwen3-8B/piqa_down_proj_band0_L2/mechanism.md) |
| piqa_down_proj_band1_L20 | {'shuffled_0': 0, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-8B/piqa_down_proj_band1_L20/mechanism.md) |
| piqa_down_proj_band2_L31 | {'shuffled_0': 4, 'shuffled_1': 6, 'shuffled_2': 2} | [equations](Qwen3-8B/piqa_down_proj_band2_L31/mechanism.md) |
| siqa_up_proj_band0_L3 | {'shuffled_0': 4, 'shuffled_1': 6, 'shuffled_2': 6} | [equations](Qwen3-8B/siqa_up_proj_band0_L3/mechanism.md) |
| siqa_up_proj_band1_L16 | {'shuffled_0': 4, 'shuffled_1': 2, 'shuffled_2': 4} | [equations](Qwen3-8B/siqa_up_proj_band1_L16/mechanism.md) |
| siqa_up_proj_band2_L34 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-8B/siqa_up_proj_band2_L34/mechanism.md) |
| siqa_down_proj_band0_L2 | {'shuffled_0': 4, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-8B/siqa_down_proj_band0_L2/mechanism.md) |
| siqa_down_proj_band1_L19 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-8B/siqa_down_proj_band1_L19/mechanism.md) |
| siqa_down_proj_band2_L35 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-8B/siqa_down_proj_band2_L35/mechanism.md) |
| winogrande_up_proj_band0_L7 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-8B/winogrande_up_proj_band0_L7/mechanism.md) |
| winogrande_up_proj_band1_L17 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-8B/winogrande_up_proj_band1_L17/mechanism.md) |
| winogrande_up_proj_band2_L35 | {'shuffled_0': 4, 'shuffled_1': 6, 'shuffled_2': 6} | [equations](Qwen3-8B/winogrande_up_proj_band2_L35/mechanism.md) |
| winogrande_down_proj_band0_L2 | {'shuffled_0': 4, 'shuffled_1': 6, 'shuffled_2': 2} | [equations](Qwen3-8B/winogrande_down_proj_band0_L2/mechanism.md) |
| winogrande_down_proj_band1_L23 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-8B/winogrande_down_proj_band1_L23/mechanism.md) |
| winogrande_down_proj_band2_L35 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 2} | [equations](Qwen3-8B/winogrande_down_proj_band2_L35/mechanism.md) |
| hellaswag_up_proj_band0_L3 | {'shuffled_0': 6, 'shuffled_1': 6, 'shuffled_2': 6} | [equations](Qwen3-8B/hellaswag_up_proj_band0_L3/mechanism.md) |
| hellaswag_up_proj_band1_L18 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-8B/hellaswag_up_proj_band1_L18/mechanism.md) |
| hellaswag_up_proj_band2_L35 | {'shuffled_0': 0, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-8B/hellaswag_up_proj_band2_L35/mechanism.md) |
| hellaswag_down_proj_band0_L2 | {'shuffled_0': 6, 'shuffled_1': 6, 'shuffled_2': 6} | [equations](Qwen3-8B/hellaswag_down_proj_band0_L2/mechanism.md) |
| hellaswag_down_proj_band1_L14 | {'shuffled_0': 4, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-8B/hellaswag_down_proj_band1_L14/mechanism.md) |
| hellaswag_down_proj_band2_L34 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-8B/hellaswag_down_proj_band2_L34/mechanism.md) |

These local pointwise comparisons do not establish that an entire graph is interpretable. Read the stored rules and failure cases, and check whether shuffled controls actually changed parent identities.

### Qwen3-14B

Status: `{'state': 'complete', 'motifs': 48}`

Completed 48 local motifs. [Rules and per-prompt errors](Qwen3-14B/summary.json).

![Held-out prediction](Qwen3-14B/heldout_prediction.png)

![Dependency controls](Qwen3-14B/dependency_controls.png)

![Downstream patch back](Qwen3-14B/downstream_patch_back.png)

| Comparator | Motifs where dependency rules have positive error-reduction CI |
|---|---:|
| independent_additive | 12/48 |
| dependency_additive | 13/48 |
| dense_pair | 5/48 |
| best_single | 33/48 |
| shuffled_0 | 21/48 |
| shuffled_1 | 39/48 |
| shuffled_2 | 23/48 |

| Motif | Shuffled changed edges (three seeds) | Fitted mechanism |
|---|---|---|
| arcc_up_proj_band0_L7 | {'shuffled_0': 6, 'shuffled_1': 4, 'shuffled_2': 6} | [equations](Qwen3-14B/arcc_up_proj_band0_L7/mechanism.md) |
| arcc_up_proj_band1_L19 | {'shuffled_0': 4, 'shuffled_1': 4, 'shuffled_2': 6} | [equations](Qwen3-14B/arcc_up_proj_band1_L19/mechanism.md) |
| arcc_up_proj_band2_L31 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-14B/arcc_up_proj_band2_L31/mechanism.md) |
| arcc_down_proj_band0_L2 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-14B/arcc_down_proj_band0_L2/mechanism.md) |
| arcc_down_proj_band1_L17 | {'shuffled_0': 4, 'shuffled_1': 6, 'shuffled_2': 4} | [equations](Qwen3-14B/arcc_down_proj_band1_L17/mechanism.md) |
| arcc_down_proj_band2_L39 | {'shuffled_0': 4, 'shuffled_1': 6, 'shuffled_2': 2} | [equations](Qwen3-14B/arcc_down_proj_band2_L39/mechanism.md) |
| arce_up_proj_band0_L2 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-14B/arce_up_proj_band0_L2/mechanism.md) |
| arce_up_proj_band1_L20 | {'shuffled_0': 0, 'shuffled_1': 4, 'shuffled_2': 2} | [equations](Qwen3-14B/arce_up_proj_band1_L20/mechanism.md) |
| arce_up_proj_band2_L38 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-14B/arce_up_proj_band2_L38/mechanism.md) |
| arce_down_proj_band0_L2 | {'shuffled_0': 0, 'shuffled_1': 0, 'shuffled_2': 0} | [equations](Qwen3-14B/arce_down_proj_band0_L2/mechanism.md) |
| arce_down_proj_band1_L20 | {'shuffled_0': 4, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-14B/arce_down_proj_band1_L20/mechanism.md) |
| arce_down_proj_band2_L39 | {'shuffled_0': 4, 'shuffled_1': 4, 'shuffled_2': 2} | [equations](Qwen3-14B/arce_down_proj_band2_L39/mechanism.md) |
| boolq_up_proj_band0_L7 | {'shuffled_0': 4, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-14B/boolq_up_proj_band0_L7/mechanism.md) |
| boolq_up_proj_band1_L19 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 4} | [equations](Qwen3-14B/boolq_up_proj_band1_L19/mechanism.md) |
| boolq_up_proj_band2_L38 | {'shuffled_0': 2, 'shuffled_1': 0, 'shuffled_2': 2} | [equations](Qwen3-14B/boolq_up_proj_band2_L38/mechanism.md) |
| boolq_down_proj_band0_L2 | {'shuffled_0': 0, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-14B/boolq_down_proj_band0_L2/mechanism.md) |
| boolq_down_proj_band1_L18 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 0} | [equations](Qwen3-14B/boolq_down_proj_band1_L18/mechanism.md) |
| boolq_down_proj_band2_L38 | {'shuffled_0': 0, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-14B/boolq_down_proj_band2_L38/mechanism.md) |
| obqa_up_proj_band0_L7 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-14B/obqa_up_proj_band0_L7/mechanism.md) |
| obqa_up_proj_band1_L20 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-14B/obqa_up_proj_band1_L20/mechanism.md) |
| obqa_up_proj_band2_L39 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-14B/obqa_up_proj_band2_L39/mechanism.md) |
| obqa_down_proj_band0_L2 | {'shuffled_0': 0, 'shuffled_1': 0, 'shuffled_2': 0} | [equations](Qwen3-14B/obqa_down_proj_band0_L2/mechanism.md) |
| obqa_down_proj_band1_L23 | {'shuffled_0': 0, 'shuffled_1': 2, 'shuffled_2': 0} | [equations](Qwen3-14B/obqa_down_proj_band1_L23/mechanism.md) |
| obqa_down_proj_band2_L39 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-14B/obqa_down_proj_band2_L39/mechanism.md) |
| piqa_up_proj_band0_L7 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 2} | [equations](Qwen3-14B/piqa_up_proj_band0_L7/mechanism.md) |
| piqa_up_proj_band1_L20 | {'shuffled_0': 2, 'shuffled_1': 6, 'shuffled_2': 6} | [equations](Qwen3-14B/piqa_up_proj_band1_L20/mechanism.md) |
| piqa_up_proj_band2_L27 | {'shuffled_0': 4, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-14B/piqa_up_proj_band2_L27/mechanism.md) |
| piqa_down_proj_band0_L2 | {'shuffled_0': 4, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-14B/piqa_down_proj_band0_L2/mechanism.md) |
| piqa_down_proj_band1_L22 | {'shuffled_0': 4, 'shuffled_1': 6, 'shuffled_2': 6} | [equations](Qwen3-14B/piqa_down_proj_band1_L22/mechanism.md) |
| piqa_down_proj_band2_L27 | {'shuffled_0': 0, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-14B/piqa_down_proj_band2_L27/mechanism.md) |
| siqa_up_proj_band0_L7 | {'shuffled_0': 0, 'shuffled_1': 0, 'shuffled_2': 0} | [equations](Qwen3-14B/siqa_up_proj_band0_L7/mechanism.md) |
| siqa_up_proj_band1_L21 | {'shuffled_0': 6, 'shuffled_1': 6, 'shuffled_2': 4} | [equations](Qwen3-14B/siqa_up_proj_band1_L21/mechanism.md) |
| siqa_up_proj_band2_L38 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-14B/siqa_up_proj_band2_L38/mechanism.md) |
| siqa_down_proj_band0_L2 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-14B/siqa_down_proj_band0_L2/mechanism.md) |
| siqa_down_proj_band1_L21 | {'shuffled_0': 4, 'shuffled_1': 6, 'shuffled_2': 6} | [equations](Qwen3-14B/siqa_down_proj_band1_L21/mechanism.md) |
| siqa_down_proj_band2_L39 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 2} | [equations](Qwen3-14B/siqa_down_proj_band2_L39/mechanism.md) |
| winogrande_up_proj_band0_L7 | {'shuffled_0': 0, 'shuffled_1': 2, 'shuffled_2': 0} | [equations](Qwen3-14B/winogrande_up_proj_band0_L7/mechanism.md) |
| winogrande_up_proj_band1_L20 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-14B/winogrande_up_proj_band1_L20/mechanism.md) |
| winogrande_up_proj_band2_L37 | {'shuffled_0': 4, 'shuffled_1': 8, 'shuffled_2': 6} | [equations](Qwen3-14B/winogrande_up_proj_band2_L37/mechanism.md) |
| winogrande_down_proj_band0_L2 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-14B/winogrande_down_proj_band0_L2/mechanism.md) |
| winogrande_down_proj_band1_L18 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 2} | [equations](Qwen3-14B/winogrande_down_proj_band1_L18/mechanism.md) |
| winogrande_down_proj_band2_L37 | {'shuffled_0': 2, 'shuffled_1': 8, 'shuffled_2': 4} | [equations](Qwen3-14B/winogrande_down_proj_band2_L37/mechanism.md) |
| hellaswag_up_proj_band0_L7 | {'shuffled_0': 4, 'shuffled_1': 0, 'shuffled_2': 4} | [equations](Qwen3-14B/hellaswag_up_proj_band0_L7/mechanism.md) |
| hellaswag_up_proj_band1_L21 | {'shuffled_0': 4, 'shuffled_1': 4, 'shuffled_2': 4} | [equations](Qwen3-14B/hellaswag_up_proj_band1_L21/mechanism.md) |
| hellaswag_up_proj_band2_L39 | {'shuffled_0': 2, 'shuffled_1': 4, 'shuffled_2': 2} | [equations](Qwen3-14B/hellaswag_up_proj_band2_L39/mechanism.md) |
| hellaswag_down_proj_band0_L2 | {'shuffled_0': 2, 'shuffled_1': 6, 'shuffled_2': 6} | [equations](Qwen3-14B/hellaswag_down_proj_band0_L2/mechanism.md) |
| hellaswag_down_proj_band1_L22 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 2} | [equations](Qwen3-14B/hellaswag_down_proj_band1_L22/mechanism.md) |
| hellaswag_down_proj_band2_L39 | {'shuffled_0': 2, 'shuffled_1': 2, 'shuffled_2': 0} | [equations](Qwen3-14B/hellaswag_down_proj_band2_L39/mechanism.md) |

These local pointwise comparisons do not establish that an entire graph is interpretable. Read the stored rules and failure cases, and check whether shuffled controls actually changed parent identities.
