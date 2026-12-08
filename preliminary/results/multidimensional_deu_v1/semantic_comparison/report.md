# Does a DEU group reveal more semantic structure than a single DEU?

This extension tests fixed candidates from multidimensional_deu_v1. It does not redefine interpretability as accuracy. The evidence is semantic decodability, semantic-specific causal transfer, dimensionality controls and the original paper-aligned geometry. A negative or mixed result is retained.

## Prespecified protocol

- Three checkpoints: Qwen3-4B, Qwen3-8B and Qwen3-14B (the preceding experiment's proxy for the requested 13B). All 16 selected task/module candidates are evaluated without selecting candidates by new test outcomes.
- Controlled variables: resulting weekday (7 classes) and resulting month (12 classes) after a modular calendar shift. Ground truth follows calendar arithmetic, without keyword or model-judge labels. Two training templates, one validation template and two unseen test templates share arithmetic combinations: this tests template generalization, not unseen arithmetic combinations.
- Each matched pair changes only the starting weekday/month; offset, question template and option order remain fixed. Options are independently permuted per template/arithmetic pair using fixed seeds; each recipient/donor pair shares its order. Test templates also use new option permutations. These are linguistic-template and ground-truth controls, not a claim of complete nuisance elimination.
- Every representation uses a standardized linear ridge classifier with the same validation-selected alpha grid. Best single and top-two original group members are ranked on validation accuracy; test labels never choose members, alpha or candidates. full_group has more dimensions; joint_plane vs top2_singles and random_plane are the equal-dimensional comparisons.
- Three random 2D planes are drawn inside the group. Three nonmember groups have matching layer/module/member count, excluding all selected candidate members; they are size controls, not singular-value/energy-matched controls. Their full-dimensional probes and patches test group specificity relative to other directions outside the selected candidate union; some controls can belong to other parts of the original graph.
- Causal donor patching transplants signed coefficients at the final prompt token. Up to 48 matched pairs per domain/candidate are sampled using a fixed seed, across unseen templates. Positive donor-minus-recipient logit shift is the primary directional outcome. The single-DEU causal comparator is selected by validation semantic-decoding accuracy, not optimized for causal effect. Donor-answer rate and a subset where both clean answers are correct are also retained.
- Paired 95% percentile-bootstrap intervals resample arithmetic-pair clusters (2,000 replicates), pooling duplicate templates/twins within clusters. These are pointwise exploratory intervals, without correction across candidates/domains; positive intervals are evidence on these data, not a universal proof.
- Identity self-patching provides the clean baseline. Rotating the same two-dimensional plane by 0.731 radians should preserve the intervention. This verifies implementation invariance, rather than assessing a different pruning strategy.
- The eight original reasoning datasets are additionally re-probed with 16 training / 16 validation / 32 test cases per task, using their original answer-option labels. Those results are answer-information diagnostics, not an independent semantic-interpretability definition.
- All cases, selected members, predictions, individual intervention outcomes, confidence intervals and local geometry are retained. NPZ arrays use the central ignored npz_artifacts directory.

## Results

### Qwen3-4B

Run status: `{'state': 'complete'}`. Figures can contain pending entries until completion.

Clean-model held-out option accuracy: weekday: 0.173; month: 0.099.

Semantic-decoding comparisons with pointwise positive joint-minus-single intervals: **0/32**. Directional-patching comparisons with positive joint-minus-single intervals: **3/32**. These counts do not account for multiple comparisons.

Both semantic-decoding and causal advantage over the selected single DEU: **0/32**. Also exceeding all three random-plane and all three nonmember controls on both outcomes: **0/32**. Validation competence above chance: {'weekday': {'validation_accuracy': 0.14285714285714288, 'chance': 0.14285714285714285, 'advantage_ci95': [-0.06122448979591834, 0.07142857142857145], 'above_chance': False}, 'month': {'validation_accuracy': 0.09027777777777776, 'chance': 0.08333333333333333, 'advantage_ci95': [-0.020833333333333336, 0.03819444444444445], 'above_chance': False}}. See [paired evidence details](Qwen3-4B/evidence_summary.json).

![Semantic comparisons](Qwen3-4B/semantic_comparison.png)

![Paired differences](Qwen3-4B/joint_vs_single_intervals.png)

![Dimension and membership controls](Qwen3-4B/dimension_and_membership_controls.png)

Raw [semantic probes](Qwen3-4B/semantic_probes.json), [interventions](Qwen3-4B/semantic_interventions.json), [controlled-distribution geometry](Qwen3-4B/semantic_geometry.json), and [reasoning answer probes](Qwen3-4B/reasoning_probes.json).

### Qwen3-8B

Run status: `{'state': 'complete'}`. Figures can contain pending entries until completion.

Clean-model held-out option accuracy: weekday: 0.240; month: 0.139.

Semantic-decoding comparisons with pointwise positive joint-minus-single intervals: **0/32**. Directional-patching comparisons with positive joint-minus-single intervals: **1/32**. These counts do not account for multiple comparisons.

Both semantic-decoding and causal advantage over the selected single DEU: **0/32**. Also exceeding all three random-plane and all three nonmember controls on both outcomes: **0/32**. Validation competence above chance: {'weekday': {'validation_accuracy': 0.14285714285714288, 'chance': 0.14285714285714285, 'advantage_ci95': [-0.06122448979591834, 0.07142857142857145], 'above_chance': False}, 'month': {'validation_accuracy': 0.08680555555555555, 'chance': 0.08333333333333333, 'advantage_ci95': [-0.024305555555555556, 0.034722222222222224], 'above_chance': False}}. See [paired evidence details](Qwen3-8B/evidence_summary.json).

![Semantic comparisons](Qwen3-8B/semantic_comparison.png)

![Paired differences](Qwen3-8B/joint_vs_single_intervals.png)

![Dimension and membership controls](Qwen3-8B/dimension_and_membership_controls.png)

Raw [semantic probes](Qwen3-8B/semantic_probes.json), [interventions](Qwen3-8B/semantic_interventions.json), [controlled-distribution geometry](Qwen3-8B/semantic_geometry.json), and [reasoning answer probes](Qwen3-8B/reasoning_probes.json).

### Qwen3-14B

Run status: `{'state': 'complete'}`. Figures can contain pending entries until completion.

Clean-model held-out option accuracy: weekday: 0.153; month: 0.113.

Semantic-decoding comparisons with pointwise positive joint-minus-single intervals: **0/32**. Directional-patching comparisons with positive joint-minus-single intervals: **1/32**. These counts do not account for multiple comparisons.

Both semantic-decoding and causal advantage over the selected single DEU: **0/32**. Also exceeding all three random-plane and all three nonmember controls on both outcomes: **0/32**. Validation competence above chance: {'weekday': {'validation_accuracy': 0.14285714285714288, 'chance': 0.14285714285714285, 'advantage_ci95': [-0.06122448979591834, 0.07142857142857145], 'above_chance': False}, 'month': {'validation_accuracy': 0.06597222222222221, 'chance': 0.08333333333333333, 'advantage_ci95': [-0.041666666666666664, 0.01388888888888888], 'above_chance': False}}. See [paired evidence details](Qwen3-14B/evidence_summary.json).

![Semantic comparisons](Qwen3-14B/semantic_comparison.png)

![Paired differences](Qwen3-14B/joint_vs_single_intervals.png)

![Dimension and membership controls](Qwen3-14B/dimension_and_membership_controls.png)

Raw [semantic probes](Qwen3-14B/semantic_probes.json), [interventions](Qwen3-14B/semantic_interventions.json), [controlled-distribution geometry](Qwen3-14B/semantic_geometry.json), and [reasoning answer probes](Qwen3-14B/reasoning_probes.json).

## Interpretation

Calendar interventions are inconclusive if the clean model cannot reliably answer the controlled questions under forced option-logit scoring. A competence safeguard, added after observing the initial 4B baseline, checks whether the validation accuracy-minus-chance cluster-bootstrap interval is positive; this is reported separately in model_competence.json and must not be described as preregistered. Low baseline performance does not establish that the graph lacks semantic information.

Evidence for a more informative multidimensional semantic representation requires joint decoding to improve over the selected single DEU, directional patching to outperform that single DEU, and equal-dimensional controls to fail to explain the advantage. Even that is restricted to the tested concept, distribution and local group. A single DEU may already encode a multiclass variable; linear-probe failure does not prove it lacks all information. No automatic claim that the whole cross-layer graph is interpretable, all members are individually uninterpretable, or all nonmembers are safe to prune is made.
