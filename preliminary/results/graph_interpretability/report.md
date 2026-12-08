# Exploratory semantic and functional diagnostics of adaptive Up/Down graphs

## Relationship to the NaNA reference

NaNA Section 2.2 interprets static vocabulary projections of Up right singular vectors and Down left singular vectors. Appendix E.2 / Figure 9 uses GPT-4o-mini to rate semantic consistency on both signs. Appendix K.1 analyzes highly interpretable detectors and effectors. Reference-aligned member interpretation is pending for this experiment.

The results below use contextual ablation readouts, a local Qwen3-4B judge, keyword labels, and intervention diagnostics. Their existing scores retain the original exploratory protocol. [Reference-aligned protocol](../../nana_interpretability_protocol.md) · [Reference PDF](../../../reference/5974_SVD_as_a_Fast_Interpretab.pdf)

Graph membership is frozen from the earlier adaptive experiment. New examples are sampled from the same STRIPv3 loader, excluding all original graph-building and graph-evaluation IDs. Each of eight datasets contributes 32 fresh calibration and 32 fresh test examples. Graph selection and validation therefore use separate examples.

Five concept labels are reproducible keyword rules: negation, quantity, time, physical vocabulary, and social vocabulary. They are exploratory lexical labels. A concept selects one graph and one activation orientation on fresh calibration data only. Activation averages absolute detector coefficients normalized by calibration RMS, first within each layer and then across layers.

Causal tests remove the graph at all positions. Three independently sampled controls match its node count in every layer and projection and exclude every task graph member. Each individual member is tested on the same eight fresh task examples as the group token readout.

Controlled negation tests contain 12 factual categories, positive and negated forms, and swapped answer orders: 48 prompts total. Targets are known from construction. These measure sensitivity to negation across these templates. Patch-back restores clean detector coefficients at the final position of every removed graph projection. Earlier positions remain ablated. This is a within-example rescue test. Cross-example interchange is a separate experiment.

A fixed local Qwen3-4B judge rates causal top-20 token lists with a High/Medium/Low rubric. These ratings use an exploratory judge and include self-evaluation for 4B. Large group effects and token coherence alone do not establish semantic specificity.

## Qwen3-4B

| Graph task | Members | Test margin drop | Matched drop | Negation selectivity | Group rescue | Contextual High members (local judge) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arcc | 851 | +3.9586 | +0.1608 | -0.7931 | +0.1128 | 57 |
| arce | 848 | +3.8905 | +0.1230 | +0.4912 | -0.1789 | 66 |
| boolq | 851 | +3.6786 | +0.2291 | -1.7007 | -0.0742 | 45 |
| obqa | 853 | +3.5321 | +0.0314 | -1.0397 | +0.1120 | 53 |
| piqa | 854 | +3.6920 | +0.1950 | -0.8989 | +0.1587 | 52 |
| siqa | 848 | +3.6657 | -0.0149 | -1.3004 | +0.0916 | 67 |
| winogrande | 849 | +3.7008 | +0.1535 | -0.8707 | +0.3580 | 68 |
| hellaswag | 852 | +3.9860 | +0.3724 | -0.8280 | +0.1499 | 65 |

Negation selectivity is the paired difference between negated and positive margin drops, after subtracting the same contrast for the matched control. Positive values indicate greater relative effect on negated questions. Rescue is the reduction in absolute margin error after final-position patch-back.

| Concept | Calibration-selected graph | Calibration AUROC | Test AUROC | Test positives / negatives |
| --- | --- | ---: | ---: | --- |
| negation | obqa | 0.755 | 0.746 | 38 / 218 |
| quantity | siqa | 0.792 | 0.753 | 83 / 173 |
| time | arce | 0.734 | 0.667 | 60 / 196 |
| physical | arcc | 0.638 | 0.676 | 57 / 199 |
| social | siqa | 0.675 | 0.638 | 57 / 199 |

AUROC 0.5 corresponds to chance ranking. Global AUROC can reflect dataset differences. The causal heatmap uses within-dataset concept contrasts with at least two positive and two negative examples.

[Raw causal tests](Qwen3-4B/causal_tests.json) · [Concept selection](Qwen3-4B/concept_discovery.json) · [New sample IDs and labels](Qwen3-4B/cases.json) · [Controlled pairs](Qwen3-4B/minimal_pairs.json)

[Group, single-member and rescue figure](Qwen3-4B/causal_validation.png) · [Concept selectivity heatmap](Qwen3-4B/concept_selectivity.png) · [Concept prediction figure](Qwen3-4B/concept_prediction.png)

[Token lists and fixed-judge semantic ratings](Qwen3-4B/semantic_judge.json)

Groups with a High token rating while all individuals and the matched group lack a High rating: **0/8**. This is an exploratory contextual group criterion. Static reference-aligned member scores are pending.

## Qwen3-8B

| Graph task | Members | Test margin drop | Matched drop | Negation selectivity | Group rescue | Contextual High members (local judge) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arcc | 855 | +4.2701 | +0.0003 | -0.5369 | +0.4439 | 76 |
| arce | 856 | +4.1084 | -0.0514 | +0.4317 | -0.0702 | 78 |
| boolq | 857 | +4.0660 | +0.0864 | -0.4893 | +0.0028 | 56 |
| obqa | 847 | +4.1010 | +0.0095 | +0.6534 | +0.1994 | 77 |
| piqa | 850 | +4.2057 | -0.0251 | -0.0558 | +0.0628 | 69 |
| siqa | 855 | +4.0076 | +0.1072 | +0.3362 | +0.2094 | 87 |
| winogrande | 858 | +4.3578 | +0.1001 | +0.8553 | +0.2484 | 81 |
| hellaswag | 851 | +4.3693 | -0.0117 | -0.1711 | +0.0320 | 103 |

Negation selectivity is the paired difference between negated and positive margin drops, after subtracting the same contrast for the matched control. Positive values indicate greater relative effect on negated questions. Rescue is the reduction in absolute margin error after final-position patch-back.

| Concept | Calibration-selected graph | Calibration AUROC | Test AUROC | Test positives / negatives |
| --- | --- | ---: | ---: | --- |
| negation | obqa | 0.753 | 0.747 | 38 / 218 |
| quantity | siqa | 0.792 | 0.730 | 83 / 173 |
| time | arcc | 0.718 | 0.696 | 60 / 196 |
| physical | arce | 0.653 | 0.658 | 57 / 199 |
| social | siqa | 0.685 | 0.633 | 57 / 199 |

AUROC 0.5 corresponds to chance ranking. Global AUROC can reflect dataset differences. The causal heatmap uses within-dataset concept contrasts with at least two positive and two negative examples.

[Raw causal tests](Qwen3-8B/causal_tests.json) · [Concept selection](Qwen3-8B/concept_discovery.json) · [New sample IDs and labels](Qwen3-8B/cases.json) · [Controlled pairs](Qwen3-8B/minimal_pairs.json)

[Group, single-member and rescue figure](Qwen3-8B/causal_validation.png) · [Concept selectivity heatmap](Qwen3-8B/concept_selectivity.png) · [Concept prediction figure](Qwen3-8B/concept_prediction.png)

[Token lists and fixed-judge semantic ratings](Qwen3-8B/semantic_judge.json)

Groups with a High token rating while all individuals and the matched group lack a High rating: **0/8**. This is an exploratory contextual group criterion. Static reference-aligned member scores are pending.

## Qwen3-14B

| Graph task | Members | Test margin drop | Matched drop | Negation selectivity | Group rescue | Contextual High members (local judge) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arcc | 946 | +4.0939 | +0.0400 | -0.2904 | +0.2141 | 71 |
| arce | 948 | +4.2015 | +0.0124 | -0.6660 | -0.0712 | 70 |
| boolq | 946 | +4.4304 | +0.1395 | -0.2243 | -0.0243 | 18 |
| obqa | 945 | +4.1367 | -0.0378 | +0.2814 | -0.2464 | 53 |
| piqa | 944 | +4.2053 | +0.0077 | -0.4830 | +0.5426 | 54 |
| siqa | 942 | +4.0563 | +0.0062 | -1.2947 | +0.3156 | 36 |
| winogrande | 944 | +4.1335 | -0.0048 | +0.0617 | +0.4646 | 81 |
| hellaswag | 943 | +4.2520 | +0.0405 | -0.2421 | -0.0737 | 49 |

Negation selectivity is the paired difference between negated and positive margin drops, after subtracting the same contrast for the matched control. Positive values indicate greater relative effect on negated questions. Rescue is the reduction in absolute margin error after final-position patch-back.

| Concept | Calibration-selected graph | Calibration AUROC | Test AUROC | Test positives / negatives |
| --- | --- | ---: | ---: | --- |
| negation | obqa | 0.774 | 0.755 | 38 / 218 |
| quantity | siqa | 0.794 | 0.773 | 83 / 173 |
| time | arcc | 0.740 | 0.700 | 60 / 196 |
| physical | arcc | 0.633 | 0.693 | 57 / 199 |
| social | hellaswag | 0.726 | 0.720 | 57 / 199 |

AUROC 0.5 corresponds to chance ranking. Global AUROC can reflect dataset differences. The causal heatmap uses within-dataset concept contrasts with at least two positive and two negative examples.

[Raw causal tests](Qwen3-14B/causal_tests.json) · [Concept selection](Qwen3-14B/concept_discovery.json) · [New sample IDs and labels](Qwen3-14B/cases.json) · [Controlled pairs](Qwen3-14B/minimal_pairs.json)

[Group, single-member and rescue figure](Qwen3-14B/causal_validation.png) · [Concept selectivity heatmap](Qwen3-14B/concept_selectivity.png) · [Concept prediction figure](Qwen3-14B/concept_prediction.png)

[Token lists and fixed-judge semantic ratings](Qwen3-14B/semantic_judge.json)

Groups with a High token rating while all individuals and the matched group lack a High rating: **0/8**. This is an exploratory contextual group criterion. Static reference-aligned member scores are pending.

