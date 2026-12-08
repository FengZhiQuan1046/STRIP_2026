# Local dependency mechanism

Motif: `piqa_up_proj_band1_L13`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (12, 'down_proj', 3) | 1.38504 | 1.02381 |
| 1 | (12, 'up_proj', 3) | 5.59736 | 1.5913 |
| 2 | (12, 'down_proj', 0) | 2.08274 | 2.69896 |
| 3 | (12, 'down_proj', 13) | 0.873187 | 0.339359 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (13, 'up_proj', 1)

`predicted normalized change = -0.468193 (m_0 L_0) -0.160995 (m_1 L_1) -0.130618 (m_2 L_2) -0.0946543 (m_3 L_3) +0.0389575 (m_1 m_2) -0.0251662 (m_1 m_3 L_1 L_3) +0.0121264 (m_1 m_3 C_1 C_3) +0.00916243 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (13, 'down_proj', 0)

`predicted normalized change = -0.714942 (m_2 L_2) +0.388466 (m_0 L_0) +0.244818 (m_3 L_3) +0.226655 (m_1 L_1) -0.100932 (m_2 C_2) +0.0839284 (m_1 m_2) -0.0951519 (m_2 m_3 L_2 L_3) -0.059572 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (13, 'up_proj', 18)

`predicted normalized change = +0.117759 (m_2 L_2) -0.0379927 (m_3 L_3) +0.0653293 (m_2 m_3 L_2 L_3) +0.0541117 (m_2) +0.020893 (m_2 C_2) +0.00458767 (m_2 m_3 C_2 C_3) +0.0150659 (m_3) +0.00285086 (m_3 C_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0116264 (m_0 L_0) -0.00774639 (m_1 C_1) +0.0092595 (m_3 L_3) -0.00478661 (m_0 C_0) -0.00715536 (m_0 m_2 C_0 C_2) +0.00315595 (m_2 L_2) -0.00409294 (m_1 m_3) +0.011332 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.