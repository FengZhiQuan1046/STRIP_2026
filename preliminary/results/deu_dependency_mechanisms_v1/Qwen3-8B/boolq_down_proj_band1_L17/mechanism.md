# Local dependency mechanism

Motif: `boolq_down_proj_band1_L17`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (16, 'up_proj', 10) | 6.30182 | 1.88454 |
| 1 | (16, 'down_proj', 6) | 1.01887 | 0.286249 |
| 2 | (16, 'down_proj', 43) | 1.27309 | 0.2422 |
| 3 | (16, 'down_proj', 13) | 1.42896 | 0.199574 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (17, 'down_proj', 7)

`predicted normalized change = +0.470324 (m_0 L_0) +0.0846955 (m_1 m_3) +0.0438751 (m_0 m_2 L_0 L_2) -0.299768 (m_1 L_1) +0.352094 (m_3 L_3) +0.284536 (m_2 L_2) -0.122915 (m_0 m_1 C_0 C_1) +0.134689 (m_0 m_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (17, 'up_proj', 33)

`predicted normalized change = -0.187784 (m_0) +0.143599 (m_2 L_2) -0.0713734 (m_1 L_1) -0.0926693 (m_3) +0.0827292 (m_1) +0.0265143 (m_0 m_2 L_0 L_2) +0.00726081 (m_2 C_2) -0.00558498 (m_3 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (17, 'up_proj', 44)

`predicted normalized change = -0.0624915 (m_1) +0.0586873 (m_1 L_1) -0.00105912 (m_1 C_1)`

Selected terms: 3; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.00930098 (m_2 L_2) -0.00443334 (m_3 C_3) -0.00463623 (m_0 C_0) +0.00441789 (m_0) -0.00332481 (m_1 C_1) -0.00387674 (m_1 L_1) -0.00488032 (m_2 C_2) +0.00494038 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.