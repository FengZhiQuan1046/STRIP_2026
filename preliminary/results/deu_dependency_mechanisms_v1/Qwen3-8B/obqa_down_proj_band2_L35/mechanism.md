# Local dependency mechanism

Motif: `obqa_down_proj_band2_L35`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (34, 'up_proj', 0) | 194.316 | 183.232 |
| 1 | (34, 'down_proj', 0) | 333.893 | 293.642 |
| 2 | (34, 'up_proj', 13) | 17.7179 | 17.4268 |
| 3 | (34, 'down_proj', 5) | 36.9592 | 40.0472 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (35, 'down_proj', 10)

`predicted normalized change = +1.39316 (m_0 C_0) +0.64902 (m_1 L_1) +0.446463 (m_2 C_2) +0.230558 (m_0 m_1 L_0 L_1) +0.175829 (m_3 C_3) +0.316957 (m_0 m_2 C_0 C_2) +1.39509 (m_0) -0.0844394 (m_3 L_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (35, 'down_proj', 2)

`predicted normalized change = -0.667725 (m_0 L_0) -0.203702 (m_2 L_2) -0.0530818 (m_1 L_1) +0.134796 (m_3 L_3) +0.160233 (m_0 m_1) -0.188498 (m_0 m_3) -0.0595954 (m_1 m_3 L_1 L_3) +0.0221298 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (35, 'up_proj', 4)

`predicted normalized change = +0.362641 (m_0 L_0) +0.357805 (m_0) +0.328029 (m_0 C_0)`

Selected terms: 3; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0364044 (m_1 m_3 L_1 L_3) -0.020017 (m_0 L_0) +0.0213286 (m_2 m_3 L_2 L_3) +0.0176075 (m_0 m_1) +0.0211391 (m_3 L_3) -0.00990623 (m_1 m_2 L_1 L_2) -0.0264509 (m_0 m_3 L_0 L_3) -0.033641 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.