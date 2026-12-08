# Local dependency mechanism

Motif: `piqa_down_proj_band2_L24`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (23, 'up_proj', 3) | 12.6439 | 8.65636 |
| 1 | (23, 'up_proj', 1) | 14.1488 | 14.9552 |
| 2 | (23, 'up_proj', 2) | 15.437 | 13.0836 |
| 3 | (23, 'up_proj', 0) | 13.6494 | 10.42 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (24, 'down_proj', 1)

`predicted normalized change = -0.580357 (m_0 C_0) -0.376379 (m_1) -0.363015 (m_2) +0.151707 (m_3 C_3) -0.106263 (m_1 m_2 L_1 L_2) -0.054864 (m_0 m_1 C_0 C_1) +0.0075019 (m_1 m_3 L_1 L_3) -0.00137108 (m_2 m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (24, 'down_proj', 4)

`predicted normalized change = +0.245662 (m_1 L_1) +0.167636 (m_0) +0.113313 (m_3 L_3) +0.140353 (m_0 m_1 L_0 L_1) +0.0567902 (m_1 m_3 C_1 C_3) +0.0464662 (m_0 m_3) +0.0460878 (m_3 C_3) -0.082604 (m_0 m_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (24, 'down_proj', 9)

`predicted normalized change = +0.115183 (m_0 L_0) -0.0806435 (m_2 L_2) -0.0578364 (m_1 L_1) +0.0693447 (m_3 L_3) -0.0221011 (m_2 m_3 C_2 C_3) -0.0224057 (m_1 m_3 L_1 L_3) +0.0145353 (m_0 m_2) -0.0114445 (m_1 m_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0467198 (m_3 C_3) +0.052435 (m_1 L_1) -0.00758692 (m_2) +0.00325504 (m_0 m_1) -0.0137518 (m_0 m_2 C_0 C_2) +0.030702 (m_3 L_3) +0.0766608 (m_1 m_3 C_1 C_3) +0.0105742 (m_0 C_0)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.