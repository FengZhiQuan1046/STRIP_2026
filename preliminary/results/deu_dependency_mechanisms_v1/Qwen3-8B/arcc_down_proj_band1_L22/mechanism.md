# Local dependency mechanism

Motif: `arcc_down_proj_band1_L22`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (21, 'down_proj', 2) | 3.23589 | 5.26119 |
| 1 | (21, 'down_proj', 0) | 2.17714 | 0.799982 |
| 2 | (21, 'down_proj', 3) | 2.31833 | 5.33892 |
| 3 | (21, 'up_proj', 7) | 7.90312 | 1.34732 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (22, 'down_proj', 2)

`predicted normalized change = +0.402142 (m_0 L_0) +0.159544 (m_1 L_1) -0.176304 (m_2 C_2) +0.0433145 (m_3) +0.204636 (m_0) +0.038784 (m_0 m_1 L_0 L_1) -0.0544485 (m_1 m_2 C_1 C_2) +0.0655893 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (22, 'down_proj', 5)

`predicted normalized change = +0.182938 (m_2 L_2) +0.155546 (m_3 L_3) +0.116646 (m_0 L_0) +0.137248 (m_2 C_2) +0.0726647 (m_2 m_3 C_2 C_3) +0.0664338 (m_0 m_2 L_0 L_2) -0.0219311 (m_2 m_3) +0.018961 (m_3 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (22, 'up_proj', 30)

`predicted normalized change = +0.0463315 (m_2 L_2) +0.0341046 (m_2 C_2) +0.0326512 (m_2)`

Selected terms: 3; ridge alpha: 100.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0758496 (m_0 L_0) +0.0283001 (m_1 C_1) +0.0276966 (m_2 C_2) +0.0362136 (m_0 m_2 L_0 L_2) -0.024057 (m_0 m_1 L_0 L_1) -0.00618694 (m_1 L_1) +0.041348 (m_0 m_3) +0.0378819 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.