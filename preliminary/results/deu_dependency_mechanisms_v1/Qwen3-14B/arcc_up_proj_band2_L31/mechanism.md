# Local dependency mechanism

Motif: `arcc_up_proj_band2_L31`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (30, 'down_proj', 1) | 45.9792 | 44.8019 |
| 1 | (30, 'up_proj', 1) | 35.0323 | 51.4944 |
| 2 | (30, 'down_proj', 5) | 9.03675 | 4.45962 |
| 3 | (30, 'up_proj', 4) | 16.0589 | 3.41024 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (31, 'up_proj', 1)

`predicted normalized change = -0.772061 (m_0 L_0) +0.342612 (m_1 L_1) -0.150862 (m_2 L_2) -0.246669 (m_0 m_1 L_0 L_1) +0.0981154 (m_1 m_2) -0.0705524 (m_0 m_2) -0.04858 (m_0 C_0) -0.0386174 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (31, 'up_proj', 7)

`predicted normalized change = -0.292802 (m_0 L_0) +0.131614 (m_1 L_1) -0.0894831 (m_2 L_2) +0.0358545 (m_3) -0.0784047 (m_0 m_1 L_0 L_1) +0.0570658 (m_1 m_2) +0.0136386 (m_0 m_3 L_0 L_3) -0.00446524 (m_2 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (31, 'up_proj', 13)

`predicted normalized change = -0.0833147 (m_2 L_2) +0.0846184 (m_3) +0.0726984 (m_1 L_1) +0.0433917 (m_0 C_0) +0.0509902 (m_1 m_2) +0.0232535 (m_0 m_3 C_0 C_3) -0.00872162 (m_3 C_3) +0.012602 (m_0 m_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.010678 (m_1 C_1) +0.00880672 (m_0 L_0) -0.00614514 (m_3) -0.00702061 (m_2) -0.00346836 (m_1 m_3 C_1 C_3) +0.000580288 (m_2 m_3 C_2 C_3) +0.00770299 (m_1) -0.00583655 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.