# Local dependency mechanism

Motif: `hellaswag_up_proj_band0_L3`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (2, 'up_proj', 197) | 25.2113 | 24.613 |
| 1 | (2, 'up_proj', 2) | 47.1633 | 44.5884 |
| 2 | (2, 'up_proj', 5) | 22.6062 | 7.63213 |
| 3 | (2, 'up_proj', 15) | 36.7751 | 33.0429 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (3, 'up_proj', 9)

`predicted normalized change = +0.613547 (m_0 C_0) -4.0816 (m_1) -0.985634 (m_0 m_1 L_0 L_1) -3.24303 (m_1 L_1) +1.24025 (m_0 L_0) +1.08024 (m_0 m_1) +1.09358 (m_0) -0.609547 (m_1 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (3, 'down_proj', 2)

`predicted normalized change = -1.61959 (m_1) -0.728224 (m_3) -0.912632 (m_2 L_2) -2.86448 (m_1 m_3 L_1 L_3) -0.533649 (m_2 m_3) -1.69382 (m_1 m_2) +1.23091 (m_1 m_2 L_1 L_2) -2.56822 (m_1 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (3, 'down_proj', 12)

`predicted normalized change = -0.329314 (m_2 L_2) +0.180345 (m_0 C_0) +0.252552 (m_0 m_2 L_0 L_2) +0.221193 (m_2) -0.0624954 (m_2 C_2) -0.00360658 (m_0 m_2) +0.16389 (m_0 L_0) -0.164415 (m_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.142446 (m_1) +0.107681 (m_3) +0.036175 (m_0 C_0) -0.0820695 (m_1 m_3 L_1 L_3) -0.00147494 (m_1 m_2 L_1 L_2) +0.119178 (m_1 m_2 C_1 C_2) +0.0122878 (m_0 m_3 L_0 L_3) -0.0539648 (m_2 m_3 L_2 L_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.