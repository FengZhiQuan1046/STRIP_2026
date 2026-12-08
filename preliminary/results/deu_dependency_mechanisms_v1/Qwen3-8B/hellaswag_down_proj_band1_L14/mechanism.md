# Local dependency mechanism

Motif: `hellaswag_down_proj_band1_L14`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (13, 'down_proj', 11) | 1.37317 | 0.252112 |
| 1 | (13, 'up_proj', 5) | 7.3517 | 3.29361 |
| 2 | (13, 'up_proj', 2) | 6.33608 | 1.19598 |
| 3 | (13, 'down_proj', 32) | 1.56383 | 0.285663 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (14, 'down_proj', 7)

`predicted normalized change = +0.92344 (m_0 L_0) +0.568447 (m_1 L_1) +0.507378 (m_2 L_2) -0.140605 (m_3 L_3) +0.111536 (m_1 m_2 C_1 C_2) +0.12254 (m_0 m_2 C_0 C_2) -0.109768 (m_3 C_3) -0.157408 (m_0 m_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (14, 'down_proj', 73)

`predicted normalized change = +0.421574 (m_2 L_2) -0.121337 (m_3 L_3) +0.0301955 (m_3 C_3) -0.0814122 (m_2 m_3 L_2 L_3) +0.018651 (m_2 C_2) -0.0151313 (m_2 m_3 C_2 C_3) +0.0538076 (m_2 m_3) -0.218836 (m_2)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (14, 'down_proj', 42)

`predicted normalized change = +0.0951597 (m_3 L_3) -0.0238392 (m_1) -0.0146201 (m_1 C_1) +0.00378284 (m_3 C_3) -0.010615 (m_1 m_3 C_1 C_3) -0.0065644 (m_1 m_3 L_1 L_3) -0.0240091 (m_3) +0.0192027 (m_1 m_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0332896 (m_0) +0.0277732 (m_2 L_2) -0.0261668 (m_2 C_2) +0.0242261 (m_1 C_1) +0.0194003 (m_1 m_2 C_1 C_2) -0.0249176 (m_1 m_3 L_1 L_3) +0.0178457 (m_1 m_3 C_1 C_3) -0.00295977 (m_1 L_1)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.