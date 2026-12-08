# Local dependency mechanism

Motif: `siqa_down_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'down_proj', 0) | 2.25537 | 3.69092 |
| 1 | (1, 'up_proj', 0) | 45.0638 | 33.1593 |
| 2 | (1, 'down_proj', 1) | 0.721997 | 1.11615 |
| 3 | (1, 'up_proj', 1) | 31.8574 | 28.3689 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'down_proj', 28)

`predicted normalized change = -3.50673 (m_0) +1.87738 (m_0 m_2) -0.0696271 (m_1 m_3) +1.35469 (m_1 L_1) -0.88673 (m_0 m_3) -0.684269 (m_2 L_2) -1.28762 (m_0 m_1 C_0 C_1) -0.306819 (m_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 0)

`predicted normalized change = +3.6343 (m_0 L_0) +0.37636 (m_1) +1.68354 (m_0 m_1 L_0 L_1) -0.0527138 (m_0) -0.411538 (m_1 L_1) +0.00399678 (m_0 m_1) -0.625795 (m_0 C_0) -0.593366 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (2, 'down_proj', 193)

`predicted normalized change = -1.65557 (m_0 L_0) -0.735377 (m_0 m_3 C_0 C_3) -0.298592 (m_2 C_2) -0.433403 (m_3 C_3) -0.804458 (m_0 m_2 L_0 L_2) +0.514322 (m_2 m_3) -0.194071 (m_0 C_0) -0.0667405 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.391381 (m_0 L_0) -0.160111 (m_0 m_3) +0.163456 (m_1 C_1) -0.308436 (m_0 m_2 C_0 C_2) -0.314985 (m_0 m_1 C_0 C_1) -0.104646 (m_1 m_3 L_1 L_3) +0.0950649 (m_1 m_2 C_1 C_2) +0.0270279 (m_2 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.