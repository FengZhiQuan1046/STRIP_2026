# Local dependency mechanism

Motif: `winogrande_down_proj_band2_L35`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (34, 'up_proj', 0) | 170.801 | 148.456 |
| 1 | (34, 'down_proj', 2558) | 6.01188 | 5.73829 |
| 2 | (34, 'down_proj', 0) | 113.571 | 48.6532 |
| 3 | (34, 'down_proj', 11) | 9.64969 | 3.98217 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (35, 'down_proj', 373)

`predicted normalized change = +1.10863 (m_0 C_0) -0.178255 (m_1 C_1) -0.050935 (m_1 m_3 C_1 C_3) -0.42632 (m_0 m_2) +0.0902416 (m_2 C_2) -0.0931091 (m_3 L_3) +0.109481 (m_0 m_1 L_0 L_1) +0.122431 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (35, 'down_proj', 285)

`predicted normalized change = +2.46995 (m_0) +0.232013 (m_3 L_3) -0.122398 (m_1 L_1) +0.829482 (m_0 m_3 C_0 C_3) -0.781615 (m_0 m_3 L_0 L_3) +0.128737 (m_0 m_1) -0.0988463 (m_1 m_3 C_1 C_3) +1.35608 (m_0 L_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (35, 'down_proj', 460)

`predicted normalized change = -2.8093 (m_0 L_0) -0.305966 (m_2 L_2) +0.26349 (m_1 C_1) -0.51086 (m_0 m_2 C_0 C_2) -0.0917382 (m_1 m_2 C_1 C_2) +0.121337 (m_0 m_1 L_0 L_1) -0.377912 (m_0 m_2) +0.643652 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0483931 (m_0) -0.0295614 (m_1 L_1) +0.0107663 (m_2) +0.0403595 (m_0 m_2 C_0 C_2) +0.0484419 (m_0 m_3 C_0 C_3) -0.00413531 (m_0 m_3 L_0 L_3) -0.00665409 (m_3) -0.0126329 (m_0 m_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.