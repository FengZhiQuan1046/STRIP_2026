# Local dependency mechanism

Motif: `hellaswag_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 3) | 1.17821 | 7.87413 |
| 1 | (6, 'down_proj', 30) | 0.11866 | 5.42182 |
| 2 | (6, 'down_proj', 19) | 0.481067 | 4.37179 |
| 3 | (6, 'down_proj', 10) | 0.642065 | 3.02549 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'up_proj', 0)

`predicted normalized change = -0.766967 (m_0) -0.565568 (m_1) -0.215261 (m_3) +0.00206567 (m_0 m_1 C_0 C_1) +0.158858 (m_1 m_3) +0.0611126 (m_0 m_3 L_0 L_3) +0.234844 (m_0 m_1) -0.11899 (m_0 C_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 1)

`predicted normalized change = -0.808819 (m_2) +0.528945 (m_3) -0.535311 (m_0) -0.0964532 (m_0 m_2 C_0 C_2) -0.376227 (m_0 m_3) +0.168712 (m_0 m_3 L_0 L_3) +0.0931906 (m_2 m_3 L_2 L_3) -0.099347 (m_0 C_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 75)

`predicted normalized change = +0.537008 (m_1) -0.536467 (m_0 L_0) -0.375132 (m_0 m_1) +0.112547 (m_2) +0.106634 (m_0 m_2 C_0 C_2) -0.0980038 (m_1 m_2) -0.137922 (m_1 C_1) +0.0952442 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.204081 (m_0 L_0) -0.212674 (m_2) -0.208199 (m_1 m_2 C_1 C_2) +0.191018 (m_1 L_1) +0.123534 (m_1 m_3 C_1 C_3) +0.105686 (m_3 L_3) +0.0401128 (m_0 m_1 L_0 L_1) +0.0140916 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.