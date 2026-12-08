# Local dependency mechanism

Motif: `arcc_up_proj_band2_L27`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (26, 'down_proj', 0) | 9.16678 | 12.872 |
| 1 | (26, 'up_proj', 4) | 8.83562 | 1.46656 |
| 2 | (26, 'up_proj', 1) | 19.42 | 29.7208 |
| 3 | (26, 'up_proj', 0) | 11.3406 | 2.03241 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (27, 'up_proj', 4)

`predicted normalized change = +0.315325 (m_1 L_1) +0.331834 (m_0 L_0) +0.19569 (m_2 L_2) -0.0898503 (m_3 L_3) +0.128799 (m_0 m_2 L_0 L_2) -0.0294604 (m_0 m_3 L_0 L_3) +0.0113094 (m_1 m_2 C_1 C_2) +0.0083091 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (27, 'down_proj', 27)

`predicted normalized change = +0.289671 (m_2 L_2) +0.0951057 (m_0 C_0) +0.0323503 (m_0 m_2 C_0 C_2) -0.0950181 (m_2) +0.0551199 (m_0 L_0) +0.0395656 (m_0 m_2 L_0 L_2) +0.0452067 (m_2 C_2) -0.0189401 (m_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (27, 'down_proj', 244)

`predicted normalized change = +0.0673248 (m_2 L_2) +0.100375 (m_0 C_0) -0.0494965 (m_1 L_1) +0.044826 (m_3 L_3) +0.0395147 (m_0 m_2 L_0 L_2) -0.0279645 (m_1 m_2 C_1 C_2) -0.0101068 (m_1 C_1) +0.00885393 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0370205 (m_2 L_2) -0.0125612 (m_1 L_1) -0.0130834 (m_1 m_2 C_1 C_2) +0.00552727 (m_3) -0.00525428 (m_0 C_0) -0.00306174 (m_3 C_3) +0.00357573 (m_1 C_1) -0.00375014 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.