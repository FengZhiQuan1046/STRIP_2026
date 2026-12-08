# Local dependency mechanism

Motif: `hellaswag_down_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'down_proj', 0) | 0.952968 | 1.64155 |
| 1 | (1, 'up_proj', 0) | 71.6968 | 58.3743 |
| 2 | (1, 'down_proj', 2) | 0.359593 | 0.580231 |
| 3 | (1, 'down_proj', 11) | 0.152211 | 0.0357254 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'down_proj', 5)

`predicted normalized change = +5.65574 (m_0 C_0) +2.8153 (m_1 L_1) +1.63978 (m_2 C_2) -0.810712 (m_0 m_1 L_0 L_1) -2.11323 (m_0 L_0) -5.01944 (m_0 m_2) +4.25288 (m_0 m_2 L_0 L_2) +0.632281 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 11)

`predicted normalized change = +3.51199 (m_0 C_0) +0.58553 (m_1 L_1) -0.488123 (m_2) -2.16354 (m_0 L_0) -0.364037 (m_3 L_3) +0.82156 (m_0 m_1 C_0 C_1) +0.5438 (m_0 m_2 C_0 C_2) +0.595636 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (2, 'down_proj', 13)

`predicted normalized change = +2.63041 (m_0 L_0) +0.615295 (m_1 C_1) -1.95826 (m_0 m_1) -0.488953 (m_0 m_1 C_0 C_1) -0.566276 (m_0) +0.46047 (m_1) +0.0665324 (m_0 C_0) +0.369359 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.140133 (m_0 L_0) +0.089502 (m_0 m_2 L_0 L_2) -0.0157519 (m_0 m_3 L_0 L_3) -0.00178911 (m_0 m_1 C_0 C_1) -0.0405375 (m_1) -0.130133 (m_0 m_3) -0.107355 (m_0 m_1 L_0 L_1) +0.0232762 (m_2 m_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.