# Local dependency mechanism

Motif: `hellaswag_up_proj_band1_L17`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (16, 'down_proj', 0) | 2.4089 | 4.68433 |
| 1 | (16, 'up_proj', 9) | 7.44022 | 0.961678 |
| 2 | (16, 'up_proj', 17) | 5.98306 | 1.59419 |
| 3 | (16, 'up_proj', 23) | 4.44788 | 1.51064 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (17, 'up_proj', 0)

`predicted normalized change = +0.207971 (m_3) -0.154705 (m_0 L_0) +0.0454052 (m_1 C_1) -0.116656 (m_0 m_1 L_0 L_1) -0.0372073 (m_0) -0.0717731 (m_1 m_3) -0.0741981 (m_0 m_3) +0.0405257 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (17, 'down_proj', 949)

`predicted normalized change = +0.447939 (m_2) -0.151391 (m_3) +0.0725391 (m_0 m_2 C_0 C_2) -0.0926153 (m_0 C_0) -0.0623529 (m_1 C_1) +0.106914 (m_0 L_0) +0.0783238 (m_0 m_3 L_0 L_3) +0.06823 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (17, 'down_proj', 13)

`predicted normalized change = +0.203368 (m_1 L_1) +0.155364 (m_0 L_0) -0.0888958 (m_2) +0.0690237 (m_0) +0.0781721 (m_0 m_1 L_0 L_1) +0.0238271 (m_2 C_2) -0.0196287 (m_1 m_2 C_1 C_2) -0.0225216 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0660991 (m_0 C_0) -0.0269006 (m_2 C_2) +0.0155353 (m_0 L_0) -0.0565379 (m_0) +0.0552435 (m_0 m_1 C_0 C_1) -0.0270148 (m_0 m_2 C_0 C_2) -0.00602242 (m_0 m_1) +0.0142881 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.