# Local dependency mechanism

Motif: `hellaswag_down_proj_band1_L17`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (16, 'up_proj', 17) | 5.98306 | 1.59419 |
| 1 | (16, 'up_proj', 23) | 4.44788 | 1.51064 |
| 2 | (16, 'up_proj', 9) | 7.44022 | 0.961678 |
| 3 | (16, 'down_proj', 0) | 2.4089 | 4.68433 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (17, 'down_proj', 949)

`predicted normalized change = +0.447933 (m_0) -0.151404 (m_1) +0.0725436 (m_0 m_3 C_0 C_3) -0.0926021 (m_3 C_3) -0.0622885 (m_2 C_2) +0.106908 (m_3 L_3) +0.0783201 (m_1 m_3 L_1 L_3) +0.068219 (m_2 m_3 L_2 L_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (17, 'up_proj', 0)

`predicted normalized change = +0.207971 (m_1) -0.154708 (m_3 L_3) +0.0454813 (m_2 C_2) -0.116658 (m_2 m_3 L_2 L_3) -0.0371975 (m_3) -0.0716422 (m_1 m_2) -0.074207 (m_1 m_3) +0.0404708 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (17, 'down_proj', 13)

`predicted normalized change = +0.20342 (m_2 L_2) +0.155363 (m_3 L_3) -0.0889071 (m_0) +0.0690322 (m_3) +0.0781555 (m_2 m_3 L_2 L_3) +0.0237853 (m_0 C_0) -0.0198567 (m_0 m_2 C_0 C_2) -0.0224994 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0660991 (m_3 C_3) -0.0267512 (m_0 C_0) +0.0155275 (m_3 L_3) -0.0565282 (m_3) +0.0552448 (m_2 m_3 C_2 C_3) -0.0271264 (m_0 m_3 C_0 C_3) -0.00602625 (m_2 m_3) +0.0142898 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.