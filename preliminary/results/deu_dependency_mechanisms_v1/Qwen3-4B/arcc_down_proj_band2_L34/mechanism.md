# Local dependency mechanism

Motif: `arcc_down_proj_band2_L34`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (33, 'up_proj', 0) | 73.2323 | 81.5987 |
| 1 | (33, 'up_proj', 2) | 21.8291 | 27.1179 |
| 2 | (33, 'down_proj', 0) | 40.2175 | 40.1264 |
| 3 | (33, 'up_proj', 8) | 13.504 | 8.49629 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (34, 'down_proj', 2556)

`predicted normalized change = +0.659177 (m_0 L_0) -0.110904 (m_1 L_1) +0.18982 (m_2 L_2) -0.3961 (m_1 m_2) -0.132622 (m_0 m_2 C_0 C_2) +0.0419856 (m_0 m_1) +0.449425 (m_0) +0.193514 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (34, 'up_proj', 8)

`predicted normalized change = -0.607157 (m_0 L_0) +0.19572 (m_2 L_2) -0.0264334 (m_0 m_2 L_0 L_2) -0.0349795 (m_2 C_2) +0.266769 (m_0) +0.146726 (m_0 m_2 C_0 C_2) +0.0681404 (m_2) -0.19197 (m_0 m_2)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (34, 'up_proj', 7)

`predicted normalized change = -0.779242 (m_0 L_0) -0.116724 (m_3 L_3) +0.0457018 (m_2 C_2) +0.091357 (m_2 m_3) -0.490134 (m_0 m_3 L_0 L_3) -0.445987 (m_0 m_3) +0.358846 (m_0) +0.0378162 (m_2 L_2)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0462828 (m_0 C_0) +0.0109067 (m_2 C_2) +0.0390779 (m_0 m_2 C_0 C_2) -0.00517467 (m_0 m_3 C_0 C_3) +0.0238267 (m_0 m_1) +0.0199525 (m_0 m_2) +0.0271565 (m_0 m_3) +0.00332838 (m_1 m_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.