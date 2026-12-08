# Local dependency mechanism

Motif: `siqa_up_proj_band1_L23`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (22, 'up_proj', 5) | 12.9717 | 2.48857 |
| 1 | (22, 'up_proj', 9) | 9.81133 | 4.18021 |
| 2 | (22, 'up_proj', 0) | 14.4735 | 17.7216 |
| 3 | (22, 'down_proj', 0) | 3.63335 | 2.96519 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (23, 'up_proj', 5)

`predicted normalized change = +0.337823 (m_0 L_0) +0.260314 (m_1 L_1) +0.253411 (m_2) -0.0523284 (m_1 m_2) -0.0567109 (m_0 m_2) +0.0429034 (m_0 m_1 C_0 C_1) +0.00572916 (m_0 C_0) +0.0535252 (m_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (23, 'down_proj', 11)

`predicted normalized change = -0.130132 (m_3 L_3) +0.109859 (m_1 L_1) -0.094572 (m_0) +0.0261261 (m_2 L_2) -0.0483109 (m_2 m_3 L_2 L_3) +0.0339717 (m_0 C_0) +0.0142539 (m_1 m_3 C_1 C_3) +0.0130745 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (23, 'up_proj', 14)

`predicted normalized change = +0.16261 (m_0 L_0) -0.0533526 (m_2 L_2) +0.0314024 (m_3 L_3) +0.00342482 (m_0 m_2 C_0 C_2) +0.00485836 (m_0 C_0) -0.0038316 (m_2 m_3 C_2 C_3) +0.0151291 (m_3) -0.00351719 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0173738 (m_2 C_2) +0.0178748 (m_3 L_3) +0.0105384 (m_0) +0.00403656 (m_1 C_1) -0.0264505 (m_0 m_2 C_0 C_2) +0.0265954 (m_1 m_2 L_1 L_2) -0.00906943 (m_2 m_3 L_2 L_3) +0.0120744 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.