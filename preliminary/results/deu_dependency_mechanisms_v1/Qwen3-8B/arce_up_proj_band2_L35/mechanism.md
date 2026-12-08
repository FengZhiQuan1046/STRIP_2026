# Local dependency mechanism

Motif: `arce_up_proj_band2_L35`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (34, 'up_proj', 0) | 194.021 | 194.769 |
| 1 | (34, 'down_proj', 1) | 66.1029 | 98.7956 |
| 2 | (34, 'down_proj', 2) | 24.7471 | 33.2194 |
| 3 | (34, 'down_proj', 4085) | 7.67657 | 6.18894 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (35, 'up_proj', 4)

`predicted normalized change = +0.475906 (m_0 L_0) +0.016719 (m_1 m_2) +0.0965784 (m_1 C_1) -0.127314 (m_2 L_2) +0.20449 (m_0 m_2 L_0 L_2) +0.0497388 (m_3 L_3) -0.0540779 (m_0 m_1 L_0 L_1) +0.395008 (m_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (35, 'up_proj', 32)

`predicted normalized change = +0.622871 (m_0 L_0) +0.0893169 (m_1 L_1) -0.0942015 (m_3 C_3) -0.0571138 (m_0 m_1 C_0 C_1) -0.0377045 (m_0 m_3 C_0 C_3) -0.0271881 (m_1 m_3 L_1 L_3) +0.327263 (m_0) -0.0516114 (m_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (35, 'down_proj', 1)

`predicted normalized change = +0.720582 (m_0 L_0) +0.0710737 (m_1) +0.00606925 (m_2 m_3) -0.197632 (m_0 m_2) -0.107218 (m_2 L_2) -0.0373378 (m_3 L_3) +0.0388638 (m_0 m_1) +0.0104713 (m_0 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0441908 (m_1 L_1) +0.0375662 (m_0 C_0) -0.0594894 (m_0 m_2 C_0 C_2) -0.0251958 (m_2) -0.0108492 (m_3 C_3) -0.0127657 (m_0 m_3) +0.169555 (m_0 m_1 C_0 C_1) -0.166442 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.