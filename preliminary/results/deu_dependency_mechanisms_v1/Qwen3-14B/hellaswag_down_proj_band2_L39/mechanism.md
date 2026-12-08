# Local dependency mechanism

Motif: `hellaswag_down_proj_band2_L39`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (38, 'up_proj', 0) | 245.455 | 273.006 |
| 1 | (38, 'up_proj', 19) | 22.8495 | 13.4981 |
| 2 | (38, 'down_proj', 0) | 313.955 | 413.569 |
| 3 | (38, 'down_proj', 28) | 22.7769 | 12.0214 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (39, 'down_proj', 117)

`predicted normalized change = -1.19869 (m_0) +0.170141 (m_1 L_1) -0.109819 (m_2 C_2) -0.0460967 (m_3) +0.14711 (m_0 m_2 L_0 L_2) +0.129887 (m_0 m_1 L_0 L_1) -0.330229 (m_0 m_3) +0.290295 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (39, 'up_proj', 4)

`predicted normalized change = -0.591094 (m_0 C_0) +0.15844 (m_2) +0.0601352 (m_0 m_2 L_0 L_2) -0.253556 (m_0 L_0) -0.283018 (m_0) +0.29851 (m_0 m_2 C_0 C_2) +0.28946 (m_0 m_2) +0.074695 (m_2 L_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (39, 'down_proj', 111)

`predicted normalized change = +0.722107 (m_0) -0.113399 (m_1 L_1) +0.0349315 (m_3) -0.076207 (m_0 m_1 C_0 C_1) -0.0460962 (m_0 m_2 C_0 C_2) +0.343113 (m_0 m_3) -0.335997 (m_0 m_3 C_0 C_3) +0.0184739 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.193409 (m_3 C_3) -0.0163177 (m_1 m_2 C_1 C_2) +0.74607 (m_0 C_0) -0.0446963 (m_2) -0.0494276 (m_0 m_3 C_0 C_3) +0.156562 (m_3) -0.0289779 (m_0 m_2 C_0 C_2) -0.717418 (m_0 L_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.