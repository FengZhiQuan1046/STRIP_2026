# Local dependency mechanism

Motif: `winogrande_down_proj_band1_L18`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (17, 'down_proj', 0) | 9.98211 | 10.3581 |
| 1 | (17, 'up_proj', 97) | 4.51352 | 1.10652 |
| 2 | (17, 'down_proj', 26) | 2.42643 | 0.679002 |
| 3 | (17, 'up_proj', 23) | 5.15365 | 1.46405 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (18, 'down_proj', 8)

`predicted normalized change = -0.370417 (m_0 C_0) +0.242186 (m_1 L_1) +0.181482 (m_2 L_2) +0.136085 (m_3 L_3) -0.127751 (m_0 m_2 C_0 C_2) -0.0915684 (m_0 m_3 C_0 C_3) +0.0778887 (m_0 m_1 C_0 C_1) +0.0557949 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (18, 'down_proj', 31)

`predicted normalized change = +0.294097 (m_0 C_0) -0.199814 (m_2 L_2) -0.0704752 (m_0 m_2 L_0 L_2) +0.276547 (m_0 L_0) +0.0547737 (m_0 m_2 C_0 C_2) -0.0225086 (m_2 C_2) -0.0209853 (m_0 m_2) +0.0280215 (m_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (18, 'down_proj', 23)

`predicted normalized change = -0.0434454 (m_0 L_0) -0.0128727 (m_3 C_3) -0.0435487 (m_0 m_3 C_0 C_3) -0.00895612 (m_3) -0.0221149 (m_0 m_3 L_0 L_3) -0.0432127 (m_0) -0.0426469 (m_0 C_0) -0.00876316 (m_3 L_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0116919 (m_0) -0.0214345 (m_0 m_1 C_0 C_1) -0.0262047 (m_0 m_3 C_0 C_3) +0.00689062 (m_0 m_3 L_0 L_3) -0.00768879 (m_1 C_1) +0.000270511 (m_0 m_1 L_0 L_1) -0.00356774 (m_0 C_0) +0.000144752 (m_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.