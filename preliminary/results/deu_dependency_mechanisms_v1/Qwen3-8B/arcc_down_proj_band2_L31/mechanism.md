# Local dependency mechanism

Motif: `arcc_down_proj_band2_L31`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (30, 'down_proj', 0) | 30.3415 | 35.2469 |
| 1 | (30, 'down_proj', 1) | 55.6208 | 60.0175 |
| 2 | (30, 'up_proj', 0) | 49.5989 | 57.4161 |
| 3 | (30, 'up_proj', 1) | 29.1226 | 29.2339 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (31, 'down_proj', 24)

`predicted normalized change = -0.548514 (m_1 L_1) -0.434552 (m_0 L_0) +0.156267 (m_2 C_2) +0.208162 (m_1 m_2 C_1 C_2) +0.112116 (m_0 m_3 C_0 C_3) +0.210802 (m_0 m_2 L_0 L_2) +0.114843 (m_1 m_3) -0.0545666 (m_3 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (31, 'down_proj', 12)

`predicted normalized change = +0.737044 (m_0 C_0) +0.494356 (m_1) +0.107082 (m_3 L_3) -0.33377 (m_0 m_2 L_0 L_2) -0.248694 (m_0 m_3 L_0 L_3) -0.222761 (m_1 m_3 C_1 C_3) -0.616067 (m_1 m_2 C_1 C_2) +0.500713 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (31, 'down_proj', 4089)

`predicted normalized change = -0.281786 (m_2 L_2) +0.367694 (m_0 L_0) +0.184004 (m_1) -0.192988 (m_0 m_2 L_0 L_2) -0.058923 (m_1 m_2 C_1 C_2) -0.190297 (m_2 C_2) -0.092717 (m_0 m_1 C_0 C_1) +0.087579 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0124001 (m_0 L_0) +0.00821598 (m_1 L_1) -0.165544 (m_0 m_2 L_0 L_2) -0.00308909 (m_2 C_2) -0.159682 (m_0 m_2) +0.0123862 (m_1 m_3 C_1 C_3) -0.00659853 (m_3 C_3) +0.00869117 (m_2 m_3 L_2 L_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.