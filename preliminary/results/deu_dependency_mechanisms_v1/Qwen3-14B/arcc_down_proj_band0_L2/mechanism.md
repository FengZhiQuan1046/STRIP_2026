# Local dependency mechanism

Motif: `arcc_down_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'down_proj', 0) | 4.50873 | 4.53975 |
| 1 | (1, 'up_proj', 8) | 17.3437 | 16.2734 |
| 2 | (1, 'up_proj', 1) | 19.7922 | 11.5054 |
| 3 | (1, 'up_proj', 9) | 9.34838 | 7.13651 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'down_proj', 23)

`predicted normalized change = +5.37421 (m_0 L_0) -2.80617 (m_0 m_2) +0.257376 (m_1) -1.18973 (m_0 m_1 L_0 L_1) -0.145384 (m_3 C_3) -8.69536 (m_0 m_3 L_0 L_3) +0.165751 (m_2 C_2) -8.33068 (m_0 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (2, 'down_proj', 1)

`predicted normalized change = -10.923 (m_0 L_0) +2.80742 (m_0 m_2) -0.186774 (m_1) +3.46599 (m_0 m_1 L_0 L_1) -0.187889 (m_2 C_2) +8.53192 (m_0) -2.83473 (m_0 C_0) +2.67341 (m_0 m_1)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (2, 'down_proj', 0)

`predicted normalized change = +4.75537 (m_0 L_0) -2.50518 (m_0 m_2) +0.184768 (m_1) -0.884141 (m_0 m_1 L_0 L_1) -7.60033 (m_0 m_3 L_0 L_3) +0.143911 (m_2 C_2) -7.36513 (m_0 m_3) -0.0698243 (m_3 C_3)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.514751 (m_0 L_0) +0.0967846 (m_0 m_2) -0.0118989 (m_1 m_2 L_1 L_2) +0.0172089 (m_2 L_2) -0.0123797 (m_3) -0.00709442 (m_1 L_1) +0.0101157 (m_0 m_3) +0.391525 (m_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.