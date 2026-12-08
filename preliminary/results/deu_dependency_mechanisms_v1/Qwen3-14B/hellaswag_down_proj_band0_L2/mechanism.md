# Local dependency mechanism

Motif: `hellaswag_down_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'down_proj', 0) | 3.64253 | 3.91151 |
| 1 | (1, 'down_proj', 1) | 0.721127 | 0.500934 |
| 2 | (1, 'up_proj', 8) | 17.6088 | 16.1068 |
| 3 | (1, 'up_proj', 10) | 13.9042 | 13.1937 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'down_proj', 14)

`predicted normalized change = -4.45713 (m_0 L_0) +0.649517 (m_1 L_1) +5.14523 (m_0 m_2 L_0 L_2) +0.244268 (m_2 C_2) +0.637858 (m_0 m_1 C_0 C_1) +2.64498 (m_0) +4.11481 (m_0 m_2) -0.261036 (m_0 m_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 0)

`predicted normalized change = +7.98102 (m_0 L_0) -4.79413 (m_0 m_2 L_0 L_2) +0.188979 (m_3 C_3) +0.724858 (m_0 m_3 L_0 L_3) -0.115321 (m_2 C_2) -5.36816 (m_0) -0.0929666 (m_2 m_3 C_2 C_3) -2.91465 (m_0 m_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (2, 'down_proj', 30)

`predicted normalized change = +8.38184 (m_0 L_0) +0.214167 (m_3 C_3) +0.990845 (m_0 m_3 L_0 L_3) -4.11149 (m_0) +0.589505 (m_0 m_3) -1.45403 (m_0 m_3 C_0 C_3) +0.131657 (m_3) -1.41585 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.988367 (m_0) +0.186968 (m_0 m_1 L_0 L_1) -0.142884 (m_1) +0.0219105 (m_3) -0.00896888 (m_2 C_2) +0.880743 (m_0 L_0) +0.0953266 (m_1 C_1) -0.0231865 (m_2 m_3 L_2 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.