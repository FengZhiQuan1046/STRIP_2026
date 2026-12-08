# Local dependency mechanism

Motif: `boolq_up_proj_band1_L12`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (11, 'down_proj', 2) | 1.62249 | 0.861448 |
| 1 | (11, 'up_proj', 4) | 6.42242 | 2.71591 |
| 2 | (11, 'up_proj', 0) | 2.70185 | 4.59393 |
| 3 | (11, 'up_proj', 1) | 6.66555 | 2.55621 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (12, 'up_proj', 0)

`predicted normalized change = +1.05608 (m_0 L_0) +0.50068 (m_1) +0.247855 (m_2 L_2) +0.169856 (m_0 m_1 L_0 L_1) +0.148141 (m_2 C_2) -0.102349 (m_0 m_2) -0.0747486 (m_0 C_0) +0.0320812 (m_1 C_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (12, 'down_proj', 18)

`predicted normalized change = +0.0803427 (m_2 L_2) +0.115153 (m_1 L_1) +0.0631451 (m_3 L_3) +0.0471525 (m_2 C_2) +0.0261726 (m_1 m_3 L_1 L_3) -0.00648817 (m_1 C_1) +0.0144964 (m_2 m_3 L_2 L_3) -0.00709262 (m_1 m_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (12, 'down_proj', 400)

`predicted normalized change = +0.105098 (m_3) +0.092471 (m_1 L_1) +0.0413097 (m_2 L_2) +0.0266754 (m_2 C_2) +0.0186366 (m_2 m_3 C_2 C_3) +0.0309496 (m_1 m_2) -0.0178734 (m_1 m_2 L_1 L_2) +0.00109827 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.00884696 (m_0 C_0) +0.0056118 (m_2 L_2) -0.00471051 (m_2 m_3) -0.00060459 (m_0 m_2 L_0 L_2) +0.000324079 (m_0 m_3 C_0 C_3) +0.000227021 (m_2 C_2) -0.000270156 (m_0 m_1 L_0 L_1) -0.00246268 (m_1 C_1)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.