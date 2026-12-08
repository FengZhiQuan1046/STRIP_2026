# Local dependency mechanism

Motif: `winogrande_up_proj_band2_L37`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (36, 'up_proj', 0) | 76.3019 | 76.1902 |
| 1 | (36, 'up_proj', 1) | 23.7724 | 16.3984 |
| 2 | (36, 'up_proj', 3) | 24.2672 | 22.6231 |
| 3 | (36, 'down_proj', 2) | 76.2798 | 78.8955 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (37, 'up_proj', 14)

`predicted normalized change = -0.890711 (m_0 L_0) +0.201126 (m_1 L_1) +0.245867 (m_0 m_1) -0.264816 (m_0 C_0) -0.183098 (m_0 m_1 C_0 C_1) -0.29536 (m_0) -0.0969097 (m_1 C_1) +0.0882123 (m_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (37, 'down_proj', 5119)

`predicted normalized change = -3.06202 (m_0 L_0) -0.856965 (m_2) +0.426764 (m_3) +0.367457 (m_2 m_3) +0.386989 (m_0 m_2) +0.316772 (m_0 m_3) -0.759537 (m_0 C_0) -0.488409 (m_2 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (37, 'down_proj', 5112)

`predicted normalized change = +0.343204 (m_0 L_0) +0.119894 (m_3 L_3) +0.0798822 (m_2) +0.100634 (m_2 m_3) +0.238672 (m_0 m_2 L_0 L_2) +0.0444163 (m_0 m_3) +0.157038 (m_0) -0.14917 (m_0 m_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0198746 (m_0 L_0) +0.0320888 (m_0 m_1 C_0 C_1) -0.0111481 (m_0 m_1 L_0 L_1) -0.00385134 (m_3 C_3) +0.00696723 (m_1) +0.00440674 (m_0 m_2) -0.00449537 (m_1 L_1) +0.00472211 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.