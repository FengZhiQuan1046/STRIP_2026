# Local dependency mechanism

Motif: `winogrande_up_proj_band2_L34`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (33, 'up_proj', 0) | 74.5464 | 73.7103 |
| 1 | (33, 'down_proj', 6) | 7.6335 | 5.90381 |
| 2 | (33, 'down_proj', 0) | 47.5926 | 35.3507 |
| 3 | (33, 'up_proj', 2) | 19.4569 | 25.4836 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (34, 'up_proj', 1)

`predicted normalized change = +1.28926 (m_0 L_0) -0.0615052 (m_1 L_1) +0.156098 (m_0 m_1 C_0 C_1) -0.280491 (m_0) -0.122137 (m_0 m_1 L_0 L_1) -0.0826263 (m_0 C_0) -0.0430695 (m_1) -0.0238181 (m_1 C_1)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (34, 'down_proj', 1)

`predicted normalized change = +0.605314 (m_2) -0.252965 (m_3 C_3) -0.231921 (m_0 L_0) +0.225303 (m_1 L_1) +0.149638 (m_0 m_1) -0.0635323 (m_0 m_3) -0.0484632 (m_1 m_3 L_1 L_3) -0.0405735 (m_0 m_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (34, 'up_proj', 7)

`predicted normalized change = -0.190672 (m_0) +0.0590734 (m_2 L_2) -0.18267 (m_0 C_0) +0.0177139 (m_0 m_2 L_0 L_2) +0.0538157 (m_2 C_2) -0.176092 (m_0 L_0) -0.0193115 (m_0 m_2) +0.0483107 (m_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0377164 (m_0) +0.0146605 (m_2) +0.00590078 (m_1 L_1) -0.00106207 (m_3 L_3) +0.0190302 (m_0 m_1) -0.00146524 (m_0 m_1 L_0 L_1) +0.0052215 (m_1 m_3 L_1 L_3) +0.000323804 (m_2 m_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.