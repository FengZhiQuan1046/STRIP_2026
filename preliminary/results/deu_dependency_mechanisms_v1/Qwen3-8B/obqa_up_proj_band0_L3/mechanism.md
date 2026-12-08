# Local dependency mechanism

Motif: `obqa_up_proj_band0_L3`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (2, 'up_proj', 0) | 894.44 | 775.955 |
| 1 | (2, 'down_proj', 0) | 1.1489 | 1.35799 |
| 2 | (2, 'up_proj', 12) | 27.5057 | 20.4582 |
| 3 | (2, 'up_proj', 5) | 29.0516 | 10.613 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (3, 'up_proj', 14)

`predicted normalized change = +1.37916 (m_0) -0.377531 (m_3 C_3) +0.610973 (m_1 L_1) -0.299898 (m_2 L_2) -0.480521 (m_0 m_1) -0.322435 (m_0 m_3 C_0 C_3) -0.183725 (m_0 m_2 C_0 C_2) +0.0700616 (m_1 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (3, 'down_proj', 6)

`predicted normalized change = +1.3623 (m_0 L_0) +1.3475 (m_2 C_2) +0.755356 (m_3 L_3) -0.713653 (m_1 L_1) +1.65784 (m_0 m_1 C_0 C_1) -1.38902 (m_0 m_2 L_0 L_2) -0.593729 (m_0 m_3 L_0 L_3) -0.4476 (m_1 m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (3, 'down_proj', 2)

`predicted normalized change = -0.928689 (m_3 C_3) +1.53259 (m_0 C_0) -0.292058 (m_1 m_2 C_1 C_2) -0.401758 (m_1 m_3 L_1 L_3) -0.646992 (m_2 C_2) +0.718923 (m_1 L_1) -1.03596 (m_0 m_1 C_0 C_1) +0.524284 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0755924 (m_0 L_0) +0.0316375 (m_1 L_1) -0.0583018 (m_0 m_3 C_0 C_3) -0.0472205 (m_2 L_2) +0.0160908 (m_3 C_3) +0.0548479 (m_1 m_2 C_1 C_2) -0.0498847 (m_0 m_2) -0.0238285 (m_2 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.