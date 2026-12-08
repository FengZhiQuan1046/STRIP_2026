# Local dependency mechanism

Motif: `winogrande_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 1) | 1.41596 | 356.552 |
| 1 | (6, 'down_proj', 4) | 0.737208 | 34.077 |
| 2 | (6, 'up_proj', 13) | 31.6529 | 21.673 |
| 3 | (6, 'up_proj', 0) | 47.435 | 42.1461 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'up_proj', 0)

`predicted normalized change = -2.06732 (m_0) -1.31371 (m_1) -0.423605 (m_3 L_3) -0.48124 (m_2 L_2) +0.933751 (m_0 m_1) +0.284054 (m_0 m_3 L_0 L_3) -0.375298 (m_0 m_2 C_0 C_2) +0.471938 (m_0 L_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 139)

`predicted normalized change = +1.82927 (m_1) +1.6926 (m_0) -0.586437 (m_2 C_2) -1.51621 (m_0 m_1) -0.293104 (m_0 m_2) +0.18578 (m_2 m_3) +0.186716 (m_0 m_3 C_0 C_3) -0.144482 (m_1 m_3 L_1 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (7, 'up_proj', 12)

`predicted normalized change = -0.732658 (m_2 C_2) +1.27237 (m_0) +0.490286 (m_1) +0.245099 (m_0 m_2 C_0 C_2) +0.193733 (m_0 m_1 C_0 C_1) -0.0837235 (m_1 m_2 L_1 L_2) +0.105824 (m_0 L_0) +0.503981 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.194267 (m_0 C_0) -0.0742398 (m_1 L_1) +0.181143 (m_0 m_2 L_0 L_2) -0.0323058 (m_0 m_1) +0.185498 (m_0 L_0) -0.0605988 (m_0 m_3) -0.0304521 (m_3 C_3) -0.0120112 (m_1 m_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.