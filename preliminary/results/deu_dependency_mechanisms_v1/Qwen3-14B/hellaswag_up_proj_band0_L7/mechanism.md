# Local dependency mechanism

Motif: `hellaswag_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 5) | 0.870011 | 6.13927 |
| 1 | (6, 'down_proj', 0) | 1.85523 | 19.0923 |
| 2 | (6, 'down_proj', 4) | 0.51494 | 7.97836 |
| 3 | (6, 'down_proj', 1) | 2.13926 | 77.8073 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'up_proj', 9)

`predicted normalized change = -0.569148 (m_0) -0.592283 (m_2) -0.652478 (m_1) -0.0190882 (m_3 C_3) -0.633087 (m_1 m_3 L_1 L_3) +0.440999 (m_1 m_2) -0.213835 (m_2 m_3 C_2 C_3) -0.171648 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (7, 'down_proj', 118)

`predicted normalized change = -2.09168 (m_1 m_3) +0.714199 (m_3) -0.358377 (m_1) +0.686607 (m_2) -0.809577 (m_1 m_2 L_1 L_2) +0.149105 (m_2 m_3 C_2 C_3) -0.374757 (m_2 m_3) -0.0903551 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (7, 'down_proj', 139)

`predicted normalized change = +2.95583 (m_1 m_3 L_1 L_3) +1.20096 (m_2) -0.614751 (m_3 C_3) -0.216214 (m_1) +0.197019 (m_2 m_3 C_2 C_3) -0.544886 (m_1 m_2) -0.734223 (m_2 m_3) -0.420345 (m_3 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.323029 (m_1 m_3) +0.124722 (m_3 C_3) -0.119532 (m_0 m_1 L_0 L_1) +0.0781051 (m_2 L_2) -0.119499 (m_1 m_2) -0.0978498 (m_2 m_3) +0.00620583 (m_0 m_2 C_0 C_2) +0.169963 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.