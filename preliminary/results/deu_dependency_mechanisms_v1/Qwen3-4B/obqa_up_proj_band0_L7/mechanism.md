# Local dependency mechanism

Motif: `obqa_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 11) | 1.09237 | 31.2421 |
| 1 | (6, 'down_proj', 5) | 1.88055 | 36.2955 |
| 2 | (6, 'down_proj', 9) | 0.13891 | 24.145 |
| 3 | (6, 'down_proj', 12) | 0.517606 | 16.2638 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'up_proj', 58)

`predicted normalized change = +0.321166 (m_0) -0.294283 (m_1 C_1) +0.296034 (m_2) +0.188073 (m_3) +0.16564 (m_0 m_1 L_0 L_1) -0.149971 (m_0 m_2) -0.121826 (m_1 m_2) -0.0500734 (m_2 m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 1)

`predicted normalized change = -0.848816 (m_1) +0.291615 (m_2) -0.129457 (m_3 C_3) +0.282686 (m_2 m_3) -0.112412 (m_1 m_2 C_1 C_2) -0.0598241 (m_1 m_2 L_1 L_2) -0.00156878 (m_1 m_3 C_1 C_3) -0.00455685 (m_2 L_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 7)

`predicted normalized change = +0.37983 (m_2) +0.372353 (m_0 L_0) +0.266663 (m_3) -0.132986 (m_0 m_2) +0.077658 (m_0 m_3) -0.00712018 (m_2 m_3 C_2 C_3) +0.0404057 (m_2 C_2) -0.0193221 (m_2 m_3 L_2 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.315627 (m_0 C_0) +0.326513 (m_1 C_1) -0.167447 (m_2 C_2) -0.129274 (m_0 m_3 L_0 L_3) +0.102244 (m_0 m_1 L_0 L_1) -0.149085 (m_2 m_3) -0.0389147 (m_0 m_2 L_0 L_2) +0.171058 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.