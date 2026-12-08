# Local dependency mechanism

Motif: `obqa_up_proj_band1_L20`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (19, 'up_proj', 1) | 12.1475 | 1.83481 |
| 1 | (19, 'down_proj', 0) | 7.50236 | 12.033 |
| 2 | (19, 'up_proj', 18) | 6.11976 | 1.50398 |
| 3 | (19, 'up_proj', 4) | 8.91135 | 5.42137 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (20, 'up_proj', 1)

`predicted normalized change = +0.844894 (m_0 L_0) +0.15541 (m_2) -0.076812 (m_1) +0.0888223 (m_0 m_1 C_0 C_1) +0.0433572 (m_1 m_2 C_1 C_2) +0.124338 (m_1 m_2 L_1 L_2) +0.108524 (m_1 m_2) +0.00961948 (m_2 C_2)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (20, 'down_proj', 1)

`predicted normalized change = +0.848087 (m_1 C_1) -0.161765 (m_2 m_3 L_2 L_3) -0.295849 (m_1 m_2) +0.188253 (m_3 L_3) +0.427235 (m_1 L_1) +0.119262 (m_1 m_3 L_1 L_3) -0.138024 (m_3 C_3) -0.0317044 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (20, 'down_proj', 4)

`predicted normalized change = -0.556344 (m_1 L_1) -0.342298 (m_0 L_0) -0.0804325 (m_3 L_3) -0.0870185 (m_0 m_3 L_0 L_3) -0.0372532 (m_0 m_1 C_0 C_1) +0.0674051 (m_1 m_3 C_1 C_3) -0.158274 (m_1 C_1) -0.014709 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0376267 (m_1 C_1) +0.0121718 (m_0 C_0) +0.0156122 (m_0 L_0) +0.00560629 (m_3 L_3) +0.0158102 (m_0 m_1) +0.015073 (m_0 m_1 C_0 C_1) +0.00119552 (m_2 m_3 C_2 C_3) -0.00355359 (m_2 L_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.