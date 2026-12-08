# Local dependency mechanism

Motif: `siqa_up_proj_band0_L3`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (2, 'up_proj', 0) | 885.084 | 775.116 |
| 1 | (2, 'down_proj', 0) | 1.04069 | 1.38638 |
| 2 | (2, 'up_proj', 27) | 28.3887 | 25.4037 |
| 3 | (2, 'down_proj', 2) | 1.49622 | 1.60353 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (3, 'up_proj', 14)

`predicted normalized change = +1.06399 (m_0 L_0) +0.2975 (m_1 C_1) +0.243644 (m_3 C_3) -0.55912 (m_0 m_1 L_0 L_1) -0.0291109 (m_0 m_3 C_0 C_3) +0.0293209 (m_1 m_3) +0.487471 (m_0 C_0) +0.255993 (m_1)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (3, 'down_proj', 2)

`predicted normalized change = +2.13098 (m_0 L_0) -0.610254 (m_2 L_2) +0.436543 (m_1 L_1) -1.49053 (m_0 m_1 C_0 C_1) -0.0161812 (m_1 m_2 C_1 C_2) +0.60494 (m_1 C_1) -0.118863 (m_0 m_2) -0.848564 (m_0 m_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (3, 'down_proj', 45)

`predicted normalized change = -1.14402 (m_0 C_0) -0.60691 (m_0 m_1) +0.303581 (m_3) +0.720807 (m_0 m_3) +0.146609 (m_1 L_1) -0.159999 (m_1 m_3) +0.343293 (m_0 m_3 C_0 C_3) -0.474976 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.149351 (m_0) +0.0398985 (m_2 L_2) -0.0560203 (m_1 m_2 C_1 C_2) +0.0217661 (m_0 m_1 C_0 C_1) -0.262968 (m_0 m_3 C_0 C_3) +0.26022 (m_0 m_3 L_0 L_3) +0.0175435 (m_2 m_3 C_2 C_3) -0.00743016 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.