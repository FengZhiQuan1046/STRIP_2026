# Local dependency mechanism

Motif: `winogrande_down_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'down_proj', 0) | 2.30933 | 4.17338 |
| 1 | (1, 'up_proj', 0) | 42.2932 | 32.2635 |
| 2 | (1, 'up_proj', 1) | 31.5829 | 28.4287 |
| 3 | (1, 'up_proj', 7) | 5.40051 | 1.77211 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'down_proj', 1)

`predicted normalized change = -8.34807 (m_0 L_0) -10.0693 (m_0 m_2 L_0 L_2) -5.30742 (m_0 m_1 L_0 L_1) -0.397812 (m_1 m_2) +0.662427 (m_1 L_1) -0.273285 (m_2) +4.15365 (m_0 m_2 C_0 C_2) +0.405618 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (2, 'down_proj', 4)

`predicted normalized change = -7.01744 (m_0 L_0) -5.15013 (m_0 m_1 L_0 L_1) +0.443976 (m_1 m_3 L_1 L_3) -2.7244 (m_0 m_2 L_0 L_2) +1.40141 (m_2 L_2) +1.08869 (m_1 L_1) -0.585635 (m_2 m_3 L_2 L_3) +0.57348 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (2, 'down_proj', 0)

`predicted normalized change = +7.68168 (m_0 L_0) +0.751624 (m_1) +5.52196 (m_0 m_1 L_0 L_1) -1.99286 (m_0 C_0) -1.42455 (m_0) -1.42358 (m_0 m_1 C_0 C_1) -0.410618 (m_1 L_1) +1.74754 (m_0 m_1)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.333261 (m_0) -0.053188 (m_2) +0.368722 (m_0 m_2 C_0 C_2) -0.0899994 (m_0 m_1 C_0 C_1) +0.0385193 (m_1 L_1) -0.311957 (m_0 m_2) -0.0551442 (m_0 L_0) +0.00886008 (m_1 m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.