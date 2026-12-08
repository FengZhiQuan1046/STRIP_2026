# Local dependency mechanism

Motif: `piqa_down_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 16) | 0.617018 | 21.4926 |
| 1 | (6, 'down_proj', 29) | 0.577061 | 26.576 |
| 2 | (6, 'down_proj', 22) | 1.08147 | 25.2628 |
| 3 | (6, 'down_proj', 3) | 1.02681 | 37.1565 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'down_proj', 24)

`predicted normalized change = -1.43889 (m_0) +0.553308 (m_3) -0.530565 (m_2) +0.600691 (m_1 L_1) -0.379911 (m_1 m_3) +0.700186 (m_0 m_3) +0.361032 (m_0 m_1) +0.336566 (m_2 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (7, 'up_proj', 14)

`predicted normalized change = +0.409542 (m_2) +0.438916 (m_2 L_2) +0.0317761 (m_2 C_2)`

Selected terms: 3; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 14)

`predicted normalized change = +0.254798 (m_1) +0.30088 (m_3) -0.407731 (m_1 m_3) -0.232832 (m_3 C_3) +0.235308 (m_1 C_1) +0.365481 (m_1 L_1) +0.0701947 (m_1 m_3 C_1 C_3) -0.134307 (m_3 L_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.200312 (m_3) -0.176123 (m_1) -0.124383 (m_2) -0.102984 (m_0 L_0) +0.0393828 (m_1 m_2 C_1 C_2) +0.0188497 (m_0 C_0) -0.010323 (m_1 m_3 C_1 C_3) -0.0096466 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.