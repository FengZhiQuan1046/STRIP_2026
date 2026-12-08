# Local dependency mechanism

Motif: `obqa_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 1) | 1.50405 | 259.196 |
| 1 | (6, 'down_proj', 3) | 0.310159 | 34.5306 |
| 2 | (6, 'down_proj', 4) | 0.783658 | 24.9879 |
| 3 | (6, 'down_proj', 0) | 1.57991 | 60.8936 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'up_proj', 1)

`predicted normalized change = +2.87313 (m_0) +0.683995 (m_1) +0.635362 (m_3 C_3) +0.714239 (m_2) -1.15024 (m_0 m_2) -0.836592 (m_0 m_1) -0.710129 (m_0 m_3) -0.509529 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (7, 'down_proj', 900)

`predicted normalized change = +0.4834 (m_0) +0.558049 (m_2 L_2) -1.15904 (m_0 m_1) -0.924319 (m_0 m_2) +0.308691 (m_1) -0.306342 (m_1 m_2) -0.180594 (m_0 L_0) -0.448043 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (7, 'up_proj', 7)

`predicted normalized change = -0.596089 (m_0) +0.381478 (m_3 L_3) +0.0195367 (m_0 m_3) +0.12967 (m_0 L_0) -0.265443 (m_0 m_3 C_0 C_3) -0.255283 (m_0 m_3 L_0 L_3) +0.420187 (m_0 C_0) +0.347443 (m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.50746 (m_0) -0.322006 (m_3) -0.279663 (m_1) +0.148163 (m_1 m_3 L_1 L_3) +0.224954 (m_0 m_2 C_0 C_2) -0.0332477 (m_0 m_1 L_0 L_1) +0.158673 (m_1 L_1) -0.105713 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.