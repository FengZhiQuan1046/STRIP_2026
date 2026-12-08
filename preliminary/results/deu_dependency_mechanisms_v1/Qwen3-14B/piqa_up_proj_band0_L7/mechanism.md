# Local dependency mechanism

Motif: `piqa_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 1) | 1.7244 | 297.112 |
| 1 | (6, 'down_proj', 3) | 0.298004 | 39.8668 |
| 2 | (6, 'down_proj', 2) | 1.07865 | 65.4236 |
| 3 | (6, 'down_proj', 0) | 1.87145 | 69.534 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'up_proj', 12)

`predicted normalized change = +0.49728 (m_1) +0.17286 (m_0) +0.296138 (m_0 m_1) +0.167413 (m_1 C_1) +0.0401823 (m_0 m_1 L_0 L_1) +0.0072037 (m_0 C_0) -0.0298979 (m_1 L_1) +0.0133306 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 1)

`predicted normalized change = +0.756869 (m_0) +0.263528 (m_1) +0.41386 (m_2) -0.249159 (m_3 L_3) +0.49683 (m_0 m_3 L_0 L_3) -0.243259 (m_0 m_2 L_0 L_2) -0.122686 (m_0 m_1) +0.236236 (m_1 C_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 118)

`predicted normalized change = -1.00034 (m_0 m_3) +1.00265 (m_1) -0.647663 (m_1 m_3) +0.316973 (m_2) -0.536241 (m_0 m_1) -0.605475 (m_3 L_3) +0.713488 (m_2 m_3) +0.262138 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.334733 (m_0 L_0) -0.151552 (m_2 C_2) +0.148351 (m_2 m_3 L_2 L_3) -0.133104 (m_1) -0.112895 (m_0 m_2 C_0 C_2) -0.0649555 (m_1 L_1) -0.0199714 (m_0 m_1 C_0 C_1) +0.0579424 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.