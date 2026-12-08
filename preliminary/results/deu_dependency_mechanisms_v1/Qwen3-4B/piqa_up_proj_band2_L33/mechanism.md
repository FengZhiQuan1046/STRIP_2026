# Local dependency mechanism

Motif: `piqa_up_proj_band2_L33`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (32, 'up_proj', 0) | 44.1186 | 49.494 |
| 1 | (32, 'up_proj', 1) | 20.146 | 19.6718 |
| 2 | (32, 'up_proj', 2) | 25.1825 | 30.3396 |
| 3 | (32, 'down_proj', 1) | 14.5091 | 22.8866 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (33, 'up_proj', 3)

`predicted normalized change = -0.719382 (m_0 L_0) +0.560703 (m_1 L_1) -0.177662 (m_3 L_3) +0.0923215 (m_2 C_2) -0.071661 (m_0 m_1 C_0 C_1) -0.0521613 (m_0 m_2 C_0 C_2) +0.0562577 (m_1 m_2 C_1 C_2) -0.035331 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (33, 'up_proj', 1)

`predicted normalized change = -0.158541 (m_0 C_0) +0.52455 (m_1 L_1) -0.115429 (m_0 m_1) -0.370442 (m_0 L_0) +0.11098 (m_1 C_1) +0.121439 (m_0) -0.21959 (m_1) -0.0801096 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (33, 'down_proj', 2556)

`predicted normalized change = -0.302905 (m_0 L_0) -0.0869753 (m_2 C_2) +0.0430396 (m_1 C_1) -0.0475533 (m_0 m_1) +0.00821068 (m_1 m_2 L_1 L_2) +0.0199598 (m_0 C_0) +0.0411618 (m_1 L_1) +0.00330262 (m_0 m_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0233532 (m_2) +0.0207303 (m_1 L_1) -0.0117646 (m_0 C_0) -0.0212568 (m_0 m_1 L_0 L_1) -0.0130592 (m_1 m_3 C_1 C_3) +0.026397 (m_1 m_2 C_1 C_2) -0.0187459 (m_0 m_2 C_0 C_2) -0.0159349 (m_2 m_3 L_2 L_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.