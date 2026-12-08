# Local dependency mechanism

Motif: `boolq_down_proj_band2_L38`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (37, 'up_proj', 3) | 23.5344 | 19.2254 |
| 1 | (37, 'down_proj', 0) | 112.219 | 178.353 |
| 2 | (37, 'down_proj', 1) | 24.5313 | 49.1186 |
| 3 | (37, 'down_proj', 5119) | 3.81606 | 2.71474 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (38, 'down_proj', 21)

`predicted normalized change = +0.207285 (m_1) +0.207609 (m_0 L_0) -0.0731333 (m_2 L_2) +0.0225538 (m_3 L_3) -0.177414 (m_0 m_1 L_0 L_1) +0.0896395 (m_0 m_1 C_0 C_1) -0.033084 (m_0 m_2 L_0 L_2) +0.0410473 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (38, 'up_proj', 5)

`predicted normalized change = +0.350776 (m_2 L_2) -0.421841 (m_0 L_0) -0.139975 (m_3 L_3) +0.0964519 (m_0 m_2 C_0 C_2) +0.101599 (m_2 C_2) -0.0626169 (m_0) +0.0408694 (m_0 m_3) +0.032186 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (38, 'down_proj', 3)

`predicted normalized change = +0.172195 (m_1 L_1) +0.0677745 (m_2 L_2) -0.0620092 (m_3 L_3) -0.0378179 (m_0 L_0) -0.00997291 (m_0 m_2 L_0 L_2) +0.0217321 (m_1 m_3 L_1 L_3) -0.0353569 (m_1 m_3 C_1 C_3) -0.00416472 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.00622621 (m_3 L_3) +0.00842655 (m_2 C_2) -0.00689256 (m_0 C_0) -0.0262034 (m_1 m_2 L_1 L_2) -0.00831256 (m_1 m_3 C_1 C_3) -0.0221128 (m_1 m_2) +0.0137227 (m_0 m_3) +0.0116884 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.