# Local dependency mechanism

Motif: `arce_up_proj_band0_L1`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (0, 'down_proj', 0) | 2.29064 | 3.03138 |
| 1 | (0, 'up_proj', 0) | 4.79815 | 0.656479 |
| 2 | (0, 'down_proj', 1) | 0.231441 | 0.576361 |
| 3 | (0, 'down_proj', 4) | 0.258617 | 0.0967496 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (1, 'up_proj', 3)

`predicted normalized change = -0.958521 (m_0) -0.288509 (m_0 m_1 L_0 L_1) +0.0499015 (m_1) -0.889556 (m_0 C_0) -0.887814 (m_0 L_0) -0.00148645 (m_0 m_1 C_0 C_1) -0.330444 (m_0 m_1) +0.0040559 (m_1 C_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (1, 'down_proj', 10)

`predicted normalized change = -2.47307 (m_0 L_0) -0.602965 (m_2 C_2) -0.458442 (m_3 L_3) -0.264934 (m_1) -0.719208 (m_0 m_3 L_0 L_3) +2.42365 (m_0 m_2 L_0 L_2) +0.539592 (m_0 m_1) -1.92649 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (1, 'down_proj', 167)

`predicted normalized change = +1.01526 (m_0 L_0) +1.01213 (m_0) +0.986501 (m_0 C_0)`

Selected terms: 3; ridge alpha: 100.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.833423 (m_0 L_0) -0.895203 (m_0 m_2 L_0 L_2) -0.254626 (m_0 m_1 C_0 C_1) +0.120683 (m_0 m_3 C_0 C_3) -0.0465336 (m_0 m_1 L_0 L_1) +0.0282216 (m_0 m_3 L_0 L_3) +0.504001 (m_0 m_2 C_0 C_2) -0.0169975 (m_2 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.