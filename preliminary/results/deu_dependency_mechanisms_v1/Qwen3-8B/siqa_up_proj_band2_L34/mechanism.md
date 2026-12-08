# Local dependency mechanism

Motif: `siqa_up_proj_band2_L34`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (33, 'up_proj', 0) | 87.4456 | 87.8387 |
| 1 | (33, 'up_proj', 2) | 17.0578 | 29.4526 |
| 2 | (33, 'down_proj', 4087) | 6.40562 | 4.88132 |
| 3 | (33, 'down_proj', 0) | 94.785 | 96.8967 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (34, 'up_proj', 4)

`predicted normalized change = +0.353062 (m_0 L_0) +0.279931 (m_1 L_1) -0.0126474 (m_0 m_3) -0.028288 (m_2 C_2) -0.0469945 (m_0 m_1 C_0 C_1) -0.0234697 (m_3) -0.0246989 (m_1 m_3 L_1 L_3) -0.00933349 (m_0 m_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (34, 'down_proj', 4094)

`predicted normalized change = +1.19357 (m_0 L_0) -0.476993 (m_1 C_1) -0.60707 (m_2) +0.213414 (m_3 L_3) +0.619072 (m_0 m_1 L_0 L_1) -0.0306419 (m_0 m_3) -0.155214 (m_0 m_2 L_0 L_2) +0.152121 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (34, 'down_proj', 21)

`predicted normalized change = -0.517037 (m_2 C_2) +0.224226 (m_3 L_3) +0.0975066 (m_0 m_3) -0.209716 (m_2 m_3 C_2 C_3) -3.18827 (m_0 m_2 L_0 L_2) +0.0443185 (m_0) +2.13218 (m_0 m_2) +0.914151 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0162066 (m_2 C_2) +0.0132643 (m_0 m_3) -0.00942604 (m_1 C_1) +0.0114458 (m_3) +0.00916203 (m_0) +0.0107755 (m_0 m_1 C_0 C_1) -0.000281605 (m_1 m_3 L_1 L_3) -0.00532715 (m_0 m_1)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.