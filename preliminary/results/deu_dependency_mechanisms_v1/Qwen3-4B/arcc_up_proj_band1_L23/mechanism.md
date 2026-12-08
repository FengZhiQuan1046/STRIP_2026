# Local dependency mechanism

Motif: `arcc_up_proj_band1_L23`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (22, 'up_proj', 5) | 12.9989 | 3.66201 |
| 1 | (22, 'up_proj', 9) | 10.3006 | 3.27642 |
| 2 | (22, 'up_proj', 0) | 16.1161 | 17.8221 |
| 3 | (22, 'down_proj', 7) | 1.96249 | 0.184217 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (23, 'up_proj', 5)

`predicted normalized change = +0.259363 (m_0 L_0) +0.289161 (m_1 L_1) +0.201132 (m_2) +0.121116 (m_3 L_3) +0.0262448 (m_2 m_3) +0.0189707 (m_0 m_2) +0.00315 (m_0 m_3 C_0 C_3) +0.182645 (m_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (23, 'down_proj', 273)

`predicted normalized change = -0.130774 (m_0) -0.0792287 (m_1) -0.0231957 (m_0 m_1 C_0 C_1) +0.0360573 (m_0 C_0) +0.0213354 (m_1 C_1) +0.0142291 (m_0 m_1) -0.103302 (m_0 L_0) -0.0214759 (m_1 L_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (23, 'up_proj', 10)

`predicted normalized change = -0.0759073 (m_0 L_0) +0.0543387 (m_3 L_3) -0.0516895 (m_0 m_3) +0.00767518 (m_0 m_3 C_0 C_3) +0.0059917 (m_3 C_3) -0.0153417 (m_0 C_0) +0.0225139 (m_3) +0.0005815 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0315715 (m_0 L_0) +0.0241408 (m_2) +0.0128291 (m_1 L_1) +0.0242705 (m_2 m_3 C_2 C_3) -0.00407016 (m_0 m_2 C_0 C_2) +0.0100329 (m_3) -0.00516593 (m_2 m_3 L_2 L_3) +0.0181137 (m_2 m_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.