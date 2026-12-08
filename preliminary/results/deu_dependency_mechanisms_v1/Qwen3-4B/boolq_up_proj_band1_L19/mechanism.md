# Local dependency mechanism

Motif: `boolq_up_proj_band1_L19`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (18, 'up_proj', 11) | 7.44016 | 2.61009 |
| 1 | (18, 'down_proj', 2) | 1.76042 | 0.65603 |
| 2 | (18, 'down_proj', 0) | 5.48368 | 3.82877 |
| 3 | (18, 'up_proj', 13) | 4.39201 | 3.41125 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (19, 'up_proj', 14)

`predicted normalized change = -0.607627 (m_0 L_0) -0.212322 (m_1 L_1) -0.227493 (m_2 L_2) -0.163198 (m_3 L_3) -0.0820478 (m_0 m_2 L_0 L_2) -0.0399593 (m_0 m_1) -0.0437487 (m_1 C_1) -0.0279436 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (19, 'down_proj', 118)

`predicted normalized change = -0.667768 (m_2 L_2) +0.0840204 (m_3 L_3) -0.00412782 (m_2 m_3 C_2 C_3) +0.00682104 (m_2 m_3) -0.100321 (m_2 C_2) +0.0488398 (m_3 C_3) +0.334718 (m_2) +0.0366313 (m_3)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (19, 'up_proj', 12)

`predicted normalized change = +0.339015 (m_0 L_0) -0.130836 (m_2 C_2) -0.106765 (m_3 L_3) -0.0804476 (m_1 L_1) -0.0310077 (m_0 m_1 C_0 C_1) -0.00864297 (m_1 m_2) -0.112234 (m_2 L_2) +0.0336199 (m_0 m_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0203267 (m_3) +0.0111585 (m_0) +0.0105926 (m_2) +0.00418488 (m_1 m_2 C_1 C_2) +0.106588 (m_1 m_2) +0.110468 (m_1 m_2 L_1 L_2) +0.00943024 (m_2 m_3 C_2 C_3) -0.00402144 (m_1 C_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.