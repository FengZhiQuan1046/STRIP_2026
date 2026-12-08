# Local dependency mechanism

Motif: `obqa_down_proj_band1_L23`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (22, 'down_proj', 1) | 4.11143 | 5.4926 |
| 1 | (22, 'up_proj', 7) | 15.2022 | 1.45958 |
| 2 | (22, 'down_proj', 20) | 2.92214 | 0.935724 |
| 3 | (22, 'up_proj', 11) | 7.65882 | 5.45682 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (23, 'down_proj', 22)

`predicted normalized change = +0.660975 (m_0 C_0) +0.422852 (m_1 L_1) -0.382406 (m_2) -0.145896 (m_3) +0.485383 (m_0 L_0) +0.0417457 (m_1 C_1) -0.0941341 (m_0 m_3 L_0 L_3) -0.0661517 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (23, 'down_proj', 9)

`predicted normalized change = +0.341027 (m_0 C_0) -0.198236 (m_2 L_2) +0.184387 (m_3) +0.109713 (m_1 L_1) -0.0466582 (m_1 C_1) +0.0445574 (m_0 m_1) +0.079924 (m_0 L_0) +0.0203397 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (23, 'up_proj', 0)

`predicted normalized change = -0.235521 (m_0 L_0) -0.136277 (m_2 L_2) -0.229516 (m_1 L_1) +0.0328057 (m_1 m_2 L_1 L_2) -0.01664 (m_1 C_1) +0.0505695 (m_0) -0.01317 (m_0 m_2) +0.190345 (m_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0138833 (m_1 C_1) +0.00829138 (m_2 L_2) -0.00947271 (m_0 L_0) +0.0119506 (m_0 m_1 C_0 C_1) -0.0218958 (m_0 m_1 L_0 L_1) +0.0054265 (m_0 C_0) +0.000358535 (m_0 m_2 C_0 C_2) -0.0077262 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.