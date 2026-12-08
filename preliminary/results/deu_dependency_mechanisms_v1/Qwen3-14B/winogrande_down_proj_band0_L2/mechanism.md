# Local dependency mechanism

Motif: `winogrande_down_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'down_proj', 0) | 4.55161 | 5.04783 |
| 1 | (1, 'up_proj', 10) | 12.6552 | 12.6874 |
| 2 | (1, 'up_proj', 1) | 18.5773 | 11.0247 |
| 3 | (1, 'up_proj', 9) | 8.86515 | 6.97504 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'down_proj', 8)

`predicted normalized change = +13.9333 (m_0 L_0) -6.73915 (m_0 m_2) -0.44532 (m_3 L_3) +0.196114 (m_1 m_2 L_1 L_2) -1.04125 (m_0 m_3 L_0 L_3) +0.688535 (m_2 L_2) +0.618278 (m_1 L_1) -1.21725 (m_0 m_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (2, 'down_proj', 1)

`predicted normalized change = -5.22701 (m_0 L_0) +2.2483 (m_0 m_2) -0.0223507 (m_1 m_2 L_1 L_2) +0.807088 (m_0 m_1) -0.317957 (m_1 L_1) -0.290403 (m_2 L_2) +1.16436 (m_0 m_2 C_0 C_2) -1.0145 (m_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 23)

`predicted normalized change = +6.01357 (m_0 L_0) -3.0406 (m_0 m_2 C_0 C_2) -0.125457 (m_3 C_3) +0.0987009 (m_1 m_2 L_1 L_2) -0.393358 (m_0 m_3 L_0 L_3) +0.339808 (m_1 C_1) +0.244592 (m_2 C_2) -0.486001 (m_0 m_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.132291 (m_0 L_0) +0.120308 (m_0 m_2) -0.0242141 (m_2 L_2) -0.0123252 (m_1 m_3 L_1 L_3) -0.0159522 (m_0 m_3 C_0 C_3) +0.0162009 (m_0 m_1) -0.017613 (m_1 C_1) +0.0169336 (m_3 L_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.