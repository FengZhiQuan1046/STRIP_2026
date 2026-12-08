# Local dependency mechanism

Motif: `piqa_up_proj_band2_L24`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (23, 'up_proj', 2) | 9.86381 | 11.3795 |
| 1 | (23, 'up_proj', 4) | 13.9675 | 3.854 |
| 2 | (23, 'down_proj', 0) | 14.2076 | 17.6839 |
| 3 | (23, 'up_proj', 7) | 12.8582 | 4.36047 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (24, 'up_proj', 2)

`predicted normalized change = -0.385998 (m_0 L_0) +0.26345 (m_1 L_1) -0.140042 (m_3 L_3) +0.0901807 (m_2 L_2) -0.0295569 (m_3 C_3) +0.0104269 (m_0 m_2 L_0 L_2) +0.0083376 (m_1 C_1) +0.0098203 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (24, 'up_proj', 10)

`predicted normalized change = +0.144691 (m_3 L_3) +0.0762215 (m_1) -0.0458678 (m_2) +0.0156192 (m_1 m_2 C_1 C_2) +0.0218741 (m_1 m_3) +0.00341402 (m_2 m_3 C_2 C_3) +0.0309462 (m_1 m_2) -0.00509895 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (24, 'up_proj', 751)

`predicted normalized change = +0.138705 (m_2 L_2) +0.0557308 (m_1 L_1) -0.0437368 (m_0 L_0) +0.0102274 (m_1 m_2) +0.0331347 (m_1 C_1) -0.0103049 (m_0 m_1 L_0 L_1) -0.0168798 (m_0 m_2 L_0 L_2) -0.0243356 (m_0 C_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0197896 (m_3 L_3) -0.0147605 (m_2 L_2) +0.00788623 (m_0 C_0) +0.0027799 (m_1 m_2 L_1 L_2) -0.00279465 (m_1 C_1) +0.00413142 (m_1 L_1) +0.00677455 (m_0 m_2 L_0 L_2) -0.00267254 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.