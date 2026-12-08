# Local dependency mechanism

Motif: `arce_down_proj_band2_L39`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (38, 'up_proj', 0) | 260.814 | 287.852 |
| 1 | (38, 'down_proj', 0) | 272.311 | 366.47 |
| 2 | (38, 'down_proj', 1) | 56.1439 | 61.7357 |
| 3 | (38, 'up_proj', 2) | 29.0652 | 37.6213 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (39, 'down_proj', 1)

`predicted normalized change = +0.550582 (m_3 L_3) -0.837838 (m_0 L_0) +0.162434 (m_1 m_2) -0.605502 (m_1 C_1) +0.459498 (m_2 L_2) +0.464424 (m_0 m_3 L_0 L_3) -0.539738 (m_0 m_2) -0.267742 (m_0 m_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (39, 'up_proj', 6)

`predicted normalized change = +0.298605 (m_0) +0.0482371 (m_2 L_2) -0.0784996 (m_0 m_2 C_0 C_2) +0.279455 (m_0 L_0) +0.187624 (m_0 C_0) +0.0290006 (m_2 C_2) -0.0563711 (m_0 m_2) +0.0196998 (m_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (39, 'down_proj', 111)

`predicted normalized change = +0.752774 (m_0) +0.0110097 (m_2 C_2) -0.326686 (m_0 m_2 L_0 L_2) -0.0999066 (m_0 C_0) +0.180446 (m_0 m_2 C_0 C_2) +0.0592951 (m_2) -0.133391 (m_0 L_0) +0.0775445 (m_0 m_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0964566 (m_0 C_0) -0.0316548 (m_1) +0.018126 (m_0 m_3 L_0 L_3) -0.0137123 (m_2 C_2) +0.0919688 (m_0 m_2) +0.0719281 (m_0 m_1) +0.0184106 (m_1 m_3 L_1 L_3) +0.0350855 (m_0 m_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.