# Local dependency mechanism

Motif: `obqa_down_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'down_proj', 0) | 4.76973 | 4.70052 |
| 1 | (1, 'up_proj', 10) | 12.9569 | 12.7853 |
| 2 | (1, 'up_proj', 8) | 17.3381 | 16.4451 |
| 3 | (1, 'up_proj', 7) | 5.17396 | 6.51407 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'down_proj', 23)

`predicted normalized change = +4.86305 (m_0 L_0) +2.13048 (m_0 m_2) -0.339196 (m_2 C_2) +0.261816 (m_1 C_1) -0.0738182 (m_0 m_1 C_0 C_1) +0.475981 (m_0 m_3) -0.133576 (m_3 C_3) +0.584824 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 1)

`predicted normalized change = -4.39215 (m_0 L_0) -1.90306 (m_0 m_2) +0.221447 (m_2 C_2) +0.0240874 (m_1 m_3 C_1 C_3) -0.340707 (m_0 m_1 C_0 C_1) -0.192396 (m_1 C_1) +0.150033 (m_3 C_3) -0.477396 (m_0 m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 0)

`predicted normalized change = +4.98726 (m_0 L_0) +1.04693 (m_0 m_2) -0.273942 (m_2 C_2) -0.121339 (m_1 m_3 C_1 C_3) +0.0242566 (m_1 m_2 C_1 C_2) -0.430828 (m_0 m_1 C_0 C_1) +0.188897 (m_1 C_1) -0.185253 (m_0 m_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.121373 (m_0 C_0) -0.049672 (m_0 m_1) +0.0373154 (m_0 m_3 L_0 L_3) +0.00142663 (m_2 C_2) +0.0817028 (m_0 m_2 L_0 L_2) -0.0081572 (m_1 L_1) +0.0658986 (m_0 m_2 C_0 C_2) +0.0521106 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.