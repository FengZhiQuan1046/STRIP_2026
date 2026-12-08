# Local dependency mechanism

Motif: `piqa_up_proj_band2_L27`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (26, 'down_proj', 0) | 7.37222 | 6.06824 |
| 1 | (26, 'up_proj', 8) | 13.6736 | 1.68398 |
| 2 | (26, 'up_proj', 0) | 25.4457 | 19.473 |
| 3 | (26, 'down_proj', 1) | 11.8639 | 14.3586 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (27, 'up_proj', 7)

`predicted normalized change = -0.953715 (m_1 L_1) -0.700498 (m_0 L_0) +0.831433 (m_2) -0.304968 (m_0 m_1) -0.293082 (m_0 m_2 L_0 L_2) -0.0632493 (m_1 m_2) +0.00603959 (m_1 C_1) -0.289942 (m_0 C_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (27, 'down_proj', 1)

`predicted normalized change = -0.835881 (m_0 L_0) +1.3219 (m_3 L_3) +0.46341 (m_1 L_1) +0.337405 (m_2 C_2) +0.263884 (m_1 m_2 C_1 C_2) -0.364173 (m_0 m_2) +0.2612 (m_1 m_2 L_1 L_2) -0.789731 (m_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (27, 'up_proj', 11)

`predicted normalized change = -0.31583 (m_2 L_2) -0.150622 (m_0 L_0) +0.121708 (m_3 L_3) -0.026872 (m_0 m_2 C_0 C_2) -0.0447911 (m_0 m_3) -0.0233748 (m_2 m_3 C_2 C_3) -0.162947 (m_2 C_2) -0.0396567 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0272639 (m_1 L_1) -0.0230458 (m_2 L_2) -0.0189125 (m_3) -0.0273943 (m_1 m_2 C_1 C_2) +0.000238575 (m_0 C_0) -0.00390808 (m_0 m_3) -0.0179176 (m_1 m_2) +0.00227313 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.