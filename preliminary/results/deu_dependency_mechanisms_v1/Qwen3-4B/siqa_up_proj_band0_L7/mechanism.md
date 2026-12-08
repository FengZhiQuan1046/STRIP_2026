# Local dependency mechanism

Motif: `siqa_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 3) | 1.11184 | 33.0072 |
| 1 | (6, 'down_proj', 29) | 0.535674 | 23.451 |
| 2 | (6, 'down_proj', 33) | 0.37953 | 22.1281 |
| 3 | (6, 'down_proj', 0) | 0.827113 | 46.5698 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'up_proj', 45)

`predicted normalized change = -0.977273 (m_0 L_0) -0.0270486 (m_1 m_2) -0.734435 (m_1) -0.477395 (m_2 C_2) +0.407991 (m_3) +0.220731 (m_0 m_3 C_0 C_3) +0.379281 (m_0 m_1) +0.230387 (m_1 m_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 25)

`predicted normalized change = +0.365382 (m_3 L_3) +0.274187 (m_2) +0.0789467 (m_2 m_3 C_2 C_3) +0.143493 (m_2 m_3 L_2 L_3) +0.110416 (m_3 C_3) +0.183924 (m_2 m_3) +0.190407 (m_2 L_2) +0.187944 (m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 12)

`predicted normalized change = -0.185919 (m_1) +0.107526 (m_2) -0.0682134 (m_1 m_2) +0.0261059 (m_1 C_1) +0.104115 (m_2 C_2) +0.015392 (m_1 m_2 C_1 C_2) +0.0877877 (m_2 L_2) -0.114479 (m_1 L_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.193986 (m_0) -0.0858671 (m_3 L_3) +0.121077 (m_1 m_3 L_1 L_3) -0.0729675 (m_1) -0.00803704 (m_0 m_1 C_0 C_1) +0.0476934 (m_0 m_3 C_0 C_3) -0.00104801 (m_1 m_2 C_1 C_2) -0.0130078 (m_3 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.