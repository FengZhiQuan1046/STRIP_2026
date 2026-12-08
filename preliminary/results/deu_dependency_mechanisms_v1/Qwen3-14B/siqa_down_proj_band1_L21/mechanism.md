# Local dependency mechanism

Motif: `siqa_down_proj_band1_L21`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (20, 'down_proj', 0) | 24.1828 | 24.4922 |
| 1 | (20, 'up_proj', 10) | 6.25703 | 3.96455 |
| 2 | (20, 'up_proj', 15) | 7.14544 | 5.81792 |
| 3 | (20, 'up_proj', 30) | 4.84966 | 4.49875 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (21, 'down_proj', 0)

`predicted normalized change = +1.27046 (m_0 L_0) +0.0898368 (m_1 L_1) +0.0476265 (m_2 L_2) -0.0794642 (m_0 m_2 C_0 C_2) +0.531326 (m_0 C_0) +0.0455779 (m_0 m_1) +0.021512 (m_1 m_2 C_1 C_2) +0.295168 (m_0)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (21, 'down_proj', 34)

`predicted normalized change = -1.1145 (m_0 C_0) -0.112665 (m_3 L_3) +0.358381 (m_0 m_3 L_0 L_3) -0.31558 (m_0 m_2 C_0 C_2) -0.0702915 (m_2 L_2) +0.272787 (m_0 m_2 L_0 L_2) +0.230079 (m_0 m_3) -0.0471436 (m_2 m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (21, 'up_proj', 0)

`predicted normalized change = +0.948131 (m_0 L_0) -0.0533599 (m_2 L_2) +0.256165 (m_0 C_0) -0.0782473 (m_0) +0.0241009 (m_0 m_2 C_0 C_2) -0.0168503 (m_0 m_2 L_0 L_2) -0.0193202 (m_2 C_2) +0.0150727 (m_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0198334 (m_0 C_0) +0.0121174 (m_2 C_2) -0.0102397 (m_3) -0.0024398 (m_0 m_1 C_0 C_1) +0.0246655 (m_0 m_2 L_0 L_2) +0.00178694 (m_2 L_2) -0.0203196 (m_0 m_3 C_0 C_3) +0.00112381 (m_0 m_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.