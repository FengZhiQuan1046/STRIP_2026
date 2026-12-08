# Local dependency mechanism

Motif: `winogrande_down_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'down_proj', 0) | 0.975849 | 2.8568 |
| 1 | (1, 'up_proj', 5) | 11.1578 | 2.91251 |
| 2 | (1, 'up_proj', 0) | 68.861 | 55.357 |
| 3 | (1, 'down_proj', 2) | 0.394535 | 0.922699 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'down_proj', 10)

`predicted normalized change = +4.36397 (m_0) +0.366655 (m_1) +0.498713 (m_1 C_1) +0.747032 (m_0 C_0) +0.939985 (m_0 m_1 C_0 C_1) +3.36379 (m_0 m_1) +2.48126 (m_0 m_1 L_0 L_1) -0.535646 (m_1 L_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 5)

`predicted normalized change = +1.6487 (m_0) +0.812668 (m_3) +1.15673 (m_2) -0.575743 (m_0 m_2 C_0 C_2) +0.557331 (m_0 m_3 L_0 L_3) -0.244226 (m_0 m_3 C_0 C_3) +1.56319 (m_0 L_0) -0.308461 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 0)

`predicted normalized change = -2.36133 (m_0 L_0) -0.478723 (m_3 L_3) +0.00964674 (m_1 m_2 L_1 L_2) +0.324092 (m_0 m_1 L_0 L_1) -0.465722 (m_2) +0.399387 (m_0 m_2 L_0 L_2) +0.206185 (m_1 L_1) -0.283656 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0798122 (m_0 L_0) +0.00734304 (m_0 C_0) +0.0400548 (m_1 m_2 C_1 C_2) +0.0415392 (m_3 C_3) -0.0857228 (m_0 m_3) -0.0248577 (m_2 m_3 L_2 L_3) -0.00249479 (m_1 m_3 L_1 L_3) -0.0153477 (m_3 L_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.