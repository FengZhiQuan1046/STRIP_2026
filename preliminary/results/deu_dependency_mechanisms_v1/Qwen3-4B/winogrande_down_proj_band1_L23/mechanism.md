# Local dependency mechanism

Motif: `winogrande_down_proj_band1_L23`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (22, 'down_proj', 5) | 2.00461 | 0.190527 |
| 1 | (22, 'up_proj', 0) | 13.4005 | 17.7594 |
| 2 | (22, 'down_proj', 0) | 3.10297 | 2.2323 |
| 3 | (22, 'up_proj', 14) | 6.76628 | 1.01263 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (23, 'down_proj', 4)

`predicted normalized change = +0.213919 (m_2) +0.200019 (m_1 L_1) -0.252 (m_0 L_0) +0.156469 (m_3) +0.112593 (m_1 m_2 C_1 C_2) -0.0462193 (m_2 m_3 L_2 L_3) +0.027433 (m_1 m_3 C_1 C_3) -0.0116989 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (23, 'down_proj', 11)

`predicted normalized change = -0.212402 (m_2 L_2) -0.175446 (m_3 L_3) -0.205387 (m_0 L_0) +0.11625 (m_0 m_2 L_0 L_2) -0.0803914 (m_2 m_3 L_2 L_3) +0.0589924 (m_0 m_3) -0.0588567 (m_2 C_2) -0.018771 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (23, 'down_proj', 2)

`predicted normalized change = -0.0966337 (m_1) +0.101456 (m_0 L_0) +0.125145 (m_0 m_1) -0.0216543 (m_0 m_1 C_0 C_1) +0.00283588 (m_0 C_0) +0.0881585 (m_0) -0.0896537 (m_1 C_1) -0.0857293 (m_1 L_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0265083 (m_1 L_1) -0.0679025 (m_0 m_1 C_0 C_1) -0.045015 (m_0 m_1 L_0 L_1) +0.00283665 (m_0 C_0) +0.00852936 (m_2 L_2) -0.00661314 (m_0 m_1) -0.0136826 (m_0 L_0) +0.00188681 (m_1 m_3 L_1 L_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.