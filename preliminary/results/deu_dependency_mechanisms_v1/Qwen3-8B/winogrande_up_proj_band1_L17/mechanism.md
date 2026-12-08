# Local dependency mechanism

Motif: `winogrande_up_proj_band1_L17`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (16, 'down_proj', 0) | 6.97616 | 16.4825 |
| 1 | (16, 'down_proj', 2) | 1.48545 | 1.34257 |
| 2 | (16, 'down_proj', 21) | 1.85337 | 1.00402 |
| 3 | (16, 'up_proj', 10) | 9.07774 | 5.45334 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (17, 'up_proj', 4)

`predicted normalized change = -0.390318 (m_0 L_0) +0.238626 (m_1 L_1) -0.0697973 (m_3 L_3) -0.020787 (m_1 m_3 L_1 L_3) -0.128152 (m_0) +0.209079 (m_0 m_3) +0.0410692 (m_1 C_1) -0.19252 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (17, 'down_proj', 90)

`predicted normalized change = -0.197886 (m_1 L_1) +0.241167 (m_0) -0.147834 (m_3 C_3) -0.102749 (m_2 L_2) -0.0633829 (m_0 m_1 L_0 L_1) -0.170073 (m_0 m_3 C_0 C_3) +0.179968 (m_0 m_3) +0.0302018 (m_0 L_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (17, 'up_proj', 25)

`predicted normalized change = -0.314415 (m_2 L_2) +0.121637 (m_0) +0.178362 (m_3) -0.106131 (m_0 m_2 C_0 C_2) -0.277371 (m_0 m_3 C_0 C_3) -0.0616467 (m_2 m_3) +0.203494 (m_0 m_3 L_0 L_3) +0.120147 (m_0 L_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.00969284 (m_1 C_1) -0.0112637 (m_0 C_0) +0.0137709 (m_0 m_2 L_0 L_2) -0.00942391 (m_2 C_2) +0.00811735 (m_0 m_3 C_0 C_3) -0.0146149 (m_0 m_3 L_0 L_3) -0.00977699 (m_1 m_3) +0.00199086 (m_3 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.