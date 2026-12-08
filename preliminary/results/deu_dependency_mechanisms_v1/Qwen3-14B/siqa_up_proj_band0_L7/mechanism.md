# Local dependency mechanism

Motif: `siqa_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 1) | 1.60115 | 263.665 |
| 1 | (6, 'down_proj', 2) | 1.02998 | 58.3995 |
| 2 | (6, 'up_proj', 0) | 46.7594 | 42.6817 |
| 3 | (6, 'up_proj', 4) | 33.7853 | 33.6267 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'up_proj', 0)

`predicted normalized change = -2.46077 (m_0) -1.57056 (m_1) +1.89484 (m_0 m_1) -0.406913 (m_2) +0.61055 (m_1 m_3 C_1 C_3) +0.176859 (m_3 L_3) +0.261809 (m_0 m_2 L_0 L_2) +0.203186 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (7, 'down_proj', 1)

`predicted normalized change = +0.979458 (m_1) +1.08364 (m_0) -1.31367 (m_0 m_1) +0.258283 (m_2 L_2) -0.333089 (m_3) -0.273196 (m_1 m_2 C_1 C_2) +0.202279 (m_2 m_3 C_2 C_3) -0.130719 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (7, 'down_proj', 0)

`predicted normalized change = +0.56869 (m_1) +0.262932 (m_2 C_2) +0.483905 (m_0) -0.724153 (m_0 m_1) -0.241531 (m_3) -0.146804 (m_1 m_2 L_1 L_2) +0.0847279 (m_2 m_3 L_2 L_3) +0.0681919 (m_1 m_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.697097 (m_0) -0.0360077 (m_1 m_3 L_1 L_3) -0.0717581 (m_0 m_2 L_0 L_2) -0.00586784 (m_0 m_3 L_0 L_3) -0.107545 (m_1 C_1) -0.0341257 (m_0 L_0) -0.195386 (m_0 m_1 L_0 L_1) +0.079831 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.