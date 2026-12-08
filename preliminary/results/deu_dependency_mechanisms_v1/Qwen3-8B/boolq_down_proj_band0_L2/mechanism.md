# Local dependency mechanism

Motif: `boolq_down_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'down_proj', 0) | 2.50794 | 3.2197 |
| 1 | (1, 'up_proj', 0) | 44.4451 | 33.1693 |
| 2 | (1, 'up_proj', 1) | 31.9225 | 29.6597 |
| 3 | (1, 'down_proj', 1) | 0.711165 | 0.895735 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'down_proj', 1)

`predicted normalized change = -2.07915 (m_0 L_0) -4.19649 (m_0 m_2 L_0 L_2) -1.45295 (m_0 m_1 C_0 C_1) +0.564278 (m_1 m_2 L_1 L_2) +0.290562 (m_1 L_1) +0.035094 (m_2 L_2) -1.90346 (m_0) -2.37376 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 510)

`predicted normalized change = -3.03962 (m_0 L_0) -0.469859 (m_0 m_3 L_0 L_3) -0.890199 (m_0 m_1 C_0 C_1) -0.479735 (m_1) -0.344595 (m_3 L_3) -0.283625 (m_1 m_3) -0.373044 (m_2 m_3 L_2 L_3) -0.233537 (m_2 L_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 0)

`predicted normalized change = +2.27091 (m_0 L_0) +0.477115 (m_1) +0.608054 (m_0 m_1 C_0 C_1) +1.61705 (m_0) +0.54443 (m_0 m_1 L_0 L_1) -0.303667 (m_0 C_0) -0.387281 (m_1 L_1) -0.48038 (m_0 m_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0340724 (m_0 m_3 C_0 C_3) +0.00783574 (m_1) +0.0147176 (m_0 m_3 L_0 L_3) +0.00965443 (m_2 L_2) -0.0197194 (m_0 m_1 C_0 C_1) -0.00473136 (m_0 L_0) +0.00251102 (m_2 m_3 L_2 L_3) +0.00871489 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.