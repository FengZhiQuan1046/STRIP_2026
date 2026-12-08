# Local dependency mechanism

Motif: `winogrande_down_proj_band2_L35`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (34, 'up_proj', 0) | 204.512 | 183.158 |
| 1 | (34, 'down_proj', 0) | 336.479 | 236.573 |
| 2 | (34, 'up_proj', 13) | 19.5966 | 18.4092 |
| 3 | (34, 'up_proj', 14) | 25.3087 | 14.8898 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (35, 'down_proj', 35)

`predicted normalized change = +2.79716 (m_0 L_0) +0.614748 (m_3 C_3) +0.560829 (m_0 m_1 C_0 C_1) +0.575356 (m_2 L_2) +0.480633 (m_1 L_1) +2.92519 (m_0 m_3 L_0 L_3) +0.237995 (m_0 m_2 L_0 L_2) -2.69783 (m_0 m_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (35, 'down_proj', 10)

`predicted normalized change = +0.437602 (m_0 C_0) +0.174186 (m_1 L_1) +0.152991 (m_2) +0.0407315 (m_0 m_1 L_0 L_1) +0.195341 (m_0 m_2 L_0 L_2) +0.0575432 (m_1 m_2 L_1 L_2) +0.225563 (m_0 m_2 C_0 C_2) +0.425697 (m_0 L_0)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

### Target (35, 'down_proj', 8)

`predicted normalized change = -0.583696 (m_1 L_1) -1.95006 (m_0 L_0) -0.136285 (m_2) +0.152872 (m_0 m_1) +0.104432 (m_0 m_2) -0.0695586 (m_1 m_2 L_1 L_2) +0.308125 (m_1 C_1) +1.65064 (m_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.017734 (m_0) -0.0129725 (m_0 m_1 L_0 L_1) +0.00256551 (m_3 C_3) +0.0042316 (m_2 C_2) +0.00360495 (m_0 m_1 C_0 C_1) +0.000470208 (m_1 m_3 L_1 L_3) -0.0164832 (m_0 m_2) -0.00454816 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.