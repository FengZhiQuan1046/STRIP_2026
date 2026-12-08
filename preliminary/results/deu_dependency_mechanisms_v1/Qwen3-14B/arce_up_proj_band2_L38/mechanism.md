# Local dependency mechanism

Motif: `arce_up_proj_band2_L38`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (37, 'down_proj', 1) | 35.4832 | 46.3038 |
| 1 | (37, 'up_proj', 2) | 28.7131 | 37.1463 |
| 2 | (37, 'up_proj', 3) | 14.2809 | 15.6235 |
| 3 | (37, 'down_proj', 0) | 111.752 | 157.893 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (38, 'up_proj', 5)

`predicted normalized change = +0.352871 (m_0 L_0) +0.685063 (m_1 L_1) -0.254211 (m_2 L_2) -0.0241027 (m_0 m_1 L_0 L_1) -0.0416784 (m_1 m_2 C_1 C_2) +0.328359 (m_0) +0.0229369 (m_0 m_2 C_0 C_2) -0.14137 (m_0 m_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (38, 'up_proj', 3)

`predicted normalized change = +0.284143 (m_1 L_1) -0.123196 (m_3 L_3) +0.0516966 (m_2 L_2) -0.0543615 (m_0 C_0) +0.0114353 (m_0 m_1 L_0 L_1) -0.00787732 (m_2 m_3 C_2 C_3) +0.00450948 (m_1 m_2) +0.00464484 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (38, 'up_proj', 27)

`predicted normalized change = +0.187726 (m_0 L_0) +0.0704615 (m_1 C_1) -0.0531833 (m_2 L_2) -0.0147733 (m_0 m_1) +0.0305667 (m_3) +0.0459327 (m_2 m_3 L_2 L_3) +0.0264632 (m_0 m_2) -0.0109866 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0404978 (m_3) +0.014395 (m_1 C_1) -0.0123652 (m_2 C_2) +0.00682874 (m_0) -0.0149377 (m_0 m_1 L_0 L_1) +0.0187602 (m_0 m_1) -0.00568975 (m_1 m_3 C_1 C_3) -0.00443574 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.