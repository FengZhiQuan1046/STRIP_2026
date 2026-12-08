# Local dependency mechanism

Motif: `arcc_up_proj_band2_L35`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (34, 'up_proj', 0) | 195.43 | 200.083 |
| 1 | (34, 'down_proj', 2) | 23.8402 | 34.2219 |
| 2 | (34, 'down_proj', 5) | 39.215 | 36.1763 |
| 3 | (34, 'up_proj', 13) | 17.4725 | 20.0179 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (35, 'up_proj', 4)

`predicted normalized change = +0.779151 (m_0) -0.129836 (m_1 L_1) +0.0733414 (m_0 m_1 C_0 C_1) +0.0950768 (m_0 L_0) -0.016446 (m_0 C_0) +0.037081 (m_0 m_1 L_0 L_1) -0.0320077 (m_0 m_1) +0.0248324 (m_1 C_1)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (35, 'down_proj', 2)

`predicted normalized change = -0.42015 (m_0 L_0) -0.201768 (m_3 L_3) +0.175532 (m_2 L_2) -0.148777 (m_0 m_2 L_0 L_2) +0.0809114 (m_1 L_1) +0.144458 (m_0 m_1) -0.326885 (m_0 C_0) -0.0144303 (m_1 m_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (35, 'down_proj', 1)

`predicted normalized change = +0.554513 (m_0 L_0) -0.0779966 (m_1 L_1) +0.21764 (m_0 m_1 C_0 C_1) -0.0591813 (m_2 L_2) +0.0219826 (m_0 m_2 C_0 C_2) +0.0240458 (m_1 m_2 L_1 L_2) +0.12983 (m_0 C_0) -0.0456687 (m_1 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0708982 (m_2 C_2) -0.0534708 (m_0 m_2 L_0 L_2) +0.0227154 (m_1 L_1) -0.0230292 (m_0 m_3 C_0 C_3) -0.0446825 (m_0 m_1 C_0 C_1) +0.0092446 (m_3 L_3) -0.0135156 (m_0 C_0) +0.0135338 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.