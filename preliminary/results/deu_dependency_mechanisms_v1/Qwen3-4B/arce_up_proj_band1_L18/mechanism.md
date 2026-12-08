# Local dependency mechanism

Motif: `arce_up_proj_band1_L18`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (17, 'down_proj', 0) | 9.25324 | 4.24399 |
| 1 | (17, 'up_proj', 1) | 5.90058 | 2.47048 |
| 2 | (17, 'up_proj', 12) | 9.51687 | 2.18154 |
| 3 | (17, 'up_proj', 11) | 5.7341 | 1.13166 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (18, 'up_proj', 2)

`predicted normalized change = -1.32654 (m_0 L_0) +0.28411 (m_1 L_1) -0.20326 (m_3 L_3) -0.127987 (m_0 m_1) +0.125403 (m_0) +0.0185994 (m_1 C_1) +0.0209719 (m_1 m_3) -0.0312806 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (18, 'down_proj', 67)

`predicted normalized change = +0.748047 (m_0 L_0) +0.2514 (m_2 L_2) +0.125711 (m_3 L_3) -0.0240703 (m_0 m_3 C_0 C_3) -0.0964993 (m_0 m_3) -0.0622668 (m_2 m_3 L_2 L_3) -0.0559084 (m_0 m_2) -0.143784 (m_0 C_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (18, 'down_proj', 72)

`predicted normalized change = +0.560194 (m_0 C_0) +0.370941 (m_2 L_2) -0.235565 (m_1 L_1) -0.204122 (m_0 m_2 C_0 C_2) -0.85361 (m_0 m_1) +0.0363592 (m_1 m_2 C_1 C_2) -0.0983862 (m_1 m_2) -0.64652 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0414306 (m_0 C_0) +0.0451557 (m_0 m_3 C_0 C_3) -0.0114971 (m_0 m_2 C_0 C_2) +0.0129818 (m_0 m_3) -0.0128264 (m_2 m_3 C_2 C_3) -0.0119549 (m_1 m_3 C_1 C_3) -0.00810889 (m_2 C_2) -0.0376377 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.