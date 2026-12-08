# Local dependency mechanism

Motif: `winogrande_down_proj_band1_L23`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (22, 'up_proj', 0) | 21.6973 | 19.1084 |
| 1 | (22, 'up_proj', 6) | 15.2763 | 2.55088 |
| 2 | (22, 'down_proj', 13) | 1.75692 | 0.883678 |
| 3 | (22, 'down_proj', 14) | 4.23527 | 0.652944 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (23, 'down_proj', 4)

`predicted normalized change = +0.932797 (m_0 C_0) +0.525879 (m_1 L_1) +0.192188 (m_2 L_2) +0.181807 (m_3 L_3) -0.0457688 (m_1 m_2) -0.0343797 (m_2 m_3 C_2 C_3) +0.0649125 (m_0 m_2 L_0 L_2) -0.0510857 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (23, 'up_proj', 11)

`predicted normalized change = -0.237854 (m_0 L_0) +0.000503059 (m_1 m_3) -0.154963 (m_2 L_2) -0.185722 (m_1 L_1) +0.155275 (m_3 L_3) -0.0347147 (m_0 m_2) +0.0368951 (m_1 m_2) -0.0236997 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (23, 'down_proj', 25)

`predicted normalized change = +1.62912 (m_0) -0.0490673 (m_2 C_2) -0.0344104 (m_0 m_2 L_0 L_2) -0.0124405 (m_0 m_2 C_0 C_2) +0.00222554 (m_0 m_2) -0.0137541 (m_2) -0.0132947 (m_2 L_2) +1.23762 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0263519 (m_0 L_0) +0.0191048 (m_2 L_2) +0.055513 (m_0 m_1 C_0 C_1) -0.0657618 (m_0 m_1 L_0 L_1) +0.0148799 (m_0 m_2 C_0 C_2) -0.023002 (m_1 m_2 C_1 C_2) -0.01349 (m_1 L_1) -0.019029 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.