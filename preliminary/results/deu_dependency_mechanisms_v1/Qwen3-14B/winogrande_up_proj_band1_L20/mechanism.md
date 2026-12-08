# Local dependency mechanism

Motif: `winogrande_up_proj_band1_L20`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (19, 'down_proj', 0) | 3.54764 | 43.9487 |
| 1 | (19, 'up_proj', 8) | 6.75199 | 3.87211 |
| 2 | (19, 'up_proj', 0) | 19.6953 | 17.5261 |
| 3 | (19, 'up_proj', 17) | 10.4802 | 2.72078 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (20, 'up_proj', 1)

`predicted normalized change = +1.20011 (m_0) -1.01408 (m_0 m_2) +0.0041224 (m_2 m_3) -0.146663 (m_1 L_1) +0.41552 (m_0 L_0) -0.112249 (m_2 C_2) -0.0765601 (m_3) -0.121692 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (20, 'down_proj', 20)

`predicted normalized change = -1.66125 (m_0 C_0) +0.971789 (m_0 m_2 C_0 C_2) +0.110954 (m_2 C_2) +1.40018 (m_0) -0.0448789 (m_2 m_3 L_2 L_3) -1.17557 (m_0 m_2) -0.0121735 (m_0 L_0) -0.00999731 (m_3 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (20, 'down_proj', 3)

`predicted normalized change = -1.38806 (m_0) +0.893598 (m_0 m_2) -0.0907078 (m_3) +0.0838598 (m_2 C_2) -0.282706 (m_0 L_0) -0.171428 (m_0 m_3) +0.147879 (m_0 m_3 L_0 L_3) -0.0395552 (m_2 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.198546 (m_0 L_0) -0.248081 (m_0 m_2 L_0 L_2) +0.0202625 (m_3 C_3) +0.143514 (m_0) +0.00959163 (m_1 C_1) -0.0523728 (m_0 m_3 C_0 C_3) -0.188319 (m_0 m_2) -0.0438291 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.