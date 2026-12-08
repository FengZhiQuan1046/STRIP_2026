# Local dependency mechanism

Motif: `obqa_down_proj_band1_L18`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (17, 'down_proj', 0) | 8.0734 | 3.65687 |
| 1 | (17, 'up_proj', 12) | 9.22124 | 1.87324 |
| 2 | (17, 'up_proj', 9) | 10.0345 | 4.68309 |
| 3 | (17, 'up_proj', 11) | 4.94135 | 1.27613 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (18, 'down_proj', 0)

`predicted normalized change = +1.05339 (m_0 L_0) +0.107669 (m_1 L_1) +0.0792717 (m_3 L_3) -0.141732 (m_0 m_1 L_0 L_1) -0.0585409 (m_1 m_3) -0.0807854 (m_0 m_3 L_0 L_3) +0.0854929 (m_0 C_0) +0.0217042 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (18, 'up_proj', 2)

`predicted normalized change = -0.938289 (m_0 L_0) +0.243702 (m_2) -0.169403 (m_3 L_3) -0.0449529 (m_0 m_2 C_0 C_2) -0.0711859 (m_0 C_0) -0.0135816 (m_2 m_3 C_2 C_3) -0.0040397 (m_0 m_3 C_0 C_3) -0.0341242 (m_2 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (18, 'down_proj', 70)

`predicted normalized change = -0.202667 (m_0 L_0) -0.10764 (m_1) -0.0852337 (m_0 m_1) -0.0116443 (m_0 m_1 C_0 C_1) -0.197886 (m_0) -0.168425 (m_0 C_0) -0.0689856 (m_1 C_1) -0.0850577 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0248873 (m_0 L_0) -0.0095515 (m_1 L_1) +0.0299917 (m_0 m_3 C_0 C_3) -0.00151523 (m_0 m_3) +0.01267 (m_0 m_2 C_0 C_2) -0.0228266 (m_0 m_2 L_0 L_2) +0.00341786 (m_3 C_3) -0.00439434 (m_2 m_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.