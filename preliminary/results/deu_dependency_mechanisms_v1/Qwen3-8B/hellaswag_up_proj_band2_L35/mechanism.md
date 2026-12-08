# Local dependency mechanism

Motif: `hellaswag_up_proj_band2_L35`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (34, 'up_proj', 0) | 179.034 | 188.248 |
| 1 | (34, 'up_proj', 4082) | 5.84708 | 1.3566 |
| 2 | (34, 'down_proj', 0) | 342.264 | 369.24 |
| 3 | (34, 'down_proj', 1) | 74.1131 | 95.4288 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (35, 'up_proj', 8)

`predicted normalized change = +1.31588 (m_0) -0.786682 (m_1 L_1) +0.430294 (m_3 L_3) -0.381201 (m_2) +0.304786 (m_0 m_2) -0.291458 (m_0 m_3) -0.0904071 (m_0 m_1 C_0 C_1) -0.123556 (m_2 m_3 L_2 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (35, 'up_proj', 6)

`predicted normalized change = -1.40289 (m_0) -0.199268 (m_2 L_2) -0.265498 (m_0 m_2) -0.0250369 (m_3 L_3) +0.134955 (m_2 m_3 C_2 C_3) -0.0582724 (m_0 m_3) +0.108109 (m_0 C_0) +0.411168 (m_0 L_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (35, 'up_proj', 32)

`predicted normalized change = +0.612934 (m_0 L_0) -0.123057 (m_1 L_1) +0.0806583 (m_3 L_3) +0.0944609 (m_2 L_2) -0.0623412 (m_0 m_3 C_0 C_3) +0.0606093 (m_0 m_2) -0.0406855 (m_2 m_3 C_2 C_3) -0.0205203 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0764839 (m_0) -0.0357548 (m_3 L_3) +0.0885248 (m_2 C_2) +0.120313 (m_0 m_2) -0.057363 (m_1 m_2 C_1 C_2) -0.0173351 (m_2 m_3 L_2 L_3) -0.0407987 (m_0 m_1 L_0 L_1) -0.0385743 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.