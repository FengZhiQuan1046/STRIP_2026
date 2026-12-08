# Local dependency mechanism

Motif: `boolq_down_proj_band2_L35`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (34, 'up_proj', 0) | 182.987 | 199.69 |
| 1 | (34, 'up_proj', 1) | 36.8413 | 26.5086 |
| 2 | (34, 'down_proj', 2) | 41.6776 | 33.4268 |
| 3 | (34, 'down_proj', 0) | 279.834 | 344.273 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (35, 'down_proj', 3)

`predicted normalized change = +0.67924 (m_0 L_0) +0.179596 (m_1 L_1) +0.0447059 (m_1 m_3) -0.155673 (m_2 L_2) -0.199219 (m_0 m_2) +0.146561 (m_3 C_3) -0.216663 (m_0 m_3 L_0 L_3) +0.0997194 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (35, 'down_proj', 4)

`predicted normalized change = -0.93565 (m_0 L_0) +0.242284 (m_2 L_2) +0.468053 (m_0 m_2) -0.205885 (m_0) +0.191428 (m_0 C_0) +0.00183912 (m_0 m_2 C_0 C_2) +0.219678 (m_0 m_2 L_0 L_2) -0.0152777 (m_2 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (35, 'down_proj', 2)

`predicted normalized change = -0.254738 (m_0) -0.0819593 (m_3) -0.163289 (m_0 m_3 C_0 C_3) -0.225082 (m_0 C_0) -0.155794 (m_0 m_3 L_0 L_3) -0.230514 (m_0 L_0) +0.0743155 (m_3 L_3) +0.0578049 (m_3 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.34874 (m_0 C_0) -0.0181137 (m_1 C_1) +0.354903 (m_0 m_1 L_0 L_1) -0.171369 (m_0 m_1 C_0 C_1) +0.0290735 (m_2 L_2) -0.22165 (m_0 m_1) +0.103567 (m_0 m_2) +0.115213 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.