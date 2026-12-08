# Local dependency mechanism

Motif: `arcc_down_proj_band1_L17`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (16, 'down_proj', 0) | 10.6865 | 10.8022 |
| 1 | (16, 'up_proj', 2) | 8.9319 | 2.95517 |
| 2 | (16, 'down_proj', 1) | 3.70132 | 1.24887 |
| 3 | (16, 'up_proj', 17) | 5.17685 | 3.45538 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (17, 'down_proj', 10)

`predicted normalized change = +5.94818 (m_0 L_0) -1.41116 (m_1) +0.758102 (m_0 m_3 C_0 C_3) +1.21607 (m_1 m_3 L_1 L_3) -0.0165864 (m_3 C_3) +0.380182 (m_0 m_3 L_0 L_3) -0.0489705 (m_0 m_1 C_0 C_1) -0.2268 (m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (17, 'down_proj', 2)

`predicted normalized change = -0.910702 (m_0 L_0) -0.236352 (m_2 L_2) -0.0863497 (m_0 m_2 C_0 C_2) -0.0593286 (m_2 C_2) +0.444678 (m_0 C_0) +0.650849 (m_0) -0.171779 (m_0 m_2) +0.114068 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (17, 'down_proj', 3)

`predicted normalized change = +0.250231 (m_2 L_2) +0.55584 (m_0 L_0) -0.0355945 (m_3 C_3) +0.0702967 (m_0 m_2 C_0 C_2) +0.0347151 (m_0 m_3) +0.0398422 (m_2 m_3) +0.0731834 (m_2 C_2) -0.360265 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.024949 (m_0 m_1 C_0 C_1) +0.0149965 (m_1 m_2) +0.0114539 (m_1 m_3) +0.00631477 (m_0 L_0) +0.00557664 (m_0 m_2 C_0 C_2) -0.00191556 (m_0 C_0) +0.0057135 (m_2 m_3 L_2 L_3) +0.00280857 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.