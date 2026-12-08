# Local dependency mechanism

Motif: `boolq_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 29) | 1.08191 | 8.56915 |
| 1 | (6, 'down_proj', 5) | 0.960716 | 15.6576 |
| 2 | (6, 'down_proj', 0) | 2.55189 | 18.2668 |
| 3 | (6, 'down_proj', 3) | 1.56513 | 12.4241 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'up_proj', 12)

`predicted normalized change = -0.915014 (m_0) -0.826575 (m_1) -0.424151 (m_2) -0.18886 (m_0 m_1 L_0 L_1) -0.0713491 (m_1 m_2 C_1 C_2) -0.0608351 (m_1 m_2 L_1 L_2) +0.025157 (m_0 m_2 C_0 C_2) -0.0250319 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (7, 'up_proj', 20)

`predicted normalized change = +0.404122 (m_0) +0.320935 (m_2 L_2) +0.166473 (m_0 m_2) +0.274982 (m_2) +0.0183224 (m_2 C_2) -0.03449 (m_0 m_2 C_0 C_2) +0.350102 (m_0 L_0) +0.0393082 (m_0 C_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 31)

`predicted normalized change = +0.369409 (m_3) +0.322797 (m_1) +0.167786 (m_2 C_2) +0.100187 (m_0 C_0) -0.156866 (m_1 m_3 L_1 L_3) -0.101351 (m_0 m_2 C_0 C_2) +0.139018 (m_1 m_2 L_1 L_2) +0.090425 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.312881 (m_1) -0.225598 (m_0) -0.274271 (m_3) -0.133073 (m_2) +0.199358 (m_1 m_3 L_1 L_3) -0.106466 (m_2 m_3 C_2 C_3) -0.131286 (m_0 m_1 L_0 L_1) +0.0967041 (m_0 m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.