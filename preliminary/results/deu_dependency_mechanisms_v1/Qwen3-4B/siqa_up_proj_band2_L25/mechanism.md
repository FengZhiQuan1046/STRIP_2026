# Local dependency mechanism

Motif: `siqa_up_proj_band2_L25`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (24, 'up_proj', 0) | 17.3604 | 8.36074 |
| 1 | (24, 'up_proj', 2) | 10.0081 | 20.0238 |
| 2 | (24, 'down_proj', 0) | 4.89065 | 10.0021 |
| 3 | (24, 'up_proj', 1) | 11.5299 | 19.4708 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (25, 'up_proj', 2)

`predicted normalized change = -0.260122 (m_0 L_0) +0.262311 (m_1 L_1) +0.0639851 (m_2 L_2) -0.0426434 (m_0 m_2 L_0 L_2) +0.0324798 (m_0 m_1) +0.0264563 (m_1 m_2) +0.16258 (m_0) -0.0158668 (m_2 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (25, 'up_proj', 14)

`predicted normalized change = +0.0828061 (m_0) +0.145952 (m_2 L_2) -0.130793 (m_3 L_3) +0.103522 (m_2 m_3 C_2 C_3) -0.0648819 (m_0 m_3 C_0 C_3) +0.0385617 (m_0 m_2 L_0 L_2) +0.0200146 (m_2) -0.140704 (m_0 L_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (25, 'up_proj', 8)

`predicted normalized change = +0.235346 (m_0 L_0) -0.0729731 (m_1 C_1) -0.0715808 (m_3 L_3) -0.0410411 (m_2 L_2) +0.0141044 (m_2 m_3) -0.0105207 (m_1 m_2 L_1 L_2) +0.00896695 (m_0 m_2 L_0 L_2) -0.00846605 (m_0 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0354099 (m_3 C_3) -0.0300247 (m_1 C_1) +0.0243801 (m_0 C_0) -0.0370838 (m_1 m_3 L_1 L_3) -0.0047155 (m_2 L_2) +0.0005794 (m_0 m_2) -0.0141302 (m_0 L_0) +0.0264523 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.