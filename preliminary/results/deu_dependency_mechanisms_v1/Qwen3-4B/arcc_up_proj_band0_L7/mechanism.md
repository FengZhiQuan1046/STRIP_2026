# Local dependency mechanism

Motif: `arcc_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 22) | 1.27664 | 18.171 |
| 1 | (6, 'down_proj', 14) | 0.15163 | 20.2217 |
| 2 | (6, 'down_proj', 16) | 0.430841 | 15.5801 |
| 3 | (6, 'down_proj', 9) | 0.106551 | 22.6307 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'up_proj', 48)

`predicted normalized change = +0.515827 (m_0 L_0) -0.330275 (m_1) +0.333624 (m_2) -0.163869 (m_3) +0.0623219 (m_1 m_3 C_1 C_3) -0.161226 (m_2 m_3) -0.0858182 (m_0 m_3) +0.0388663 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 172)

`predicted normalized change = +0.311569 (m_2) +0.0956621 (m_2 L_2) -0.00484907 (m_2 C_2)`

Selected terms: 3; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (7, 'up_proj', 148)

`predicted normalized change = -0.936347 (m_1) -0.534775 (m_3) +0.406561 (m_2) +0.28501 (m_1 m_3) -0.121818 (m_2 m_3) -0.0438161 (m_1 C_1) +0.00706045 (m_3 L_3) +0.0394312 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.120326 (m_1) -0.165416 (m_0 m_3) +0.077466 (m_2 C_2) -0.106023 (m_0 m_2) -0.0742856 (m_3 L_3) +0.0440352 (m_1 m_3 L_1 L_3) -0.113355 (m_1 m_3) +0.0210008 (m_3 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.