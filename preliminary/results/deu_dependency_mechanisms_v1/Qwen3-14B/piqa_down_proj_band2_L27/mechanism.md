# Local dependency mechanism

Motif: `piqa_down_proj_band2_L27`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (26, 'down_proj', 0) | 7.37222 | 6.06824 |
| 1 | (26, 'down_proj', 1) | 11.8639 | 14.3586 |
| 2 | (26, 'up_proj', 0) | 25.4457 | 19.473 |
| 3 | (26, 'down_proj', 2) | 4.79739 | 2.29193 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (27, 'down_proj', 1)

`predicted normalized change = -1.50016 (m_0 L_0) +1.27734 (m_1 L_1) -0.76222 (m_3 L_3) +0.354628 (m_2 C_2) -0.517526 (m_0 m_2) +0.00867772 (m_3 C_3) -0.530439 (m_2 m_3 L_2 L_3) +0.495756 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (27, 'up_proj', 7)

`predicted normalized change = -0.950098 (m_0 L_0) +0.822308 (m_2) -0.306316 (m_3 L_3) -0.305123 (m_0 m_2 L_0 L_2) -0.413848 (m_0 m_3) -0.0854229 (m_2 m_3 L_2 L_3) +0.0736045 (m_3) -0.0049454 (m_2 m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (27, 'up_proj', 11)

`predicted normalized change = -0.333082 (m_2 L_2) -0.173312 (m_0 L_0) -0.154935 (m_3 L_3) +0.10149 (m_1 L_1) -0.0196839 (m_0 m_2 C_0 C_2) -0.16962 (m_2 C_2) +0.0289467 (m_2 m_3) +0.0221723 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0217029 (m_3 L_3) -0.0223669 (m_2 L_2) -0.0111204 (m_1) +0.00201167 (m_0 m_2 C_0 C_2) +0.0230201 (m_0 m_3 L_0 L_3) -0.0130508 (m_1 m_2 C_1 C_2) +0.0158704 (m_3) +0.00519815 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.