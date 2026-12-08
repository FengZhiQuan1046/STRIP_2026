# Local dependency mechanism

Motif: `piqa_down_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'down_proj', 0) | 2.56006 | 3.71538 |
| 1 | (1, 'up_proj', 0) | 44.8717 | 33.5908 |
| 2 | (1, 'up_proj', 1) | 30.3875 | 29.065 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'down_proj', 1)

`predicted normalized change = -7.4284 (m_0) -8.20985 (m_0 m_2) +3.43945 (m_0 m_1) -0.243604 (m_1 m_2) +1.07358 (m_1 L_1) -0.482796 (m_2) -4.64229 (m_0 C_0) -4.35177 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 116)

`predicted normalized change = +1.29969 (m_0 L_0) -0.681212 (m_1 L_1) +0.207772 (m_0 m_1) +1.27812 (m_0) +1.20656 (m_0 C_0) +0.68 (m_1) -0.204501 (m_0 m_1 C_0 C_1) -0.224534 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 0)

`predicted normalized change = +6.24248 (m_0) -5.88244 (m_0 m_1) -0.0803259 (m_1 L_1) +0.60588 (m_0 C_0) -0.774824 (m_0 L_0) -1.4002 (m_0 m_1 L_0 L_1) +1.20153 (m_1) -0.744929 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.184874 (m_0) -0.0455179 (m_0 m_1 C_0 C_1) -0.0154142 (m_1) -0.164118 (m_0 m_2) -0.0332631 (m_2 L_2) -0.138782 (m_0 m_2 C_0 C_2) +0.00712123 (m_1 m_2) -0.041549 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.