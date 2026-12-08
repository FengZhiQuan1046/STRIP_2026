# Local dependency mechanism

Motif: `winogrande_down_proj_band2_L37`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (36, 'up_proj', 0) | 76.3019 | 76.1902 |
| 1 | (36, 'up_proj', 3) | 24.2672 | 22.6231 |
| 2 | (36, 'down_proj', 2) | 76.2798 | 78.8955 |
| 3 | (36, 'up_proj', 1) | 23.7724 | 16.3984 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (37, 'down_proj', 5119)

`predicted normalized change = -3.06166 (m_0 L_0) -0.855027 (m_1) +0.426764 (m_2) +0.368226 (m_1 m_2) +0.387757 (m_0 m_1) +0.316771 (m_0 m_2) -0.759897 (m_0 C_0) -0.491134 (m_1 L_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (37, 'up_proj', 14)

`predicted normalized change = -0.890724 (m_0 L_0) +0.201106 (m_3 L_3) +0.245891 (m_0 m_3) -0.264811 (m_0 C_0) -0.183128 (m_0 m_3 C_0 C_3) -0.295352 (m_0) -0.0968787 (m_3 C_3) +0.0882059 (m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (37, 'down_proj', 5112)

`predicted normalized change = +0.343205 (m_0 L_0) +0.119894 (m_2 L_2) +0.0799824 (m_1) +0.100535 (m_1 m_2) +0.238651 (m_0 m_1 L_0 L_1) +0.0444168 (m_0 m_2) +0.157037 (m_0) -0.149248 (m_0 m_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0198652 (m_0 L_0) +0.0320061 (m_0 m_3 C_0 C_3) -0.0112365 (m_0 m_3 L_0 L_3) -0.00389021 (m_2 C_2) +0.00709064 (m_3) +0.00441253 (m_0 m_1) -0.00438523 (m_3 L_3) +0.00475176 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.