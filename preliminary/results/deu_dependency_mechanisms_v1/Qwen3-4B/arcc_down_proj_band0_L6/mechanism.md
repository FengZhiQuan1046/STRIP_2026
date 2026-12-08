# Local dependency mechanism

Motif: `arcc_down_proj_band0_L6`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (5, 'up_proj', 10) | 2.83128 | 0.874279 |
| 1 | (5, 'down_proj', 0) | 5.57716 | 4.45402 |
| 2 | (5, 'up_proj', 2559) | 5.42734 | 4.68066 |
| 3 | (5, 'up_proj', 8) | 3.42746 | 0.634908 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (6, 'down_proj', 9)

`predicted normalized change = -0.505105 (m_0) +0.457418 (m_2 C_2) -0.314843 (m_1 C_1) +0.379915 (m_3 L_3) +0.250409 (m_1 m_3 C_1 C_3) +0.0830885 (m_1 m_3) +0.179473 (m_1 m_2 C_1 C_2) -0.13933 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (6, 'down_proj', 14)

`predicted normalized change = -1.50855 (m_1 C_1) -0.255128 (m_3 L_3) +0.286285 (m_0 L_0) +0.152017 (m_1 m_3 C_1 C_3) +0.279168 (m_1 m_3) +0.105055 (m_0 m_1 L_0 L_1) -0.0688906 (m_0 m_3) -0.863773 (m_1 L_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (6, 'down_proj', 54)

`predicted normalized change = -0.302705 (m_1) -0.2295 (m_2 C_2) -0.100571 (m_0 C_0) -0.0803269 (m_3) -0.261707 (m_0 m_1 C_0 C_1) -0.0865496 (m_1 m_2 C_1 C_2) +0.0792404 (m_0 m_1) -0.0208527 (m_1 m_3 L_1 L_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.120719 (m_0 m_1 C_0 C_1) -0.107833 (m_0 m_1) -0.0111387 (m_2) -0.0102181 (m_3) +0.0168827 (m_2 m_3 C_2 C_3) +0.933026 (m_1 C_1) -0.931965 (m_1) +0.00617349 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.