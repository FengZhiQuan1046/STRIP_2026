# Local dependency mechanism

Motif: `arcc_up_proj_band1_L18`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (17, 'up_proj', 5) | 9.01751 | 2.32332 |
| 1 | (17, 'up_proj', 22) | 5.48718 | 1.98125 |
| 2 | (17, 'down_proj', 0) | 8.05925 | 7.44228 |
| 3 | (17, 'up_proj', 0) | 8.15548 | 3.89405 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (18, 'up_proj', 30)

`predicted normalized change = -0.164134 (m_2 L_2) +0.164985 (m_0 L_0) -0.150127 (m_3 L_3) +0.119882 (m_1 L_1) -0.0155488 (m_0 C_0) -0.0607652 (m_0 m_2 C_0 C_2) +0.0780714 (m_0 m_2 L_0 L_2) +0.0391743 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (18, 'down_proj', 0)

`predicted normalized change = +0.981177 (m_2 L_2) +0.112757 (m_3 L_3) +0.0665373 (m_2 m_3 C_2 C_3) +0.111318 (m_2 C_2) +0.0679228 (m_3) -0.0370586 (m_2 m_3 L_2 L_3) +0.00445073 (m_3 C_3) -0.021784 (m_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (18, 'down_proj', 38)

`predicted normalized change = +0.584925 (m_2 L_2) -0.16524 (m_0 L_0) -0.153164 (m_1) +0.110336 (m_3 L_3) -0.086195 (m_1 m_2 L_1 L_2) +0.0495753 (m_1 C_1) -0.0613105 (m_0 m_2 L_0 L_2) +0.0347274 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.19018 (m_2) -0.00956049 (m_0 C_0) +0.0318284 (m_3 L_3) +0.0810683 (m_2 m_3 C_2 C_3) -0.0801966 (m_2 m_3) -0.0227011 (m_3 C_3) +0.176483 (m_2 C_2) -0.00793496 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.