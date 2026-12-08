# Local dependency mechanism

Motif: `arcc_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | [6, 'down_proj', 22] | 1.21696 | 14.5785 |
| 1 | [6, 'down_proj', 14] | 0.164985 | 16.2835 |
| 2 | [6, 'down_proj', 16] | 0.393245 | 12.6062 |
| 3 | [6, 'down_proj', 9] | 0.0802072 | 18.174 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target [7, 'up_proj', 48]

`predicted normalized change = +0.550273 (m_0) -0.423934 (m_1) +0.36082 (m_2) -0.281373 (m_3) +0.142759 (m_1 m_3) -0.175903 (m_2 m_3) -0.0565041 (m_0 m_3 L_0 L_3) -0.101959 (m_0 m_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target [7, 'down_proj', 172]

`predicted normalized change = +0.309142 (m_2 C_2) +0.160511 (m_2) -0.0883191 (m_2 L_2)`

Selected terms: 3; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target [7, 'up_proj', 148]

`predicted normalized change = -0.886018 (m_1) -0.471599 (m_3) +0.406642 (m_2) +0.321844 (m_1 m_3) -0.115028 (m_2 m_3) -0.0444226 (m_1 C_1) -0.00401538 (m_1 L_1) -0.0133386 (m_3 L_3)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.274358 (m_3 L_3) -0.206348 (m_0) +0.173864 (m_2 m_3 L_2 L_3) +0.227387 (m_1 m_2 C_1 C_2) +0.0700525 (m_3 C_3) +0.0461638 (m_0 m_1 C_0 C_1) -0.0248565 (m_1) -0.464939 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.