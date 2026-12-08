# Local dependency mechanism

Motif: `arce_down_proj_band0_L1`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (0, 'down_proj', 0) | 3.33079 | 4.95752 |
| 1 | (0, 'up_proj', 0) | 2.38021 | 0.697239 |
| 2 | (0, 'up_proj', 15) | 1.82276 | 0.513867 |
| 3 | (0, 'up_proj', 67) | 1.42562 | 0.712826 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (1, 'down_proj', 738)

`predicted normalized change = -3.48643 (m_0 C_0) -0.490031 (m_0 m_1 C_0 C_1) -0.591206 (m_0 m_2) -0.280988 (m_0 m_1) -0.0946214 (m_0 m_2 C_0 C_2) -2.18825 (m_0) -0.0480143 (m_1 L_1) -0.658043 (m_0 L_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (1, 'down_proj', 9)

`predicted normalized change = +3.0483 (m_0 C_0) -1.26666 (m_0 m_3 C_0 C_3) +0.912018 (m_0 m_3 L_0 L_3) -0.0467268 (m_3 C_3) +2.31943 (m_0) +0.103007 (m_0 m_1 L_0 L_1) +0.0560258 (m_0 m_1 C_0 C_1) +0.0193811 (m_1 L_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (1, 'down_proj', 499)

`predicted normalized change = +2.47221 (m_0 C_0) +0.265067 (m_0 m_1 C_0 C_1) +0.334024 (m_0 m_2) +0.324093 (m_0 m_1) +1.88994 (m_0) +0.0236774 (m_1 L_1) +0.0314176 (m_0 m_2 C_0 C_2) +0.877189 (m_0 L_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.700174 (m_0) +0.107389 (m_0 m_2 C_0 C_2) +0.0897327 (m_0 m_1 C_0 C_1) -0.118411 (m_0 m_3 C_0 C_3) -0.0194043 (m_1) +0.106913 (m_0 m_3) -0.461182 (m_0 C_0) -0.030616 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.