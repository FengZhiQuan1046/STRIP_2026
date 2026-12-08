# Local dependency mechanism

Motif: `piqa_down_proj_band1_L23`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (22, 'up_proj', 0) | 16.5575 | 17.6037 |
| 1 | (22, 'down_proj', 0) | 2.74668 | 1.40409 |
| 2 | (22, 'up_proj', 19) | 9.57986 | 1.27395 |
| 3 | (22, 'up_proj', 15) | 7.54964 | 0.895218 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (23, 'down_proj', 5)

`predicted normalized change = -0.194225 (m_0 m_3 L_0 L_3) -0.135332 (m_1 m_2) +0.152689 (m_0 L_0) -0.110276 (m_1 L_1) -0.0727266 (m_2 L_2) +0.042792 (m_3 C_3) -0.0659819 (m_0 m_1 C_0 C_1) -0.0321003 (m_3 L_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

### Target (23, 'up_proj', 14)

`predicted normalized change = -0.0953349 (m_0 L_0) -0.0237628 (m_2) +0.0711415 (m_1 L_1) -0.082745 (m_0 m_2 L_0 L_2) -0.0710751 (m_1 m_2) -0.0772896 (m_0 m_1) -0.0127393 (m_2 C_2) +0.0151024 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (23, 'up_proj', 28)

`predicted normalized change = -0.105108 (m_3) +0.0839921 (m_2 L_2) -0.0560555 (m_1 L_1) +0.0339102 (m_2 m_3 L_2 L_3) +0.00806909 (m_2 C_2) -0.00822718 (m_3 C_3) -0.0201701 (m_1 m_2 L_1 L_2) +0.00847335 (m_1 m_3 L_1 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0928919 (m_0 L_0) +0.00410862 (m_1) -0.0603177 (m_0 m_3 C_0 C_3) +0.0238021 (m_0 m_2 C_0 C_2) -0.0707729 (m_0 m_2 L_0 L_2) -0.00454017 (m_2 C_2) +0.0306095 (m_1 m_3 C_1 C_3) -0.00470696 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.