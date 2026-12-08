# Local dependency mechanism

Motif: `hellaswag_up_proj_band1_L18`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (17, 'up_proj', 8) | 8.62225 | 3.9212 |
| 1 | (17, 'up_proj', 5) | 9.98854 | 0.733707 |
| 2 | (17, 'down_proj', 0) | 4.57794 | 3.05848 |
| 3 | (17, 'up_proj', 22) | 4.31935 | 0.875281 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (18, 'up_proj', 12)

`predicted normalized change = -0.564659 (m_0 L_0) -0.439144 (m_1 L_1) +0.37269 (m_2 L_2) +0.168883 (m_0 m_2 L_0 L_2) -0.110362 (m_0 m_1) +0.0845521 (m_1 m_2 L_1 L_2) +0.0468581 (m_1 m_2 C_1 C_2) -0.0454188 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (18, 'down_proj', 7)

`predicted normalized change = -0.245767 (m_2 L_2) -0.147974 (m_0 L_0) +0.0650813 (m_1 L_1) -0.0505793 (m_1 C_1) +0.0330977 (m_3) -0.108009 (m_2 C_2) -0.0608703 (m_0 m_1 C_0 C_1) -0.0623147 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (18, 'down_proj', 1)

`predicted normalized change = -0.225439 (m_2 C_2) +0.103445 (m_3) -0.0686915 (m_1 L_1) -0.0539353 (m_0 L_0) -0.241662 (m_2 L_2) -0.114073 (m_0 m_2 L_0 L_2) -0.038306 (m_1 C_1) -0.0224821 (m_3 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0881783 (m_2) -0.0425411 (m_1 L_1) +0.0404699 (m_0 L_0) +0.0815159 (m_1 m_2 C_1 C_2) -0.043135 (m_0 m_3 C_0 C_3) -0.0391339 (m_0 m_1 C_0 C_1) +0.0727082 (m_1 m_3 C_1 C_3) +0.00946668 (m_1 m_3 L_1 L_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.