# Local dependency mechanism

Motif: `hellaswag_up_proj_band2_L35`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (34, 'up_proj', 1) | 33.6258 | 39.2389 |
| 1 | (34, 'down_proj', 2557) | 7.24438 | 6.73054 |
| 2 | (34, 'up_proj', 0) | 141.832 | 144.041 |
| 3 | (34, 'down_proj', 2558) | 6.39148 | 6.21198 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (35, 'up_proj', 3)

`predicted normalized change = +0.962836 (m_0 L_0) -0.639689 (m_1 L_1) +0.447648 (m_0 m_1) +0.308953 (m_0 C_0) -0.374038 (m_0) -0.269139 (m_0 m_1 L_0 L_1) -0.19874 (m_1) +0.44936 (m_1 C_1)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (35, 'up_proj', 2549)

`predicted normalized change = +0.441305 (m_3 L_3) +0.039369 (m_0 m_2) -0.232861 (m_2 L_2) -0.171377 (m_1 L_1) +0.121671 (m_0 L_0) +0.146478 (m_2 m_3 C_2 C_3) +0.0642405 (m_0 m_1 L_0 L_1) +0.0163027 (m_0 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (35, 'down_proj', 0)

`predicted normalized change = +0.587074 (m_2) +0.10469 (m_0 L_0) -0.168376 (m_1 L_1) +0.0999873 (m_3 L_3) -0.209814 (m_0 m_2 L_0 L_2) +0.0576726 (m_0 m_1 L_0 L_1) -0.039196 (m_1 m_2 L_1 L_2) -0.0294004 (m_2 m_3 L_2 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0929283 (m_0 m_2 L_0 L_2) -0.0277137 (m_3 L_3) -0.0364117 (m_2) -0.0394678 (m_0 L_0) +0.00749259 (m_0 m_2) +0.00438185 (m_1 L_1) +0.00248126 (m_0) +0.018166 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.