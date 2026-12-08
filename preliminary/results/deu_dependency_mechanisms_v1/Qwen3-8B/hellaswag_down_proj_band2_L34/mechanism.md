# Local dependency mechanism

Motif: `hellaswag_down_proj_band2_L34`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (33, 'up_proj', 0) | 82.9145 | 94.3897 |
| 1 | (33, 'down_proj', 5) | 8.28582 | 11.2564 |
| 2 | (33, 'down_proj', 0) | 72.0888 | 92.4648 |
| 3 | (33, 'up_proj', 12) | 12.701 | 4.02064 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (34, 'down_proj', 7)

`predicted normalized change = +0.251535 (m_0 C_0) +0.106346 (m_1 L_1) +0.0751152 (m_3 L_3) -0.205057 (m_0 m_1) +0.0403153 (m_2 C_2) -0.185785 (m_0 m_3 C_0 C_3) -0.128519 (m_0 m_3) -0.165674 (m_0 m_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

### Target (34, 'down_proj', 18)

`predicted normalized change = -0.169995 (m_0 L_0) +0.00171787 (m_3 C_3) -0.16598 (m_2) +0.0888302 (m_2 m_3) +0.0680671 (m_0 m_3 C_0 C_3) -1.28769 (m_0 m_3) -0.129445 (m_3 L_3) +1.21175 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (34, 'down_proj', 8)

`predicted normalized change = +0.313653 (m_0 C_0) -0.019759 (m_2 L_2) -0.175265 (m_0 m_2 C_0 C_2) +0.268677 (m_0 m_2 L_0 L_2) -0.0661497 (m_2 C_2) -0.150711 (m_0 m_2) -0.0445398 (m_0 L_0) +0.0479036 (m_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0621396 (m_0 C_0) +0.0297471 (m_2 L_2) +0.0338611 (m_0 m_3 C_0 C_3) -0.0575526 (m_0 m_3 L_0 L_3) +0.0422424 (m_0 m_1 C_0 C_1) -0.0145013 (m_1 m_3) +0.00851273 (m_0 m_1 L_0 L_1) -0.0152469 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.