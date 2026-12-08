# Local dependency mechanism

Motif: `hellaswag_down_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'down_proj', 0) | 2.43866 | 2.85339 |
| 1 | (1, 'up_proj', 0) | 46.529 | 32.6899 |
| 2 | (1, 'down_proj', 1) | 0.830469 | 0.733705 |
| 3 | (1, 'up_proj', 1) | 30.7637 | 29.7135 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'down_proj', 116)

`predicted normalized change = +2.95257 (m_0 L_0) -1.84846 (m_1 L_1) +1.76333 (m_0 m_2 L_0 L_2) +0.898956 (m_2 L_2) -1.25552 (m_0 m_1) +2.80398 (m_0 C_0) -0.0859438 (m_2 C_2) +0.630839 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 26)

`predicted normalized change = -8.4512 (m_0) +0.0514757 (m_0 m_2 C_0 C_2) +1.05205 (m_1 L_1) -1.49101 (m_2 L_2) -1.25772 (m_0 m_1 C_0 C_1) +5.37483 (m_0 C_0) -1.70896 (m_0 m_2 L_0 L_2) +0.731098 (m_2 C_2)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (2, 'down_proj', 29)

`predicted normalized change = +7.14947 (m_0 C_0) -1.21543 (m_1 L_1) +6.01497 (m_0 m_3 C_0 C_3) -0.54949 (m_0 m_1 C_0 C_1) -5.8842 (m_0 L_0) -0.102206 (m_3) -4.68467 (m_0 m_3 L_0 L_3) -0.0902509 (m_1 m_3 L_1 L_3)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.555689 (m_0 m_3) -0.217736 (m_0 L_0) +0.2811 (m_0 m_2) +0.253134 (m_0 m_1) +0.104207 (m_1 m_3) -0.0802025 (m_0 m_2 C_0 C_2) -0.430744 (m_0 m_3 C_0 C_3) -0.172309 (m_0 C_0)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.