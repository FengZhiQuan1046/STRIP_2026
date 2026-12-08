# Local dependency mechanism

Motif: `boolq_down_proj_band0_L1`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (0, 'down_proj', 0) | 2.21426 | 2.82773 |
| 1 | (0, 'up_proj', 0) | 4.60749 | 1.1456 |
| 2 | (0, 'down_proj', 2) | 0.377835 | 0.588797 |
| 3 | (0, 'down_proj', 4) | 0.257455 | 0.114566 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (1, 'down_proj', 51)

`predicted normalized change = -2.20349 (m_0 C_0) -0.246878 (m_1 L_1) -0.0783995 (m_0 m_1 C_0 C_1) -0.308575 (m_0 m_1 L_0 L_1) -1.01148 (m_0 L_0) -0.699798 (m_0) -0.013103 (m_1 C_1) +0.204148 (m_0 m_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (1, 'down_proj', 0)

`predicted normalized change = +2.29451 (m_0 C_0) -3.0653 (m_0 m_2 L_0 L_2) +0.244857 (m_1) +0.889227 (m_2) +1.02475 (m_0 m_1 L_0 L_1) +0.154896 (m_0 m_1 C_0 C_1) +0.921542 (m_0 L_0) +0.483228 (m_2 C_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (1, 'down_proj', 7)

`predicted normalized change = -3.37718 (m_0 L_0) +0.53461 (m_3 L_3) -0.612899 (m_0 m_1 C_0 C_1) -0.178103 (m_1) +0.28224 (m_0 m_3 L_0 L_3) -0.130141 (m_0 m_1) -0.0475851 (m_0 m_3 C_0 C_3) +0.0728868 (m_1 m_3 L_1 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.249512 (m_0 C_0) +0.365153 (m_0 m_2 C_0 C_2) -0.14244 (m_0 m_1 L_0 L_1) +0.177308 (m_0 m_3 L_0 L_3) -0.0238862 (m_2 m_3 L_2 L_3) +0.0462643 (m_0 m_2) +0.0126677 (m_0 m_3 C_0 C_3) +0.104516 (m_0 m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.