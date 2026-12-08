# Local dependency mechanism

Motif: `arcc_up_proj_band0_L3`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (2, 'down_proj', 2) | 1.67238 | 1.75804 |
| 1 | (2, 'up_proj', 4) | 34.1061 | 26.8425 |
| 2 | (2, 'up_proj', 5) | 28.2966 | 9.97052 |
| 3 | (2, 'down_proj', 0) | 1.11987 | 1.47388 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (3, 'up_proj', 4)

`predicted normalized change = -0.538377 (m_0) -0.339193 (m_1) +0.299478 (m_3 L_3) +0.20612 (m_0 m_1) +0.0900826 (m_0 m_3) -0.0620749 (m_1 m_3 C_1 C_3) +0.0754659 (m_0 C_0) -0.219703 (m_1 L_1)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (3, 'down_proj', 5)

`predicted normalized change = +1.25033 (m_2 L_2) +0.6992 (m_2 m_3) +0.117829 (m_0 m_1) +0.953991 (m_3 C_3) -0.36018 (m_1 m_3 C_1 C_3) +0.533578 (m_0 C_0) -0.728479 (m_1) -0.798749 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (3, 'down_proj', 12)

`predicted normalized change = +0.785945 (m_2) +0.513688 (m_1 L_1) -0.892708 (m_3 L_3) +0.462751 (m_0) +0.775881 (m_1 m_3 C_1 C_3) +0.19732 (m_0 m_2 C_0 C_2) -0.305557 (m_1 m_2) -0.443465 (m_2 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0307602 (m_2 m_3 C_2 C_3) -0.0139048 (m_0) +0.019397 (m_3 C_3) -0.0193275 (m_0 m_3) -0.00288182 (m_1 m_3 L_1 L_3) -0.0177877 (m_0 m_1) +0.00671501 (m_1 m_3 C_1 C_3) -0.00775342 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.