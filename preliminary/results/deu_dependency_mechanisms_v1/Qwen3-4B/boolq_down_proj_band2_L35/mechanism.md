# Local dependency mechanism

Motif: `boolq_down_proj_band2_L35`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (34, 'up_proj', 0) | 138.91 | 165.046 |
| 1 | (34, 'down_proj', 2558) | 5.99108 | 5.26226 |
| 2 | (34, 'down_proj', 0) | 80.4158 | 98.2479 |
| 3 | (34, 'down_proj', 2559) | 3.20336 | 0.91472 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (35, 'down_proj', 1)

`predicted normalized change = +0.60162 (m_0 L_0) -0.405429 (m_1 L_1) +0.165478 (m_2) +0.142302 (m_0 m_2 C_0 C_2) +0.0201358 (m_0 m_1) -0.0327499 (m_1 m_2 C_1 C_2) +0.0726071 (m_0 m_1 C_0 C_1) -0.0372819 (m_0 m_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (35, 'up_proj', 5)

`predicted normalized change = +0.361477 (m_0) -0.281149 (m_2) +0.14998 (m_3 L_3) +0.184058 (m_0 m_2) +0.0629685 (m_0 m_3 C_0 C_3) -0.0689749 (m_0 m_3) -0.261333 (m_0 C_0) +0.0118505 (m_2 m_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (35, 'up_proj', 22)

`predicted normalized change = +0.282212 (m_3 L_3) -0.154015 (m_0 L_0) +0.0559114 (m_2) -0.0636217 (m_0 m_3 L_0 L_3) +0.0264788 (m_0 m_2 C_0 C_2) +0.0162179 (m_2 m_3) +0.00968819 (m_0 m_3 C_0 C_3) -0.00666032 (m_3 C_3)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.083328 (m_0) -0.0226119 (m_1 C_1) +0.0101828 (m_0 m_1 L_0 L_1) -0.00838087 (m_2) -0.0299371 (m_0 m_3 L_0 L_3) +0.0436756 (m_0 m_1 C_0 C_1) -0.0241468 (m_0 m_3 C_0 C_3) +0.0691406 (m_0 L_0)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.