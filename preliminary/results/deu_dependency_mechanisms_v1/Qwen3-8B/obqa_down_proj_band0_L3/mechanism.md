# Local dependency mechanism

Motif: `obqa_down_proj_band0_L3`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (2, 'up_proj', 12) | 27.5057 | 20.4582 |
| 1 | (2, 'up_proj', 0) | 894.44 | 775.955 |
| 2 | (2, 'up_proj', 5) | 29.0516 | 10.613 |
| 3 | (2, 'up_proj', 69) | 34.4291 | 27.7283 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (3, 'down_proj', 6)

`predicted normalized change = +1.32399 (m_1 L_1) +1.2991 (m_0 C_0) +0.773042 (m_2 C_2) -0.641079 (m_3 L_3) -1.38132 (m_0 m_1 L_0 L_1) +0.673118 (m_1 m_3 C_1 C_3) -0.639123 (m_1 m_2 L_1 L_2) -0.274316 (m_2 m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (3, 'down_proj', 2)

`predicted normalized change = +1.54686 (m_1 C_1) -0.898465 (m_2 C_2) +0.573312 (m_3) -0.562012 (m_0 C_0) +0.791579 (m_1 m_3) +0.453505 (m_0 m_1 L_0 L_1) +0.202713 (m_0 m_2 C_0 C_2) -0.175648 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (3, 'down_proj', 3)

`predicted normalized change = -13.0553 (m_1) -0.0238082 (m_1 C_1) +12.233 (m_1 L_1)`

Selected terms: 3; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0759485 (m_1 L_1) -0.0425109 (m_1 m_2 C_1 C_2) -0.00548122 (m_2 m_3 C_2 C_3) -0.0397674 (m_0 C_0) -0.043216 (m_0 m_1) -0.0308388 (m_3 L_3) -0.0323238 (m_0 m_2) +0.0416183 (m_1 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.