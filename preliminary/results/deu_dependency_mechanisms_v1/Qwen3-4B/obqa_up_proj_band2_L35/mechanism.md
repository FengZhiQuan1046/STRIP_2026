# Local dependency mechanism

Motif: `obqa_up_proj_band2_L35`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (34, 'up_proj', 0) | 155.148 | 144.807 |
| 1 | (34, 'down_proj', 0) | 112.447 | 74.0336 |
| 2 | (34, 'up_proj', 1) | 20.6889 | 32.1349 |
| 3 | (34, 'down_proj', 2557) | 7.96038 | 6.50118 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (35, 'up_proj', 5)

`predicted normalized change = +0.336586 (m_0) -0.231862 (m_1) +0.16776 (m_2 L_2) -0.106382 (m_3 L_3) -0.147354 (m_0 m_1 L_0 L_1) +0.0335296 (m_0 m_2) -0.0184773 (m_1 m_3 L_1 L_3) -0.283002 (m_0 L_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (35, 'down_proj', 6)

`predicted normalized change = +0.224868 (m_1) -0.121349 (m_3) +0.125369 (m_0) +0.130935 (m_0 m_1 L_0 L_1) +0.0187899 (m_0 L_0) +0.0251327 (m_1 m_3 C_1 C_3) +0.0842056 (m_0 m_3 L_0 L_3) -0.0757759 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (35, 'down_proj', 1)

`predicted normalized change = -0.425575 (m_0) -0.167935 (m_2 L_2) +0.0935809 (m_1 L_1) -0.0624533 (m_3 C_3) +0.108027 (m_0 m_2 L_0 L_2) +0.0514651 (m_0 m_1 L_0 L_1) +0.0413064 (m_0 m_3 C_0 C_3) -0.0201387 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.486167 (m_0 m_2) +0.0548102 (m_3 L_3) +0.307603 (m_0 L_0) +0.0262364 (m_1 L_1) -0.0151371 (m_2) +0.0308799 (m_0 m_1) -0.429498 (m_0 m_2 C_0 C_2) +0.248216 (m_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.