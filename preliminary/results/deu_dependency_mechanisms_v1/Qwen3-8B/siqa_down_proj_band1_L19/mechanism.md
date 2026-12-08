# Local dependency mechanism

Motif: `siqa_down_proj_band1_L19`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (18, 'down_proj', 3) | 2.03126 | 1.53647 |
| 1 | (18, 'down_proj', 0) | 8.17441 | 8.36305 |
| 2 | (18, 'down_proj', 1) | 2.45478 | 2.15701 |
| 3 | (18, 'up_proj', 11) | 4.82653 | 4.78345 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (19, 'down_proj', 3)

`predicted normalized change = +0.616182 (m_0 L_0) -0.538809 (m_1 C_1) -0.274483 (m_2 L_2) +0.21849 (m_3 L_3) +0.21307 (m_1 m_2) -0.0725298 (m_0 m_3) +0.0708465 (m_1 m_3) +0.131385 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (19, 'down_proj', 0)

`predicted normalized change = +0.840317 (m_1 L_1) -0.00729135 (m_2) +0.0813909 (m_3 L_3) -0.0379437 (m_1 m_2 C_1 C_2) -0.0135691 (m_2 m_3 L_2 L_3) -0.139988 (m_2 L_2) +0.00347234 (m_1 C_1) -0.101081 (m_2 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (19, 'up_proj', 5)

`predicted normalized change = +0.305058 (m_1 L_1) +0.198176 (m_0 L_0) +0.226771 (m_2 L_2) -0.110639 (m_2 C_2) +0.0289435 (m_1 m_2 C_1 C_2) -0.00288072 (m_0 C_0) -0.0036428 (m_1) -0.0477252 (m_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0115195 (m_0 C_0) +0.0164032 (m_1) +0.0285479 (m_2 m_3 L_2 L_3) -0.013791 (m_1 m_3 C_1 C_3) -0.0146017 (m_0 m_2 L_0 L_2) +0.0143835 (m_0 m_1 C_0 C_1) +0.0118483 (m_0 m_3 L_0 L_3) -0.0179288 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.