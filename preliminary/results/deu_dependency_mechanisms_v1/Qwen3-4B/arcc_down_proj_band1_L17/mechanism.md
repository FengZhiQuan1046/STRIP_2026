# Local dependency mechanism

Motif: `arcc_down_proj_band1_L17`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (16, 'down_proj', 0) | 4.35747 | 8.50519 |
| 1 | (16, 'up_proj', 17) | 7.4941 | 2.48209 |
| 2 | (16, 'up_proj', 9) | 7.03589 | 1.9259 |
| 3 | (16, 'up_proj', 1) | 4.34378 | 4.42102 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (17, 'down_proj', 2)

`predicted normalized change = +0.606138 (m_0 L_0) -0.344663 (m_1 L_1) +0.0116764 (m_2 m_3) -0.137746 (m_3 L_3) -0.158087 (m_2 L_2) -0.184577 (m_0 m_2) -0.122261 (m_0 m_3) -0.082392 (m_0 m_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (17, 'up_proj', 31)

`predicted normalized change = +0.257147 (m_0 L_0) -0.128268 (m_2) -0.134188 (m_0 m_2) -0.0106974 (m_0 m_2 C_0 C_2) +0.195822 (m_0 C_0) +0.00561724 (m_2 C_2) -0.145429 (m_0) -0.0387078 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (17, 'down_proj', 317)

`predicted normalized change = -0.457972 (m_0 L_0) -0.0620969 (m_1 L_1) +0.064241 (m_3 L_3) +0.0400645 (m_0 m_3) -0.0734277 (m_0 m_1 C_0 C_1) -0.0335258 (m_1 m_3) +0.00221376 (m_0 m_1) +0.0517769 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0236663 (m_0 L_0) -0.00969643 (m_3 C_3) -0.0101446 (m_2 m_3 L_2 L_3) +0.0023153 (m_0 m_1) -0.0108216 (m_1 C_1) +0.00784046 (m_1) -0.00930745 (m_0) -0.00884033 (m_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.