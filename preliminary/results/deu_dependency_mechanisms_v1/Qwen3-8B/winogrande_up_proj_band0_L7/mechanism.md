# Local dependency mechanism

Motif: `winogrande_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 10) | 0.67514 | 73.5333 |
| 1 | (6, 'down_proj', 34) | 0.307699 | 47.8638 |
| 2 | (6, 'down_proj', 13) | 0.442975 | 65.5477 |
| 3 | (6, 'down_proj', 5) | 2.14565 | 77.0289 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'up_proj', 77)

`predicted normalized change = +0.190577 (m_1 C_1) -0.260874 (m_0) -0.195317 (m_3 L_3) -0.0927108 (m_0 m_3 L_0 L_3) +0.162741 (m_0 m_1 L_0 L_1) -0.100139 (m_1 m_3 C_1 C_3) +0.0563379 (m_1 L_1) +0.16818 (m_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 113)

`predicted normalized change = -0.437143 (m_2) -0.388947 (m_3 L_3) +0.1212 (m_2 m_3) -0.533367 (m_2 L_2) +0.186001 (m_2 m_3 C_2 C_3) +0.0816089 (m_2 m_3 L_2 L_3) -0.0307911 (m_3 C_3) -0.169467 (m_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 15)

`predicted normalized change = +0.442327 (m_0) +0.186629 (m_1) +0.36299 (m_2 L_2) +0.219569 (m_3) +0.504203 (m_0 m_2 L_0 L_2) +0.310827 (m_0 m_3 C_0 C_3) -0.230639 (m_2 m_3 C_2 C_3) -0.259779 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.661811 (m_3) -0.388921 (m_2 L_2) -0.407901 (m_0) -0.0934731 (m_1) -0.683119 (m_0 m_3 L_0 L_3) +0.44893 (m_2 m_3 C_2 C_3) -0.307408 (m_0 m_2 C_0 C_2) +0.28917 (m_1 m_3 L_1 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.