# Local dependency mechanism

Motif: `hellaswag_down_proj_band1_L22`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (21, 'down_proj', 0) | 10.0958 | 7.43987 |
| 1 | (21, 'down_proj', 5) | 2.36444 | 0.372306 |
| 2 | (21, 'down_proj', 16) | 2.28238 | 0.594974 |
| 3 | (21, 'up_proj', 4) | 8.72693 | 1.2569 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (22, 'down_proj', 8)

`predicted normalized change = -0.509771 (m_0 L_0) -0.348514 (m_1 L_1) +0.23408 (m_2 L_2) +0.0959253 (m_3 L_3) +0.114404 (m_0 m_3 C_0 C_3) +0.147757 (m_0 m_2) +0.0777482 (m_0 m_1 C_0 C_1) -0.120706 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (22, 'up_proj', 13)

`predicted normalized change = +0.310861 (m_0 L_0) +0.263623 (m_1 L_1) +0.0839482 (m_2 L_2) -0.0506461 (m_0 m_1) -0.0211279 (m_2 C_2) +0.037151 (m_0 C_0) -0.0142486 (m_1 m_2) +0.0127089 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (22, 'down_proj', 48)

`predicted normalized change = -0.259539 (m_2 L_2) -0.466089 (m_0) -0.172387 (m_1 L_1) -0.122233 (m_3 L_3) -0.0264344 (m_3 C_3) -0.217402 (m_0 C_0) +0.0478158 (m_0 m_1) -0.0275196 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0246015 (m_1 L_1) -0.0313369 (m_0 m_3 C_0 C_3) -0.0105481 (m_0) -0.00850044 (m_0 C_0) -0.0029869 (m_1 C_1) -0.0062865 (m_2 C_2) -0.0135586 (m_0 m_2 C_0 C_2) -0.0170898 (m_1 m_3 L_1 L_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.