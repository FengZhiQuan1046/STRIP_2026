# Local dependency mechanism

Motif: `arcc_down_proj_band2_L39`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (38, 'up_proj', 0) | 265.43 | 293.712 |
| 1 | (38, 'down_proj', 3) | 89.5998 | 87.9403 |
| 2 | (38, 'down_proj', 15) | 41.9462 | 6.54029 |
| 3 | (38, 'up_proj', 3) | 28.9934 | 23.7673 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (39, 'down_proj', 8)

`predicted normalized change = +0.404602 (m_0 L_0) -0.101919 (m_1) -0.0725556 (m_2) +0.17393 (m_0 m_1 C_0 C_1) -0.15662 (m_0 m_2 L_0 L_2) +0.072843 (m_1 m_2) +0.0240663 (m_0 m_2 C_0 C_2) +0.390754 (m_0 C_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (39, 'up_proj', 6)

`predicted normalized change = +0.409297 (m_0 L_0) +0.215076 (m_1 L_1) -0.136076 (m_3 L_3) -0.085616 (m_2 L_2) -0.0655379 (m_0 m_1 C_0 C_1) +0.373577 (m_0) +0.0232588 (m_1 m_3) -0.0214684 (m_0 m_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (39, 'down_proj', 111)

`predicted normalized change = +0.195503 (m_0 L_0) +0.0510436 (m_1 L_1) -0.0197823 (m_0 m_1) +0.177715 (m_0) +0.0352684 (m_0 m_1 L_0 L_1) +0.0146388 (m_1 C_1) +0.161631 (m_0 C_0) -0.0104907 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.215356 (m_0 C_0) +0.0766221 (m_1 C_1) -0.00498091 (m_2 C_2) -0.078562 (m_0 m_2 C_0 C_2) +0.0185361 (m_0 m_3 L_0 L_3) -0.0300582 (m_1 m_2 C_1 C_2) -0.0543963 (m_0 m_2) -0.0162319 (m_2 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.