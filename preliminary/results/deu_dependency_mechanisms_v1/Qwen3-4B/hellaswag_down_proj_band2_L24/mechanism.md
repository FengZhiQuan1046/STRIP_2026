# Local dependency mechanism

Motif: `hellaswag_down_proj_band2_L24`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (23, 'up_proj', 1) | 13.8366 | 15.7179 |
| 1 | (23, 'up_proj', 3) | 11.2178 | 8.22997 |
| 2 | (23, 'up_proj', 2) | 13.3221 | 15.0575 |
| 3 | (23, 'down_proj', 1) | 0.779064 | 0.81996 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (24, 'down_proj', 1)

`predicted normalized change = -0.455991 (m_0 L_0) -0.314141 (m_2) -0.391001 (m_1 L_1) +0.0836536 (m_3 L_3) +0.0987742 (m_0 m_3 L_0 L_3) +0.126178 (m_1 m_3) +0.112033 (m_0 m_1 C_0 C_1) -0.0638464 (m_2 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (24, 'down_proj', 8)

`predicted normalized change = +0.232053 (m_2 L_2) +0.216488 (m_1 L_1) -0.105748 (m_3 L_3) +0.0631389 (m_0 C_0) -0.076434 (m_1 m_3 C_1 C_3) +0.0777726 (m_0 m_3 L_0 L_3) +0.0546286 (m_2 m_3) +0.0256698 (m_2 m_3 L_2 L_3)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (24, 'down_proj', 403)

`predicted normalized change = +0.103369 (m_1 C_1) +0.20216 (m_0 C_0) -0.17507 (m_0 L_0) -0.183903 (m_0 m_1 L_0 L_1) +0.182534 (m_0 m_1 C_0 C_1) +0.0416999 (m_1 L_1) +0.143972 (m_0) +0.0742678 (m_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.116529 (m_0 C_0) +0.0888822 (m_0 m_3 L_0 L_3) +0.0526418 (m_1) -0.0567506 (m_2) -0.0232574 (m_0 m_3) +0.0347164 (m_2 m_3 C_2 C_3) -0.0191185 (m_1 m_3 L_1 L_3) +0.0312534 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.