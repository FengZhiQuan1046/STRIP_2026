# Local dependency mechanism

Motif: `siqa_up_proj_band1_L16`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (15, 'down_proj', 0) | 5.88338 | 5.09678 |
| 1 | (15, 'up_proj', 17) | 5.77023 | 2.58185 |
| 2 | (15, 'down_proj', 166) | 1.63449 | 0.403784 |
| 3 | (15, 'up_proj', 49) | 3.6968 | 2.50242 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (16, 'up_proj', 1)

`predicted normalized change = +0.608443 (m_0 L_0) -0.0940808 (m_1) -0.0578441 (m_3) +0.0854404 (m_0 m_1 L_0 L_1) +0.167229 (m_0) +0.0210738 (m_0 m_3 L_0 L_3) -0.0149066 (m_1 m_3 L_1 L_3) +0.0230674 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (16, 'down_proj', 201)

`predicted normalized change = +0.0324174 (m_1 L_1) -0.0148604 (m_2 L_2) +0.0167892 (m_1 m_2) +0.0338472 (m_1 C_1) -0.00610786 (m_2 C_2) +0.0153779 (m_1 m_2 C_1 C_2) -0.0287575 (m_1) +0.0137986 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

### Target (16, 'down_proj', 165)

`predicted normalized change = -0.661289 (m_0 L_0) -0.00301983 (m_2 m_3) -0.132152 (m_1 L_1) +0.125905 (m_2 L_2) -0.0961394 (m_3) +0.0176803 (m_0 m_1) +0.34579 (m_0) +0.0144828 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.00678499 (m_1 C_1) +0.00678635 (m_0 m_3 L_0 L_3) +0.00507754 (m_1 m_2) -0.00865593 (m_0 m_2 C_0 C_2) -0.00553274 (m_0) -0.00154691 (m_0 m_1) +0.00132165 (m_0 C_0) +0.00491993 (m_3 L_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.