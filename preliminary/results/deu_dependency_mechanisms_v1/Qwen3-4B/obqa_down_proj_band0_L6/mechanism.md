# Local dependency mechanism

Motif: `obqa_down_proj_band0_L6`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (5, 'down_proj', 0) | 5.72485 | 4.70233 |
| 1 | (5, 'up_proj', 10) | 3.07376 | 1.19669 |
| 2 | (5, 'down_proj', 5) | 0.816454 | 0.241833 |
| 3 | (5, 'up_proj', 8) | 3.54611 | 0.443539 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (6, 'down_proj', 14)

`predicted normalized change = -4.59903 (m_0) +0.697547 (m_3) +0.565559 (m_1 L_1) +0.509909 (m_0 m_3) -0.302533 (m_1 m_3) -0.0995211 (m_3 C_3) +0.123243 (m_1 m_3 C_1 C_3) +0.168764 (m_1 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (6, 'down_proj', 9)

`predicted normalized change = -0.644264 (m_2) -0.479607 (m_1) +0.332961 (m_3 L_3) -0.191472 (m_0) +0.167711 (m_0 m_3) +0.136827 (m_0 m_3 C_0 C_3) -0.052793 (m_3 C_3) -0.0908788 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (6, 'down_proj', 19)

`predicted normalized change = -1.86805 (m_0 L_0) +0.0655948 (m_1) -0.329849 (m_0 m_1 L_0 L_1) +0.11587 (m_0 C_0) +0.00722207 (m_0 m_1 C_0 C_1) +0.426188 (m_0) +0.014395 (m_1 C_1) +0.265714 (m_0 m_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0796474 (m_0 L_0) +0.0324972 (m_2 m_3 C_2 C_3) -0.0233734 (m_1 m_3 C_1 C_3) +0.00627482 (m_1 L_1) -0.0170312 (m_1 m_2 C_1 C_2) +0.0168163 (m_0 m_3 L_0 L_3) +0.011984 (m_0 m_3 C_0 C_3) +0.00559023 (m_2 C_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.