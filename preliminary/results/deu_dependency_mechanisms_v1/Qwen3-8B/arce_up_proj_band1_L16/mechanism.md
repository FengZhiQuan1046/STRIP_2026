# Local dependency mechanism

Motif: `arce_up_proj_band1_L16`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (15, 'down_proj', 0) | 7.52214 | 6.99243 |
| 1 | (15, 'down_proj', 14) | 0.883502 | 0.612509 |
| 2 | (15, 'up_proj', 9) | 2.91073 | 3.00044 |
| 3 | (15, 'up_proj', 12) | 6.02842 | 1.25892 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (16, 'up_proj', 1)

`predicted normalized change = +0.626681 (m_0 L_0) -0.156347 (m_1 L_1) -0.102651 (m_3) +0.0516738 (m_2 L_2) -0.0359501 (m_0 m_3 L_0 L_3) +0.0157484 (m_1 C_1) +0.0936045 (m_0) +0.0188338 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (16, 'up_proj', 8)

`predicted normalized change = -0.112223 (m_0 L_0) +0.0995479 (m_2 L_2) +0.0126613 (m_1 L_1) +0.0104291 (m_1 C_1) +0.0654363 (m_2 C_2) -0.105616 (m_0 C_0) -0.0133654 (m_0 m_1 C_0 C_1) +0.101807 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

### Target (16, 'down_proj', 273)

`predicted normalized change = +0.390615 (m_0 L_0) -0.0490774 (m_3) +0.0169644 (m_0 m_3 C_0 C_3) +0.298866 (m_0 C_0) -0.0392601 (m_0 m_3) +0.0602812 (m_3 L_3) +0.00906755 (m_3 C_3) -0.0209501 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0474893 (m_0) -0.0140977 (m_2) -0.0172099 (m_1) -0.022419 (m_0 m_3 L_0 L_3) +0.0209868 (m_0 m_3 C_0 C_3) +0.00944131 (m_0 m_1 L_0 L_1) -0.00928515 (m_1 m_3 L_1 L_3) +0.00528615 (m_1 C_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.