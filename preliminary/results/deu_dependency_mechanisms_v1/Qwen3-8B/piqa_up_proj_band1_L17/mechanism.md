# Local dependency mechanism

Motif: `piqa_up_proj_band1_L17`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (16, 'down_proj', 0) | 5.14802 | 12.8736 |
| 1 | (16, 'down_proj', 1) | 1.37541 | 1.04664 |
| 2 | (16, 'up_proj', 74) | 4.11572 | 1.62337 |
| 3 | (16, 'up_proj', 15) | 6.34482 | 1.05239 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (17, 'up_proj', 0)

`predicted normalized change = -0.459869 (m_1 L_1) -0.185788 (m_0 L_0) +0.0782836 (m_2 L_2) -0.0902395 (m_0 m_2) -0.0227114 (m_1 C_1) -0.211876 (m_0) +0.0429664 (m_0 m_2 C_0 C_2) +0.0248966 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (17, 'down_proj', 0)

`predicted normalized change = +0.409846 (m_0 L_0) +0.138835 (m_0 C_0) +0.16971 (m_0)`

Selected terms: 3; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (17, 'down_proj', 55)

`predicted normalized change = +0.276357 (m_0 L_0) -0.16105 (m_3 L_3) -0.171712 (m_2 L_2) -0.0244793 (m_3 C_3) +0.0540339 (m_0 m_2) -0.0462714 (m_0 m_3 L_0 L_3) +0.0454401 (m_2 m_3) +0.0220251 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0138345 (m_1 L_1) -0.0128712 (m_0) +0.0108431 (m_0 C_0) -0.00651785 (m_2) -0.00280457 (m_3) +0.000351753 (m_0 m_3 L_0 L_3) +0.00251366 (m_1 m_2) -0.00620979 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.