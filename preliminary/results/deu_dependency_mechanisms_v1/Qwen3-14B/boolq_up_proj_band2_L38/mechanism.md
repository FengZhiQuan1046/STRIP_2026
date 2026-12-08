# Local dependency mechanism

Motif: `boolq_up_proj_band2_L38`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (37, 'up_proj', 2) | 27.9839 | 32.9109 |
| 1 | (37, 'up_proj', 3) | 23.5344 | 19.2254 |
| 2 | (37, 'down_proj', 1) | 24.5313 | 49.1186 |
| 3 | (37, 'down_proj', 5119) | 3.81606 | 2.71474 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (38, 'up_proj', 5)

`predicted normalized change = +0.45344 (m_0 L_0) +0.358875 (m_2 L_2) -0.459271 (m_1 L_1) -0.131984 (m_3 L_3) -0.108412 (m_0 m_2 L_0 L_2) +0.0749615 (m_1 m_2 C_1 C_2) +0.0873316 (m_2 C_2) +0.166577 (m_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (38, 'down_proj', 21)

`predicted normalized change = +0.2749 (m_1 L_1) -0.0368378 (m_2 L_2) +0.0436548 (m_2 m_3 L_2 L_3) -0.137958 (m_1 m_2 L_1 L_2) -0.0796379 (m_1 m_3) +0.0683079 (m_2 m_3 C_2 C_3) +0.0308092 (m_3) +0.0261612 (m_3 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (38, 'down_proj', 3)

`predicted normalized change = +0.064518 (m_2 L_2) -0.0627375 (m_3 L_3) +0.0621797 (m_0 L_0) -0.0360065 (m_1 L_1) +0.0388608 (m_0 m_2 L_0 L_2) -0.0421888 (m_0 m_3 L_0 L_3) -0.0244344 (m_0 m_3) -0.0173886 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.017468 (m_0 C_0) +0.00321842 (m_3 L_3) +0.00521788 (m_2 C_2) -0.00281803 (m_1 C_1) +0.00247726 (m_1 L_1) -0.000215889 (m_1 m_3 C_1 C_3) +0.00561966 (m_1 m_3 L_1 L_3) -0.00196411 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.