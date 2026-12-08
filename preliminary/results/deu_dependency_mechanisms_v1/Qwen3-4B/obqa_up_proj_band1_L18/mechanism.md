# Local dependency mechanism

Motif: `obqa_up_proj_band1_L18`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (17, 'down_proj', 0) | 8.0734 | 3.65687 |
| 1 | (17, 'up_proj', 9) | 10.0345 | 4.68309 |
| 2 | (17, 'up_proj', 11) | 4.94135 | 1.27613 |
| 3 | (17, 'up_proj', 12) | 9.22124 | 1.87324 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (18, 'up_proj', 2)

`predicted normalized change = -0.938285 (m_0 L_0) +0.243697 (m_1) -0.169368 (m_2 L_2) -0.0449468 (m_0 m_1 C_0 C_1) -0.0711942 (m_0 C_0) -0.0135429 (m_1 m_2 C_1 C_2) -0.00406741 (m_0 m_2 C_0 C_2) -0.0341397 (m_1 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (18, 'down_proj', 0)

`predicted normalized change = +1.05338 (m_0 L_0) +0.107653 (m_3 L_3) +0.0792602 (m_2 L_2) -0.141717 (m_0 m_3 L_0 L_3) -0.058766 (m_2 m_3) -0.0807733 (m_0 m_2 L_0 L_2) +0.0854951 (m_0 C_0) +0.0217033 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (18, 'down_proj', 70)

`predicted normalized change = -0.202668 (m_0 L_0) -0.107598 (m_3) -0.0852518 (m_0 m_3) -0.0116616 (m_0 m_3 C_0 C_3) -0.197887 (m_0) -0.168426 (m_0 C_0) -0.0689604 (m_3 C_3) -0.0850745 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0248792 (m_0 L_0) -0.00947915 (m_3 L_3) +0.0317271 (m_0 m_2 C_0 C_2) -0.00064681 (m_0 m_2) +0.0133395 (m_0 m_1 C_0 C_1) -0.0219503 (m_0 m_1 L_0 L_1) -0.0020845 (m_1 L_1) -0.0040059 (m_1 m_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.