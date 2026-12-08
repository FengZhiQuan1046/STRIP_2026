# Local dependency mechanism

Motif: `arce_up_proj_band2_L30`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (29, 'up_proj', 1) | 30.3683 | 32.6363 |
| 1 | (29, 'down_proj', 1) | 14.2321 | 19.3653 |
| 2 | (29, 'down_proj', 0) | 12.1303 | 14.7611 |
| 3 | (29, 'up_proj', 0) | 17.705 | 37.2582 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (30, 'up_proj', 2518)

`predicted normalized change = +0.0448027 (m_0 C_0) +0.0409082 (m_2 L_2) +0.0169169 (m_1 L_1) -0.0169914 (m_0 m_1 L_0 L_1) +0.00477817 (m_0 m_2 C_0 C_2) -0.00309989 (m_1 C_1) +0.000727881 (m_1 m_2 L_1 L_2) +0.0447114 (m_0 L_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (30, 'down_proj', 10)

`predicted normalized change = -0.116055 (m_0) +0.101026 (m_3 L_3) -0.0962999 (m_1 L_1) -0.0239303 (m_2 L_2) +0.041767 (m_1 m_2) -0.0185381 (m_0 m_1 C_0 C_1) -0.0139864 (m_1 m_3 C_1 C_3) -0.040233 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (30, 'down_proj', 1811)

`predicted normalized change = +0.00897132 (m_0 m_2) +0.0132408 (m_1 m_3) +0.0733242 (m_1 L_1) +0.0650249 (m_2) -0.0468576 (m_3) -0.0365223 (m_0 L_0) +0.0182406 (m_1 m_2) -0.0143289 (m_0 m_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0398804 (m_0 L_0) +0.0120495 (m_1 C_1) +0.0015086 (m_2 m_3) -0.0115557 (m_3 L_3) +0.00564503 (m_0 m_1) -0.015289 (m_0 m_3) +0.0081034 (m_0 m_2 L_0 L_2) -0.00559563 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.