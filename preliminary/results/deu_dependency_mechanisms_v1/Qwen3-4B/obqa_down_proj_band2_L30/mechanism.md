# Local dependency mechanism

Motif: `obqa_down_proj_band2_L30`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (29, 'up_proj', 0) | 19.2599 | 39.7427 |
| 1 | (29, 'up_proj', 1) | 29.6883 | 30.9117 |
| 2 | (29, 'down_proj', 0) | 12.7377 | 16.0571 |
| 3 | (29, 'down_proj', 1) | 14.0475 | 20.6221 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (30, 'down_proj', 33)

`predicted normalized change = +0.505554 (m_0 L_0) +0.25399 (m_1 L_1) +0.134239 (m_2 C_2) -0.00895393 (m_2 m_3 C_2 C_3) -0.096141 (m_0 m_3 L_0 L_3) -0.0559251 (m_3 C_3) -0.0653471 (m_1 m_3 L_1 L_3) +0.0381542 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (30, 'down_proj', 197)

`predicted normalized change = -0.262396 (m_1) +0.136553 (m_0 L_0) -0.0525079 (m_1 m_3 L_1 L_3) -0.0319119 (m_0 m_3 L_0 L_3) -0.00638289 (m_3 C_3) +0.0169032 (m_0 m_1 L_0 L_1) -0.0453885 (m_0 m_1) +0.00499747 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (30, 'down_proj', 47)

`predicted normalized change = -0.124077 (m_0 L_0) +0.0837182 (m_1 L_1) -0.0963587 (m_2 L_2) +0.0205202 (m_1 m_2 L_1 L_2) -0.0218079 (m_0 m_1) +0.0177132 (m_0 m_2 L_0 L_2) +0.0601186 (m_2 C_2) -0.0152944 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0384676 (m_1 L_1) +0.00895906 (m_0 C_0) +0.19067 (m_1 m_2 L_1 L_2) +0.0051617 (m_3 L_3) +0.0012354 (m_2 C_2) -0.179961 (m_1 m_2 C_1 C_2) -0.00429298 (m_0 m_1 C_0 C_1) -0.00517863 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.