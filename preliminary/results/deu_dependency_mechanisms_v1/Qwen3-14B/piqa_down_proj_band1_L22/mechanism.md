# Local dependency mechanism

Motif: `piqa_down_proj_band1_L22`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (21, 'down_proj', 0) | 10.4949 | 9.65258 |
| 1 | (21, 'up_proj', 9) | 8.557 | 3.23801 |
| 2 | (21, 'down_proj', 6) | 2.8565 | 1.27524 |
| 3 | (21, 'up_proj', 0) | 8.10464 | 8.27082 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (22, 'down_proj', 1)

`predicted normalized change = +1.09967 (m_0 L_0) -0.413025 (m_1 L_1) +0.301932 (m_3 L_3) -0.189391 (m_0 m_1 L_0 L_1) -0.114576 (m_0 m_3) +0.41975 (m_0 C_0) -0.0845562 (m_0 m_1 C_0 C_1) -0.156801 (m_3 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (22, 'down_proj', 2)

`predicted normalized change = -0.773784 (m_0 L_0) -0.2434 (m_2 L_2) +0.151923 (m_1 L_1) +0.062202 (m_0 m_1 C_0 C_1) +0.0405551 (m_0 m_2 L_0 L_2) +0.0254143 (m_0 m_1 L_0 L_1) +0.0369961 (m_1 m_2 L_1 L_2) -0.0126334 (m_1 C_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (22, 'down_proj', 14)

`predicted normalized change = +0.30219 (m_0 C_0) +0.25969 (m_2 L_2) -0.195039 (m_3) +0.161961 (m_0 m_3 C_0 C_3) -0.0935342 (m_2 m_3 C_2 C_3) +0.0699495 (m_0 m_2 C_0 C_2) +0.105362 (m_3 L_3) +0.0950855 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0286513 (m_0 L_0) -0.012195 (m_1 C_1) +0.0143012 (m_1) +0.00648188 (m_3 L_3) +0.00921907 (m_0 m_3 C_0 C_3) -0.0300942 (m_0 m_3 L_0 L_3) -0.0236211 (m_0 m_2 C_0 C_2) +0.00859478 (m_2 m_3 L_2 L_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.