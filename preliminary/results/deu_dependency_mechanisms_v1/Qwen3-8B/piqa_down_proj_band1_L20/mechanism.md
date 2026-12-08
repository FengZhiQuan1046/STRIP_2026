# Local dependency mechanism

Motif: `piqa_down_proj_band1_L20`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (19, 'down_proj', 0) | 6.10191 | 12.2228 |
| 1 | (19, 'up_proj', 4) | 7.87159 | 1.94605 |
| 2 | (19, 'up_proj', 1) | 10.5361 | 3.79344 |
| 3 | (19, 'up_proj', 48) | 4.73245 | 2.4612 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (20, 'down_proj', 1)

`predicted normalized change = +1.01596 (m_0 L_0) +0.606468 (m_0 m_2) +0.0309248 (m_1 m_3) -0.130076 (m_3) +0.189389 (m_1 L_1) +0.211041 (m_0 m_1) +0.0972988 (m_2 L_2) +0.407652 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (20, 'down_proj', 17)

`predicted normalized change = -0.325355 (m_0) -0.316113 (m_0 m_2) -0.17708 (m_3 C_3) -0.114704 (m_2 C_2) +0.214348 (m_2 m_3 L_2 L_3) +0.0736224 (m_0 m_3 C_0 C_3) -0.150908 (m_0 L_0) -0.09608 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (20, 'down_proj', 5)

`predicted normalized change = -0.285029 (m_0) -0.372864 (m_2 L_2) -0.216151 (m_0 m_2 C_0 C_2) +0.197881 (m_0 m_1 L_0 L_1) +0.0881871 (m_3 L_3) -0.291092 (m_0 m_2) -0.333268 (m_0 L_0) +0.0388652 (m_1 L_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0829216 (m_0 L_0) +0.0288374 (m_2) -0.0139618 (m_1) -0.0199309 (m_0 m_3 C_0 C_3) +0.00526388 (m_2 C_2) -0.0127998 (m_0 m_1 C_0 C_1) -0.0115743 (m_1 m_2 C_1 C_2) -0.0494505 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.