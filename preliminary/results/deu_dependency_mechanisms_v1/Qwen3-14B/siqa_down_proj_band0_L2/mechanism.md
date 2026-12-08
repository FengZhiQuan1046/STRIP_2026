# Local dependency mechanism

Motif: `siqa_down_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'down_proj', 0) | 4.58269 | 4.54541 |
| 1 | (1, 'up_proj', 1) | 19.5639 | 10.1882 |
| 2 | (1, 'up_proj', 10) | 12.9032 | 13.301 |
| 3 | (1, 'up_proj', 8) | 17.1239 | 16.6819 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'down_proj', 3)

`predicted normalized change = -12.7465 (m_0 L_0) +10.8584 (m_0 m_1) +6.9148 (m_0 m_2 L_0 L_2) -1.34314 (m_1 C_1) -0.532404 (m_2 C_2) -12.6347 (m_0) +10.6565 (m_0 m_1 C_0 C_1) -11.6114 (m_0 C_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 5)

`predicted normalized change = -5.44613 (m_0 L_0) +4.90404 (m_0 m_1 C_0 C_1) -0.574217 (m_3) -0.227434 (m_1 m_2 C_1 C_2) -2.95899 (m_0 m_3) -0.915991 (m_2 C_2) -0.109681 (m_1 C_1) -5.34186 (m_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 23)

`predicted normalized change = +6.71258 (m_0 L_0) -3.76407 (m_0 m_1 L_0 L_1) +0.323523 (m_3) +1.66041 (m_0 m_3) +0.079513 (m_1 m_2 C_1 C_2) +0.357199 (m_2 C_2) -0.466565 (m_0 m_2) +0.118965 (m_1 L_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0112289 (m_1 L_1) -0.00399439 (m_2) +0.0103639 (m_0 L_0) -0.00560316 (m_0 C_0) -0.00693256 (m_3 L_3) +0.017881 (m_0 m_1 L_0 L_1) -0.00731243 (m_0 m_1 C_0 C_1) -0.0112705 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.