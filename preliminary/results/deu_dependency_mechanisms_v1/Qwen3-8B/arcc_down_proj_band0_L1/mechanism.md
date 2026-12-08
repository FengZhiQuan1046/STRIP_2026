# Local dependency mechanism

Motif: `arcc_down_proj_band0_L1`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (0, 'down_proj', 0) | 3.27761 | 4.82528 |
| 1 | (0, 'up_proj', 134) | 0.919195 | 0.173953 |
| 2 | (0, 'up_proj', 240) | 1.54153 | 0.0962905 |
| 3 | (0, 'up_proj', 16) | 1.85376 | 0.359853 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (1, 'down_proj', 13)

`predicted normalized change = -12.258 (m_0 L_0) -0.982029 (m_0 m_2 C_0 C_2) -0.587367 (m_0 m_1 C_0 C_1) -4.4 (m_0 C_0) +0.0201506 (m_2 L_2) +0.211506 (m_0 m_2 L_0 L_2) -0.0452236 (m_1 L_1) +4.63782 (m_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (1, 'down_proj', 9)

`predicted normalized change = +2.07029 (m_0 L_0) +1.01863 (m_0 m_3 C_0 C_3) -1.92811 (m_0 m_3 L_0 L_3) +2.69561 (m_0 C_0) -0.485322 (m_3 L_3) +0.0444063 (m_3 C_3) -0.994898 (m_0 m_3) -0.414668 (m_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (1, 'down_proj', 65)

`predicted normalized change = -2.10977 (m_0 L_0) -0.597263 (m_0 m_2 C_0 C_2) -0.964271 (m_0 m_3 C_0 C_3) +0.890722 (m_0 m_3 L_0 L_3) -0.120105 (m_0 m_2) -2.48631 (m_0 C_0) +0.0296907 (m_3 L_3) -0.0206966 (m_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.345634 (m_0 L_0) -0.0830191 (m_0 m_2 C_0 C_2) -0.237 (m_0 m_2 L_0 L_2) +0.0559442 (m_0 m_1 C_0 C_1) -0.342021 (m_0 C_0) +0.142485 (m_0 m_3 C_0 C_3) +0.115949 (m_0 m_1 L_0 L_1) -0.141734 (m_0 m_1)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.