# Local dependency mechanism

Motif: `siqa_down_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'down_proj', 0) | 0.945889 | 2.2365 |
| 1 | (1, 'down_proj', 2) | 0.367184 | 0.74011 |
| 2 | (1, 'down_proj', 1) | 0.565268 | 2.14711 |
| 3 | (1, 'up_proj', 5) | 9.93012 | 1.99825 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'down_proj', 5)

`predicted normalized change = +1.44057 (m_0 L_0) +0.698385 (m_1 L_1) -2.34826 (m_0 m_3 L_0 L_3) +2.59577 (m_0 m_1 L_0 L_1) -0.625449 (m_1 m_3 L_1 L_3) -0.235216 (m_3 L_3) +0.505294 (m_0 C_0) +1.36943 (m_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 67)

`predicted normalized change = +1.74413 (m_0 C_0) -0.526531 (m_2 L_2) -0.874784 (m_0 m_2) +0.404969 (m_0 m_3) +0.341825 (m_3 C_3) +0.234285 (m_0 m_3 C_0 C_3) +0.0323019 (m_2 m_3) -0.286772 (m_3 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (2, 'down_proj', 409)

`predicted normalized change = +1.70247 (m_0 L_0) +0.919604 (m_0 m_2 L_0 L_2) -0.0253757 (m_1 m_3 L_1 L_3) +0.360991 (m_2 C_2) +0.42755 (m_1 C_1) +0.302455 (m_1 m_2 L_1 L_2) -0.132153 (m_3 L_3) +0.105281 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.112125 (m_0 L_0) +0.059747 (m_2 m_3) -0.149694 (m_0 m_2) +0.024794 (m_2) -0.00703255 (m_1 m_2 C_1 C_2) -0.0904341 (m_0 m_1 L_0 L_1) +0.0565151 (m_0 m_3 C_0 C_3) -0.0275687 (m_0 m_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.