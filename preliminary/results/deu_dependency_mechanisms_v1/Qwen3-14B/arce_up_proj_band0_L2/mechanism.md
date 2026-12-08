# Local dependency mechanism

Motif: `arce_up_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'up_proj', 10) | 13.3387 | 13.557 |
| 1 | (1, 'down_proj', 3) | 0.30643 | 0.229512 |
| 2 | (1, 'down_proj', 0) | 4.52634 | 4.54847 |
| 3 | (1, 'up_proj', 1) | 19.9161 | 11.2802 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'up_proj', 10)

`predicted normalized change = +0.453531 (m_0 C_0) -0.389555 (m_1) +0.366862 (m_3 L_3) +0.106474 (m_1 m_2 C_1 C_2) +0.0760222 (m_0 m_1 C_0 C_1) +0.0586023 (m_0 m_2) -0.0334526 (m_2 m_3 C_2 C_3) +0.0236754 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (2, 'down_proj', 5)

`predicted normalized change = -11.1386 (m_2 L_2) +2.58511 (m_2 m_3 C_2 C_3) -0.543591 (m_0 C_0) -0.498248 (m_0 m_3 C_0 C_3) -4.21126 (m_0 m_2 L_0 L_2) +2.44276 (m_2 C_2) +3.79626 (m_0 m_2) +1.46065 (m_2 m_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 1)

`predicted normalized change = -6.79893 (m_2 L_2) +2.53605 (m_2 m_3 C_2 C_3) -0.147046 (m_0 m_3) -0.173105 (m_0 C_0) +3.30211 (m_0 m_2) -0.107509 (m_3 C_3) +1.79554 (m_2 C_2) -3.09281 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.708857 (m_1 m_2 L_1 L_2) -0.260689 (m_2 L_2) +0.245114 (m_2 m_3 L_2 L_3) +0.205331 (m_0 m_2) -0.215011 (m_1 m_2 C_1 C_2) +0.295311 (m_1 m_2) +0.0267155 (m_0 m_3 L_0 L_3) -0.00915028 (m_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.