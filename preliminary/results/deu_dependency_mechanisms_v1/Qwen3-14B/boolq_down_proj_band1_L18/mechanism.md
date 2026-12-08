# Local dependency mechanism

Motif: `boolq_down_proj_band1_L18`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (17, 'down_proj', 0) | 11.2125 | 8.75372 |
| 1 | (17, 'up_proj', 123) | 6.84306 | 1.2913 |
| 2 | (17, 'down_proj', 2) | 3.70059 | 1.41882 |
| 3 | (17, 'up_proj', 5) | 9.89365 | 1.28663 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (18, 'down_proj', 9)

`predicted normalized change = +0.852507 (m_0) +0.302709 (m_1) +0.209075 (m_2 C_2) -0.146009 (m_3) -0.107026 (m_0 m_3 C_0 C_3) +0.00128983 (m_0 m_1 L_0 L_1) +0.0286065 (m_1 m_3 C_1 C_3) +0.132017 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (18, 'down_proj', 0)

`predicted normalized change = +1.30982 (m_0 L_0) -0.0996167 (m_1 L_1) -0.0432034 (m_3) +0.0971402 (m_0 m_1 L_0 L_1) -0.0707605 (m_1 m_3) +0.250213 (m_0 C_0) -0.0200567 (m_1 C_1) +0.221362 (m_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (18, 'down_proj', 3)

`predicted normalized change = +0.603769 (m_2 L_2) +0.252363 (m_0 C_0) +0.108592 (m_1) -0.0658137 (m_0 m_1 C_0 C_1) -0.0584083 (m_1 m_2) -0.125211 (m_0 m_2 C_0 C_2) +0.0513961 (m_0 m_1) +0.120233 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0189854 (m_0 C_0) +0.00829184 (m_2 L_2) +0.149368 (m_3) -0.00897841 (m_0 m_3 C_0 C_3) +0.0103929 (m_1 m_2 C_1 C_2) -0.00551495 (m_1 C_1) +0.00631246 (m_1 m_3 C_1 C_3) -0.143537 (m_3 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.