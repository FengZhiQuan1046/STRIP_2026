# Local dependency mechanism

Motif: `winogrande_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 33) | 0.411784 | 30.0559 |
| 1 | (6, 'down_proj', 59) | 0.250949 | 20.8875 |
| 2 | (6, 'down_proj', 5) | 2.20745 | 57.3667 |
| 3 | (6, 'down_proj', 16) | 0.432411 | 25.9671 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'up_proj', 230)

`predicted normalized change = -0.381845 (m_0) -0.221488 (m_1) +0.019757 (m_0 m_1 L_0 L_1) +0.0210468 (m_0 m_1 C_0 C_1) -0.134123 (m_0 m_1) +0.0579203 (m_1 L_1) -0.0101709 (m_0 L_0) +0.00835831 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (7, 'down_proj', 56)

`predicted normalized change = -1.51034 (m_3) +0.713115 (m_2 L_2) +0.848876 (m_0) +0.329886 (m_2 m_3) -0.225869 (m_0 m_3 L_0 L_3) -0.198379 (m_0 m_2) -0.685371 (m_2) -0.0555086 (m_3 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (7, 'down_proj', 218)

`predicted normalized change = -0.589507 (m_2) +0.55701 (m_2 L_2) +0.196727 (m_2 C_2)`

Selected terms: 3; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.164016 (m_2 C_2) -0.178883 (m_1 m_3 L_1 L_3) -0.157923 (m_0 m_3 C_0 C_3) +0.0123835 (m_0 L_0) -0.0857379 (m_1 L_1) -0.0356844 (m_0 m_2 L_0 L_2) -0.000415882 (m_0 m_3 L_0 L_3) -0.125826 (m_1 m_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.