# Local dependency mechanism

Motif: `siqa_down_proj_band2_L35`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (34, 'up_proj', 0) | 184.841 | 183.112 |
| 1 | (34, 'down_proj', 0) | 342.897 | 275.159 |
| 2 | (34, 'up_proj', 13) | 17.9906 | 18.5198 |
| 3 | (34, 'down_proj', 2) | 20.7301 | 32.8659 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (35, 'down_proj', 10)

`predicted normalized change = +2.6123 (m_0) -0.534432 (m_1) +0.459746 (m_2 L_2) +0.60217 (m_0 m_1 C_0 C_1) -0.224318 (m_3) +0.169378 (m_0 m_3) -0.07478 (m_1 m_3) +0.0105784 (m_0 m_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (35, 'down_proj', 12)

`predicted normalized change = -0.367072 (m_1 C_1) +0.0191878 (m_2 m_3) -0.446194 (m_0 m_1) +0.152683 (m_0 L_0) -0.161413 (m_2) +0.162767 (m_3 L_3) -0.14968 (m_0 m_3 L_0 L_3) +0.0930972 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (35, 'down_proj', 1)

`predicted normalized change = +1.4464 (m_0) -0.12011 (m_3 L_3) -0.410044 (m_0 m_3) +0.09128 (m_1 C_1) -0.150628 (m_0 m_1) +0.0503963 (m_0 L_0) -0.269547 (m_0 C_0) +0.0680922 (m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0497527 (m_0 L_0) -0.0677524 (m_0 m_1 C_0 C_1) -0.0136026 (m_1 m_2 C_1 C_2) -0.0563157 (m_0 m_3 L_0 L_3) +0.0244888 (m_3 C_3) -0.0216018 (m_1 C_1) -0.0245464 (m_0 m_2) +0.00934809 (m_2 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.