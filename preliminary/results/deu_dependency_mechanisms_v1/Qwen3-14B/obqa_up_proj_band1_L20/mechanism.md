# Local dependency mechanism

Motif: `obqa_up_proj_band1_L20`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (19, 'down_proj', 0) | 6.22821 | 33.9005 |
| 1 | (19, 'down_proj', 6) | 1.2563 | 1.79231 |
| 2 | (19, 'up_proj', 2) | 8.46989 | 9.74404 |
| 3 | (19, 'up_proj', 49) | 5.8075 | 2.80507 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (20, 'up_proj', 1)

`predicted normalized change = +0.659336 (m_0) +0.0931191 (m_1 L_1) -0.14861 (m_2 L_2) -0.107051 (m_3) -0.022809 (m_0 m_2 L_0 L_2) +0.220847 (m_0 L_0) +0.0724278 (m_1 C_1) +0.0236517 (m_0 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (20, 'down_proj', 20)

`predicted normalized change = -0.734092 (m_0 C_0) -0.096698 (m_2 L_2) -0.0951056 (m_3 L_3) +0.0134547 (m_0 m_2 L_0 L_2) -0.537347 (m_0 L_0) +0.146791 (m_0 m_3 C_0 C_3) +0.206937 (m_0 m_2 C_0 C_2) +0.0492823 (m_2 m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (20, 'down_proj', 39)

`predicted normalized change = -0.353389 (m_0 L_0) -0.0792278 (m_2 C_2) -0.283748 (m_0 C_0) +0.0425315 (m_3 L_3) -0.015745 (m_2 m_3 C_2 C_3) +0.0535726 (m_0 m_2 L_0 L_2) +0.229204 (m_0) +0.00176313 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0361994 (m_0 L_0) +0.0130529 (m_1 L_1) +0.0068231 (m_2) +0.0099499 (m_0 m_1 C_0 C_1) -0.0407455 (m_0 m_1 L_0 L_1) -0.0138729 (m_0) -0.027221 (m_0 m_2 L_0 L_2) -0.0143331 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.