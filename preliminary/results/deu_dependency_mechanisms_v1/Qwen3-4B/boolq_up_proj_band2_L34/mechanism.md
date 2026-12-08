# Local dependency mechanism

Motif: `boolq_up_proj_band2_L34`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (33, 'down_proj', 2514) | 2.80351 | 1.85735 |
| 1 | (33, 'down_proj', 2511) | 2.24112 | 2.39853 |
| 2 | (33, 'down_proj', 0) | 43.5805 | 40.283 |
| 3 | (33, 'up_proj', 0) | 69.4209 | 80.6333 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (34, 'up_proj', 2548)

`predicted normalized change = -0.379228 (m_0 L_0) +0.331717 (m_1 L_1) -0.0846668 (m_3 L_3) -0.235726 (m_2 L_2) -0.340053 (m_1 m_3 L_1 L_3) +0.146352 (m_0 m_3 L_0 L_3) -0.0289254 (m_0 m_2 C_0 C_2) +0.0261948 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (34, 'down_proj', 1)

`predicted normalized change = +0.192507 (m_2 L_2) -0.121273 (m_3 L_3) +0.0263371 (m_2 m_3) -0.020272 (m_3 C_3) -0.0119077 (m_2 m_3 L_2 L_3) +0.0784863 (m_2 C_2) -0.0268746 (m_3) +0.0952965 (m_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (34, 'down_proj', 2559)

`predicted normalized change = +0.212643 (m_2 L_2) -0.0331395 (m_3) +0.0765413 (m_2 m_3 L_2 L_3) +0.051145 (m_2 C_2) -0.0361087 (m_2 m_3) -0.00372324 (m_3 L_3) -0.0192487 (m_2 m_3 C_2 C_3) +0.0913841 (m_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0477136 (m_3 L_3) -0.0258879 (m_2 L_2) -0.00591865 (m_1 m_3 C_1 C_3) +0.0436907 (m_1 m_3 L_1 L_3) -0.0496601 (m_0 m_3 L_0 L_3) +0.00209457 (m_0 m_3 C_0 C_3) -0.0113061 (m_0 m_1 C_0 C_1) +0.0310063 (m_3 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.