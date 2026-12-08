# Local dependency mechanism

Motif: `boolq_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 1) | 2.80616 | 106.502 |
| 1 | (6, 'down_proj', 4) | 0.68549 | 10.7436 |
| 2 | (6, 'down_proj', 0) | 1.87326 | 25.7517 |
| 3 | (6, 'down_proj', 6) | 0.677807 | 7.47837 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'up_proj', 0)

`predicted normalized change = -1.44779 (m_0) -0.713909 (m_1) -0.454579 (m_0 m_1 L_0 L_1) +0.511685 (m_0 C_0) -0.318153 (m_0 m_1 C_0 C_1) -0.338883 (m_1 C_1) +0.16245 (m_0 L_0) -0.449202 (m_0 m_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (7, 'down_proj', 39)

`predicted normalized change = -1.84476 (m_0) -1.45948 (m_1) -0.416649 (m_3) -0.457432 (m_0 m_2 C_0 C_2) +1.21943 (m_0 m_1) +1.44981 (m_1 m_2) -0.672616 (m_2) -0.975978 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 2)

`predicted normalized change = +1.29249 (m_2 L_2) +0.449883 (m_3) +0.42374 (m_1 L_1) -0.37349 (m_1 m_2 C_1 C_2) +0.323611 (m_2 m_3 C_2 C_3) -0.123803 (m_1 m_2 L_1 L_2) -0.113282 (m_1 m_3 C_1 C_3) +0.149969 (m_2 C_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.165507 (m_0 L_0) -0.0985098 (m_2 L_2) +0.209015 (m_0 m_2 L_0 L_2) -0.0688869 (m_1 m_2 L_1 L_2) -0.082115 (m_0 m_3 C_0 C_3) +0.0807087 (m_0 m_1 C_0 C_1) -0.0477629 (m_2 C_2) -0.019665 (m_1 m_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.