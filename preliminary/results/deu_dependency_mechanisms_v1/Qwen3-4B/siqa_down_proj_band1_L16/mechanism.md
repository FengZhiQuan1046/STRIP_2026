# Local dependency mechanism

Motif: `siqa_down_proj_band1_L16`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (15, 'down_proj', 0) | 4.95863 | 3.3784 |
| 1 | (15, 'up_proj', 15) | 5.18397 | 2.28425 |
| 2 | (15, 'down_proj', 2) | 1.61602 | 0.369027 |
| 3 | (15, 'down_proj', 27) | 1.15027 | 0.0873327 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (16, 'down_proj', 7)

`predicted normalized change = +0.968616 (m_0 L_0) +0.113893 (m_1 m_3) +0.248943 (m_2 L_2) +0.312848 (m_1 L_1) +0.307348 (m_3 L_3) -0.0577866 (m_2 m_3 C_2 C_3) +0.153819 (m_2 C_2) +0.152041 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (16, 'up_proj', 1)

`predicted normalized change = +0.425351 (m_0 L_0) -0.0822918 (m_3 L_3) -0.0189807 (m_0 m_3) -0.0124728 (m_0 m_3 C_0 C_3) -0.00327089 (m_0 C_0) +0.0270415 (m_0) -0.0104057 (m_3) -0.0203275 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (16, 'down_proj', 21)

`predicted normalized change = +0.041618 (m_2) -0.0274973 (m_0 m_2 L_0 L_2) -0.0107674 (m_0 C_0) -0.0412905 (m_2 C_2) +0.00459604 (m_0 L_0) +0.0268419 (m_0 m_2) -0.0100777 (m_0 m_2 C_0 C_2) +0.00203317 (m_0)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0191133 (m_0 L_0) +0.0117918 (m_3 L_3) -0.0113593 (m_3 C_3) -0.0150424 (m_0 m_2 C_0 C_2) +0.00304593 (m_1 L_1) +0.00915988 (m_1 m_2 C_1 C_2) -0.00740176 (m_1 m_2 L_1 L_2) +0.0067454 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.