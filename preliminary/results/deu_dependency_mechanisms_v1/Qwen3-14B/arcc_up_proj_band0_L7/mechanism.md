# Local dependency mechanism

Motif: `arcc_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 1) | 1.56574 | 234.205 |
| 1 | (6, 'down_proj', 3) | 0.308039 | 31.3369 |
| 2 | (6, 'down_proj', 0) | 1.52651 | 55.0182 |
| 3 | (6, 'down_proj', 2) | 1.27761 | 51.7699 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'up_proj', 1)

`predicted normalized change = -1.72438 (m_0 C_0) +0.662306 (m_1) +0.34421 (m_2) +0.215979 (m_0 m_1 C_0 C_1) -0.598679 (m_0 L_0) +0.221512 (m_0 m_1 L_0 L_1) -0.0814092 (m_1 m_2) -0.0653222 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (7, 'up_proj', 15)

`predicted normalized change = +1.34676 (m_3) -1.32161 (m_2) -0.630002 (m_1) -0.430641 (m_2 m_3) -0.470845 (m_1 m_3) +0.257624 (m_1 m_2 C_1 C_2) -0.568869 (m_3 C_3) +0.246772 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (7, 'up_proj', 16)

`predicted normalized change = +0.685729 (m_3) +0.628779 (m_2 C_2) +0.47908 (m_0 m_2 C_0 C_2) -0.256403 (m_0 C_0) +0.249134 (m_2 m_3 C_2 C_3) -0.315688 (m_0 m_3) +0.310801 (m_0 m_2 L_0 L_2) -0.142382 (m_0 L_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.732174 (m_0) -0.302121 (m_1 m_2) -0.425358 (m_0 m_2) -0.13288 (m_1) -0.131337 (m_1 m_3 L_1 L_3) -0.105123 (m_0 m_1 C_0 C_1) +0.103633 (m_1 m_2 L_1 L_2) -0.086734 (m_0 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.