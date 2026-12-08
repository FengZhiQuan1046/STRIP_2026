# Local dependency mechanism

Motif: `siqa_down_proj_band2_L35`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (34, 'up_proj', 0) | 164.408 | 149.581 |
| 1 | (34, 'down_proj', 2558) | 6.17053 | 5.54041 |
| 2 | (34, 'down_proj', 2) | 20.7915 | 39.4368 |
| 3 | (34, 'down_proj', 0) | 111.721 | 70.1632 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (35, 'down_proj', 15)

`predicted normalized change = -1.0424 (m_0 L_0) -0.0204876 (m_1 m_2) -0.281867 (m_1 C_1) +0.225476 (m_3 C_3) +0.167709 (m_2 L_2) -0.137951 (m_0 m_3) -0.110707 (m_0 m_1 L_0 L_1) +0.0383994 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (35, 'down_proj', 1)

`predicted normalized change = -0.537361 (m_0) -0.444455 (m_1 L_1) +0.248499 (m_2 L_2) +0.228615 (m_3 C_3) +0.147551 (m_0 m_3 L_0 L_3) +0.0883037 (m_0 m_1) -0.0599309 (m_1 m_2) +0.361338 (m_0 L_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (35, 'down_proj', 556)

`predicted normalized change = +0.562548 (m_0 L_0) -0.00520518 (m_1 m_2) -0.106953 (m_3 C_3) +0.0961006 (m_1) -0.0686378 (m_2 L_2) +0.053753 (m_0 m_3) -0.0830305 (m_0 m_2 L_0 L_2) +0.0787332 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0291278 (m_1 L_1) -0.0394474 (m_0 m_3 C_0 C_3) +0.0213571 (m_2 L_2) +0.00800687 (m_0 m_3 L_0 L_3) +0.00984803 (m_3 C_3) -0.00698147 (m_0 C_0) -0.0139767 (m_0 m_2 L_0 L_2) +0.0114965 (m_0 m_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.