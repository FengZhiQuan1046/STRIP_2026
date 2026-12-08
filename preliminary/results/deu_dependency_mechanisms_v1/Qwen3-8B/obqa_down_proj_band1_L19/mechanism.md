# Local dependency mechanism

Motif: `obqa_down_proj_band1_L19`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (18, 'down_proj', 0) | 6.88148 | 7.75152 |
| 1 | (18, 'down_proj', 1) | 3.00748 | 2.5314 |
| 2 | (18, 'up_proj', 11) | 5.16925 | 4.687 |
| 3 | (18, 'up_proj', 3) | 4.09628 | 2.46503 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (19, 'down_proj', 4)

`predicted normalized change = -0.611638 (m_0 L_0) +0.371767 (m_1 L_1) -0.293568 (m_2 L_2) +0.19215 (m_3 L_3) -0.0478678 (m_0) +0.284182 (m_0 m_1 L_0 L_1) +0.195876 (m_0 m_1) -0.012152 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (19, 'down_proj', 19)

`predicted normalized change = +0.268732 (m_0 C_0) +0.207726 (m_2 L_2) -0.180756 (m_0 m_3) -0.149584 (m_0 m_2) -0.139837 (m_2 m_3) +0.0172306 (m_3) +0.163333 (m_0 L_0) +0.0546418 (m_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (19, 'down_proj', 0)

`predicted normalized change = +0.636948 (m_0 L_0) -0.136692 (m_1 L_1) +0.0945532 (m_2 L_2) -0.0853266 (m_3) -0.0424392 (m_0 m_2) -0.115011 (m_1 C_1) +0.0325103 (m_0 m_3 L_0 L_3) -0.0237715 (m_0 m_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.017866 (m_0 C_0) +0.00855588 (m_2 C_2) -0.0234234 (m_0 m_3 C_0 C_3) -0.00177123 (m_0 m_3 L_0 L_3) -0.00617121 (m_0 m_2 L_0 L_2) -0.000609791 (m_1) +0.00408525 (m_1 m_3 C_1 C_3) +0.0149089 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.