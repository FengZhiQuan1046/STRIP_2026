# Local dependency mechanism

Motif: `boolq_up_proj_band1_L19`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (18, 'up_proj', 9) | 8.64937 | 1.39432 |
| 1 | (18, 'up_proj', 14) | 9.38197 | 1.09389 |
| 2 | (18, 'up_proj', 5) | 9.35542 | 3.13881 |
| 3 | (18, 'down_proj', 0) | 4.17365 | 5.65699 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (19, 'up_proj', 16)

`predicted normalized change = -0.207735 (m_1 L_1) -0.176875 (m_0 L_0) +0.129975 (m_2 L_2) +0.0481541 (m_3 L_3) -0.0167955 (m_2 C_2) +0.00852866 (m_0 m_2 C_0 C_2) -0.00766858 (m_0 m_3 C_0 C_3) -0.0119925 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (19, 'up_proj', 6)

`predicted normalized change = +0.355531 (m_2 L_2) -0.0702193 (m_0 L_0) -0.0570907 (m_3 L_3) +0.0585314 (m_0 m_2 L_0 L_2) -0.0418989 (m_0 m_3 L_0 L_3) -0.0181109 (m_2 m_3 C_2 C_3) +0.00794064 (m_0 m_3 C_0 C_3) -0.0318666 (m_3 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (19, 'down_proj', 136)

`predicted normalized change = -0.170283 (m_3 L_3) +0.201412 (m_1 L_1) +0.132624 (m_2 L_2) +0.169193 (m_2 m_3 L_2 L_3) +0.0989203 (m_1 m_3 L_1 L_3) -0.091982 (m_1 m_2 L_1 L_2) -0.10504 (m_3 C_3) -0.01078 (m_1 C_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0117772 (m_2) +0.0158955 (m_0 m_3 C_0 C_3) -0.0166204 (m_2 m_3 C_2 C_3) -0.00335306 (m_2 C_2) +0.00445182 (m_1 C_1) +0.00360076 (m_1 m_3 L_1 L_3) -0.0101171 (m_2 m_3) -0.00261847 (m_1)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.