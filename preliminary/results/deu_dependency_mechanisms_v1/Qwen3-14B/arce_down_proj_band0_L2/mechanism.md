# Local dependency mechanism

Motif: `arce_down_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'down_proj', 0) | 4.52634 | 4.54847 |
| 1 | (1, 'up_proj', 10) | 13.3387 | 13.557 |
| 2 | (1, 'up_proj', 9) | 9.37876 | 7.14364 |
| 3 | (1, 'up_proj', 1) | 19.9161 | 11.2802 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'down_proj', 5)

`predicted normalized change = -9.20629 (m_0 L_0) +4.69543 (m_0 m_3 C_0 C_3) +0.475882 (m_2 L_2) -0.83609 (m_1 C_1) +7.91442 (m_0 m_2 L_0 L_2) -0.175271 (m_3 L_3) -6.48824 (m_0 m_2 C_0 C_2) +0.444129 (m_0 m_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 1)

`predicted normalized change = -5.3494 (m_0 L_0) +2.79437 (m_0 m_3 C_0 C_3) +0.556307 (m_0 m_2 L_0 L_2) -0.189279 (m_1 m_3) -0.0815498 (m_1 m_2) -0.230181 (m_2 m_3) +0.667444 (m_0 m_1) -0.23888 (m_1 C_1)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (2, 'down_proj', 30)

`predicted normalized change = +4.5773 (m_0 L_0) -2.48706 (m_0 m_3 C_0 C_3) +0.337505 (m_1 C_1) -3.69487 (m_0 m_2 L_0 L_2) +0.120458 (m_3 L_3) -0.430364 (m_0 m_1 C_0 C_1) +3.3658 (m_0 m_2 C_0 C_2) +0.0752027 (m_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.22059 (m_0 L_0) +0.225983 (m_0 m_3 L_0 L_3) +0.203815 (m_0 m_1) +0.184473 (m_0 m_2) +0.00939632 (m_1 m_3 L_1 L_3) -0.0474281 (m_0) -0.010232 (m_2) +0.0184701 (m_3 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.