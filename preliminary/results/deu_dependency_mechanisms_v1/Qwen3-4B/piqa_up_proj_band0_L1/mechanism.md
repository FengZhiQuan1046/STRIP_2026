# Local dependency mechanism

Motif: `piqa_up_proj_band0_L1`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (0, 'down_proj', 0) | 2.41888 | 2.99356 |
| 1 | (0, 'up_proj', 0) | 4.8446 | 0.78235 |
| 2 | (0, 'up_proj', 51) | 0.966814 | 0.349307 |
| 3 | (0, 'up_proj', 21) | 1.47987 | 0.528101 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (1, 'up_proj', 2)

`predicted normalized change = -6.33803 (m_0) -0.424786 (m_1 L_1) -0.405764 (m_0 m_1) +0.129926 (m_0 m_1 C_0 C_1) -0.0203932 (m_1 C_1) +1.96002 (m_0 L_0) +0.149095 (m_0 m_1 L_0 L_1) +1.0642 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (1, 'down_proj', 9)

`predicted normalized change = -9.98507 (m_0) -0.663861 (m_0 m_2 L_0 L_2) -0.270982 (m_0 m_3) -0.0496754 (m_0 m_3 C_0 C_3) +0.437756 (m_0 m_2 C_0 C_2) +8.48854 (m_0 C_0) +0.0582043 (m_2) -0.0437597 (m_2 m_3)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (1, 'down_proj', 18)

`predicted normalized change = -12.9099 (m_0 C_0) -0.24326 (m_1 L_1) -0.0357907 (m_0 m_1 C_0 C_1) -3.38772 (m_0 m_1 L_0 L_1) +7.48181 (m_0) +0.0211045 (m_1 C_1) +3.13649 (m_0 m_1) +2.80073 (m_0 L_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.261758 (m_0) -0.0872559 (m_0 m_1 C_0 C_1) +0.0800522 (m_0 m_3 C_0 C_3) -0.158327 (m_0 m_2 C_0 C_2) -0.188038 (m_0 m_3) -0.216653 (m_0 C_0) -0.0374209 (m_1 L_1) +0.0240886 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.