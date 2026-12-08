# Local dependency mechanism

Motif: `boolq_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 0) | 3.00433 | 29.0889 |
| 1 | (6, 'down_proj', 10) | 0.461227 | 22.0502 |
| 2 | (6, 'down_proj', 2) | 1.54341 | 28.71 |
| 3 | (6, 'down_proj', 32) | 0.841501 | 12.5556 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'up_proj', 1)

`predicted normalized change = -0.567718 (m_1) -0.37312 (m_0 L_0) -0.0666073 (m_0 m_1 C_0 C_1) -0.202906 (m_0 m_1) +0.0837653 (m_1 C_1) +0.252647 (m_0) -0.0347789 (m_0 C_0) +0.00338076 (m_1 L_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 0)

`predicted normalized change = +1.54418 (m_0) +0.394045 (m_3 L_3) -0.358045 (m_0 m_2 L_0 L_2) +0.0681496 (m_2 m_3 C_2 C_3) +0.0800187 (m_2) +0.208716 (m_2 m_3 L_2 L_3) -0.115744 (m_0 m_2 C_0 C_2) +0.0510622 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 4091)

`predicted normalized change = -0.75041 (m_2 L_2) -0.716709 (m_0) -0.34731 (m_3) -0.136787 (m_1) +0.539226 (m_0 m_2) +0.0979512 (m_0 m_1 C_0 C_1) +0.286389 (m_2 m_3) -0.0669214 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.114226 (m_2) +0.0934315 (m_0) -0.0981197 (m_0 m_1 L_0 L_1) -0.0527572 (m_3 L_3) -0.113005 (m_0 m_2) -0.00068203 (m_0 m_3) -0.064478 (m_1) +0.0297234 (m_1 m_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.