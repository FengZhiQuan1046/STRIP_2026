# Local dependency mechanism

Motif: `arce_down_proj_band1_L15`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (14, 'down_proj', 0) | 5.62723 | 5.92214 |
| 1 | (14, 'up_proj', 18) | 6.87788 | 2.03968 |
| 2 | (14, 'up_proj', 2) | 9.05305 | 1.37482 |
| 3 | (14, 'up_proj', 6) | 6.08855 | 1.28726 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (15, 'down_proj', 14)

`predicted normalized change = -0.614987 (m_0 L_0) +0.244466 (m_1 L_1) -0.221148 (m_3 L_3) -0.153359 (m_2 L_2) +0.037871 (m_0 m_1 C_0 C_1) -0.0639628 (m_0 m_3 C_0 C_3) +0.00691346 (m_0 m_3) +0.00251086 (m_0 m_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (15, 'down_proj', 382)

`predicted normalized change = -0.393185 (m_0) +0.12276 (m_3 L_3) -0.0203169 (m_1 m_2) -0.0708304 (m_1 L_1) -0.0290167 (m_2 C_2) -0.0718595 (m_0 m_3 C_0 C_3) -0.0485417 (m_2) -0.0776399 (m_0 m_3 L_0 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (15, 'down_proj', 53)

`predicted normalized change = +0.645323 (m_0 L_0) +0.129431 (m_2 L_2) -0.0964745 (m_3) -0.111516 (m_1) -0.0374964 (m_0 m_2 C_0 C_2) -0.0603062 (m_0 m_1 L_0 L_1) +0.0301189 (m_1 C_1) +0.0275899 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.00546584 (m_1 C_1) +0.0078616 (m_3 L_3) +0.00738848 (m_0 C_0) +0.00561977 (m_2) -0.00783684 (m_1 m_3 C_1 C_3) -0.00546862 (m_2 m_3 C_2 C_3) +0.00721584 (m_1 m_2 C_1 C_2) -0.00924732 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.