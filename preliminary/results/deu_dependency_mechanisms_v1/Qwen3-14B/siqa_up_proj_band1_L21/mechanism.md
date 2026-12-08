# Local dependency mechanism

Motif: `siqa_up_proj_band1_L21`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (20, 'down_proj', 0) | 24.1828 | 24.4922 |
| 1 | (20, 'down_proj', 10) | 2.42512 | 2.68016 |
| 2 | (20, 'up_proj', 15) | 7.14544 | 5.81792 |
| 3 | (20, 'up_proj', 30) | 4.84966 | 4.49875 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (21, 'up_proj', 0)

`predicted normalized change = +0.93818 (m_0 L_0) +0.122469 (m_1 L_1) -0.0823416 (m_2 L_2) +0.253626 (m_0 C_0) +0.0281092 (m_0 m_2 C_0 C_2) -0.0177281 (m_0 m_1 C_0 C_1) -0.105432 (m_0) +0.0305596 (m_1 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (21, 'down_proj', 0)

`predicted normalized change = +1.22603 (m_0 L_0) +0.0320753 (m_2 L_2) -0.225973 (m_0 m_2 C_0 C_2) +0.545224 (m_0 C_0) +0.250164 (m_0) -0.369957 (m_0 m_2 L_0 L_2) +0.514835 (m_0 m_2) +0.0023472 (m_2 C_2)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (21, 'down_proj', 34)

`predicted normalized change = -1.03684 (m_0 C_0) -0.161711 (m_3 L_3) +0.304285 (m_0 m_3 L_0 L_3) -0.0472964 (m_2 m_3 C_2 C_3) +0.298385 (m_0 m_3) -0.258304 (m_0 m_2 C_0 C_2) +0.340957 (m_0 m_2 L_0 L_2) -0.0186413 (m_2 L_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0190342 (m_0 C_0) -0.0116279 (m_1) +0.0120262 (m_2 C_2) -0.0117082 (m_3) +0.0248689 (m_0 m_2 L_0 L_2) -0.0211496 (m_0 m_3 C_0 C_3) +0.00141801 (m_2 L_2) +0.00201393 (m_0 m_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.