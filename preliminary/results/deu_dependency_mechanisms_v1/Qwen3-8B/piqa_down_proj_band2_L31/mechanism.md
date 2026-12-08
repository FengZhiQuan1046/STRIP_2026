# Local dependency mechanism

Motif: `piqa_down_proj_band2_L31`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (30, 'down_proj', 0) | 31.9538 | 38.2785 |
| 1 | (30, 'up_proj', 0) | 49.9239 | 62.7797 |
| 2 | (30, 'up_proj', 1) | 27.3497 | 26.6195 |
| 3 | (30, 'up_proj', 3) | 14.6395 | 14.6124 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (31, 'down_proj', 12)

`predicted normalized change = +1.03582 (m_0 L_0) +0.242571 (m_1) +0.693916 (m_0 m_1) +0.377541 (m_0 m_2) -0.102069 (m_3 L_3) +0.0507793 (m_2) +0.459724 (m_0 C_0) +0.0477783 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (31, 'down_proj', 14)

`predicted normalized change = +0.440389 (m_0 L_0) -0.387928 (m_1) +0.245836 (m_0 m_2) -0.346804 (m_0 m_1 L_0 L_1) +0.0704042 (m_2 L_2) +0.280217 (m_1 m_2 L_1 L_2) +0.245083 (m_0 C_0) -0.252741 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (31, 'down_proj', 51)

`predicted normalized change = +0.0824515 (m_1 C_1) +0.253299 (m_0 L_0) +0.152611 (m_0 m_1) +0.0967995 (m_0 m_1 L_0 L_1) +0.0861554 (m_0) +0.0708453 (m_1) -0.00820481 (m_0 C_0) -0.00731271 (m_1 L_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0128041 (m_2 L_2) +0.00644635 (m_1 L_1) -0.0064249 (m_3 C_3) +0.00512725 (m_0 m_2 L_0 L_2) -0.00240358 (m_0 m_2 C_0 C_2) +0.00726809 (m_1 m_2) -0.00103585 (m_0 m_1) -0.00146222 (m_0 C_0)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.