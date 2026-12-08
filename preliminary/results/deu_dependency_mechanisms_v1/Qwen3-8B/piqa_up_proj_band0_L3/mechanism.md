# Local dependency mechanism

Motif: `piqa_up_proj_band0_L3`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (2, 'up_proj', 4) | 28.8769 | 25.3533 |
| 1 | (2, 'down_proj', 2) | 1.30912 | 1.72585 |
| 2 | (2, 'up_proj', 0) | 874.464 | 763.913 |
| 3 | (2, 'up_proj', 5) | 22.7445 | 7.42788 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (3, 'up_proj', 4)

`predicted normalized change = +0.622883 (m_2) -0.368046 (m_0 C_0) +0.439544 (m_1 C_1) -0.679624 (m_1 m_2 L_1 L_2) -0.30036 (m_0 m_1 C_0 C_1) +0.222896 (m_0 m_2 L_0 L_2) +0.214553 (m_1 L_1) -0.244653 (m_0 L_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (3, 'down_proj', 19)

`predicted normalized change = +1.92758 (m_3 L_3) -1.13464 (m_0 L_0) +0.506423 (m_2 C_2) +0.456065 (m_1 C_1) -0.48585 (m_2 m_3) +0.681121 (m_0 m_2) -1.16601 (m_1 m_2 L_1 L_2) +0.557665 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (3, 'down_proj', 2)

`predicted normalized change = +2.10746 (m_2) -0.693639 (m_3 L_3) +0.737566 (m_2 m_3 C_2 C_3) +0.0161018 (m_3) -0.589444 (m_3 C_3) -0.451489 (m_2 m_3 L_2 L_3) -0.505945 (m_2 m_3) +1.98268 (m_2 L_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0339723 (m_2 C_2) -0.0325439 (m_0) -0.025809 (m_3) +0.0537312 (m_1 m_2) +0.00610462 (m_0 m_2 C_0 C_2) +0.0303284 (m_1 m_2 L_1 L_2) +0.0148351 (m_1 C_1) +0.019578 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.