# Multidimensional DEU analysis

[New: semantic group-versus-single comparison, controls and paired-interval figures](semantic_comparison/report.md).

Primary source: [Engels et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/d3221cdb27e49d9c1cd35ad254feccfe-Paper-Conference.pdf), Definitions 2–3 and Appendix B.2.

## What is being tested

A feature is irreducible if no orthogonal rotation and translation decomposes its distribution into independent blocks or a disjoint lower-dimensional mixture. This is a geometric definition, not an automatic semantic-interpretability certificate. Semantic meaning requires identifiable variables, readable examples, and appropriate causal interventions.

For each of the eight existing adaptive task graphs, analyze each layer and Up/Down projection separately. The signed DEU coefficient is z_i = sigma_i v_i^T h at the final prompt token. Since the left singular vectors u_i are orthonormal, PCA of these coefficients is isometric to PCA of the selected module-output reconstruction sum_i u_i z_i. Do not concatenate distinct layers into a single feature. No SAE is trained: these are DEU-selected candidate subspaces, an adaptation of the paper.

$$S(f)=\min_{R,k} I((Rf)_{1:k};(Rf)_{k+1:d}),\qquad M_\epsilon(f)=\max_{\|v\|=1,c}\Pr\left[|v^Tf+c|<\epsilon\sqrt{\mathbb E[(v^Tf+c)^2]}\right].$$

## Protocol and numerical limits

- Reuse the preceding experiment's 32 calibration and 32 held-out evaluation examples per dataset, disjoint from graph discovery. All eight datasets are pooled for geometry: 256 calibration and 256 evaluation prompts. Thus each task graph is tested on an explicitly task-mixed input distribution, not only its own dataset. This distribution can itself create mixtures.
- Fit PCA and isotropic normalization on calibration only. Evaluate PC1–2 and PC2–3 where rank permits, retaining explained variance and every per-case coordinate. These planes cannot certify the irreducibility of the full group.
- S uses the paper's 1,000-angle search, 40×40 histogram, clipping to [-3,3], and natural-log MI in nats. Held-out MI uses the calibration-selected angle. Histogram bias is substantial at 256 samples; a same-size covariance-matched Gaussian reference is diagnostic, not a significance test.
- M uses epsilon 0.05, 0.1 and 0.2, searching 128 directions and 65 empirical-quantile translations. This finite search is an approximation/lower bound, replacing the paper's 10,000-step softened gradient optimization. Held-out M freezes the calibration direction and translation; its RMS denominator is evaluated on the held-out distribution.
- Rank candidates by calibration S × (1−M_0.1), following the paper's exploratory cluster ranking. Select one local plane per task per module; no threshold declares a feature interpretable.
- On held-out same-dataset pairs with different correct option labels, transplant donor coefficients at the final token. Measure the change in donor-answer minus recipient-answer logit. Compare the joint PCA plane, each PCA axis, every original DEU, the full local group, an equal-dimension random plane and an identity self-patch. Pairs are reused and dependent; reported standard errors are descriptive, not hypothesis tests.
- Donor-label transfer probes answer-related causal influence, and may reflect option-label coding. It does not prove a human concept was transferred. activation_examples.json retains real prompts and coordinates for semantic inspection. Calendar-circle discovery, semantic ground-truth intervention, and NaNA interpretable-percentage claims are outside this run; no such conclusion is inferred.
- PCA axes and original DEUs differ. Stronger joint effects alone do not prove nonlinear synergy or that members are individually uninterpretable. Graph nonmembers are not automatically safe to prune.
- The requested “13B” model uses the existing Qwen3-14B checkpoint, as in the preceding experiment.

## Run status and results

### Qwen3-4B

Status: `{'state': 'complete'}`

Analyzed 1152 local PCA planes. Raw geometry: [CSV](Qwen3-4B/local_geometry.csv). Candidate evidence: [examples](Qwen3-4B/activation_examples.json).

| Candidate | Joint shift | PC1 shift | PC2 shift | Random shift |
|---|---:|---:|---:|---:|
| arcc_L2_up_proj_PC23 | 0.0046 | -0.0021 | -0.0031 | 0.0019 |
| arcc_L8_down_proj_PC23 | 0.0098 | 0.0113 | 0.0047 | 0.0045 |
| arce_L4_up_proj_PC23 | -0.0117 | 0.0033 | -0.0000 | -0.0024 |
| arce_L29_down_proj_PC23 | 0.0004 | -0.0004 | -0.0028 | -0.0052 |
| boolq_L28_up_proj_PC23 | 0.0185 | 0.0219 | 0.0155 | 0.0124 |
| boolq_L4_down_proj_PC23 | -0.0089 | 0.0052 | -0.0100 | -0.0152 |
| obqa_L2_up_proj_PC23 | -0.0077 | 0.0031 | -0.0016 | 0.0001 |
| obqa_L28_down_proj_PC23 | -0.0002 | 0.0010 | -0.0087 | -0.0142 |
| piqa_L5_up_proj_PC23 | -0.0078 | -0.0178 | -0.0127 | -0.0222 |
| piqa_L28_down_proj_PC23 | -0.0034 | -0.0034 | 0.0002 | -0.0012 |
| siqa_L4_up_proj_PC23 | -0.0046 | -0.0051 | -0.0100 | 0.0103 |
| siqa_L34_down_proj_PC23 | -0.0039 | -0.0057 | -0.0022 | 0.0069 |
| winogrande_L3_up_proj_PC23 | 0.0271 | 0.0105 | 0.0149 | 0.0070 |
| winogrande_L2_down_proj_PC23 | 0.0187 | 0.0333 | 0.0280 | 0.0201 |
| hellaswag_L28_up_proj_PC23 | -0.0032 | -0.0020 | -0.0044 | -0.0012 |
| hellaswag_L8_down_proj_PC23 | -0.0037 | -0.0012 | -0.0139 | -0.0039 |

![Geometry and causal results](Qwen3-4B/geometry_and_causality.png)

### Qwen3-8B

Status: `{'state': 'complete'}`

Analyzed 1151 local PCA planes. Raw geometry: [CSV](Qwen3-8B/local_geometry.csv). Candidate evidence: [examples](Qwen3-8B/activation_examples.json).

| Candidate | Joint shift | PC1 shift | PC2 shift | Random shift |
|---|---:|---:|---:|---:|
| arcc_L32_up_proj_PC23 | -0.0011 | -0.0111 | -0.0120 | -0.0266 |
| arcc_L19_down_proj_PC23 | -0.0261 | -0.0233 | -0.0292 | -0.0226 |
| arce_L8_up_proj_PC23 | -0.0151 | -0.0007 | 0.0014 | -0.0051 |
| arce_L29_down_proj_PC23 | 0.0042 | 0.0140 | 0.0042 | 0.0154 |
| boolq_L33_up_proj_PC23 | 0.0825 | -0.0146 | 0.0669 | 0.0371 |
| boolq_L17_down_proj_PC23 | 0.0127 | 0.0142 | -0.0015 | -0.0210 |
| obqa_L21_up_proj_PC23 | 0.0202 | 0.0065 | -0.0051 | 0.0020 |
| obqa_L14_down_proj_PC23 | -0.0141 | 0.0083 | 0.0062 | 0.0032 |
| piqa_L26_up_proj_PC23 | 0.0127 | 0.0000 | 0.0029 | -0.0078 |
| piqa_L19_down_proj_PC23 | -0.0166 | 0.0195 | -0.0156 | -0.0156 |
| siqa_L27_up_proj_PC23 | 0.0019 | 0.0028 | -0.0104 | -0.0066 |
| siqa_L34_down_proj_PC23 | 0.0051 | 0.0042 | 0.0123 | 0.0395 |
| winogrande_L15_up_proj_PC23 | -0.0049 | 0.0049 | 0.0181 | -0.0005 |
| winogrande_L2_down_proj_PC23 | 0.0044 | 0.0107 | 0.0073 | 0.0059 |
| hellaswag_L20_up_proj_PC23 | 0.0219 | 0.0110 | 0.0090 | 0.0024 |
| hellaswag_L12_down_proj_PC23 | -0.0136 | -0.0036 | -0.0171 | -0.0195 |

![Geometry and causal results](Qwen3-8B/geometry_and_causality.png)

### Qwen3-14B

Status: `{'state': 'complete'}`

Analyzed 1280 local PCA planes. Raw geometry: [CSV](Qwen3-14B/local_geometry.csv). Candidate evidence: [examples](Qwen3-14B/activation_examples.json).

| Candidate | Joint shift | PC1 shift | PC2 shift | Random shift |
|---|---:|---:|---:|---:|
| arcc_L28_up_proj_PC23 | -0.0058 | 0.0077 | -0.0116 | -0.0056 |
| arcc_L26_down_proj_PC23 | 0.0060 | 0.0016 | -0.0210 | 0.0051 |
| arce_L36_up_proj_PC23 | 0.0049 | -0.0017 | -0.0042 | -0.0006 |
| arce_L26_down_proj_PC23 | -0.0077 | 0.0102 | 0.0052 | 0.0167 |
| boolq_L0_up_proj_PC23 | 0.0018 | 0.0028 | 0.0031 | 0.0077 |
| boolq_L31_down_proj_PC23 | 0.0062 | -0.0143 | 0.0232 | -0.0022 |
| obqa_L3_up_proj_PC23 | 0.0016 | -0.0010 | -0.0030 | -0.0081 |
| obqa_L17_down_proj_PC23 | 0.0044 | 0.0001 | -0.0059 | -0.0031 |
| piqa_L1_up_proj_PC23 | 0.0067 | -0.0056 | -0.0177 | 0.0022 |
| piqa_L22_down_proj_PC23 | -0.0022 | -0.0173 | 0.0010 | 0.0135 |
| siqa_L37_up_proj_PC12 | -0.0045 | 0.0041 | 0.0020 | -0.0113 |
| siqa_L27_down_proj_PC23 | 0.0015 | 0.0038 | 0.0092 | 0.0229 |
| winogrande_L37_up_proj_PC23 | -0.0056 | 0.0073 | 0.0066 | 0.0129 |
| winogrande_L3_down_proj_PC23 | 0.0085 | 0.0122 | 0.0127 | 0.0242 |
| hellaswag_L32_up_proj_PC23 | -0.0041 | -0.0013 | -0.0024 | -0.0000 |
| hellaswag_L0_down_proj_PC23 | 0.0096 | 0.0030 | 0.0083 | 0.0111 |

![Geometry and causal results](Qwen3-14B/geometry_and_causality.png)

## Conclusion policy

Results support candidate geometric dependence and answer-related causal influence only. A human-interpretable multidimensional feature requires independent semantic validation. No irreducibility certification, safe-pruning conclusion, or interpretability percentage is produced from these diagnostics alone.
