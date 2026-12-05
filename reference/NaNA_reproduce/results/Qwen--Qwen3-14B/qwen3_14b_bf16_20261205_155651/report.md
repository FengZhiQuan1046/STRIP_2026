# NaNA reproduction with Qwen3-14B

Run status is **complete**.

## Configuration

Model revision `40c069824f4251a91eefaf281ebe4c544efd3e18`. BF16 model inference with FP32 down-projection SVD and FP32 component arithmetic.

Intervened zero-based layers 12–39. Seed 42. Completed cases 320 of 320.

## Method

For $W=U\operatorname{diag}(s)V^T$ and the actual SwiGLU down-input $z$, component $i$ contributes $c_i=s_i(v_i^Tz)(u_i^Tt)$. The target direction $t$ comes from Qwen's untied language-model head.

SCA selects the largest strictly positive contributions. Detector uses positive signed detector activations. Random samples the full singular basis with a fixed seed per layer. Neuron selects positive target-directed contributions of original SwiGLU intermediate coordinates.

Selection uses the unmodified forward pass. Interventions recompute activations throughout the model, modifying only the final prompt position. Reconstruction retains selected components. Ablation subtracts them. Scaling adds alpha times one component. No model weights are trained or saved after intervention.

## Dataset adaptation

The official target-variance and prefix-variance datasets each contain 100 examples. The 100 generalization prefixes come from the official GPT2-Medium file, with targets recomputed as Qwen3-14B's unmodified top-1 prediction. The 20 anchor prompts follow Appendix H. Raw completion prompts are used without a chat template.

Fixed textual targets use the first standalone token, following the official implementation. Every case records all target token IDs and a multi-token flag. Generalization uses the exact Qwen prediction ID. Results therefore measure next-token prediction, including tokenizer differences.

## Aggregated measurements

| Dataset | Method | Intervention | k | n | Target probability | Target rank | Top-1 accuracy |
|---|---|---|---:|---:|---:|---:|---:|
| anchors | original | original | 0 | 20 | 0.28619 | 25.65 | 0.400 |
| anchors | sca | reconstruct | 1 | 20 | 0.04302 | 1588.45 | 0.050 |
| anchors | sca | ablate | 1 | 20 | 0.12015 | 38.55 | 0.100 |
| anchors | sca | reconstruct | 2 | 20 | 0.05203 | 1652.60 | 0.050 |
| anchors | sca | ablate | 2 | 20 | 0.06120 | 78.50 | 0.050 |
| anchors | sca | reconstruct | 5 | 20 | 0.00218 | 1156.70 | 0.000 |
| anchors | sca | ablate | 5 | 20 | 0.04476 | 307.40 | 0.050 |
| anchors | sca | reconstruct | 10 | 20 | 0.01634 | 1156.80 | 0.000 |
| anchors | sca | ablate | 10 | 20 | 0.04499 | 676.55 | 0.050 |
| anchors | sca | reconstruct | 20 | 20 | 0.11179 | 2518.25 | 0.400 |
| anchors | sca | ablate | 20 | 20 | 0.02585 | 3196.95 | 0.050 |
| anchors | sca | reconstruct | 50 | 20 | 0.23643 | 167.35 | 0.300 |
| anchors | sca | ablate | 50 | 20 | 0.00130 | 23393.30 | 0.000 |
| anchors | sca | reconstruct | 100 | 20 | 0.58188 | 18.70 | 0.700 |
| anchors | sca | ablate | 100 | 20 | 0.00003 | 82609.00 | 0.000 |
| anchors | detector | reconstruct | 1 | 20 | 0.00804 | 1624.25 | 0.050 |
| anchors | detector | ablate | 1 | 20 | 0.25244 | 27.20 | 0.350 |
| anchors | detector | reconstruct | 2 | 20 | 0.00444 | 1032.15 | 0.100 |
| anchors | detector | ablate | 2 | 20 | 0.21856 | 25.25 | 0.200 |
| anchors | detector | reconstruct | 5 | 20 | 0.01078 | 950.00 | 0.050 |
| anchors | detector | ablate | 5 | 20 | 0.20576 | 27.10 | 0.200 |
| anchors | detector | reconstruct | 10 | 20 | 0.00831 | 2213.30 | 0.050 |
| anchors | detector | ablate | 10 | 20 | 0.20138 | 24.15 | 0.250 |
| anchors | detector | reconstruct | 20 | 20 | 0.01692 | 2154.70 | 0.050 |
| anchors | detector | ablate | 20 | 20 | 0.20762 | 19.90 | 0.250 |
| anchors | detector | reconstruct | 50 | 20 | 0.02854 | 5121.80 | 0.050 |
| anchors | detector | ablate | 50 | 20 | 0.23027 | 27.50 | 0.300 |
| anchors | detector | reconstruct | 100 | 20 | 0.03605 | 3110.45 | 0.050 |
| anchors | detector | ablate | 100 | 20 | 0.21685 | 26.00 | 0.400 |
| anchors | random | reconstruct | 1 | 20 | 0.01439 | 7300.55 | 0.050 |
| anchors | random | ablate | 1 | 20 | 0.28797 | 24.85 | 0.400 |
| anchors | random | reconstruct | 2 | 20 | 0.01263 | 7617.65 | 0.050 |
| anchors | random | ablate | 2 | 20 | 0.28634 | 22.25 | 0.400 |
| anchors | random | reconstruct | 5 | 20 | 0.00872 | 7201.70 | 0.000 |
| anchors | random | ablate | 5 | 20 | 0.28657 | 23.00 | 0.400 |
| anchors | random | reconstruct | 10 | 20 | 0.01596 | 13959.05 | 0.050 |
| anchors | random | ablate | 10 | 20 | 0.28619 | 28.30 | 0.400 |
| anchors | random | reconstruct | 20 | 20 | 0.00968 | 15096.30 | 0.000 |
| anchors | random | ablate | 20 | 20 | 0.28546 | 29.30 | 0.400 |
| anchors | random | reconstruct | 50 | 20 | 0.03083 | 9959.40 | 0.050 |
| anchors | random | ablate | 50 | 20 | 0.28665 | 25.20 | 0.450 |
| anchors | random | reconstruct | 100 | 20 | 0.01474 | 4152.70 | 0.000 |
| anchors | random | ablate | 100 | 20 | 0.28897 | 33.25 | 0.450 |
| anchors | neuron | reconstruct | 1 | 20 | 0.12576 | 15181.05 | 0.150 |
| anchors | neuron | ablate | 1 | 20 | 0.17563 | 28.50 | 0.250 |
| anchors | neuron | reconstruct | 2 | 20 | 0.15270 | 8974.15 | 0.200 |
| anchors | neuron | ablate | 2 | 20 | 0.14008 | 50.95 | 0.200 |
| anchors | neuron | reconstruct | 5 | 20 | 0.21167 | 9135.70 | 0.250 |
| anchors | neuron | ablate | 5 | 20 | 0.09638 | 216.55 | 0.150 |
| anchors | neuron | reconstruct | 10 | 20 | 0.48876 | 7508.10 | 0.500 |
| anchors | neuron | ablate | 10 | 20 | 0.08271 | 436.55 | 0.150 |
| anchors | neuron | reconstruct | 20 | 20 | 0.66297 | 5004.95 | 0.750 |
| anchors | neuron | ablate | 20 | 20 | 0.05026 | 1302.45 | 0.100 |
| anchors | neuron | reconstruct | 50 | 20 | 0.84770 | 6490.35 | 0.900 |
| anchors | neuron | ablate | 50 | 20 | 0.00591 | 8517.45 | 0.000 |
| anchors | neuron | reconstruct | 100 | 20 | 0.85948 | 405.90 | 0.900 |
| anchors | neuron | ablate | 100 | 20 | 0.00105 | 28769.60 | 0.000 |
| generalization | original | original | 0 | 100 | 0.37583 | 1.00 | 1.000 |
| generalization | sca | reconstruct | 1 | 100 | 0.00026 | 2663.88 | 0.010 |
| generalization | sca | ablate | 1 | 100 | 0.18862 | 4.57 | 0.370 |
| generalization | sca | reconstruct | 2 | 100 | 0.00045 | 1726.82 | 0.020 |
| generalization | sca | ablate | 2 | 100 | 0.13756 | 8.32 | 0.280 |
| generalization | sca | reconstruct | 5 | 100 | 0.00612 | 1722.77 | 0.040 |
| generalization | sca | ablate | 5 | 100 | 0.05059 | 26.67 | 0.080 |
| generalization | sca | reconstruct | 10 | 100 | 0.02369 | 601.96 | 0.110 |
| generalization | sca | ablate | 10 | 100 | 0.01652 | 61.89 | 0.020 |
| generalization | sca | reconstruct | 20 | 100 | 0.07229 | 455.43 | 0.380 |
| generalization | sca | ablate | 20 | 100 | 0.00102 | 264.82 | 0.000 |
| generalization | sca | reconstruct | 50 | 100 | 0.34744 | 31.36 | 0.680 |
| generalization | sca | ablate | 50 | 100 | 0.00001 | 7956.26 | 0.000 |
| generalization | sca | reconstruct | 100 | 100 | 0.82972 | 1.61 | 0.960 |
| generalization | sca | ablate | 100 | 100 | 0.00000 | 87910.79 | 0.000 |
| generalization | detector | reconstruct | 1 | 100 | 0.00129 | 899.45 | 0.000 |
| generalization | detector | ablate | 1 | 100 | 0.33341 | 2.40 | 0.650 |
| generalization | detector | reconstruct | 2 | 100 | 0.00123 | 956.18 | 0.000 |
| generalization | detector | ablate | 2 | 100 | 0.31918 | 4.00 | 0.600 |
| generalization | detector | reconstruct | 5 | 100 | 0.00221 | 808.06 | 0.000 |
| generalization | detector | ablate | 5 | 100 | 0.31435 | 3.47 | 0.590 |
| generalization | detector | reconstruct | 10 | 100 | 0.00298 | 779.98 | 0.000 |
| generalization | detector | ablate | 10 | 100 | 0.31442 | 3.42 | 0.620 |
| generalization | detector | reconstruct | 20 | 100 | 0.00333 | 733.40 | 0.000 |
| generalization | detector | ablate | 20 | 100 | 0.31865 | 3.43 | 0.610 |
| generalization | detector | reconstruct | 50 | 100 | 0.00413 | 632.51 | 0.010 |
| generalization | detector | ablate | 50 | 100 | 0.29575 | 3.75 | 0.570 |
| generalization | detector | reconstruct | 100 | 100 | 0.00793 | 366.82 | 0.010 |
| generalization | detector | ablate | 100 | 100 | 0.28170 | 3.44 | 0.550 |
| generalization | random | reconstruct | 1 | 100 | 0.00057 | 2885.77 | 0.000 |
| generalization | random | ablate | 1 | 100 | 0.37545 | 1.00 | 0.990 |
| generalization | random | reconstruct | 2 | 100 | 0.00054 | 2985.33 | 0.000 |
| generalization | random | ablate | 2 | 100 | 0.37563 | 1.02 | 0.980 |
| generalization | random | reconstruct | 5 | 100 | 0.00054 | 2740.14 | 0.000 |
| generalization | random | ablate | 5 | 100 | 0.37679 | 1.02 | 0.980 |
| generalization | random | reconstruct | 10 | 100 | 0.00076 | 2878.32 | 0.000 |
| generalization | random | ablate | 10 | 100 | 0.37657 | 1.02 | 0.980 |
| generalization | random | reconstruct | 20 | 100 | 0.00070 | 3095.31 | 0.000 |
| generalization | random | ablate | 20 | 100 | 0.37729 | 1.04 | 0.960 |
| generalization | random | reconstruct | 50 | 100 | 0.00046 | 2602.90 | 0.000 |
| generalization | random | ablate | 50 | 100 | 0.38026 | 1.07 | 0.950 |
| generalization | random | reconstruct | 100 | 100 | 0.00046 | 2746.74 | 0.000 |
| generalization | random | ablate | 100 | 100 | 0.37117 | 1.12 | 0.910 |
| generalization | neuron | reconstruct | 1 | 100 | 0.03768 | 1326.94 | 0.080 |
| generalization | neuron | ablate | 1 | 100 | 0.08998 | 7.99 | 0.180 |
| generalization | neuron | reconstruct | 2 | 100 | 0.22038 | 953.95 | 0.300 |
| generalization | neuron | ablate | 2 | 100 | 0.03733 | 17.41 | 0.040 |
| generalization | neuron | reconstruct | 5 | 100 | 0.42457 | 22.85 | 0.530 |
| generalization | neuron | ablate | 5 | 100 | 0.00927 | 60.68 | 0.010 |
| generalization | neuron | reconstruct | 10 | 100 | 0.61313 | 3.35 | 0.650 |
| generalization | neuron | ablate | 10 | 100 | 0.00200 | 182.15 | 0.000 |
| generalization | neuron | reconstruct | 20 | 100 | 0.72197 | 24.18 | 0.740 |
| generalization | neuron | ablate | 20 | 100 | 0.00034 | 779.10 | 0.000 |
| generalization | neuron | reconstruct | 50 | 100 | 0.80156 | 3034.06 | 0.810 |
| generalization | neuron | ablate | 50 | 100 | 0.00003 | 7009.93 | 0.000 |
| generalization | neuron | reconstruct | 100 | 100 | 0.85171 | 1595.87 | 0.870 |
| generalization | neuron | ablate | 100 | 100 | 0.00000 | 38062.02 | 0.000 |
| prefix | original | original | 0 | 100 | 0.03960 | 8.15 | 0.120 |
| prefix | sca | reconstruct | 1 | 100 | 0.00002 | 13953.62 | 0.000 |
| prefix | sca | ablate | 1 | 100 | 0.01210 | 25.12 | 0.000 |
| prefix | sca | reconstruct | 2 | 100 | 0.00012 | 5159.10 | 0.000 |
| prefix | sca | ablate | 2 | 100 | 0.00517 | 38.87 | 0.000 |
| prefix | sca | reconstruct | 5 | 100 | 0.00073 | 54.35 | 0.000 |
| prefix | sca | ablate | 5 | 100 | 0.00110 | 94.24 | 0.000 |
| prefix | sca | reconstruct | 10 | 100 | 0.00373 | 20.08 | 0.140 |
| prefix | sca | ablate | 10 | 100 | 0.00025 | 255.62 | 0.000 |
| prefix | sca | reconstruct | 20 | 100 | 0.03001 | 277.17 | 0.500 |
| prefix | sca | ablate | 20 | 100 | 0.00001 | 1273.18 | 0.000 |
| prefix | sca | reconstruct | 50 | 100 | 0.37769 | 1165.02 | 0.590 |
| prefix | sca | ablate | 50 | 100 | 0.00000 | 26717.08 | 0.000 |
| prefix | sca | reconstruct | 100 | 100 | 0.80086 | 27.34 | 0.860 |
| prefix | sca | ablate | 100 | 100 | 0.00000 | 135769.59 | 0.000 |
| prefix | detector | reconstruct | 1 | 100 | 0.00003 | 8525.63 | 0.000 |
| prefix | detector | ablate | 1 | 100 | 0.01733 | 21.01 | 0.020 |
| prefix | detector | reconstruct | 2 | 100 | 0.00003 | 6411.35 | 0.000 |
| prefix | detector | ablate | 2 | 100 | 0.01383 | 28.23 | 0.010 |
| prefix | detector | reconstruct | 5 | 100 | 0.00003 | 8791.42 | 0.000 |
| prefix | detector | ablate | 5 | 100 | 0.01303 | 34.84 | 0.010 |
| prefix | detector | reconstruct | 10 | 100 | 0.00003 | 7673.06 | 0.000 |
| prefix | detector | ablate | 10 | 100 | 0.01227 | 36.64 | 0.010 |
| prefix | detector | reconstruct | 20 | 100 | 0.00003 | 6579.71 | 0.000 |
| prefix | detector | ablate | 20 | 100 | 0.01261 | 38.51 | 0.010 |
| prefix | detector | reconstruct | 50 | 100 | 0.00005 | 2838.28 | 0.000 |
| prefix | detector | ablate | 50 | 100 | 0.01400 | 44.12 | 0.010 |
| prefix | detector | reconstruct | 100 | 100 | 0.00008 | 1370.32 | 0.000 |
| prefix | detector | ablate | 100 | 100 | 0.01450 | 51.86 | 0.010 |
| prefix | random | reconstruct | 1 | 100 | 0.00001 | 41430.20 | 0.000 |
| prefix | random | ablate | 1 | 100 | 0.03982 | 8.17 | 0.120 |
| prefix | random | reconstruct | 2 | 100 | 0.00000 | 41220.92 | 0.000 |
| prefix | random | ablate | 2 | 100 | 0.03958 | 8.26 | 0.120 |
| prefix | random | reconstruct | 5 | 100 | 0.00000 | 40937.28 | 0.000 |
| prefix | random | ablate | 5 | 100 | 0.03947 | 8.26 | 0.120 |
| prefix | random | reconstruct | 10 | 100 | 0.00000 | 39581.36 | 0.000 |
| prefix | random | ablate | 10 | 100 | 0.03930 | 8.27 | 0.120 |
| prefix | random | reconstruct | 20 | 100 | 0.00000 | 37168.59 | 0.000 |
| prefix | random | ablate | 20 | 100 | 0.04005 | 8.16 | 0.120 |
| prefix | random | reconstruct | 50 | 100 | 0.00001 | 32490.94 | 0.000 |
| prefix | random | ablate | 50 | 100 | 0.04330 | 7.61 | 0.140 |
| prefix | random | reconstruct | 100 | 100 | 0.00000 | 29318.16 | 0.000 |
| prefix | random | ablate | 100 | 100 | 0.04803 | 6.72 | 0.140 |
| prefix | neuron | reconstruct | 1 | 100 | 0.00062 | 29170.19 | 0.000 |
| prefix | neuron | ablate | 1 | 100 | 0.00693 | 42.53 | 0.010 |
| prefix | neuron | reconstruct | 2 | 100 | 0.01286 | 19849.95 | 0.040 |
| prefix | neuron | ablate | 2 | 100 | 0.00285 | 86.19 | 0.000 |
| prefix | neuron | reconstruct | 5 | 100 | 0.07347 | 10010.01 | 0.120 |
| prefix | neuron | ablate | 5 | 100 | 0.00070 | 273.39 | 0.000 |
| prefix | neuron | reconstruct | 10 | 100 | 0.21301 | 3626.17 | 0.300 |
| prefix | neuron | ablate | 10 | 100 | 0.00017 | 900.56 | 0.000 |
| prefix | neuron | reconstruct | 20 | 100 | 0.46918 | 1811.11 | 0.580 |
| prefix | neuron | ablate | 20 | 100 | 0.00002 | 3380.70 | 0.000 |
| prefix | neuron | reconstruct | 50 | 100 | 0.62366 | 94.79 | 0.810 |
| prefix | neuron | ablate | 50 | 100 | 0.00000 | 23772.53 | 0.000 |
| prefix | neuron | reconstruct | 100 | 100 | 0.75110 | 30.31 | 0.920 |
| prefix | neuron | ablate | 100 | 100 | 0.00000 | 93120.15 | 0.000 |
| target | original | original | 0 | 100 | 0.00099 | 1042.81 | 0.000 |
| target | sca | reconstruct | 1 | 100 | 0.00003 | 26010.57 | 0.000 |
| target | sca | ablate | 1 | 100 | 0.00021 | 1792.50 | 0.000 |
| target | sca | reconstruct | 2 | 100 | 0.00003 | 21942.64 | 0.000 |
| target | sca | ablate | 2 | 100 | 0.00013 | 2395.37 | 0.000 |
| target | sca | reconstruct | 5 | 100 | 0.00009 | 16845.43 | 0.000 |
| target | sca | ablate | 5 | 100 | 0.00003 | 4265.57 | 0.000 |
| target | sca | reconstruct | 10 | 100 | 0.00029 | 14178.48 | 0.000 |
| target | sca | ablate | 10 | 100 | 0.00000 | 9533.70 | 0.000 |
| target | sca | reconstruct | 20 | 100 | 0.00269 | 6941.09 | 0.040 |
| target | sca | ablate | 20 | 100 | 0.00000 | 28914.24 | 0.000 |
| target | sca | reconstruct | 50 | 100 | 0.07181 | 2770.26 | 0.310 |
| target | sca | ablate | 50 | 100 | 0.00000 | 113415.67 | 0.000 |
| target | sca | reconstruct | 100 | 100 | 0.51397 | 9.92 | 0.780 |
| target | sca | ablate | 100 | 100 | 0.00000 | 150317.53 | 0.000 |
| target | detector | reconstruct | 1 | 100 | 0.00004 | 28865.66 | 0.000 |
| target | detector | ablate | 1 | 100 | 0.00060 | 1086.14 | 0.000 |
| target | detector | reconstruct | 2 | 100 | 0.00004 | 17721.79 | 0.000 |
| target | detector | ablate | 2 | 100 | 0.00060 | 1661.73 | 0.000 |
| target | detector | reconstruct | 5 | 100 | 0.00002 | 22374.79 | 0.000 |
| target | detector | ablate | 5 | 100 | 0.00087 | 1470.61 | 0.000 |
| target | detector | reconstruct | 10 | 100 | 0.00002 | 20569.72 | 0.000 |
| target | detector | ablate | 10 | 100 | 0.00045 | 1760.44 | 0.000 |
| target | detector | reconstruct | 20 | 100 | 0.00002 | 18663.93 | 0.000 |
| target | detector | ablate | 20 | 100 | 0.00024 | 2063.90 | 0.000 |
| target | detector | reconstruct | 50 | 100 | 0.00003 | 16099.13 | 0.000 |
| target | detector | ablate | 50 | 100 | 0.00039 | 3266.54 | 0.000 |
| target | detector | reconstruct | 100 | 100 | 0.00000 | 15089.22 | 0.000 |
| target | detector | ablate | 100 | 100 | 0.00040 | 2460.20 | 0.000 |
| target | random | reconstruct | 1 | 100 | 0.00000 | 61868.51 | 0.000 |
| target | random | ablate | 1 | 100 | 0.00099 | 1039.25 | 0.000 |
| target | random | reconstruct | 2 | 100 | 0.00000 | 62475.37 | 0.000 |
| target | random | ablate | 2 | 100 | 0.00101 | 1039.59 | 0.000 |
| target | random | reconstruct | 5 | 100 | 0.00000 | 60592.84 | 0.000 |
| target | random | ablate | 5 | 100 | 0.00099 | 1038.79 | 0.000 |
| target | random | reconstruct | 10 | 100 | 0.00000 | 62139.69 | 0.000 |
| target | random | ablate | 10 | 100 | 0.00096 | 1046.49 | 0.000 |
| target | random | reconstruct | 20 | 100 | 0.00000 | 65207.84 | 0.000 |
| target | random | ablate | 20 | 100 | 0.00099 | 1016.32 | 0.000 |
| target | random | reconstruct | 50 | 100 | 0.00000 | 51395.87 | 0.000 |
| target | random | ablate | 50 | 100 | 0.00099 | 1002.26 | 0.000 |
| target | random | reconstruct | 100 | 100 | 0.00001 | 62364.65 | 0.000 |
| target | random | ablate | 100 | 100 | 0.00116 | 1032.43 | 0.000 |
| target | neuron | reconstruct | 1 | 100 | 0.00001 | 48870.49 | 0.000 |
| target | neuron | ablate | 1 | 100 | 0.00018 | 1946.99 | 0.000 |
| target | neuron | reconstruct | 2 | 100 | 0.00001 | 43676.38 | 0.000 |
| target | neuron | ablate | 2 | 100 | 0.00010 | 2830.12 | 0.000 |
| target | neuron | reconstruct | 5 | 100 | 0.00011 | 26340.47 | 0.000 |
| target | neuron | ablate | 5 | 100 | 0.00002 | 6352.17 | 0.000 |
| target | neuron | reconstruct | 10 | 100 | 0.00995 | 15065.25 | 0.040 |
| target | neuron | ablate | 10 | 100 | 0.00000 | 14634.74 | 0.000 |
| target | neuron | reconstruct | 20 | 100 | 0.09381 | 5315.66 | 0.170 |
| target | neuron | ablate | 20 | 100 | 0.00000 | 38702.68 | 0.000 |
| target | neuron | reconstruct | 50 | 100 | 0.49379 | 192.92 | 0.620 |
| target | neuron | ablate | 50 | 100 | 0.00000 | 110010.06 | 0.000 |
| target | neuron | reconstruct | 100 | 100 | 0.74021 | 34.80 | 0.890 |
| target | neuron | ablate | 100 | 100 | 0.00000 | 145937.39 | 0.000 |

## Outputs

`cases/` contains full top-15 prediction distributions, selected IDs, signed contributions, target tokenization and intervention metrics. `metrics.csv` contains individual observations. `summary.csv` contains dataset means and probability standard errors. `svd_timing.csv` reports factor preparation, cache loading and reconstruction checks. `effector_tokens.json` exports both signs for the first 12 singular directions in every layer. `figures/` contains pathway curves, spectra and activation-frequency heatmaps.

Intervention times include SVD projection hooks and clean model computation. They characterize this interpretability implementation. SVD timings include CPU factor serialization on a cache miss and disk loading on a cache hit. Recorded GPU peaks include resident factors.

## Scope and interpretation

This adapts the published GPT-2-family experiments to the user-requested Qwen3-14B architecture. Qwen numerical outcomes must be measured independently. The GPT-2 SAE and TransCoder checkpoints have incompatible architectures, so those pretrained baselines are excluded. External semantic judging is left as exported token lists for inspection. Down-projection effector interpretation is implemented. Up-projection detector semantic labeling requires a separate treatment of Qwen's multiplicative gate and is outside these down-projection pathway measurements.

The local linear decomposition is exact up to floating-point error. Final-logit effects also depend on downstream RMSNorm, attention and nonlinear MLPs and are measured by actual intervened forward passes. Positive-only reconstruction is an experimental hypothesis and can fail to recover the original behavior. Empirical fidelity determines the outcome.

The default layer start maps GPT2-Medium's layer 7 of 24 proportionally to the Qwen depth. The k grid and single random seed are explicit adaptation settings. Dataset frequency counts and probability errors describe variation across cases. They do not measure variability across random seeds.

## Sources

[Official paper](https://proceedings.mlr.press/v306/xue26a.html)

[Official NaNA code](https://github.com/minxue29031/NaNA)
