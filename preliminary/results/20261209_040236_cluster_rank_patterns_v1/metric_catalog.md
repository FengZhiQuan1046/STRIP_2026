# Predefined metric catalog

All metrics are exploratory candidates; diagnostics and amplitude metrics are not cluster proportions.

| ID | Kind | Family | Meaning |
|---|---|---|---|
| raw_top1_l1 | share | concentration | raw: top-1 absolute coordinate share |
| raw_top2_l1 | share | concentration | raw: top-2 absolute coordinate share |
| raw_top4_l1 | share | concentration | raw: top-4 absolute coordinate share |
| raw_top8_l1 | share | concentration | raw: top-8 absolute coordinate share |
| raw_top16_l1 | share | concentration | raw: top-16 absolute coordinate share |
| raw_top32_l1 | share | concentration | raw: top-32 absolute coordinate share |
| raw_top64_l1 | share | concentration | raw: top-64 absolute coordinate share |
| raw_top128_l1 | share | concentration | raw: top-128 absolute coordinate share |
| raw_top1_l2 | share | concentration | raw: top-1 coefficient-square share (not physical energy) |
| raw_top4_l2 | share | concentration | raw: top-4 coefficient-square share (not physical energy) |
| raw_top16_l2 | share | concentration | raw: top-16 coefficient-square share (not physical energy) |
| raw_top64_l2 | share | concentration | raw: top-64 coefficient-square share (not physical energy) |
| raw_top1_l1_ge_0.005 | binary | concentration | raw: fraction with top-cluster L1 share >= 0.005 |
| raw_top1_l1_ge_0.01 | binary | concentration | raw: fraction with top-cluster L1 share >= 0.01 |
| raw_top1_l1_ge_0.05 | binary | concentration | raw: fraction with top-cluster L1 share >= 0.05 |
| raw_top1_l1_ge_0.5 | binary | concentration | raw: fraction with top-cluster L1 share >= 0.5 |
| raw_top1_l2_ge_0.1 | binary | concentration | raw: fraction with top-cluster coefficient-square share >= 0.1 |
| raw_top1_l2_ge_0.5 | binary | concentration | raw: fraction with top-cluster coefficient-square share >= 0.5 |
| raw_entropy_concentration | share | concentration | raw: one minus normalized absolute-coordinate entropy |
| raw_hhi | share | concentration | raw: sum of squared absolute-coordinate shares |
| raw_effective_sparsity | share | concentration | raw: one minus effective-cluster fraction |
| raw_gini | share | concentration | raw: Gini coefficient of absolute cluster coordinates |
| raw_top1_to_top2 | ratio | concentration | raw: largest/second-largest absolute coefficient |
| raw_coefficient_norm | amplitude | diagnostic | raw: expansion-vector norm |
| raw_input_present_mass | share | input_frequency | raw: coordinate share in input_present clusters |
| raw_rare_document_mass | share | input_frequency | raw: coordinate share in rare_document clusters |
| raw_common_document_mass | share | input_frequency | raw: coordinate share in common_document clusters |
| raw_rare_other_task_mass | share | input_frequency | raw: coordinate share in rare_other_task clusters |
| raw_common_other_task_mass | share | input_frequency | raw: coordinate share in common_other_task clusters |
| raw_input_tfidf_top1_mass | share | input_frequency | raw: mass in top 1 fixed-input TF-IDF clusters |
| raw_input_tfidf_top3_mass | share | input_frequency | raw: mass in top 3 fixed-input TF-IDF clusters |
| raw_input_tfidf_top5_mass | share | input_frequency | raw: mass in top 5 fixed-input TF-IDF clusters |
| raw_input_tfidf_weighted_mass | share | input_frequency | raw: TF-IDF-weighted coordinate share, weights scaled to [0,1] |
| raw_large_cluster_mass | share | structural | raw: size-weighted coordinate share |
| raw_pos_purity_mass | share | structural | raw: grammatical-category-purity weighted coordinate share |
| stable_top1_l1 | share | concentration | stable: top-1 absolute coordinate share |
| stable_top2_l1 | share | concentration | stable: top-2 absolute coordinate share |
| stable_top4_l1 | share | concentration | stable: top-4 absolute coordinate share |
| stable_top8_l1 | share | concentration | stable: top-8 absolute coordinate share |
| stable_top16_l1 | share | concentration | stable: top-16 absolute coordinate share |
| stable_top32_l1 | share | concentration | stable: top-32 absolute coordinate share |
| stable_top64_l1 | share | concentration | stable: top-64 absolute coordinate share |
| stable_top128_l1 | share | concentration | stable: top-128 absolute coordinate share |
| stable_top1_l2 | share | concentration | stable: top-1 coefficient-square share (not physical energy) |
| stable_top4_l2 | share | concentration | stable: top-4 coefficient-square share (not physical energy) |
| stable_top16_l2 | share | concentration | stable: top-16 coefficient-square share (not physical energy) |
| stable_top64_l2 | share | concentration | stable: top-64 coefficient-square share (not physical energy) |
| stable_top1_l1_ge_0.005 | binary | concentration | stable: fraction with top-cluster L1 share >= 0.005 |
| stable_top1_l1_ge_0.01 | binary | concentration | stable: fraction with top-cluster L1 share >= 0.01 |
| stable_top1_l1_ge_0.05 | binary | concentration | stable: fraction with top-cluster L1 share >= 0.05 |
| stable_top1_l1_ge_0.5 | binary | concentration | stable: fraction with top-cluster L1 share >= 0.5 |
| stable_top1_l2_ge_0.1 | binary | concentration | stable: fraction with top-cluster coefficient-square share >= 0.1 |
| stable_top1_l2_ge_0.5 | binary | concentration | stable: fraction with top-cluster coefficient-square share >= 0.5 |
| stable_entropy_concentration | share | concentration | stable: one minus normalized absolute-coordinate entropy |
| stable_hhi | share | concentration | stable: sum of squared absolute-coordinate shares |
| stable_effective_sparsity | share | concentration | stable: one minus effective-cluster fraction |
| stable_gini | share | concentration | stable: Gini coefficient of absolute cluster coordinates |
| stable_top1_to_top2 | ratio | concentration | stable: largest/second-largest absolute coefficient |
| stable_coefficient_norm | amplitude | diagnostic | stable: expansion-vector norm |
| stable_input_present_mass | share | input_frequency | stable: coordinate share in input_present clusters |
| stable_rare_document_mass | share | input_frequency | stable: coordinate share in rare_document clusters |
| stable_common_document_mass | share | input_frequency | stable: coordinate share in common_document clusters |
| stable_rare_other_task_mass | share | input_frequency | stable: coordinate share in rare_other_task clusters |
| stable_common_other_task_mass | share | input_frequency | stable: coordinate share in common_other_task clusters |
| stable_input_tfidf_top1_mass | share | input_frequency | stable: mass in top 1 fixed-input TF-IDF clusters |
| stable_input_tfidf_top3_mass | share | input_frequency | stable: mass in top 3 fixed-input TF-IDF clusters |
| stable_input_tfidf_top5_mass | share | input_frequency | stable: mass in top 5 fixed-input TF-IDF clusters |
| stable_input_tfidf_weighted_mass | share | input_frequency | stable: TF-IDF-weighted coordinate share, weights scaled to [0,1] |
| stable_large_cluster_mass | share | structural | stable: size-weighted coordinate share |
| stable_pos_purity_mass | share | structural | stable: grammatical-category-purity weighted coordinate share |
| stable_reconstruction_fidelity | share | diagnostic | One minus stable-inverse reconstruction error |
| projection_top1_l1 | share | concentration | projection: top-1 absolute coordinate share |
| projection_top2_l1 | share | concentration | projection: top-2 absolute coordinate share |
| projection_top4_l1 | share | concentration | projection: top-4 absolute coordinate share |
| projection_top8_l1 | share | concentration | projection: top-8 absolute coordinate share |
| projection_top16_l1 | share | concentration | projection: top-16 absolute coordinate share |
| projection_top32_l1 | share | concentration | projection: top-32 absolute coordinate share |
| projection_top64_l1 | share | concentration | projection: top-64 absolute coordinate share |
| projection_top128_l1 | share | concentration | projection: top-128 absolute coordinate share |
| projection_top1_l2 | share | concentration | projection: top-1 coefficient-square share (not physical energy) |
| projection_top4_l2 | share | concentration | projection: top-4 coefficient-square share (not physical energy) |
| projection_top16_l2 | share | concentration | projection: top-16 coefficient-square share (not physical energy) |
| projection_top64_l2 | share | concentration | projection: top-64 coefficient-square share (not physical energy) |
| projection_top1_l1_ge_0.005 | binary | concentration | projection: fraction with top-cluster L1 share >= 0.005 |
| projection_top1_l1_ge_0.01 | binary | concentration | projection: fraction with top-cluster L1 share >= 0.01 |
| projection_top1_l1_ge_0.05 | binary | concentration | projection: fraction with top-cluster L1 share >= 0.05 |
| projection_top1_l1_ge_0.5 | binary | concentration | projection: fraction with top-cluster L1 share >= 0.5 |
| projection_top1_l2_ge_0.1 | binary | concentration | projection: fraction with top-cluster coefficient-square share >= 0.1 |
| projection_top1_l2_ge_0.5 | binary | concentration | projection: fraction with top-cluster coefficient-square share >= 0.5 |
| projection_entropy_concentration | share | concentration | projection: one minus normalized absolute-coordinate entropy |
| projection_hhi | share | concentration | projection: sum of squared absolute-coordinate shares |
| projection_effective_sparsity | share | concentration | projection: one minus effective-cluster fraction |
| projection_gini | share | concentration | projection: Gini coefficient of absolute cluster coordinates |
| projection_top1_to_top2 | ratio | concentration | projection: largest/second-largest absolute coefficient |
| projection_coefficient_norm | amplitude | diagnostic | projection: expansion-vector norm |
| projection_input_present_mass | share | input_frequency | projection: coordinate share in input_present clusters |
| projection_rare_document_mass | share | input_frequency | projection: coordinate share in rare_document clusters |
| projection_common_document_mass | share | input_frequency | projection: coordinate share in common_document clusters |
| projection_rare_other_task_mass | share | input_frequency | projection: coordinate share in rare_other_task clusters |
| projection_common_other_task_mass | share | input_frequency | projection: coordinate share in common_other_task clusters |
| projection_input_tfidf_top1_mass | share | input_frequency | projection: mass in top 1 fixed-input TF-IDF clusters |
| projection_input_tfidf_top3_mass | share | input_frequency | projection: mass in top 3 fixed-input TF-IDF clusters |
| projection_input_tfidf_top5_mass | share | input_frequency | projection: mass in top 5 fixed-input TF-IDF clusters |
| projection_input_tfidf_weighted_mass | share | input_frequency | projection: TF-IDF-weighted coordinate share, weights scaled to [0,1] |
| projection_large_cluster_mass | share | structural | projection: size-weighted coordinate share |
| projection_pos_purity_mass | share | structural | projection: grammatical-category-purity weighted coordinate share |
| seed37_top1_l1 | share | concentration | seed37: top-1 absolute coordinate share |
| seed37_top2_l1 | share | concentration | seed37: top-2 absolute coordinate share |
| seed37_top4_l1 | share | concentration | seed37: top-4 absolute coordinate share |
| seed37_top8_l1 | share | concentration | seed37: top-8 absolute coordinate share |
| seed37_top16_l1 | share | concentration | seed37: top-16 absolute coordinate share |
| seed37_top32_l1 | share | concentration | seed37: top-32 absolute coordinate share |
| seed37_top64_l1 | share | concentration | seed37: top-64 absolute coordinate share |
| seed37_top128_l1 | share | concentration | seed37: top-128 absolute coordinate share |
| seed37_top1_l2 | share | concentration | seed37: top-1 coefficient-square share (not physical energy) |
| seed37_top4_l2 | share | concentration | seed37: top-4 coefficient-square share (not physical energy) |
| seed37_top16_l2 | share | concentration | seed37: top-16 coefficient-square share (not physical energy) |
| seed37_top64_l2 | share | concentration | seed37: top-64 coefficient-square share (not physical energy) |
| seed37_top1_l1_ge_0.005 | binary | concentration | seed37: fraction with top-cluster L1 share >= 0.005 |
| seed37_top1_l1_ge_0.01 | binary | concentration | seed37: fraction with top-cluster L1 share >= 0.01 |
| seed37_top1_l1_ge_0.05 | binary | concentration | seed37: fraction with top-cluster L1 share >= 0.05 |
| seed37_top1_l1_ge_0.5 | binary | concentration | seed37: fraction with top-cluster L1 share >= 0.5 |
| seed37_top1_l2_ge_0.1 | binary | concentration | seed37: fraction with top-cluster coefficient-square share >= 0.1 |
| seed37_top1_l2_ge_0.5 | binary | concentration | seed37: fraction with top-cluster coefficient-square share >= 0.5 |
| seed37_entropy_concentration | share | concentration | seed37: one minus normalized absolute-coordinate entropy |
| seed37_hhi | share | concentration | seed37: sum of squared absolute-coordinate shares |
| seed37_effective_sparsity | share | concentration | seed37: one minus effective-cluster fraction |
| seed37_gini | share | concentration | seed37: Gini coefficient of absolute cluster coordinates |
| seed37_top1_to_top2 | ratio | concentration | seed37: largest/second-largest absolute coefficient |
| seed37_coefficient_norm | amplitude | diagnostic | seed37: expansion-vector norm |
| orthogonal_top1_l1 | share | concentration | orthogonal: top-1 absolute coordinate share |
| orthogonal_top2_l1 | share | concentration | orthogonal: top-2 absolute coordinate share |
| orthogonal_top4_l1 | share | concentration | orthogonal: top-4 absolute coordinate share |
| orthogonal_top8_l1 | share | concentration | orthogonal: top-8 absolute coordinate share |
| orthogonal_top16_l1 | share | concentration | orthogonal: top-16 absolute coordinate share |
| orthogonal_top32_l1 | share | concentration | orthogonal: top-32 absolute coordinate share |
| orthogonal_top64_l1 | share | concentration | orthogonal: top-64 absolute coordinate share |
| orthogonal_top128_l1 | share | concentration | orthogonal: top-128 absolute coordinate share |
| orthogonal_top1_l2 | share | concentration | orthogonal: top-1 coefficient-square share (not physical energy) |
| orthogonal_top4_l2 | share | concentration | orthogonal: top-4 coefficient-square share (not physical energy) |
| orthogonal_top16_l2 | share | concentration | orthogonal: top-16 coefficient-square share (not physical energy) |
| orthogonal_top64_l2 | share | concentration | orthogonal: top-64 coefficient-square share (not physical energy) |
| orthogonal_top1_l1_ge_0.005 | binary | concentration | orthogonal: fraction with top-cluster L1 share >= 0.005 |
| orthogonal_top1_l1_ge_0.01 | binary | concentration | orthogonal: fraction with top-cluster L1 share >= 0.01 |
| orthogonal_top1_l1_ge_0.05 | binary | concentration | orthogonal: fraction with top-cluster L1 share >= 0.05 |
| orthogonal_top1_l1_ge_0.5 | binary | concentration | orthogonal: fraction with top-cluster L1 share >= 0.5 |
| orthogonal_top1_l2_ge_0.1 | binary | concentration | orthogonal: fraction with top-cluster coefficient-square share >= 0.1 |
| orthogonal_top1_l2_ge_0.5 | binary | concentration | orthogonal: fraction with top-cluster coefficient-square share >= 0.5 |
| orthogonal_entropy_concentration | share | concentration | orthogonal: one minus normalized absolute-coordinate entropy |
| orthogonal_hhi | share | concentration | orthogonal: sum of squared absolute-coordinate shares |
| orthogonal_effective_sparsity | share | concentration | orthogonal: one minus effective-cluster fraction |
| orthogonal_gini | share | concentration | orthogonal: Gini coefficient of absolute cluster coordinates |
| orthogonal_top1_to_top2 | ratio | concentration | orthogonal: largest/second-largest absolute coefficient |
| orthogonal_coefficient_norm | amplitude | diagnostic | orthogonal: expansion-vector norm |
| tokens_positive_purity | share | vocabulary | positive top-20 tokens: purity |
| tokens_positive_top2_cluster_share | share | vocabulary | positive top-20 tokens: top2_cluster_share |
| tokens_positive_top4_cluster_share | share | vocabulary | positive top-20 tokens: top4_cluster_share |
| tokens_positive_entropy_concentration | share | vocabulary | positive top-20 tokens: entropy_concentration |
| tokens_positive_peak_alignment | alignment | vocabulary | positive peak normalized lexical alignment |
| tokens_negative_purity | share | vocabulary | negative top-20 tokens: purity |
| tokens_negative_top2_cluster_share | share | vocabulary | negative top-20 tokens: top2_cluster_share |
| tokens_negative_top4_cluster_share | share | vocabulary | negative top-20 tokens: top4_cluster_share |
| tokens_negative_entropy_concentration | share | vocabulary | negative top-20 tokens: entropy_concentration |
| tokens_negative_peak_alignment | alignment | vocabulary | negative peak normalized lexical alignment |
| tokens_either_sign_purity | share | vocabulary | Maximum single-cluster purity over both signed token lists |
| tokens_opposite_sign_overlap | share | structural | Shared-cluster mass between positive and negative top-20 tokens |
| tokens_mean_alignment | alignment | vocabulary | Mean alignment magnitude across both top-20 lists |
| raw_stable_top1_agreement | binary | diagnostic | Raw/stable largest-cluster agreement |
| raw_stable_top8_overlap | share | diagnostic | Raw/stable top-eight cluster overlap |
| raw_stable_profile_agreement | share | diagnostic | One minus total-variation distance of raw/stable absolute-coordinate shares |
| raw_top_cluster_is_singleton | binary | structural | Largest raw coordinate belongs to a one-token cluster |
| raw_top_cluster_size | share | structural | Size of largest-coordinate cluster / largest cluster size |
| raw_crossfit_anchor12_mass | share | crossfit_anchors | raw: mass in top-score anchor clusters selected from even layers |
| stable_crossfit_anchor12_mass | share | crossfit_anchors | stable: mass in top-score anchor clusters selected from even layers |
| projection_crossfit_anchor12_mass | share | crossfit_anchors | projection: mass in top-score anchor clusters selected from even layers |