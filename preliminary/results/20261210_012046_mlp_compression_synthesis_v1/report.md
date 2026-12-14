# Evidence audit and a proposed MLP compression method

**Status: research proposal, not a newly implemented or benchmarked compressor.** Existing experiments support design constraints; they do not demonstrate that the proposed method beats STRIPv6.

## Recommendation

Use budget-constrained, conditional joint compression of the Up/Down pair in each gated MLP, with calibration-based Down compensation and a small interaction-aware search. Retain the gate and attention weights in the first version. Graphs propose local tests; semantic interpretation and token projections remain diagnostics.

## 1. What the existing evidence actually supports

| Experiment family | Observed evidence | Consequence |
|---|---|---|
| [20261207_013906_reasoning_deu_circuits](../20261207_013906_reasoning_deu_circuits/report.md) | Sparse full-depth paths influence outputs, but retain-only fidelity collapses. | Do not equate discovered paths with a sufficient model. |
| [20261207_033628_reasoning_deu_circuits_up_down](../20261207_033628_reasoning_deu_circuits_up_down/report.md) | MLP-only path union retains 28.1/41.7/34.4 percent accuracy versus 77.1/80.2/80.2 percent baselines. | Graph nonmembership is not a pruning label. |
| [20261207_150455_reasoning_deu_graph_up_down](../20261207_150455_reasoning_deu_graph_up_down/report.md) | Many-to-many dependencies and large connected groups appear under small-prompt controls. | Use local candidate interactions; do not force one direction per layer. |
| [20261207_151925_reasoning_deu_graph_adaptive](../20261207_151925_reasoning_deu_graph_adaptive/report.md) | Every candidate layer hits its 12-per-projection cap; retain-only fidelity remains poor. | Candidate coverage is incomplete; weakly connected components are not standalone features. |
| [20261207_201758_graph_interpretability](../20261207_201758_graph_interpretability/report.md) | Strict exploratory semantic-emergence candidates: 0/8 per model; reference-aligned scores pending. | Do not use semantic ratings as the compression objective. |
| [20261207_222202_multidimensional_deu_v1](../20261207_222202_multidimensional_deu_v1/report.md) | Local-plane geometric dependence and donor-answer influence have limited semantic scope. | Prefer subspace-aware diagnostics, but do not infer universal interpretability. |
| [20261207_222202_multidimensional_deu_v1/semantic_comparison](../20261207_222202_multidimensional_deu_v1/semantic_comparison/report.md) | No joint semantic-decoding and causal advantage over the selected single direction; calendar competence inadequate. | This experiment does not establish a semantic-group compression advantage. |
| [20261208_001139_deu_dependency_mechanisms_v1](../20261208_001139_deu_dependency_mechanisms_v1/report.md) | Multi-input prediction outperforms a lower-information single predictor in many cases, with an acknowledged confound. | Use equal-information and equal-size intervention controls. |
| [20261208_211721_deu_group_sufficiency_v2](../20261208_211721_deu_group_sufficiency_v2/report.md) | Local equivalence 18/48,21/48,23/44; stricter multidirection minimal-specific candidates 5/48,4/48,6/44. | Some local groups matter jointly; no full-graph or universal superiority claim. 14B report is incomplete. |
| [20261208_225657_token_cluster_basis_v1](../20261208_225657_token_cluster_basis_v1/report.md) | Oblique lexical bases have condition numbers about 1.46e4,6.77e5,7.57e5. | Raw coefficient dominance is an unsafe pruning criterion. |
| [20261208_225657_token_cluster_basis_v1/input_tfidf](../20261208_225657_token_cluster_basis_v1/input_tfidf/report.md) | Input-selected clusters vary by model and have tied top scores; static curves remain fixed. | Lexical specificity is a diagnostic, not causal necessity. |
| [20261209_040236_cluster_rank_patterns_v1](../20261209_040236_cluster_rank_patterns_v1/report.md) | 8064 exploratory plot groups; cross_model_candidates.json is empty under the stated discovery criterion. | No robust cross-model cluster ordering signal was selected by that scan. |
| [20261209_150633_input_token_projection_v1](../20261209_150633_input_token_projection_v1/report.md) | Static unit-direction projections, vocabulary controls and prior reasoning inputs are available. | Separate singular rank, native contribution and lexical alignment. |
| [20261209_202934_input_token_projection_sigma_neutral_v1](../20261209_202934_input_token_projection_sigma_neutral_v1/report.md) | Explicit-factor removal changes ranks, but fixed-input keyword concentration remains weak. | Removing sigma is a diagnostic; actual compression must preserve functional amplitudes. |
| [20261210_001123_input_token_projection_verbs_v1](../20261210_001123_input_token_projection_verbs_v1/report.md) | Verb curves are approximately flat in the cross-layer average for the fixed input. | Do not rank pruning eligibility by POS-token projection. |
| [20261210_003911_input_token_peak_attribution_v1](../20261210_003911_input_token_peak_attribution_v1/report.md) | Newline, colon and leading-space the account for about 85-93 percent of positive leading-bin excess in this prompt. | Audit formatting confounds; do not assume these computations are dispensable. |
| [20261210_005139_input_token_peak_depth_v1](../20261210_005139_input_token_peak_depth_v1/report.md) | Formatting-token concentration varies strongly by depth and differs between Up and Down. | Use layer-specific ranks; no fixed early/late pruning law is established. |
| [20261210_010448_input_token_category_depth_v1](../20261210_010448_input_token_category_depth_v1/report.md) | 24 manually defined categories; one fixed input; adverbs absent. | POS/TF-IDF plots are descriptive, not task-wide causal ranking evidence. |

The strict group results are conditional on a 5-6-direction local intervention pool and a few monitored endpoints. They do not certify whole-model sufficiency, a unique human concept, superiority over every equal-size control, or safe removal of all nonmembers. The 14B report has 44 completed motifs, while its status file records an interrupted/in-progress next motif; missing outcomes are not counted as failures or successes.

The preliminary models are Qwen3-4B/8B/14B; the STRIPv6 artifacts are Llama-3-8B with per-task LoRA. Cross-family transfer of these observations is an untested hypothesis.

## 2. STRIPv6 needs a physical-budget correction before any algorithmic claim

![Storage and accuracy audit](stripv6_storage_accuracy_audit.png)

The current runtime ranks remaining matrices by their native 50-percent-tail activation energy and chooses cohorts of sixteen. It searches 95,90,...,5-percent retained ranks, choosing lexicographically by search accuracy, then factor storage, then loss. Each cohort shares a retention percentage. Verification is measured after committing, without a rejection rule. All target matrices are eventually processed; no dense/no-op choice competes with the trials. These properties are visible in [stripv6_runtime.py](../../../stripv6_runtime.py).

The retained-rank percentage is not a parameter-byte percentage. For a dense m-by-n matrix and equal element sizes, dense cost is mn while factor cost is r(m+n). A factorization only saves storage if
$$r < \frac{mn}{m+n}.$$

For the Llama-3-8B Up/Down shape 14336 by 4096, the break-even rank is about 3185.8 (77.78 percent of 4096). A 95-percent retained factorization expands this matrix. Square attention matrices require less than 50-percent retained rank to shrink. Gate, LoRA and other constant costs must still be counted in a deployed model.

| Run family | Dataset | Baseline accuracy | Final accuracy | Delta (pp) | Final target factors / dense targets |
|---|---|---:|---:|---:|---:|
| stripv6_backbone | arcc | 79.86% | 76.62% | -3.24 | 1.241x |
| stripv6_projection_mix | arcc | 79.86% | 76.62% | -3.24 | 1.241x |
| stripv6_backbone | arce | 93.35% | 91.67% | -1.68 | 1.262x |
| stripv6_projection_mix | arce | 93.35% | 91.67% | -1.68 | 1.262x |
| stripv6_backbone | boolq | 74.62% | 69.14% | -5.47 | 1.239x |
| stripv6_projection_mix | boolq | 75.44% | 71.22% | -4.22 | 1.136x |
| stripv6_backbone | hellaswag | 96.10% | 94.68% | -1.41 | 1.271x |
| stripv6_projection_mix | hellaswag | 96.15% | 94.71% | -1.43 | 1.284x |
| stripv6_backbone | obqa | 88.20% | 85.80% | -2.40 | 1.223x |
| stripv6_projection_mix | obqa | 88.20% | 85.80% | -2.40 | 1.223x |
| stripv6_backbone | piqa | 90.04% | 85.20% | -4.84 | 1.202x |
| stripv6_projection_mix | piqa | 90.04% | 85.20% | -4.84 | 1.202x |
| stripv6_backbone | siqa | 82.40% | 79.53% | -2.87 | 1.204x |
| stripv6_projection_mix | siqa | 82.40% | 79.53% | -2.87 | 1.204x |
| stripv6_backbone | winogrande | 88.87% | 87.29% | -1.58 | 1.225x |
| stripv6_projection_mix | winogrande | 88.87% | 87.29% | -1.58 | 1.225x |

Across these sixteen artifacts, final target-factor storage is 1.136-1.284 times dense target storage. This scope is the six target backbone projections only, not total model bytes. Baseline/final accuracy uses their named JSON fields and matching recorded sample counts. The historical round-zero accuracy on four older tasks used 128 samples; it is not substituted for the full-split baseline. The two run families do not have a verified identical teacher/adapter state and are not a controlled method comparison.

The runtime restores dense base layers in its finally block. The inspected completed run directories contain metrics and predictions, rather than a compressed-model checkpoint. A new method must explicitly export, reload and benchmark the final representation. Factor storage estimates alone do not establish deployed VRAM or speed improvement.

## 3. Proposed compression unit and budget

For a gated MLP, $F_\ell(h)=W_{d,\ell}[\operatorname{SiLU}(W_{g,\ell}h)\odot W_{u,\ell}h]$. The actual effective Up/Down operators also include their frozen task LoRA paths when present.

Keep the gate dense initially and choose Up and Down ranks independently, as a JOINT candidate for one MLP block. Preserve the intermediate channel indexing and the nonlinear gate/product. A generic rotation of the intermediate coordinates cannot simply be pushed through elementwise SiLU and multiplication. This version is low-rank factorization, not a claim of structured neuron-width pruning.

Every projection has a dense/no-op representation. Factor candidates must save real parameter bytes at the intended dtype; include biases, LoRA, alignment padding and metadata as relevant. For hidden size d and intermediate size m, a factorized Up/Down pair plus a dense gate has approximate backbone cost
$$P_\ell=dm+(d+m)(r_{u,\ell}+r_{d,\ell}),\qquad P_\ell^{\rm dense}=3dm.$$

For example, rank 2048 in both Llama-3-8B MLP projections retains about 76.19 percent of MLP backbone parameters including the gate, rather than 50 percent. This is arithmetic, not an accuracy or speed result. Some layers may stay dense while other layers take lower ranks. Report both MLP-only and whole-model storage.

## 4. Calibrate candidates on the whole gated computation

Start with activation-aware candidate subspaces from the CURRENT compressed prefix. For a linear operator, use regularized activation second moments to initialize an approximation to the output-weighted error, rather than raw weight Frobenius error or token-list concentration:
$$\min_{\operatorname{rank}(\widehat W)\le r}\|(W-\widehat W)C_h^{1/2}\|_F^2.$$

This is established methodology, not a novel contribution: [ASVD](https://arxiv.org/abs/2312.05821) uses activation-aware decomposition, and [SVD-LLM, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/3104e1ab39875cf54fe1eb4473e7c5a1-Abstract-Conference.html) uses whitening and sequential low-rank updates. [SVD-LLM V2, NAACL 2025](https://aclanthology.org/2025.naacl-long.217/) also addresses dynamic compression-ratio allocation. These are essential baselines; whitening or nonuniform ranks alone are not the proposed research novelty.

After selecting a trial Up approximation, run the original gate with its ACTUAL compressed Up output. Let rows of Z be these post-gate intermediate activations, and T be the original teacher MLP output evaluated on the SAME current block inputs. For a separate frozen Down LoRA path, subtract that known student-path contribution from T before fitting the base Down operator. Choose a low-rank compensated Down mapping by reduced-rank ridge regression:
$$\widehat B_r=\arg\min_{\operatorname{rank}(B)\le r}\|\Omega^{1/2}(ZB-T)\|_F^2+\lambda\|B\|_F^2,\qquad \widehat W_d=\widehat B_r^T.$$

Here T denotes the residualized target if an unchanged adapter path is present. For lambda greater than zero, set C=Z^T Omega Z+lambda I and N=C^{-1/2}Z^T Omega T. Then B_r=C^{-1/2}[N]_r, where [N]_r is its best rank-r SVD approximation. Implement this through linear solves and a thin sample-space/QR or sketched formulation; do not explicitly invert an intermediate-width covariance.

This step fits coefficients from calibration data. It uses no SGD or adapter fine-tuning, but should be described precisely as gradient-free post-training calibration, not as having no parameter fitting. The full task loss still compares the compressed network with the original teacher on identical prompts, so a locally good repair cannot hide accumulated downstream drift.

## 5. Use dependency information to search compression actions

An action a is a concrete rank reduction, local subspace replacement or joint Up/Down candidate, with measured positive byte savings. Under current accepted compression set P, define incremental held-out-selection loss and pair interaction by
$$\Delta_a(P)=\mathcal L(P\cup\{a\})-\mathcal L(P),\qquad I_{ab}(P)=\Delta_{a,b}(P)-\Delta_a(P)-\Delta_b(P).$$

Large positive I means joint compression is more damaging than independent estimates predict; avoid that combination or allocate extra rank. Negative I suggests a potentially compensating/subadditive combination, which still needs direct verification. Strong detector dependence alone does not say that connected directions should be deleted together. Use old graphs only to shortlist a manageable set of local joint trials, especially same-block and adjacent-layer actions.

Native DEU indices do not automatically align with an activation-whitened basis. Recompute action responses or compare projectors in the original hidden space; do not transplant old graph rank IDs into a different basis. Do not make every giant connected component an indivisible pruning unit.

Keep a small beam of alternative accepted configurations rather than committing to one fixed sixteen-matrix order. A practical pilot might use beam width 3 and hardware-aligned rank steps of 32/64, with a fixed forward-pass evaluation budget. These are proposed starting values, not experimentally selected optima. Every accepted action refreshes affected activations and candidate values.

## 6. Objective, data and acceptance

$$\min_P\max_{s\in\mathcal S}\mathbb E_{x\sim s}[D_{KL}(p_T(x)\Vert p_P(x))]\quad\text{subject to}\quad\operatorname{bytes}(P)\le B,\quad\operatorname{Acc}_T(s)-\operatorname{Acc}_P(s)\le\epsilon_s.$$

Use the appropriate output distribution: option logits for the existing reasoning suite; vocabulary distributions and generation metrics require a separate protocol. Candidate screening can use local output error and actual activation/gradient sensitivity, but final candidate decisions must use full-model loss and accuracy constraints. Do not divide the actual functional distortion by singular values merely because sigma-neutral diagnostics were plotted.

- Freeze checkpoint revision, adapter weights, task, prompt format and case IDs before comparing methods. Preserve the same frozen LoRA paths in teacher and student. Do not combine results from different task adapters as if they were one teacher.
- Separate calibration/fit, search, selection-validation and final test examples. Repeated validation decisions make that split part of model selection; only the untouched final test estimates generalization.
- Stratify calibration by prompt length, answer label and token position. Use per-example weighting so long sequences do not automatically dominate. Preserve a full-token reference; do not discard punctuation or give TF-IDF words unvalidated exclusive importance.
- Add controlled formatting variants of the same questions and remap labels correctly if answer order changes. Match teacher/student on each version. Report original-format and alternative-format fidelity separately. The one-input newline observation motivates this test; it does not prove all formatting is a nuisance.
- Rank eligible actions initially by incremental loss per actual byte saved. Include no-op, rollback and stop choices. Use global drift relative to the original teacher, not only drift from the preceding round. Reject actions that violate selection constraints even if they reduce local reconstruction error.
- Do not force all layers to compress or claim a target budget was achieved if no feasible action remains. Return the measured Pareto frontier. Calibrate compute budgets and compare search cost across methods.

```text
freeze teacher, adapters, splits, budget and tolerances
start with the dense model in the beam
repeat until the budget is met or no feasible progress remains:
    collect/update activations from each current compressed prefix
    propose positive-byte-saving Up/Down rank pairs and local joint actions
    initialize candidates with activation-aware factors
    compensate Down on the actual post-gate compressed-Up activations
    score full-model incremental loss and selected local interactions
    retain a small Pareto beam passing selection-validation constraints
    rollback rejected branches; keep dense representations when preferable
export the selected structure, release dense originals, reload and benchmark
```

## 7. Tests required before calling this method better

First compare against a corrected STRIPv6 with a no-op option, byte-saving eligibility and a true budget. Otherwise an improvement may come only from fixing representation expansion. Also compare activation-aware SVD/ASVD, SVD-LLM and SVD-LLM V2 at equal actual MLP bytes, identical teacher/adapters/data, and matched search compute.

| Ablation | Question |
|---|---|
| Physical-budget correction only | Is the gain explained by eliminating expanding factors? |
| Independent versus joint Up/Down rank choices | Does respecting the gated block help? |
| With/without student-input Down compensation | Does local repair reduce actual output drift? |
| Independent search versus graph-prior local joint search | Does dependence add value after equalizing evaluation budgets? |
| Greedy versus a small beam, equal trial budget | Does retaining alternative branches help? |
| Plain versus format-stratified calibration | Is robustness improved without harming the original format? |
| Discovered versus same-size shuffled neighborhoods | Do graph identities matter, not just extra evaluations? |
| With/without optional gradient-based recovery | Are any training-free gains being confused with later fine-tuning? |

At several predeclared MLP and whole-model byte budgets, report task accuracy, teacher KL, worst-task/format drift, perplexity or generation quality only when actually measured, serialized checkpoint bytes, resident parameter bytes, peak memory, prefill/decode latency and throughput. Benchmark a reloaded student after freeing calibration caches and dense originals, on fixed hardware and batch/sequence lengths. Two GEMMs can be slower than one despite fewer arithmetic operations.

For a task-specific STRIPv6 adapter, first reproduce one task end-to-end. For Qwen, start with 4B and then replicate on 8B/14B. Add independent sampling/search seeds. The research hypothesis is that conditional action interactions plus whole-gated-block compensation improve the accuracy/storage frontier beyond corrected activation-aware baselines. This hypothesis remains untested.

## Evidence files

[STRIPv6 audit table](stripv6_audit.csv), [preliminary experiment inventory](preliminary_evidence.csv), [audit figure](stripv6_storage_accuracy_audit.png). No running experiments, model weights or previous results are modified by this synthesis.
