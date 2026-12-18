# ver3: Native DEU Pruning with Sparse Spectral Scaling and Latent KV Compression

> Historical subversions: [v3.1–v3.3](revision_index.md#v3). This base document retains its original scope; related branches are recorded separately.

**Project:** Interpretable_LoRA

**Revision date:** October 30, 2026

**Implementation:** `--mode stripv3`, export schema `stripv3-scaling-v2`

**Status:** Implemented reference algorithm; large-model performance and novelty remain unverified.

This revision replaces the previous free-LoRA-recovery version of ver3. The model now removes native backbone directions and learns gains on only a subset of the remaining directions. It does not use a free $BA$ branch to recreate discarded capacity. Q, K, V, O, Up, and Down are all compression candidates. The integrated KV mode stores compressed native V coordinates and independently compresses keys after RoPE.

See [STRIPv3.md](STRIPv3.md) for commands, artifacts, and implementation limitations. Only STRIPv3 is retained in this project.

## 1. Objective and scope

The objective is to find a smaller task-adapted model with lower deployment memory and, where measured, lower latency:

1. Represent selected backbone projections using their native SVD directions.
2. Train a small number of gains on those directions using downstream fitting data.
3. Propose unnecessary directions using activations and gain trajectories.
4. Validate deletions with complete-model interventions and matched short gain recovery.
5. Physically remove accepted directions from deployment factors.
6. In integrated KV mode, cache low-dimensional coordinates instead of reconstructing historical full K/V.

All six projection types are considered in every selected block. “Compress everything that can be compressed” means all eligible modules are searched, not that every module must lose rank regardless of task damage. Some may remain dense, and a finite search budget can stop before all beneficial deletions are discovered.

The initial implementation uses standard full-attention Llama, Qwen2, or Mistral causal LMs; one process; greedy decoding; and BF16 model computation. Gate projection weights, normalization, embeddings, and the LM head remain frozen. The ordinary gated-MLP computation is retained.

## 2. Interpretation and related work

Conjecture's [SVD interpretability article](https://www.conjecture.dev/research/the-singular-value-decompositions-of-transformer-weight-matrices-are-highly-interpretable) primarily motivates semantic interpretation of MLP directions and the OV circuit. The local [NaNA manuscript](../reference/5974_SVD_as_a_Fast_Interpretab.pdf) develops Detector–Effector Units and intervention-based analysis, particularly for MLP projections. These motivate functional analysis; they do not establish that equal-index singular vectors in different matrices form a shared semantic unit or that arbitrary singular directions commute with RoPE.

Relevant prior work includes:

- [SVD-LLM](https://arxiv.org/abs/2403.07378): data-aware low-rank backbone compression.
- [Adaptive Rank Selections](https://aclanthology.org/2024.naacl-long.13/): nonuniform rank allocation.
- [Zero Sum SVD](https://arxiv.org/abs/2602.02848): loss-sensitive singular-component selection.
- [SVFT](https://arxiv.org/abs/2405.19597): parameter-efficient updates in singular-vector coordinates; fixed-basis adaptation is not itself new.
- [TinyFusion](https://arxiv.org/abs/2412.01199): recoverability-aware pruning, including LoRA-based recovery estimation.
- [RankAdaptor](https://aclanthology.org/2025.findings-naacl.321/): LoRA capacity allocation for pruned-model recovery.
- [Eigen Attention](https://aclanthology.org/2024.findings-emnlp.899/), [LoRC](https://arxiv.org/abs/2410.03111), and [MHA2MLA](https://aclanthology.org/2025.acl-long.1597/): low-rank cache representations and attention conversion.

No novelty claim follows merely from combining SVD, pruning, gain training, and cache compression. The hypotheses to test are whether sparse gain trajectories improve deletion proposals, whether functional pairing improves the quality–cost trade-off, and whether the exported model achieves actual deployment savings under controlled recovery/search budgets.

## 3. Native DEUs and sparse trainable gains

Use PyTorch's output-by-input convention. For each target matrix:

$$
W_\ell^0=U_\ell\Sigma_\ell V_\ell^\top
=\sum_{i=1}^{r_\ell}\sigma_{\ell,i}u_{\ell,i}v_{\ell,i}^\top.
$$

The right singular vector is a detector, the left singular vector is an effector, and the singular value is the original gain. These are native weight directions, not components of a newly trained adapter update.

Choose a trainable subset $T_\ell$ and a retained subset $S_\ell$. The intended compressed effective weight is

$$
\widetilde W_\ell
=\sum_{i\in S_\ell}\sigma_{\ell,i}(1+\alpha_{\ell,i})
 u_{\ell,i}v_{\ell,i}^\top,
\qquad
\alpha_{\ell,i}=0\quad\text{for }i\notin T_\ell.
$$

Only the scalar parameters $\{\alpha_{\ell,i}:i\in T_\ell\}$ receive gradients. Initialize them to zero. The reference parameterization permits amplification, attenuation, and sign reversal; positivity is not enforced. A positive-only gain parameterization is a separate ablation.

The update before pruning is

$$
\Delta W_\ell^{\mathrm{scale}}
=U_{\ell,T}\operatorname{diag}(\sigma_{\ell,T}\odot\alpha_{\ell,T})V_{\ell,T}^\top.
$$

This is a restricted low-rank update, not standard trainable LoRA A/B. Its rank is at most $|T_\ell|$ and its directions are fixed. After deletion it only acts on $T_\ell\cap S_\ell$. Deleted directions have zero functional gradient and cannot be restored by a residual branch.

### 3.1 Initial scaling subset

Before fitting, run the guide examples through the original model and measure

$$
e_{\ell,i}=\mathbb E[(\sigma_{\ell,i}v_{\ell,i}^\top x_\ell)^2].
$$

Select the highest-energy `stripv3_scale_rank` components, or `lora_rank` if the explicit setting is omitted, capped by the matrix rank. This fixes $T_\ell$ for the entire run. Break ties by original singular index. No new trainable directions are introduced during recovery.

`lora_alpha` does not multiply these gains. The gain is exactly $1+\alpha_i$, independent of an alpha/r LoRA scale. Use `--stripv3_scale_rank` in new commands to avoid confusing trainable gain count with retained backbone rank.

The energy criterion selects where adaptation can occur, not what must survive compression. An unmodified component can still be essential. A component with a large learned gain can still be removable after other gains compensate.

### 3.2 SVD and numerical identity

Compute compact SVD offline on CPU in FP64. Canonicalize each pair's sign by making the largest-magnitude entry in its right singular vector nonnegative, and store the actual basis. Nearly degenerate singular directions are not guaranteed to have stable semantic identities across runs.

Cast execution factors to BF16. Before a module is compressed, its forward is the original dense projection plus the sparse gain update. At zero gains this exactly preserves the stored BF16 base projection. This avoids treating full-rank BF16 SVD reconstruction noise as initial task adaptation.

After a module is compressed, its forward uses only the selected factors. Training/search retain full bases for candidate construction and rollback; deployment discards them. Training memory is therefore not claimed to be smaller.

## 4. Target modules and functional groups

Default targets in every decoder block are:

```text
self_attn.q_proj
self_attn.k_proj
self_attn.v_proj
self_attn.o_proj
mlp.up_proj
mlp.down_proj
```

`--stripv3_layers` can restrict the block indices for experiments or resource limits. Gate weights stay frozen. A direct arbitrary `--target_modules` override is rejected by the runner so the experimental scope is explicit.

The search uses three functional groups in each block:

| Group | Modules | Functional interpretation |
|---|---|---|
| QK | Q and K | Where the attention head reads |
| VO / OV circuit | V and O | What is read and written to the residual stream |
| Up–Down | Up and Down, with the original gate/nonlinearity | What MLP features are detected and written back |

Each matrix keeps its own SVD basis, indices, and rank. There is no equal-index matching between different projections. Proposals include either side alone and coordinated two-sided deletion. A pair is accepted or rolled back atomically.

### 4.1 QK and RoPE

For one query head and its assigned KV head:

$$
a_{ts}=\frac{x_t^\top W_Q^\top R_t^\top R_sW_Kx_s}{\sqrt{d_h}}.
$$

Q/K effects depend on both matrices, inputs, and relative position. The implementation retains ordinary RoPE and head dimensions while factorizing the projection weights. It does not replace QK with the SVD of $W_Q^\top W_K$, which would omit position-dependent rotations.

Complete-model task loss is the acceptance signal. Attention KL can be useful for later diagnostic analysis, but the current implementation does not use or report it as an additional acceptance criterion.

### 4.2 VO and GQA

For query head $h$ sharing KV head $g(h)$:

$$
W_{OV}^{(h)}=W_O^{(h)}W_V^{(g(h))}.
$$

The residual-space effect of a V component depends on O. Under GQA, one V head is shared by several query heads; evaluating the complete attention module automatically includes all these consumers. The reference compresses the full V projection matrix, not independently conflicting copies per query head.

### 4.3 Up–Down and gating

For gated MLPs:

$$
z(x)=\operatorname{SiLU}(W_{\mathrm{gate}}x)\odot W_{\mathrm{up}}x,
\qquad y=W_{\mathrm{down}}z(x).
$$

The gate and activation remain in their original locations. Up/Down compression is not an SVD of $W_{\mathrm{down}}W_{\mathrm{up}}$. At a fixed gate activation, the relationship between an Up effector and a Down detector can be analyzed through

$$
C_{ji}(x)=(v_j^{\mathrm{down}})^\top
\operatorname{diag}(\operatorname{SiLU}(W_{\mathrm{gate}}x))u_i^{\mathrm{up}}.
$$

This motivates functional pairing but is not assumed to be an additive causal score and is not computed by the initial controller. Actual candidate validation executes the whole gated model.

## 5. Data protocol

Use only the task training split for fitting and architecture selection. Normalize prompts with NFKC and whitespace folding only for identity hashing. Deduplicate exact prompt/response pairs; contradictory responses for the same canonical prompt are rejected.

Sort by SHA256 of `ver3|task|canonical_prompt`, then split using floor boundaries at 80%, 88%, and 94%:

| Split | Fraction | Purpose |
|---|---:|---|
| fit | 80% | Initial gain fitting and recovery gradients |
| guide | 8% | Initial trainable subset, activation/trajectory statistics, cheap candidate screening |
| search | 6% | Recovery assessment and rank acceptance |
| audit | 6% | One independent final check; never feeds selection |

Require every split to be nonempty. Seventeen unique examples are the minimum supported by the split arithmetic, not a sufficient scientific dataset. `max_train_samples` caps the pool before splitting.

An optional disjoint retention guidance file adds a cumulative retention-loss constraint. Official validation/test data never choose ranks or gains. `validation_file` is evaluation-only. HumanEval and MTBench need separate external fitting data.

Use response-only next-token cross-entropy, first averaging supervised tokens within each example and then averaging examples. Report generated-output task metrics separately. Teacher-forced loss does not guarantee generated-answer quality.

## 6. Fitting and proposal features

Fit only the selected gains on `fit`. Record scaling checkpoints at fractions 0, 0.1, 0.25, 0.5, 0.75, and 1.0 of optimizer updates, rounding to completed updates and deduplicating indices.

At each checkpoint, run a fixed guide subset and sample at most 16 evenly spaced response-prediction positions per example. Use at most 128 guide examples by default. Store checkpoint and example identities.

For each native direction, record:

$$
e_i=\mathbb E[(\sigma_iv_i^\top x)^2],
\qquad b_i=\alpha_{i,T}^2,
\qquad v_i^{\mathrm{traj}}=\sum_t(\alpha_{i,t}-\alpha_{i,t-1})^2.
$$

The default keep-priority score uses within-matrix ascending percentile ranks:

$$
q_i=0.5P(e_i)+0.25P(b_i)+0.25P(v_i^{\mathrm{traj}}).
$$

The lowest-priority components are proposed for removal. These weights are fixed starting heuristics, not validated constants. Alternatives exposed by `stripv3_selector` are activation, singular value, terminal gain activity, and random ordering. The random control uses a recorded seed.

The heuristic cannot establish uselessness. Functional interventions and held-out recovery checks can reject it. After accepting a candidate, refresh guide activation statistics and append the gain change to the trajectory record in the same fixed basis.

## 7. Candidate ranks, pairing, and search cost

A rank-$k$ factorized $d_o\times d_i$ projection uses approximately $k(d_o+d_i)$ multiply-adds per token, rather than $d_od_i$ for a dense projection. Gain training adds no extra deployed rank. Require weight candidates to satisfy

$$
k<\frac{d_od_i}{d_o+d_i}.
$$

Use positive multiples of 64 by default, strictly below both the current retained rank and the arithmetic threshold. Smaller multiples are useful for tiny-model tests. Candidates need not retain a contiguous prefix of singular values: keep the highest-scoring active indices.

For each functional group:

1. Propose each eligible rank on either projection alone.
2. Propose coordinated deletions on both sides by matching progress along their candidate-rank ladders.
3. Do not require equal ranks, equal retained fractions, or matching DEU identities. The coordinated ladder avoids an exhaustive Cartesian rank grid and does not guarantee a global optimum.

Screen complete-model guide loss and deployment savings. Keep the two lowest-damage candidates per group, then shortlist at most four globally by damage per positive cost saving. Candidates without deployment savings are logged and discarded.

The maximum accepted search rounds defaults to eight and is controlled by `stripv3_rounds`. Every eligible module is screened, but this budget can limit the final number of compressed groups. Increase it deliberately when seeking broader compression and account for the extra search cost.

## 8. Paired gain recovery and acceptance

For each shortlisted candidate, clone the current gain state conceptually into an unpruned control and a pruned candidate. Use identical fitting minibatches, random seeds, optimizer initialization, and recovery steps. Only the selected gain parameters are optimized. Restore candidate masks, bases, and gains after rejection or trial completion.

Define local recovery damage:

$$
d_G=\mathcal L_{\mathrm{search}}(\operatorname{Recover}_H(M_{-G}))
-\mathcal L_{\mathrm{search}}(\operatorname{Recover}_H(M)).
$$

The default recovery budget is 20 updates. Reuse the control run across candidates in a round. Evaluate the actual exported arithmetic, not a dense masked approximation.

Accept a candidate only when:

- Local recovery damage is at most `stripv3_local_tolerance`, default 0.01.
- Cumulative search NLL increase against the original full fitted reference is at most `stripv3_task_tolerance`, default 0.02.
- Optional cumulative retention damage is at most `stripv3_retention_tolerance`, default 0.02.
- The declared deployment objective improves.

These NLL tolerances are experimental settings, not universal quality guarantees. Choose the eligible candidate with the largest deployment saving; break ties by lower task NLL and then group name. No candidate passing is a valid outcome. Mean-loss acceptance is implemented; bootstrap-bound acceptance is not.

Audit the final selected model exactly once. An audit failure is recorded, not followed by rank tuning on audit.

## 9. Physical weight export

For accepted modules:

$$
L_\ell=U_{\ell,S}\operatorname{diag}(\sigma_{\ell,S}\odot(1+\alpha_{\ell,S})),
\qquad R_\ell=V_{\ell,S}^\top,
$$

$$
y=L_\ell(R_\ell x)+b_\ell.
$$

The export stores only the retained factors and original bias. There is no original dense weight, full SVD bank, trainable gain parameter, or A/B residual branch in a compressed deployment projection. Scaling has been absorbed into L.

Uncompressed projections merge their sparse gain update into a dense weight. Compression is determined by validation, not forced merely because a spectral training wrapper exists.

SVD rounding, gain merging, and changed multiplication order can differ numerically in BF16. Candidate acceptance and final audit therefore use the same deployment representation used by export.

## 10. V cache from native detector coordinates

When V is compressed:

$$
\widetilde W_V=L_VR_V,
\qquad c_t^V=R_Vx_t.
$$

Store only $c_t^V$ for each token. For query head $h$ assigned to KV head $g(h)$:

$$
o_t^{(h)}
=L_V^{(g(h))}\left(\sum_jp_{tj}^{(h)}c_j^V\right)
+b_V^{(g(h))}\sum_jp_{tj}^{(h)}.
$$

Here $L_V^{(g)}$ selects the rows corresponding to KV head g. Query heads retain their own attention probabilities but share the same global V latent cache. The cache stores one vector per token, not one copy per query or KV head:

```text
V latent shape: [batch, 1, cached_tokens, retained_V_rank]
```

The original V bias, if present, is applied after aggregation with the sum of attention weights. This also handles non-unit sums from dropout during training. At deterministic inference ordinary unmasked softmax rows sum to one.

No historical full V tensor is reconstructed for attention. Expand only the current aggregated output. This is exact relative to the selected low-rank V projection up to numerical order; the only representational approximation is the accepted native DEU deletion.

If V remains dense, keep ordinary full V caching. The integrated mode must not pretend that an uncompressed V projection has obtained a smaller cache.

## 11. K cache after RoPE

Weight rank alone does not determine the post-RoPE cache rank:

$$
k_t^R=R_t\widetilde W_Kx_t.
$$

Different $R_t$ rotate key vectors differently. Keep native K-weight pruning and post-RoPE cache projection as distinct decisions.

After initial gain fitting, collect guide keys after RoPE and form an uncentered second moment for each KV head. Its eigenvectors define a fixed basis $P_K$. Select a possibly different subset for each KV head, using a common retained rank within the layer for a rectangular cache layout.

Store

$$
z_t^K=P_K^\top k_t^R,
\qquad \bar q_t=P_K^\top q_t^R,
$$

and compute logits directly:

$$
\widetilde a_{tj}=\frac{\bar q_t^\top z_j^K}{\sqrt{d_h}}+\operatorname{mask}_{tj}.
$$

Keep the original $\sqrt{d_h}$ scale, not $\sqrt{r_K}$. The K-cache directions are activation-space components, not the native K-weight DEUs; they need separate provenance.

Replay the saved gain checkpoints on matched guide examples in this fixed final-fit key basis to collect coordinate energy, terminal coordinate change, and trajectory variation. Use the same percentile proposal heuristic as native weights. Propose key-cache ranks in multiples of 16, then validate with complete-model loss and gain recovery.

The basis remains fixed during search, though retained columns can shrink and the upstream gains can change. Refresh functional statistics after accepted proposals. Never change weights, gains, bases, or ranks while reusing a live inference cache.

K-weight proposals, V-weight proposals, other weight proposals, and K-cache proposals compete in the same search against the same fixed task reference. The implementation does not claim that their individual loss effects are additive.

## 12. Cache layout, memory objective, and latency

Integrated `kv_cache` mode uses a custom attention wrapper with Hugging Face DynamicCache. It stores:

```text
K: [batch, kv_heads, tokens, retained_key_cache_rank]
V: [batch, 1, tokens, retained_native_V_rank]       # compressed V
   or [batch, kv_heads, tokens, head_dim]           # dense V
```

The wrapper preserves GQA assignment, RoPE, causal/padding masks, and original attention scaling. Batch reordering operates on the latent tensors. A cache tied to another wrapper/basis/projection state is rejected. Treat deployed models as immutable while caches are live.

For a compressed layer and batch one, BF16 cache bytes per token are

$$
B_{\mathrm{token}}=2(H_{KV}r_K+k_V).
$$

For dense V, replace $k_V$ with $H_{KV}d_h$. If K has not been projected, use $r_K=d_h$.

The integrated memory objective includes both model state and a declared batch-one cache length:

$$
C_{\mathrm{memory}}=B_{\mathrm{exported\ model}}+
T_{\mathrm{budget}}\sum_\ell B_{\mathrm{token},\ell}.
$$

`stripv3_cache_length` sets $T_{\mathrm{budget}}$, default 2048. Fixed key bases are included in exported model state. This objective allows Q/O/Up/Down weight savings to compete with cache savings rather than assigning them zero benefit. It is a memory-accounting objective, not actual peak GPU memory; temporary score matrices and workspaces are excluded.

`backbone` mode disables custom cache compression and optimizes weight deployment only. Its default objective is latency; integrated mode defaults to memory. `stripv3_objective` can override this choice.

Timing measures median batch-one prefill plus a fixed number of cached decode steps on a declared guide prompt, with warmup and synchronization. This is a decision workload, not a broad deployment benchmark.

**The attention kernel is eager reference code.** It can allocate large attention-score tensors and may be slower than fused baseline attention. Low cache bytes do not establish speedup. FlashAttention/FlashMLA integration, joint MLA conversion, quantized caches, sliding windows, and beam search are outside the current implementation.

## 13. Training and numerical defaults

- BF16 model weights, forwards, backwards, recovery, and all numerical model tests.
- FP32 statistics/loss accumulation; FP64 offline SVD/eigendecomposition where appropriate.
- Gain initialization zero; fixed trainable subset selected by guide energy.
- Original base parameters frozen; no gate, embedding, norm, or LM-head updates.
- Suggested gain fitting: AdamW, learning rate $2\times10^{-4}$, zero weight decay, 100 warmup steps, 2,000 updates, effective batch 32, gradient clip 1.0. These are starting values requiring evaluation.
- Recovery: constant learning rate $2\times10^{-5}$, 20 updates, fresh optimizer, identical random seed/minibatches for control and candidate.
- No LoRA dropout. Preserve model training/evaluation mode during probes.
- Initial NLG token limits: 512 source and 256 target tokens, subject to model context limits. Reference answers do not determine inference prompt truncation.
- Optimization seeds 42, 25252, and 2026; deterministic data split independent of seed.

The implementation retains fixed-size gain vectors and full candidate banks during search for reliable rollback. Deleted gain entries have no effect and zero data gradient; deployment removes them. A training-memory-efficient bank implementation is future engineering work.

## 14. Algorithm

```text
split task training data into fit / guide / search / audit
freeze the pretrained model
inject scaling-only native spectral layers into QKVO + Up/Down
select a fixed small trainable-gain subset per matrix using guide energy

fit gains; save scaling snapshots and guide feature statistics
if integrated KV mode:
    build fixed post-RoPE key bases
    replay gain snapshots to collect key-coordinate trajectory features

save the original full fitted reference metrics
repeat within search budget:
    propose native DEU deletion on one side or both sides of each functional group
    additionally propose post-RoPE key-cache column deletion in integrated mode
    screen complete-model guide damage and deployment savings
    run a matched unpruned gain-recovery control
    recover shortlisted candidates using only surviving selected gains
    accept the best candidate meeting local, cumulative, retention, and cost constraints
    restore every rejected candidate; refresh statistics after acceptance
    stop if none qualifies

run one independent audit
export only dense merged weights or retained low-rank factors, plus key-cache bases
build fresh caches for inference
```

## 15. Validation and scientific comparisons

Required implementation checks:

1. Zero-gain dense mode equals the original BF16 projection.
2. Only selected gains are trainable; no free A/B tensors remain in the fitted model.
3. Deleted directions have zero influence/gradient and cannot return through recovery.
4. Compressed training and exported factor forwards agree.
5. QK, VO, and Up–Down paired candidates install/rollback atomically with independent native index sets.
6. V shared-latent attention agrees with full V reconstruction for the same compressed model, including GQA and bias.
7. Post-RoPE K projection agrees with an explicit projected-key reference at the original attention scale.
8. Full-prefix and cached decoding agree within BF16 tolerance, including masks, positional offsets, and cache reorder.
9. Export/reload preserves logits and actual compressed cache shapes.
10. Search rejection restores the previous gain state and all masks/bases.
11. End-to-end backbone-only and integrated runs produce fitting, search, audit, export, and prediction artifacts.

Required scientific baselines:

- Uncompressed pretrained model and uncompressed sparse-gain adaptation.
- Ordinary free LoRA under a separately reported capacity and compute budget.
- Singular-value and activation-based pruning with the same gain recovery budget.
- Direct-loss selection without trajectory features.
- Terminal-gain features versus the full trajectory heuristic.
- Independent matrix proposals versus functional-pair proposals.
- Shared-native-V cache and post-RoPE K cache ablations separately.
- Appropriate SVD-LLM / low-rank KV baselines at matched deployed bytes and workload.

Report search cost, recovery cost, fitting cost, parameter count, actual cache bytes, total/peak memory, prefill latency, decode latency, task metrics, retention metrics, and independent audit outcomes. Use held-out contexts longer than calibration contexts to test RoPE-space transfer. Do not use tiny-model correctness tests as evidence of downstream improvement.

## 16. Artifacts, compatibility, and reproducibility

Pin model/tokenizer/dataset revisions and save the environment and hardware. Store:

```text
manifest.json / run_config.json   # arguments, versions, model revision, data identity
splits/                          # fit, guide, search, audit and retention identities
scaling_indices.json             # fixed trainable native directions per matrix
scaling/                         # fitted scaling.pt and scaling_config.json
trajectory/                      # gain checkpoints; no free A/B adapter weights
bases.pt / features.pt            # native and post-RoPE bases, latest statistics
search.jsonl                     # every screened/recovered/accepted proposal
reference_metrics.json
selected_structure.json          # retained indices per projection and key-cache space
audit_metrics.json
export/                          # full deployable model, compressed factors, key bases
benchmark.json / predictions.json
```

`scaling/` is not a standard PEFT adapter. It requires the saved basis provenance and source model to interpret. The self-contained `export/` is the supported deployment artifact; load it with `models.stripv3_model.load_export`.

The new schema is `stripv3-scaling-v2`. Earlier `stripv3-v1` free-A/B exports are rejected rather than silently treated as the revised method. Original `strip` exports and ordinary LoRA modes are unaffected. Partial fitting/search resume and importing a final ordinary LoRA as a scaling trajectory are not supported.

A research claim is warranted only if the revised method improves a clearly measured quality–deployment-cost trade-off or reduces search cost relative to strong controls. Neither interpretable directions nor low rank alone guarantees those outcomes.
