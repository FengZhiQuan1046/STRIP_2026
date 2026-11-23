# LoRA and KV Caches: A Taxonomy of Related Work

**Updated:** November 11, 2026.

This document organizes 15 papers by the problem they address. Descriptions are based on paper abstracts, selected method sections, and author-maintained resources consulted during this review. It is a research-positioning guide, not a reproduction study or an exhaustive novelty assessment. Years refer to the first public version unless otherwise stated. Proposed comparisons and implications for this project are our analysis, not claims attributed to the cited authors.

## 1. Problem definitions and taxonomy

LoRA reduces the number of trainable parameters used for adaptation. A KV cache stores input-dependent key and value states for autoregressive inference. Sharing pretrained weights does not imply that different adapters produce interchangeable caches: upstream adapter updates can change the hidden states supplied to later K/V projections.

The following objectives should be distinguished:

- **Token-axis compression:** store fewer KV positions, replace a span with learned memory states, or add compact restoration states.
- **Feature-axis compression:** store lower-dimensional coordinates for each cached position.
- **Precision reduction:** represent cache entries with fewer bits.
- **Cross-adapter sharing:** avoid storing or recomputing duplicated context state across adapters.
- **Cache management:** decide which adapters and cache blocks reside in device memory.

| Category | Research question | Main mechanism | Representative papers |
|---|---|---|---|
| A. Learned compression and quality recovery | How can a model preserve behavior under a restricted cache? | Conditional adapters, compressed-memory learning, distillation, restoration | Compressed Context Memory; KV-Distill; Quality Recovery; RestoreKV; RIFT |
| B. Learned cache selection | Which prompt KV positions will future responses need? | Learned lookahead tokens and selectively activated LoRA | LookaheadKV |
| C. Cache-compatible adapter activation | How can an adapter switch reuse an existing prefix cache? | Restrict adaptation to tokens at or after an invocation boundary | Activated LoRA; aLoRA serving |
| D. Cross-adapter/model reuse | How can multiple model variants avoid redundant prefix storage and computation? | Shared base and low-rank components, precomputation, selective recomputation | LRAgent; ForkKV; PReCache; DroidSpeak |
| E. Serving resource management | Which LoRA weights and KV blocks should remain on the GPU? | Dependency-aware caching and cost-based swapping | ELORA |
| F. Representation compression and memory analysis | Which KV dimensions are redundant, and when does parameter memory complement context memory? | Low-rank projection or controlled document-cache eviction | Palu; Rethinking LoRA Memory |

Categories overlap. RIFT includes both cache selection and adapter training. DroidSpeak is broader than LoRA. Palu uses low-rank factorization, which should not be equated with training a LoRA update.

## 2. Category A: Learned compression and quality recovery

### A1. Compressed Context Memory for Online Language Model Interaction

**Sources:** [Paper, 2023; ICLR 2024](https://arxiv.org/abs/2312.03414); [author project page](https://janghyun1230.github.io/memory/).

**Problem.** Online interaction produces an expanding context whose KV storage and attention costs grow over time.

**Method.** A conditional LoRA learns to compress accumulated context key/value information into compact memory. The training formulation parallelizes the recursive compression procedure, and the method is evaluated on interaction and streaming settings.

**Role of LoRA.** LoRA parameterizes the learned compression behavior while the pretrained backbone is not fully fine-tuned.

**Compression axis.** The number of memory positions representing the context, rather than simply the numerical precision or feature dimension of every original KV entry.

**Relevance.** This is direct prior work on using adapters to construct compressed context memory. A DEU-guided method must establish an advantage beyond learning a compression adapter.

### A2. KV-Distill: Nearly Lossless Learnable Context Compression for LLMs

**Source:** [Paper, 2025](https://arxiv.org/abs/2503.10337).

**Problem.** A compressed representation of a long context must support future questions without knowing those questions when the context is compressed.

**Method.** Treat compressed-cache and uncompressed-cache execution as a student–teacher pair. Train a parameter-efficient adapter using a KL-type objective on generated-output distributions. The framework supports compression of context spans in a question-independent manner.

**Role of adaptation.** Learn model behavior compatible with the shorter context representation. The abstract specifies parameter-efficient adapters; exact adapter configuration should be taken from the experimental implementation when reproducing a baseline.

**Compression axis.** Context representation length. It is not equivalent to per-head feature projection.

**Relevance.** Full-cache distillation is an established training strategy. Its use alone does not demonstrate the value of DEU analysis. Compare the same fidelity objective with and without DEU-guided decisions.

### A3. Quality Recovery for Quantized KV Caches via Low-Rank Attention Adaptation

**Source:** [Paper, 2026](https://arxiv.org/abs/2609.04263).

**Problem.** Low-bit KV formats introduce model- and quantizer-dependent quality degradation.

**Method.** Keep the quantizer fixed and distill floating-cache behavior into low-rank Q/K/V projection updates. The student executes a physically packed incremental cache during training.

**Role of low-rank adaptation.** Compensate for a specified cache format through attention-projection updates, rather than redesign the cache format itself.

**Compression axis.** Numerical precision.

**Important qualification.** The paper evaluates perplexity and retrieval separately; recovering perplexity does not necessarily recover long-context retrieval.

**Relevance.** This is a direct baseline for adapting weights to cache compression. A sigma-plus-LoRA approach should be compared with ordinary low-rank recovery at matched trainable parameters and compute.

### A4. RestoreKV: Recovering Full-Cache Behavior Under Aggressive Query-Agnostic KV Cache Eviction

**Sources:** [Paper, 2026](https://arxiv.org/abs/2608.01247); [author repository](https://github.com/cvsp-lab/RestoreKV).

**Problem.** Selecting a small subset of original KV positions can discard information needed by later queries.

**Method.** After context prefill, a few learned restore tokens attend to the full cache in a LoRA-adapted pass. Their resulting cache complements the retained original entries. Restore entries consume part of the same total KV budget. Adapters are disabled for subsequent queries and decoding.

**Training signal.** Parameter-efficient self-distillation from a frozen full-cache model.

**Role of LoRA.** Generate context-dependent restoration states in a one-time cache-construction pass.

**Compression axis.** A mixture of selected original positions and learned replacement information.

**Relevance.** A proposed residual or compensation cache should be compared with learned restoration under the same total budget, including the extra states and construction cost.

### A5. RIFT: KV Cache Compression for Draft Models with Complementary Compressibility Training

**Sources:** [Author project page, 2026](https://research.nvidia.com/labs/nemotron/rift/); [paper](https://arxiv.org/abs/2610.31098).

**Problem.** Compressing the draft model's cache in speculative decoding can reduce the number of proposed tokens accepted by the target model.

**Method.** Combine importance-selected positions with recent tokens, with static or refreshed selections. Complement this with compression-aware distillation: train LoRA draft adapters under restricted attention while varying compression ratios across examples.

**Role of LoRA.** Adapt the draft model to the restricted context available under cache compression.

**Compression axis and setting.** Token selection for a speculative-decoding draft model.

**Relevance.** This supports studying compression during adapter training. Acceptance length and speculative throughput must not be treated as interchangeable with standalone answer quality.

## 3. Category B: Learned cache selection

### B1. LookaheadKV: Fast and Accurate KV Cache Eviction by Glimpsing into the Future without Generation

**Sources:** [Paper, 2026](https://arxiv.org/abs/2603.10899); [method text](https://arxiv.org/html/2603.10899v1).

**Problem.** Future-response attention can improve prompt-KV selection, but explicitly generating a surrogate response incurs additional prefill overhead.

**Method.** Append learned lookahead tokens and activate lookahead LoRA modules on those tokens. Train them to predict importance distributions obtained from actual future responses, enabling eviction without explicit draft generation at inference.

**Role of LoRA.** Parameterize an importance estimator, rather than directly factorize all cached K/V states.

**Compression axis.** Prompt-token eviction at prefill time.

**Relevance.** This is a close comparison for using output-dependent supervision to estimate information importance. Token importance, adapter-component importance, and cache-coordinate importance are different quantities and require separate interventions and cost accounting.

## 4. Category C: Cache-compatible adapter activation

### C1. Activated LoRA: Fine-tuned LLMs for Intrinsics

**Sources:** [Paper, 2025](https://arxiv.org/abs/2504.12397); [author repository](https://github.com/IBM/activated-lora).

**Problem.** Applying an ordinary adapter to an existing conversation generally changes the prefix states, requiring prefix-cache recomputation.

**Method.** Activate the adapter only at and after an invocation boundary. Earlier tokens are processed with base weights, making their cache reusable between compatible execution paths.

**Role of LoRA.** A token-dependent activation architecture trained for this execution pattern.

**Primary saving.** Avoided prefix recomputation during adapter switching; the method does not inherently reduce the bytes of each KV entry.

**Relevance.** Cache compatibility is obtained by restricting where adaptation occurs. Compare this restriction with methods that adapt the entire prefix and subsequently approximate or reconstruct its cache.

### C2. Efficient Multi-Adapter LLM Serving via Cross-Model KV-Cache Reuse with Activated LoRA

**Source:** [Paper, 2025](https://arxiv.org/abs/2512.17910).

**Problem.** An inference engine must expose aLoRA's reusable-prefix property through correct cache indexing and execution.

**Method.** Extend vLLM with base-aligned block hashing and activation-aware masking to support cache reuse and dynamic adapter activation across multi-adapter pipelines.

**Role of LoRA.** The system uses aLoRA's cache-compatible prefix semantics.

**Relevance.** Mathematical reuse must be realized through physically shared cache blocks. Report actual resident memory, prefill latency, and decode latency rather than only tensor-size estimates.

## 5. Category D: Cross-adapter and cross-model reuse

### D1. LRAgent: Efficient KV Cache Sharing for Multi-LoRA LLM Agents

**Source:** [Paper, 2026; ICML 2026](https://arxiv.org/abs/2602.01053).

**Problem.** Multiple specialized agents repeatedly build caches for the same context despite sharing a pretrained backbone.

**Method.** Separate a shared base component from an adapter-dependent component and store the latter in low-rank form. A shared-A architecture additionally permits sharing the low-rank cache. Flash-LoRA-Attention reorders computation to avoid materializing the low-rank contribution at full width.

**Role of LoRA.** Its factorization determines the cache decomposition and the conditions for low-rank sharing.

**Key assumptions to inspect.** Differences in layer inputs across adapters, shared-A constraints, and the implementation cost of reconstructing adapter contributions.

**Relevance to Separable Adapter Caches.** Base-plus-low-rank splitting and shared-A low-rank-cache sharing are existing mechanisms. Any additional claim must concern a distinct treatment of drift, independently trained adapters, or the storage–quality frontier.

### D2. ForkKV: Scaling Multi-LoRA Agent Serving via Copy-on-Write Disaggregated KV Cache

**Source:** [Paper, 2026](https://arxiv.org/abs/2604.06370).

**Problem.** Adapter-dependent cache divergence prevents ordinary prefix caching from removing redundant memory allocation across agents.

**Method.** Physically separate shared and agent-specific cache components. Use copy-on-write management, a DualRadixTree structure, and a ResidualAttention kernel that reconstructs contributions inside on-chip memory.

**Role of LoRA.** Low-rank updates expose the small adapter-specific part of the disaggregated representation.

**Relevance.** This provides both a cache-decomposition and systems baseline. A drift-correction method should demonstrate quality improvement at matched bytes and account for reconstruction latency.

### D3. PReCache: Efficient KV Cache Sharing for Multi-LoRA Agents via Low-Rank Precomputation and Neutral Reconstruction

**Source:** [Paper, 2026](https://arxiv.org/abs/2609.34054).

**Problem.** Sequential agents repeat prefill, while directly reusing a previous agent's adapted states can weaken the current adapter's role-specific behavior.

**Method.** PreLRShared precomputes compact agent-specific low-rank caches when shared context is first processed. ReBaseShared reconstructs the shared base component from adapter-free hidden states. The paper describes execution schemes for sequential and concurrent serving.

**Role of LoRA.** Supplies compact agent-specific cache contributions; the framework is described as training-free for the adapters.

**Costs to inspect.** Precomputation across adapters, retained per-agent state, neutral-reconstruction work, and serving concurrency.

**Relevance.** Neutral reconstruction is a direct alternative to learned drift restoration. Compare both under the same context, adapters, storage budget, and prefill compute.

### D4. DroidSpeak: KV Cache Sharing for Cross-LLM Communication and Multi-LLM Serving

**Source:** [Paper, first public version 2024](https://arxiv.org/abs/2411.02820). Titles differ across versions; this document uses the arXiv page title consulted.

**Problem.** Different model variants with the same architecture process a common prefix but cannot freely interchange all cache states.

**Method.** Reuse cache at many layers and selectively recompute a subset. Pipeline cache loading with layerwise recomputation.

**Role of LoRA.** LoRA is not required by the core mechanism; the scope includes model variants with compatible architectures.

**Relevance.** Selective recomputation is an alternative to coding the difference between model states. Compare at matched prefill compute or latency, not solely at a stated compression ratio.

## 6. Category E: Serving resource management

### E1. ELORA: Efficient LoRA and KV Cache Management for Multi-LoRA LLM Serving

**Source:** [Author-hosted paper, HPCA 2026](https://www.cse.ust.hk/~weiwa/papers/elora-hpca26.pdf).

**Problem.** Independently managing adapter weights and KV entries ignores their usage dependencies and can cause inefficient GPU residency and swapping.

**Method.** A dependency-aware cache manager tracks LoRA/KV dependencies in a unified caching pool. A performance-driven swapper selects transfers using a common cost model.

**Role of LoRA.** Adapter weights are resident or swapped objects associated with particular cache entries.

**Relevance.** This is a serving-management baseline, rather than a direct method for DEU-guided compression or approximate cross-adapter cache reconstruction. It matters when evaluating an end-to-end multi-adapter service.

## 7. Category F: Low-rank representations and complementary memory

### F1. Palu: Compressing KV-Cache with Low-Rank Projection

**Sources:** [Paper, 2024; ICLR 2025](https://arxiv.org/abs/2407.21118); [author repository](https://github.com/shadowpa0327/Palu).

**Problem.** Token selection and quantization do not directly exploit redundancy across KV feature dimensions.

**Method.** Factorize projections, cache lower-dimensional intermediate states, and reconstruct or fuse the necessary computations. The design includes decomposition granularity, rank search, quantization compatibility, and optimized kernels.

**Role of LoRA.** The core cache representation is based on projection factorization, not ordinary LoRA training; the paper also evaluates integration with LoRA fine-tuning.

**Compression axis.** Feature dimension, optionally combined with precision reduction.

**Relevance.** This is a necessary representation baseline for learned K/V subspaces. Compare fixed compression, generic adaptation after compression, and DEU-guided joint adaptation at matched deployed bytes.

### F2. Rethinking LoRA Memory Through the Lens of KV Cache Compression

**Source:** [Paper, 2026](https://arxiv.org/abs/2606.05698).

**Problem.** How does document knowledge stored in adapter parameters interact with document information retained in the KV cache?

**Method.** Train document-specific adapters, progressively evict document KV states, and compare adapter contribution, supervision, and activation timing in document QA.

**Reported finding.** In the studied setting, document LoRA contributes more under aggressive cache removal. The paper reports stronger gains when the base model encodes the document and the adapter is applied during answer generation.

**Role of LoRA.** A complementary parameter-side memory channel, rather than necessarily a compressor of activation coordinates.

**Relevance.** Distinguish recovering missing document knowledge from improving the compressibility of representations. Full-cache controls and encode-time versus decode-time activation help separate these explanations.

## 8. Exact decomposition versus approximate sharing

Use row-vector token states. Let X be the base model's input to a projection and X' the corresponding adapter-model input. With an additive update AB,

$$
X'(W+AB)=XW+(X'A)B+(X'-X)W.
$$

The terms are the base projection, the direct adapter write, and the hidden-state drift projected through W. This identity is exact before any positional transformation; applying it to stored post-RoPE keys requires applying the appropriate position-dependent rotation to the key terms.

The low-rank write is exactly factorized. Replacing an adapter's X'W with a shared XW additionally requires handling or accepting the drift. Shared-A alone does not make X'A identical across arbitrary adapter executions when X' differs. Compatibility can instead come from constrained activation, approximate state similarity, neutral reconstruction, or selective recomputation. These conditions should be stated separately.

## 9. Research positioning and required comparisons

### 9.1 DEU-guided adaptation and KV compression

The proposed question is whether task-sensitive native/adapter components can guide weight updates and cache-subspace selection more effectively than generic compression-aware adaptation.

Minimum controls:

1. Ordinary LoRA with a full cache.
2. Ordinary LoRA followed by fixed cache compression.
3. Joint adapter/cache training with identical teacher losses but no DEU guidance.
4. Energy, label-gradient, intervention-confirmed, and random guidance at matched probing/search cost.
5. Native-strength-only, LoRA-only, and combined updates at matched parameter and optimization budgets.
6. Compression-specific baselines: Palu for feature compression; KV-Distill for learned context compression; Quality Recovery for quantization-aware recovery; RestoreKV for restoration states.

These baselines operate on different compression axes. Compare total storage and workload rather than equating retained-token percentage with feature rank or bit width. The project must define how adapter-component importance maps to cache-coordinate decisions; matching indices is not a valid mapping by itself.

### 9.2 Separable Adapter Caches

The local [claude_ver1 proposal](claude_ver1.pdf) investigates shared context-dependent sketches and static adapter-specific decoders. This is a proposed method, not an established result.

Direct comparisons include LRAgent, ForkKV, PReCache, aLoRA, selective recomputation, and a shared compressed pool without adapter-specific decoding. Ablations should compare stored adapter coefficients against decoded coefficients, omitted drift against reconstructed drift, shared-A against independent adapters, and sketch-only against sketch-plus-innovation storage.

Count static decoder weights, shared supplementary state, activation-time buffers, and the number of concurrently active adapters. A 1/n amortization of shared per-context storage does not establish 1/n scaling of total resident memory. An optional token-specific innovation code restores a per-adapter storage term.

## 10. Evaluation checklist

| Dimension | What must be reported |
|---|---|
| Compression axis | Token count, feature width, precision, or duplicated adapter copies |
| Memory | KV state, projections/decoders, restoration states, coefficients, metadata, active buffers, and adapter weights |
| Quality | Task metrics, retrieval, perplexity, and output divergence where applicable; these are not substitutes |
| Offline cost | Adapter training, calibration, probing, rank search, and teacher passes |
| Runtime cost | Prefill/TTFT, decode latency, throughput, extra passes, reconstruction, and transfers |
| Workload | Context/output length, batch size, adapter count, and concurrent adapter count |
| Compatibility | Ordinary versus specially trained adapters, GQA, RoPE, positional alignment, and kernel support |
| Data protocol | Separate fitting, calibration/selection, and final evaluation data |

A useful reading order is LRAgent → PReCache → Activated LoRA for sharing assumptions; Palu → KV-Distill → Quality Recovery for compression/adaptation; and LookaheadKV → RestoreKV → Rethinking LoRA Memory for learned importance, restoration, and mechanism analysis.
