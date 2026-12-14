# Verb-token projection energy

![Verb energy versus other token subsets](sigma_neutral_verb_token_overview.png)

![Individual verb curves](individual_verbs_overview.png)

## Fixed linguistic selection

Question: **Which body system protects the brain from getting bumped?**

Verbs: **protects (VBZ), getting (VBG), bumped (VBN)**. These are manually reviewed Penn Treebank-style tags for this exact question, not automatic tagger predictions. Getting is counted as a verbal auxiliary in a get-passive construction; bumped is the passive participle. Choice labels and the Answer: prompt marker are not question verbs. The annotation is fixed independently of projection scores.

## Measurement

$$E_i^{\mathrm{verbs}}=\frac{1}{3}\sum_{w\in\{\mathrm{protects,getting,bumped}\}}\sum_{t\in\mathrm{BPE}(w)}\alpha_{w,t}(\hat e_t^Tq_i)^2,\qquad\sum_t\alpha_{w,t}=1.$$

Every verb occurrence has equal total weight; overlapping BPE pieces share that weight in proportion to character overlap. In this input every selected verb is exactly one saved BPE token. All directions form the existing orthonormal basis, so each verb energy vector sums to about one. Each plotted point sums 5% of directions and each model/module curve averages layers equally.

Ranking, fixed input, token vectors and comparison curves are reused from the completed sigma-neutral experiment. Input embedding vectors are primary for Up and Down. No new inference, training or clustering occurs. The same GPU1 tmux execution policy is used. Raw arrays are saved through central ignored NPZ storage; CSV, JSON, reports and figures remain visible.

## Completed broad summaries

| Model | Module | Layers | Verb energy: first 5% | Verb energy: last 5% | First-bin verb / vocabulary enrichment |
|---|---|---:|---:|---:|---:|
| Qwen3-4B | up_proj | 36 | 5.15% | 4.95% | 0.975 |
| Qwen3-4B | down_proj | 36 | 5.16% | 4.89% | 0.970 |
| Qwen3-8B | up_proj | 36 | 5.07% | 4.95% | 1.010 |
| Qwen3-8B | down_proj | 36 | 4.97% | 4.94% | 0.991 |
| Qwen3-14B | up_proj | 40 | 5.07% | 5.01% | 1.009 |
| Qwen3-14B | down_proj | 40 | 5.08% | 4.92% | 1.010 |

These values describe this one fixed sentence. A leading peak, if present, shows geometric alignment with verb-token embeddings; it does not establish contextual grammar processing, a verb circuit or pruning safety. Layer averaging can conceal exceptions. Compare the individual verb curves before interpreting an average.

[Cross-layer summaries](cross_layer_summary.csv), [mean rank curves](mean_rank_curves.csv). Each model directory contains exact input text, annotated verb spans/token positions/weights, per-layer bin data and provenance.
