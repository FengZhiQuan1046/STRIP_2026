# Layer-wise token-category projection energy

Independent grammatical, TF-IDF and formatting category plots for all layers of Qwen3-4B, 8B and official 14B (the earlier proxy for requested 13B), both Up and Down. This uses cached exact-token results and the same fixed ARC input; no new model inference, gradient capture or clustering.

> Which body system protects the brain from getting bumped?

The prompt also includes four choices: the circulatory system; the nervous system; the skeletal system; the digestive system; and the Answer: marker.

## Annotation and measurement

- Manually reviewed Penn Treebank-style POS tags and explicitly defined main-clause roles are saved per model. This is not automatic tagger/parser output.
- Main subject head: system; full subject phrase: Which body system. Main direct-object head: brain; full object phrase: the brain. Body is an NN noun modifier. Choice fragments do not receive clause-subject roles.
- Getting is a passive auxiliary; bumped is a verbal participle. All four adjectives come from the answer choices. No adverbs occur: these figures show missing data explicitly and CSV energy values are null, not zero.
- Linguistic groups weight word occurrences equally, with character-overlap weights for BPE pieces. Formatting groups weight BPE positions equally; unique-ID control weights each ID equally.
- High TF-IDF uses the original word-score weights and top-five scores plus all cutoff ties (seven words here), from the original background training-prompt IDF. Question-only TF-IDF restricts this same selection and renormalizes.
- Groups intentionally overlap. Their energies must not be added to form an exclusive category partition.

With saved category position weights summing to one, $E_{G,\ell,b}=\sum_t w_{G,t}\sum_{i\in B_{\ell,b}}(\hat e_t^Tq_{\ell,i})^2$. All twenty rank bins sum to approximately one for a nonempty category. Figures show the highest-ranked 5% bin in each layer.

Directions are ranked by $|c_{\ell,i}|/\sigma_{\ell,i}$ separately in each layer. Token projections do not multiply by singular values. Normalized figures divide by the whole-vocabulary energy on the same directions.

## Independent figures

| Category | Scope | Exact selection | Energy by layer | Vocabulary-normalized |
|---|---|---|---|---|
| Verbs | question | protects, getting, bumped | [figure](figures/verbs_energy_by_layer.png) | [figure](figures/verbs_enrichment_by_layer.png) |
| Lexical verbs | question | protects, bumped | [figure](figures/lexical_verbs_energy_by_layer.png) | [figure](figures/lexical_verbs_enrichment_by_layer.png) |
| Verbal auxiliaries | question | getting | [figure](figures/auxiliaries_energy_by_layer.png) | [figure](figures/auxiliaries_enrichment_by_layer.png) |
| Main-clause subject heads | question | system | [figure](figures/subjects_energy_by_layer.png) | [figure](figures/subjects_enrichment_by_layer.png) |
| Complete main-clause subject phrase | question | Which, body, system | [figure](figures/subject_phrases_energy_by_layer.png) | [figure](figures/subject_phrases_enrichment_by_layer.png) |
| Main-clause direct-object heads | question | brain | [figure](figures/objects_energy_by_layer.png) | [figure](figures/objects_enrichment_by_layer.png) |
| Complete main-clause direct-object phrase | question | the, brain | [figure](figures/object_phrases_energy_by_layer.png) | [figure](figures/object_phrases_enrichment_by_layer.png) |
| Nouns | question and choices | body, system (x5), brain | [figure](figures/nouns_energy_by_layer.png) | [figure](figures/nouns_enrichment_by_layer.png) |
| Adjectives | choices | circulatory, nervous, skeletal, digestive | [figure](figures/adjectives_energy_by_layer.png) | [figure](figures/adjectives_enrichment_by_layer.png) |
| Adverbs | question and choices | No matching words in this fixed input. | [figure](figures/adverbs_energy_by_layer.png) | [figure](figures/adverbs_enrichment_by_layer.png) |
| Determiners | question and choices | Which, the (x5) | [figure](figures/determiners_energy_by_layer.png) | [figure](figures/determiners_enrichment_by_layer.png) |
| Prepositions | question | from | [figure](figures/prepositions_energy_by_layer.png) | [figure](figures/prepositions_enrichment_by_layer.png) |
| Function words | question and choices | Which, the (x5), from, getting | [figure](figures/function_words_energy_by_layer.png) | [figure](figures/function_words_enrichment_by_layer.png) |
| Lexical content words | question and choices | body, system (x5), protects, brain, bumped, circulatory, nervous, skeletal, digestive | [figure](figures/lexical_content_energy_by_layer.png) | [figure](figures/lexical_content_enrichment_by_layer.png) |
| High TF-IDF words | full prompt | protects, brain, getting, bumped, circulatory, nervous, skeletal | [figure](figures/high_tfidf_energy_by_layer.png) | [figure](figures/high_tfidf_enrichment_by_layer.png) |
| High TF-IDF words in the question | question | protects, brain, getting, bumped | [figure](figures/question_high_tfidf_energy_by_layer.png) | [figure](figures/question_high_tfidf_enrichment_by_layer.png) |
| Other linguistic words | question and choices | Which, body, system (x5), the (x5), from, digestive | [figure](figures/other_words_energy_by_layer.png) | [figure](figures/other_words_enrichment_by_layer.png) |
| Question words | question | Which, body, system, protects, the, brain, from, getting, bumped | [figure](figures/question_words_energy_by_layer.png) | [figure](figures/question_words_enrichment_by_layer.png) |
| Answer-choice words | choices | the (x4), circulatory, system (x4), nervous, skeletal, digestive | [figure](figures/choice_words_energy_by_layer.png) | [figure](figures/choice_words_enrichment_by_layer.png) |
| Prompt-format tokens | full prompt | ?[NL], A, : (x5), [NL] (x4), B, C, D, Answer | [figure](figures/formatting_tokens_energy_by_layer.png) | [figure](figures/formatting_tokens_enrichment_by_layer.png) |
| Punctuation and line-break tokens | full prompt | ?[NL], : (x5), [NL] (x4) | [figure](figures/punctuation_tokens_energy_by_layer.png) | [figure](figures/punctuation_tokens_enrichment_by_layer.png) |
| Answer-choice label tokens | full prompt | A, B, C, D | [figure](figures/choice_labels_energy_by_layer.png) | [figure](figures/choice_labels_enrichment_by_layer.png) |
| All input token positions | full prompt | Which, [SP]body, [SP]system (x5), [SP]protects, [SP]the (x5), [SP]brain, [SP]from, [SP]getting, [SP]bumped, ?[NL], A, : (x5), [SP]circ, ulatory, [NL] (x4), B, [SP]nervous, C, [SP]skeletal, D, [SP]digestive, Answer | [figure](figures/all_input_energy_by_layer.png) | [figure](figures/all_input_enrichment_by_layer.png) |
| Unique input token IDs | full prompt | Which, [SP]body, [SP]system (x5), [SP]protects, [SP]the (x5), [SP]brain, [SP]from, [SP]getting, [SP]bumped, ?[NL], A, : (x5), [SP]circ, ulatory, [NL] (x4), B, [SP]nervous, C, [SP]skeletal, D, [SP]digestive, Answer | [figure](figures/unique_input_energy_by_layer.png) | [figure](figures/unique_input_enrichment_by_layer.png) |

## Data and checks

[Category catalog](category_catalog.csv), [per-layer summaries](depth_summary.csv), [agreement checks](validation_checks.csv). Each model folder preserves word spans, POS/roles, exact BPE IDs/positions/weights, all category distributions over twenty bins in every layer, and their leading-bin subset.

The all-input curves reconstruct the original averages. Every prior verb curve and original TF-IDF curve is checked within absolute error 1e-6. Supported category weights sum to one and their rank-bin energies sum to one within 1e-3. Empty categories remain null and are excluded from statistics.

## Interpretation limits

This is one fixed question. Some categories contain one word, adjectives are choice words, and grammatical roles are question words. It cannot establish a task-wide or POS-wide law. Static token embeddings remain fixed across layers while the basis and ranking change. Curves do not measure contextual syntax, causal importance, DEU dependence or pruning safety.
