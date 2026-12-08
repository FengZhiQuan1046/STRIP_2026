# Interpretability protocol aligned with the NaNA reference

## Source and primary criterion

The local reference is *SVD as a Fast Interpretability Method for Transformers*, by Min Xue and Artur Andrzejak. Section 2.2, Equations (3)–(4), defines vocabulary projections. Appendix E.2 and Figure 9 give the semantic-labeling prompt and identify GPT-4o-mini as the judge. Appendix K.1 describes the highly interpretable subspace analysis. [Local reference PDF](../reference/5974_SVD_as_a_Fast_Interpretab.pdf)

For $W=U\Sigma V^\top$, the reference interprets the input-space right singular vector of the MLP up projection and the output-space left singular vector of the MLP down projection:

$$
s_i^{\mathrm{up}}=W_{\mathrm{emb}}v_i^{\mathrm{up}},
\qquad
s_j^{\mathrm{down}}=W_{\mathrm{emb}}u_j^{\mathrm{down}}.
$$

Both signs of each vector are inspected. For each sign, the most aligned vocabulary tokens form the semantic evidence. Figure 9 illustrates a 20-token list per sign. Appendix M.2 also examines top-100-token examples. A reproduction should record the chosen token count explicitly.

The reference judge supplies a short concept label and a semantic consistency rating. High means a clearly shared specific concept. Medium means a broad semantic theme. Low means unrelated meanings. Shared spelling or token structure alone is insufficient. A missing semantic theme can receive a null label or score.

For the signed results, report each side's rating. For the direction-level summary, count an up detector or down effector as highly interpretable when at least one sign receives High, and state this sign-aggregation convention explicitly. Report Up and Down separately before aggregating. Appendix K.1 considers highly interpretable up detectors and down effectors. Their independently decomposed component indices do not establish a pairing between Up component $i$ and Down component $i$.

## Applying the protocol to Qwen3

Qwen3 uses separate input embeddings and output-head weights. For a documented adaptation, project an Up detector through the input embedding matrix and a Down effector through the output LM head:

$$
s_i^{\mathrm{up}}=E_{\mathrm{in}}v_i^{\mathrm{up}},
\qquad
s_j^{\mathrm{down}}=W_{\mathrm{out}}u_j^{\mathrm{down}}.
$$

Record this departure from the reference's vocabulary-embedding formulation. SwiGLU gating remains active during functional interventions. The activation-dependent detector coefficient and the static singular vector provide different measurements.

## Status of the existing preliminary experiment

The current graph experiment evaluates vocabulary lists derived from the mean full-model logit difference after graph or member ablation. It uses a local Qwen3-4B judge and a shortened rating prompt. These are exploratory contextual readouts. They differ from the reference's static singular-vector vocabulary projection and GPT-4o-mini judging protocol.

The five keyword-defined concepts, concept AUROC, controlled negation contrasts, group ablations, and final-position patch-back quantify additional associations or intervention effects. They do not determine the primary reference-aligned semantic rating.

Existing numerical results remain associated with their original procedures. They must be labeled as exploratory contextual ratings or functional diagnostics. Reference-aligned member scores require a new evaluation using the static Up/Down projections and the documented judge. A local-judge result should identify its judge explicitly.

## Group-level interpretation

NaNA does not provide a semantic-score definition for arbitrary dependency-connected graphs. Group-level scoring therefore requires a declared extension. Keep the member-level reference ratings alongside any group extension.

A defensible extension fixes a context and compares:

- The reference-aligned static token lists of every member.
- The group's contextual token readout under a specified intervention.
- Same-size controls with matching layer and projection membership.
- Held-out reconstruction and ablation effects on target-token probability, rank, and task behavior.

Use the same semantic rubric on the group contextual readout and individual contextual readouts. Report this as a contextual group extension. Positive causal effects, a High group rating, and members with low static ratings are distinct findings. A claim that individually Low members form a semantically coherent group must expose all member ratings and the matched group evidence.

## Reporting requirements

| Quantity | Evidence | Report label |
| --- | --- | --- |
| Up detector semantic coherence | Static input-embedding projection of $\pm v_i$ | Reference-aligned member interpretation, with Qwen adaptation stated |
| Down effector semantic coherence | Static LM-head projection of $\pm u_j$ | Reference-aligned member interpretation, with Qwen adaptation stated |
| Local-Qwen ratings on ablation token lists | Contextual logit differences | Exploratory contextual token rating |
| Keyword-concept AUROC | Rule-defined labels and detector activations | Exploratory lexical association |
| Group ablation and patch-back | Changes in model outputs | Functional intervention diagnostic |
| Group semantic coherence | Explicit contextual group readout, semantic rubric, controls | Proposed group-level extension |

Reference-aligned interpretability, contribution magnitude, task importance, and safe prunability should each receive their own recorded measurement.
