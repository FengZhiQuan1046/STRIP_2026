# How DEU dependencies are computed

This document describes the calculations in the preliminary reasoning circuit experiment. The full model variant screens Q, K, V, O, Up, and Down projections. The Up/Down variant restricts screening and interventions to the two MLP projections.

## 1. Detector coefficient and calibration shortlist

For a linear projection $W=U\Sigma V^\top$, denote a DEU by $i=(\ell,m,k)$, where $\ell$ is the layer, $m$ the projection, and $k$ the singular-component index. For prompt $x$ at position $p$, define

$$
d_i(x,p)=\sigma_i v_i^\top z_m(x,p),
\qquad
Wz_m(x,p)=\sum_i u_i\,d_i(x,p).
$$

Here $z_m$ is the projection input. The sum ranges over DEUs in that projection, and the module bias is separate. Ablating a source DEU subtracts its live contribution $u_i d_i(x,p)$ from the source projection output at every prompt position. Downstream activations are recomputed by the model.

The answer margin is

$$
M(x)=f_{y(x)}(x)-\log\sum_{a\in\mathcal A(x)\setminus\{y(x)\}}\exp f_a(x),
$$

where $f_a$ is the logit for answer option $a$ and $y(x)$ is the correct option. Let $g_m(x,p)$ be the gradient of $M$ with respect to the projection output. For each prompt, the shortlist uses an average of two terms:

$$
\begin{aligned}
s_i(x)
&=\frac12\left[
 \left(\sigma_i v_i^\top \overline{z}_m(x)\right)
 \left(u_i^\top\overline{g}_m(x)\right)
 +d_i(x,p_{\rm last})\,u_i^\top g_m(x,p_{\rm last})
\right],\\
a_i&=\left|\frac{1}{|\mathcal C|}\sum_{x\in\mathcal C}s_i(x)\right|.
\end{aligned}
$$

Bars denote averages over non-padding prompt positions. $\mathcal C$ is the task's calibration set. The implementation retains the three DEUs with the largest $a_i$ per layer and projection for that task. The two averages in the first term are computed before multiplying.

## 2. Initial correlation and path

For each shortlisted DEU, collect its **clean final-position detector** across the same calibration prompts,

$$
\mathbf d_i=(d_i(x,p_{\rm last}))_{x\in\mathcal C},
\qquad
\mathbf c_i=\mathbf d_i-\overline{\mathbf d_i}\mathbf 1.
$$

The initial edge weight from $i$ in layer $\ell$ to $j$ in layer $\ell+1$ is

$$
r_{ij}=
\left|\frac{\mathbf c_i^\top\mathbf c_j}
{\max(\|\mathbf c_i\|_2,10^{-12})\max(\|\mathbf c_j\|_2,10^{-12})}\right|.
$$

This is the absolute Pearson correlation when both vectors are nonconstant and above the normalization floor. Constant vectors contribute zero. The absolute value treats positive and negative co-variation equally.

To select a path with one DEU per layer, normalize each node's salience within its layer and maximize the sum of node and edge scores using dynamic programming:

$$
\hat a_i=\frac{a_i}{\max_{k\in\mathcal V_\ell} a_k+10^{-12}},
\qquad
\pi_{\rm initial}
=\underset{\pi=(i_0,\ldots,i_{L-1})}{\arg\max}
\left[
\sum_{\ell=0}^{L-1}\hat a_{i_\ell}
+0.35\sum_{\ell=0}^{L-2}r_{i_\ell i_{\ell+1}}
\right].
$$

$\mathcal V_\ell$ is the layer's shortlist and $L$ is the number of layers. Correlation is a screening statistic. The next stage measures the effect of an intervention.

## 3. Causal refitting

Each layer keeps two candidates at the projection chosen by the initial path. The candidates are the original node and the highest-salience alternative in the same projection. For an edge $i\to j$, the directed effect on the downstream detector is

$$
\Delta_{i\to j}(x)
=d_j^{(-i)}(x,p_{\rm last})-d_j^{(0)}(x,p_{\rm last}),
$$

where $(-i)$ denotes an all-position ablation of $i$, and $(0)$ denotes the original model. The effect may include intervening operations in the model.

The refit uses the first three calibration prompts for the task, denoted by $\mathcal C_3$. It ranks measured effects relative to the target detector's clean scale:

$$
\begin{aligned}
R_j(\mathcal X)
&=\max\left(10^{-8},\sqrt{\frac1{|\mathcal X|}
  \sum_{x\in\mathcal X} [d_j^{(0)}(x,p_{\rm last})]^2}\right),\\
w_{i\to j}
&=\log\left(1+
\frac{\frac1{|\mathcal C_3|}\sum_{x\in\mathcal C_3}
           |\Delta_{i\to j}(x)|}
     {R_j(\mathcal C_3)}\right).
\end{aligned}
$$

The refitted path maximizes the sum of $w_{i\to j}$ over adjacent-layer edges. This stage uses measured intervention weights and does not add the initial correlation or node salience to the path objective.

## 4. Held-out edge criterion

For the refitted edge $i\to j$, $\tilde i$ is the unused source candidate at the same layer and projection. The target $j$ is held fixed. On the first four evaluation prompts $\mathcal H_4$, compute

$$
e_{ij}(x)=\frac{|\Delta_{i\to j}(x)|-|\Delta_{\tilde i\to j}(x)|}
                {R_j(\mathcal H_4)}.
$$

The report counts the edge as passing when both conditions hold:

$$
\frac14\sum_{x\in\mathcal H_4}e_{ij}(x)>0.01,
\qquad
\sum_{x\in\mathcal H_4}\mathbf 1[e_{ij}(x)>0]\ge 3.
$$

The initial path is checked with the same thresholds using a same-site alternative from the shortlist. This is an exploratory comparison against a matched intervention. The report presents the passing-edge count and the longest contiguous segment separately from the full-depth candidate path.

## 5. Group-level output effect

For a selected group $G$, the causal-effect plot reports the mean answer-margin drop on the task's held-out prompts $\mathcal H$:

$$
\operatorname{Drop}(G)=\frac1{|\mathcal H|}\sum_{x\in\mathcal H}
\left[M^{(0)}(x)-M^{(-G)}(x)\right].
$$

The initial-path plot compares $\operatorname{Drop}(G)$ with the mean across three same-layer, same-projection control groups and with $\max_{i\in G}\operatorname{Drop}(\{i\})$. The refit table separately reports the excess over the sum of single removals, $\operatorname{Drop}(G)-\sum_{i\in G}\operatorname{Drop}(\{i\})$. These output-space quantities measure the effect of removing a group and are separate from detector correlation and edge strength.

## Code and raw results

- [Calibration shortlist and initial path](deu_circuits.py)
- [Causal refitting](deu_circuit_semantics.py)
- [Held-out edge and group summary](report_deu_circuits.py)
- [Full-projection experiment report](results/20261207_013906_reasoning_deu_circuits/report.md)
- [Up/Down experiment report](results/20261207_033628_reasoning_deu_circuits_up_down/report.md)

The per-model `screen/` files store detector coefficients and margin proxies. `paths.json` stores initial paths, `causal.json` stores initial-path interventions, and `causal_refit.json` stores the calibration edge measurements, refitted paths, and held-out edge measurements.
