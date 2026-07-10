# LaTeX amendment proposal — explicit general-$m$ dynfield block emission

**Status:** awaiting Ian's approval (LaTeX-first; do not apply until approved).
**Section:** `\secref{tkfdp-dynfield}` (dynamic latent field, cap>2 covariation).
**Why now:** LF-3 of the dynfield port implements the size-$m$ block scorer
(`makeLatentFieldModel.blockLogLik`, the TS analogue of the reference
`emission.cluster_emission_per_theta`).  Per the LaTeX-first rule, the explicit
$m$-block emission equation should be in the spec before the TS lands.  Currently
the landed section gives only the **$m=2$** cherry-4case equation
(`eq:dynfield-cherry-4case`) and a one-sentence prose statement that the
$m$-column case "replaces the two-column outer products by per-column products …
the $2\times2$ no-jump/jump case structure is unchanged."  This proposal turns
that prose into an explicit equation.

The new equation is an exact generalization (no new modelling content): it
matches the reference `cluster_emission_per_theta` (`emission.py:506-528`,
per-site products `pi_prod`, `Sigma_prod`) and reduces to the landed
`eq:dynfield-cherry-4case` at $m=2$ and to the class-marginal singleton at $m=1$.

---

## 1. Passages to change

**(a) INSERT** — a new paragraph immediately AFTER `eq:dynfield-cherry-marg`
(main.tex line 6893, end of "The cap-2 cherry emission." paragraph), before
"The first (no-jump, no-jump) term carries …".

**(b) UPDATE** — the prose at main.tex lines 6938–6942, currently:

> The $\clusize$-column generalisation of \eqref{eq:dynfield-cherry-4case}
> replaces the two-column outer products by per-column products over the
> block (\eqref{eq:dynfield-clv-factor}); the $2 \times 2$ no-jump/jump
> case structure is unchanged.

→ replace the cross-reference so it points at the new explicit equation.

---

## 2. Proposed new text (full)

### (a) Insert after `eq:dynfield-cherry-marg`

```latex
\paragraph{The general $\clusize$-column block emission.}
For a block of $\clusize$ coupled columns $s = 1, \dots, \clusize$ with
classes $\siteclass_s$, write the cherry's leaf observations as
$\mathbf{X} = (X_1, \dots, X_\clusize)$ at one leaf and
$\mathbf{Y} = (Y_1, \dots, Y_\clusize)$ at the other.  The field-marginal
joint \eqref{eq:dynfield-J} and the post-jump joint \eqref{eq:dynfield-Jprime}
generalise to the block by replacing the two-class product with the product
over all $\clusize$ columns:
\begin{equation}
\fieldjoint^{(\siteclass_1, \dots, \siteclass_\clusize)}(z_1, \dots, z_\clusize)
= \sum_{\fieldsym} \fieldweight_{\fieldsym}\,
  \prod_{s=1}^{\clusize} \pifield{\siteclass_s}{\fieldsym}(z_s),
\label{eq:dynfield-block-J}
\end{equation}
\begin{equation}
\fieldjointpost^{(\siteclass_1, \dots, \siteclass_\clusize, \fieldsym_P)}(z_1, \dots, z_\clusize)
= w_{\fieldjoint}(\fieldsym_P)\,
  \fieldjoint^{(\siteclass_1, \dots, \siteclass_\clusize)}(z_1, \dots, z_\clusize)
+ w_{\eqm}(\fieldsym_P)\,
  \prod_{s=1}^{\clusize} \pifield{\siteclass_s}{\fieldsym_P}(z_s),
\label{eq:dynfield-block-Jprime}
\end{equation}
with the same weights \eqref{eq:dynfield-weights}.  Each $\fieldjoint$ remains
marginal-consistent: summing out any single column $z_s$ from
\eqref{eq:dynfield-block-J} returns the $(\clusize-1)$-column joint of the
remaining columns (and, summing out all but one, the class-marginal singleton
stationary \eqref{eq:dynfield-marginal-consistency}); hence no Sinkhorn
correction is needed at any block size.  The $\clusize$-column cherry emission
is then the same $2 \times 2$ no-jump / $\geq\!1$-jump sum as
\eqref{eq:dynfield-cherry-4case}, with the two leaf-column outer products
replaced by products over the whole block:
\begin{align}
\lefteqn{ P\bigl(\mathbf{X}, \mathbf{Y} \mid \siteclass_1, \dots, \siteclass_\clusize, t, \fieldsym_P\bigr) = } \nonumber \\
&\quad
  \beta(\fieldsym_P)^2 \,
  \prod_{s=1}^{\clusize} \cherrysig^{(\siteclass_s, \fieldsym_P)}(X_s, Y_s; t)
&& \text{[no-jump, no-jump]} \nonumber \\
&\;+\;
  \beta(\fieldsym_P)\bigl(1 - \beta(\fieldsym_P)\bigr)\,
  \Bigl[\, \prod_{s=1}^{\clusize} \pifield{\siteclass_s}{\fieldsym_P}(X_s) \Bigr]\,
  \fieldjointpost^{(\siteclass_1, \dots, \siteclass_\clusize, \fieldsym_P)}(\mathbf{Y})
&& \text{[no-jump, jump]} \nonumber \\
&\;+\;
  \bigl(1 - \beta(\fieldsym_P)\bigr)\beta(\fieldsym_P)\,
  \fieldjointpost^{(\siteclass_1, \dots, \siteclass_\clusize, \fieldsym_P)}(\mathbf{X})\,
  \Bigl[\, \prod_{s=1}^{\clusize} \pifield{\siteclass_s}{\fieldsym_P}(Y_s) \Bigr]
&& \text{[jump, no-jump]} \nonumber \\
&\;+\;
  \bigl(1 - \beta(\fieldsym_P)\bigr)^2\,
  \fieldjointpost^{(\siteclass_1, \dots, \siteclass_\clusize, \fieldsym_P)}(\mathbf{X})\,
  \fieldjointpost^{(\siteclass_1, \dots, \siteclass_\clusize, \fieldsym_P)}(\mathbf{Y})
&& \text{[jump, jump]} ,
\label{eq:dynfield-block-4case}
\end{align}
again averaged over the parent field $\fieldsym_P$ under its prior
$\fieldweight$ exactly as in \eqref{eq:dynfield-cherry-marg}.  At
$\clusize = 2$ this is \eqref{eq:dynfield-cherry-4case}; at $\clusize = 1$ the
field-marginal joint \eqref{eq:dynfield-block-J} is the class-marginal
singleton stationary, so \eqref{eq:dynfield-block-4case} reduces to the
single-column cherry emission $p_{\mbox{\tiny s-marg}}$.  The coupling between
columns of a block lives entirely in the jump terms, through the joint
\eqref{eq:dynfield-block-J}: when every $\pifield{\siteclass_s}{\fieldsym}$ is
the same across $\fieldsym$, $\fieldjoint$ factorises and the block columns are
independent.
```

### (b) Replace the prose at lines 6938–6942 with

```latex
The $\clusize$-column generalisation of \eqref{eq:dynfield-cherry-4case} is
\eqref{eq:dynfield-block-4case}: the two-column outer products are replaced by
per-column products over the block (\eqref{eq:dynfield-clv-factor}) and the
$2 \times 2$ no-jump/jump case structure is unchanged.
```

---

## 3. Why this is necessary

- **LaTeX-first for LF-3.** The size-$m$ block emission is the core of the
  dynfield port; the explicit equation must precede the TS implementation.
- **Removes the only place the spec left an equation implicit.** The landed
  section states the $m$-column form in prose; LF-3's `blockLogLik`,
  `eq:dynfield-block-J`/`-block-Jprime`/`-block-4case` is what the code computes
  per parent-field atom.  An explicit equation gives the implementation an exact
  target and the gates an exact reference.
- **No new modelling content.** It is the term-by-term generalization of the
  landed `eq:dynfield-cherry-4case` (per-column products), proven exact by the
  Hierarchical-Felsenstein factorization `eq:dynfield-clv-factor` already in the
  section, and it matches the reference `cluster_emission_per_theta`.

## 4. TypeScript / test / doc impact

- **TS (LF-3):** `ts/cluster/covariation-model.ts` `makeLatentFieldModel`
  (`maxBlockSize: Infinity`) — `BlockScorer.blockLogLik(cols)` =
  $\log \sum_{\fieldsym_P} \fieldweight_{\fieldsym_P}\,$`eq:dynfield-block-4case`,
  with `singletonLogLik` the $\clusize=1$ specialisation.  Helpers port
  `per_class_field_Q/P_half/cherry_sigma`, `jump_weights`,
  `field_marginal_joint`, `field_marginal_joint_per_theta`.
- **Tests:** (i) 4-case parity vs the Interp-2 Gillespie MC (port
  `test_math_precompute.py::test_cap2_4case…trajectory_MC`); (ii) **a new
  tree-level gate** — `blockLogLik` on a 3–4-leaf `History` vs an independent
  brute-force enumerating field atoms $\fieldsym$ at internal nodes × per-$(c,
  \fieldsym)$ GTR pruning (the equation's `eq:dynfield-clv-factor` recursion
  validated end-to-end, not just the leaf cherry).
- **Docs:** `doc/archive/proposals/latent-dynamic-field-cap-gt-2.md` (cross-reference the
  new equation labels); the LF plan in agent memory.

## 5. No other LaTeX changes

Only the insertion (a) and the one-sentence cross-reference update (b).  The
equation introduces three new labels (`eq:dynfield-block-J`,
`eq:dynfield-block-Jprime`, `eq:dynfield-block-4case`) and no new macros (all of
$\clusize, \fieldsym, \fieldweight, \pifield{}{}, \cherrysig, \fieldjoint,
\fieldjointpost, w_\fieldjoint, w_\eqm, \beta, \siteclass$ already exist).
