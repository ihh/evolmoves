# Proposal: LaTeX amendment for LF-0 — the cap-`m` dynamic latent-field covariation model

_Status: **PROPOSAL ONLY — awaiting approval, no `main.tex` edit.** No `main.tex` edit made, staged,
or committed._
_Written 2026-06-29.  Follows the CLAUDE.md spec-process rule (propose → approve → apply LaTeX →
update TS).  This amendment is purely **additive**: a new `\subsection` at the end of the existing
`\secref{tkfdp}` appendix.  It changes no existing text._

The dynfield plan/scope is already approved (see `doc/archive/proposals/latent-dynamic-field-cap-gt-2.md`,
"RECONCILIATION UPDATE" 2026-06-29).  This document drafts the actual LaTeX text for Ian to approve
before it is applied.  The math is taken verbatim from `~/tkf-dp/docs/dynfield_math.md` §§1–4,
`~/tkf-dp/src/tkfdp/coupling/dynfield/{emission.py, dp_field.py}`, and cross-checked numerically
(spectrum / closed form / detailed balance, see §4 below).

---

## 1. The verified insertion point

The TKF-DP appendix `\section{Coevolutionary column clustering — cap-2 approximation to the TKF-DP}`
(`\seclabel{tkfdp}`, line 5812) runs to the end of its last subsection
`\subsection{Separable tempering of the coupling factor}` (`\seclabel{tkfdp-tempering}`), whose body
ends at **line 6655**.  Blank lines 6656–6659 follow, then the next top-level section begins:

```
6660  \section{The MixDom generalised Phylo-HMM}
6661  \seclabel{mixdom}
```

**Recommended insertion: a NEW `\subsection` inserted just before line 6660** (i.e. in the blank
region at lines 6656–6659, after the tempering subsection's body and before
`\section{The MixDom...}`).  This makes the dynamic latent field the final subsection of the TKF-DP
appendix, which is correct: it is the cap-`m` generalisation of the cap-2 material in the same
section.  Proposed label: **`\seclabel{tkfdp-dynfield}`**.

The dynfield content mirrors the cap-2 subsection structure and notation:
- It reuses the section-local macros declared for `\secref{tkfdp}` at lines 339–351 (`\siteclass`,
  `\nclasses`, `\columnpartition`, `\dpconcentration`, `\pottsmat`, `\qsingleclass`, `\classpair`,
  `\dpdensity`) and the global `\eqm`, `\submat`, `\columnprob`, `\obsalph`, `\felsmx`.
- It declares its own additional section-local symbols via `\providecommand` (mirroring the MixDom /
  MixFrag precedent), so the global preamble is untouched.
- It cross-references the cap-2 pair CTMC (`\secref{tkfdp-pair-ctmc}`), the joint target
  (`\secref{tkfdp-joint-target}`), the reduction (`\secref{tkfdp-reduction}`), the separable
  tempering (`\secref{tkfdp-tempering}`), the Felsenstein algorithm (`\secref{felsenstein}`), and the
  Ewens prior `\eqref{eq:tkfdp-crp-ewens}`.

---

## 2. The proposed new subsection text (full)

> Cross-reference labels to confirm at apply time: `\secref{tkfdp-pair-ctmc}`,
> `\secref{tkfdp-joint-target}`, `\secref{tkfdp-reduction}`, `\secref{tkfdp-tempering}`,
> `\secref{felsenstein}`, `\eqref{eq:tkfdp-crp-ewens}`, `\eqref{eq:tkfdp-coupling-excess}` — all confirmed
> present in the current `main.tex`.  The `\cite` key `\cite{LargeHolmes2026tkfdp}` is the one already
> used throughout `\secref{tkfdp}`; an Ewens/CRP allelic-partition cite (`\cite{Ewens1972}`) is also
> already in the bibliography.

```latex
\subsection{The dynamic latent field --- cap-$m$ coevolution by a categorical mediator}
\seclabel{tkfdp-dynfield}

\providecommand{\fieldalph}{\Theta}
\providecommand{\fieldsym}{\theta}
\providecommand{\nfield}{L}
\providecommand{\fieldweight}{\rho}
\providecommand{\fieldconc}{\alpha_{\mathrm{field}}}
\providecommand{\fieldrate}{\rho_{\mathrm{chain}}}
\providecommand{\fieldgen}{Q_{F}}
\providecommand{\fieldtrans}{P_{F}}
\providecommand{\pifield}[2]{\eqm^{(#1, #2)}}
\providecommand{\Qfield}[2]{\submat^{(#1, #2)}}
\providecommand{\Pfield}[2]{P^{(#1, #2)}}
\providecommand{\cherrysig}{\Sigma}
\providecommand{\fieldjoint}{J}
\providecommand{\fieldjointpost}{J'}
\providecommand{\clusize}{m}
\providecommand{\occset}{\mathcal{O}}

The cap-2 pair CTMC of \secref{tkfdp-pair-ctmc} couples exactly two
columns through a single shared Potts matrix $\pottsmat$, and its
per-block state space grows as $k^{\,|C|}$ with cluster size $|C|$, so
the cap-2 restriction is forced on the joint target
\eqref{eq:tkfdp-joint-target} for tractability.  This subsection
specifies an alternative coupling likelihood --- the \emph{dynamic
latent field} variant of the TKF-DP \cite{LargeHolmes2026tkfdp} --- that
admits coevolving blocks of \emph{any} size $\clusize \geq 2$ with a
joint Felsenstein cost \emph{linear} in $\clusize$, by introducing a
small categorical mediator (the ``field'') that renders the coupled
columns conditionally independent given its trajectory.  At $\clusize =
2$ it is a \emph{peer} of the cap-2 Potts coupling --- it represents the
same family of pair joints (those of bounded nonnegative rank) but in a
different parameterisation, and is \emph{not} bit-identical to
\eqref{eq:tkfdp-pair-stationary}.  Everything outside the per-block
substitution likelihood --- the CRP partition prior (Ewens,
\eqref{eq:tkfdp-crp-ewens}, now with blocks of any size so the general
$(|C|-1)!$ factors return), the joint-target composition
\eqref{eq:tkfdp-joint-target}, the separable coupling-excess tempering of
\secref{tkfdp-tempering} --- carries over unchanged with $\Delta_{\coupterm}$
defined block-wise.

\paragraph{Categorical mediator.}
Any joint distribution $p(x, y)$ over two finite-alphabet sites factors
through a latent categorical variable $\fieldsym$ as $p(x, y) =
\sum_{\fieldsym} \fieldweight_{\fieldsym}\, a_{\fieldsym}(x)\,
b_{\fieldsym}(y)$, with $x \perp y \mid \fieldsym$; the minimal cardinality
of $\fieldsym$ is the nonnegative rank of $p$ (equal to $1$ iff $x \perp
y$).  A coupling edge \emph{is} a hidden common cause.  The dynamic
latent field lifts this from a per-pair static mediator to a single
\emph{shared} mediator that evolves down the tree as a small CTMC and
decouples a whole block of columns; conditioning on its trajectory makes
all columns in the block conditionally independent, so the block
Felsenstein factorises over columns and never forms the $k^{\,\clusize}$
joint state.

\paragraph{Field selector CTMC (F81-on-DP).}
The mediator is a field-valued process $\fieldsym(t)$ on the field
alphabet $\fieldalph = \{1, \ldots, \nfield\}$ shared by every column of
a block.  Its stationary weights $\fieldweight_{\fieldsym}$ (with
$\sum_{\fieldsym} \fieldweight_{\fieldsym} = 1$) are the truncated
stick-breaking weights of a Dirichlet process with concentration
$\fieldconc$, so the realised tree-labelling of $\fieldsym$ follows the
Ewens / CRP allelic partition \cite{Ewens1972} --- the same DP object as
the column partition prior \eqref{eq:tkfdp-crp-ewens}, now at the level of
the mediator's state space.  The field evolves by the F81 form
\emph{of its own stationary}, with a global scalar rate $\fieldrate$:
\begin{align}
\fieldgen(\fieldsym \to \fieldsym')
  &= \fieldrate \cdot \fieldweight_{\fieldsym'}
     &&\text{for } \fieldsym \neq \fieldsym',
\label{eq:dynfield-gen-off} \\
\fieldgen(\fieldsym \to \fieldsym)
  &= -\,\fieldrate \,(1 - \fieldweight_{\fieldsym}),
\label{eq:dynfield-gen-diag}
\end{align}
i.e.\ in matrix form $\fieldgen = \fieldrate\,(\boldsymbol{1}\,
\fieldweight^{\!\top} - I)$.  Since $\boldsymbol{1}\,\fieldweight^{\!\top}$
is rank one with trace $\sum_{\fieldsym}\fieldweight_{\fieldsym} = 1$,
the spectrum of $\fieldgen$ is $\{0\} \cup \{-\fieldrate\}^{\nfield - 1}$
(a single zero eigenvalue with right eigenvector $\boldsymbol{1}$; the
remaining $\nfield - 1$ eigenvalues all equal $-\fieldrate$).  The
uniform decay gives the closed-form transition kernel without a matrix
exponential:
\begin{equation}
\fieldtrans(\fieldsym \to \fieldsym'; t)
= \fieldweight_{\fieldsym'}
  + \bigl(\delta_{\fieldsym \fieldsym'} - \fieldweight_{\fieldsym'}\bigr)\,
    e^{-\fieldrate\, t}.
\label{eq:dynfield-transition}
\end{equation}
Detailed balance holds with respect to $\fieldweight$: $\fieldweight_{\fieldsym}\,
\fieldgen(\fieldsym \to \fieldsym') = \fieldrate\,
\fieldweight_{\fieldsym}\,\fieldweight_{\fieldsym'}$ is symmetric in
$(\fieldsym, \fieldsym')$, so the chain is reversible and its stationary
is $\fieldweight$.

\paragraph{Per-(class, field) residue CTMC.}
Each column carries the inherited site class $\siteclass \in \{1, \ldots,
\nclasses\}$ of \secref{tkfdp-setup}.  Conditional on the field value
$\fieldsym$, a column of class $\siteclass$ evolves under a reversible
GTR generator $\Qfield{\siteclass}{\fieldsym} = \mathrm{GTR}(S,
\pifield{\siteclass}{\fieldsym})$ built from the \emph{shared}
exchangeabilities $S$ and a class-and-field-indexed stationary
$\pifield{\siteclass}{\fieldsym} \in \Delta^{k-1}$.  The full
parameterisation is therefore the $(\nclasses, \nfield, k)$ tensor of
stationaries $\{\pifield{\siteclass}{\fieldsym}\}$.  Class-indexing of
the field stationary is the necessary and sufficient condition for
\emph{anti}-correlation between coupled sites: two columns sharing the
field trajectory but tilted differently per field value
($\pifield{\siteclass_1}{\fieldsym} \neq
\pifield{\siteclass_2}{\fieldsym}$) realise a non-product joint.

\paragraph{No-self-jump CTMC and state-dependent decay.}
We adopt the textbook (no-self-jump) interpretation of the F81-on-DP
chain: only real transitions $\fieldsym \to \fieldsym'$ with $\fieldsym
\neq \fieldsym'$ are \emph{jumps}; self-transitions are not events.  At a
real jump the column residue instantly re-equilibrates to the new field
stationary (the construction is reversible because the jump resets the
\emph{equilibrium}, not merely the rate; cf.\ the Tuffley--Steel covarion
distinction).  Over a half-edge of duration $t/2$ starting from parent
field $\fieldsym_P$, the no-jump probability is therefore
\emph{state-dependent}:
\begin{equation}
\beta(\fieldsym_P) = \exp\!\bigl(-\fieldrate\,(1 - \fieldweight_{\fieldsym_P})\, t/2\bigr),
\label{eq:dynfield-beta}
\end{equation}
while the field-marginal half-edge decay is the state-independent
\begin{equation}
\alpha = \exp\!\bigl(-\fieldrate\, t/2\bigr).
\label{eq:dynfield-alpha}
\end{equation}

\paragraph{Building blocks.}
Three quantities assemble the block emission.  The \emph{no-jump cherry
kernel} is the joint of the two cherry leaves at one column, conditional
on no jump on either half-edge, with both leaves descending from the
shared (unobserved) parent residue under $\Qfield{\siteclass}{\fieldsym}$:
\begin{equation}
\cherrysig^{(\siteclass, \fieldsym)}(a, b; t)
= \sum_{p \in \obsalph}
  \pifield{\siteclass}{\fieldsym}(p)\,
  \Pfield{\siteclass}{\fieldsym}(p \to a; t/2)\,
  \Pfield{\siteclass}{\fieldsym}(p \to b; t/2),
\label{eq:dynfield-sigma}
\end{equation}
where $\Pfield{\siteclass}{\fieldsym}(\cdot; t/2) = \exp(\Qfield{\siteclass}{\fieldsym}\, t/2)$.
The \emph{field-marginal joint} stationary at a coupled pair of classes
$(\siteclass_i, \siteclass_j)$ is
\begin{equation}
\fieldjoint^{(\siteclass_i, \siteclass_j)}(a, b)
= \sum_{\fieldsym} \fieldweight_{\fieldsym}\,
  \pifield{\siteclass_i}{\fieldsym}(a)\,
  \pifield{\siteclass_j}{\fieldsym}(b).
\label{eq:dynfield-J}
\end{equation}
This $\fieldjoint$ is automatically \emph{marginal-consistent}:
\begin{equation}
\sum_b \fieldjoint^{(\siteclass_i, \siteclass_j)}(a, b)
= \sum_{\fieldsym} \fieldweight_{\fieldsym}\, \pifield{\siteclass_i}{\fieldsym}(a)
= \eqm^{(\siteclass_i)}_{\mathrm{marg}}(a),
\label{eq:dynfield-marginal-consistency}
\end{equation}
the class-marginal singleton stationary.  Hence, in contrast to the
cap-2 Potts coupling (which requires the Sinkhorn / iterative-proportional-fitting
side potentials of \secref{tkfdp-pair-ctmc},
\eqref{eq:tkfdp-pair-marginal-consistency}, to restore marginal
consistency), the dynamic-field variant needs \emph{no Sinkhorn
correction}: the partner-absent stationary at an indel seam is already
the per-class marginal, so the per-block likelihood is reversible and
rooting-independent by construction.  Finally, a real jump only
\emph{partially} re-equilibrates --- the post-jump field retains
$\fieldsym_P$-mass --- so the post-jump joint is the convex combination
\begin{equation}
\fieldjointpost^{(\siteclass_i, \siteclass_j, \fieldsym_P)}(a, b)
= w_{\fieldjoint}(\fieldsym_P)\,
  \fieldjoint^{(\siteclass_i, \siteclass_j)}(a, b)
+ w_{\eqm}(\fieldsym_P)\,
  \pifield{\siteclass_i}{\fieldsym_P}(a)\,
  \pifield{\siteclass_j}{\fieldsym_P}(b),
\label{eq:dynfield-Jprime}
\end{equation}
with weights
\begin{equation}
w_{\fieldjoint}(\fieldsym_P) = \frac{1 - \alpha}{1 - \beta(\fieldsym_P)},
\qquad
w_{\eqm}(\fieldsym_P) = \frac{\alpha - \beta(\fieldsym_P)}{1 - \beta(\fieldsym_P)},
\qquad
w_{\fieldjoint} + w_{\eqm} = 1.
\label{eq:dynfield-weights}
\end{equation}
(In the boundary case $\fieldweight_{\fieldsym_P} \to 1$ we have
$\beta \to 1$, the $\geq 1$-jump contribution vanishes, and
$(w_{\fieldjoint}, w_{\eqm})$ is set to $(1, 0)$ to avoid the $0/0$.)

\paragraph{The cap-2 cherry emission.}
On a cherry of diameter $t$ (two leaf half-edges of $t/2$ each), with
parent field $\fieldsym_P$ and coupled columns $i, j$ of classes
$(\siteclass_i, \siteclass_j)$ carrying leaf observations $(X_i, X_j)$
and $(Y_i, Y_j)$, the joint emission is a $2 \times 2$ sum over the
no-jump / $\geq\!1$-jump status of each half-edge:
\begin{align}
\lefteqn{ P\bigl((X_i, X_j), (Y_i, Y_j) \mid \siteclass_i, \siteclass_j, t, \fieldsym_P\bigr) = } \nonumber \\
&\quad
  \beta(\fieldsym_P)^2 \,
  \cherrysig^{(\siteclass_i, \fieldsym_P)}(X_i, Y_i; t)\,
  \cherrysig^{(\siteclass_j, \fieldsym_P)}(X_j, Y_j; t)
&& \text{[no-jump, no-jump]} \nonumber \\
&\;+\;
  \beta(\fieldsym_P)\bigl(1 - \beta(\fieldsym_P)\bigr)\,
  \pifield{\siteclass_i}{\fieldsym_P}(X_i)\,
  \pifield{\siteclass_j}{\fieldsym_P}(X_j)\,
  \fieldjointpost^{(\siteclass_i, \siteclass_j, \fieldsym_P)}(Y_i, Y_j)
&& \text{[no-jump, jump]} \nonumber \\
&\;+\;
  \bigl(1 - \beta(\fieldsym_P)\bigr)\beta(\fieldsym_P)\,
  \fieldjointpost^{(\siteclass_i, \siteclass_j, \fieldsym_P)}(X_i, X_j)\,
  \pifield{\siteclass_i}{\fieldsym_P}(Y_i)\,
  \pifield{\siteclass_j}{\fieldsym_P}(Y_j)
&& \text{[jump, no-jump]} \nonumber \\
&\;+\;
  \bigl(1 - \beta(\fieldsym_P)\bigr)^2\,
  \fieldjointpost^{(\siteclass_i, \siteclass_j, \fieldsym_P)}(X_i, X_j)\,
  \fieldjointpost^{(\siteclass_i, \siteclass_j, \fieldsym_P)}(Y_i, Y_j)
&& \text{[jump, jump]} .
\label{eq:dynfield-cherry-4case}
\end{align}
The parent field is then averaged out under its prior:
\begin{equation}
P\bigl((X_i, X_j), (Y_i, Y_j) \mid \siteclass_i, \siteclass_j, t\bigr)
= \sum_{\fieldsym_P} \fieldweight_{\fieldsym_P}\,
  P\bigl((X_i, X_j), (Y_i, Y_j) \mid \siteclass_i, \siteclass_j, t, \fieldsym_P\bigr).
\label{eq:dynfield-cherry-marg}
\end{equation}
The first (no-jump, no-jump) term carries the per-$(\siteclass,
\fieldsym_P)$ GTR cherry dynamics for both columns; it is the
\emph{dominant} contribution at typical branch lengths (the no-jump
probability factor is $\approx \beta^2$, e.g.\ $\approx 0.45$ at $t = 0.4$
with $\fieldrate = 1$), which is precisely why the inter-leaf
correlation \emph{through the shared unobserved parent} cannot be
discarded.  A simplified ``leaf-at-stationary'' form that keeps only the
field-marginal joint at the two leaves (equivalently, the $(\text{jump},
\text{jump})$ term alone) is therefore \emph{wrong} at finite $t$; the
correlation lives in $\cherrysig$.  The class-marginal pair likelihood
$p_{\mbox{\tiny p-marg}}$ of \eqref{eq:tkfdp-ppair-marg} is recovered by
the $\nclasses^2$-weighted class sum of \eqref{eq:dynfield-cherry-marg};
the class-marginal singleton $p_{\mbox{\tiny s-marg}}$ of
\eqref{eq:tkfdp-psingle-marg} is its $\clusize = 1$ specialisation.

\paragraph{Hierarchical Felsenstein recursion (exact).}
\emph{Proposition (Hierarchical Felsenstein).}
Conditional on the field trajectory $\fieldsym(\cdot)$, the residues of
the columns in a block are independent across columns and memoryless
across field jumps.  Hence at each tree node $v$ and each field value
$\fieldsym$ the block conditional-likelihood vector factorises over the
columns of the block,
\begin{equation}
\mathrm{CLV}(v, \fieldsym) = \prod_{s \in \mathrm{block}} \mathrm{clv}_s(v, \fieldsym),
\label{eq:dynfield-clv-factor}
\end{equation}
where $\mathrm{clv}_s(\cdot, \fieldsym)$ is the ordinary single-column
Felsenstein conditional likelihood (\secref{felsenstein}) run under
$\Qfield{\siteclass_s}{\fieldsym}$.  The block likelihood is the
Felsenstein pruning of \eqref{eq:dynfield-clv-factor} over the field
alphabet $\fieldsym$, propagating the field transition kernel
\eqref{eq:dynfield-transition} along each branch and summing against
$\fieldweight$ at the root.  This recursion is exact.

Because a finite tree occupies only finitely many field atoms, the field
pruning runs over the \emph{lumped} alphabet $\fieldsym \in \occset \cup
\{*\}$ --- the occupied atoms $\occset$ plus one tail block $*$ with mass
$\fieldweight_* = \sum_{\fieldsym \notin \occset} \fieldweight_{\fieldsym}$
--- which is an \emph{exact} collapse of the infinite-state recursion by
strong lumpability of the F81-on-DP chain (see the lumpability
statement below).  The field pruning costs $O(\text{edges} \cdot
\nfield^2 + \text{edges} \cdot \nfield \cdot \clusize \cdot k^2)$, linear
in the block size $\clusize$, with no $k^{\,\clusize}$ blow-up; the cap-2
cherry emission \eqref{eq:dynfield-cherry-4case} itself costs
$O(\nclasses^2 \cdot \nfield \cdot k^4)$ per unique branch length.  The
$\clusize$-column generalisation of \eqref{eq:dynfield-cherry-4case}
replaces the two-column outer products by per-column products over the
block (\eqref{eq:dynfield-clv-factor}); the $2 \times 2$ no-jump/jump
case structure is unchanged.  This is an \emph{exact} marginal
likelihood --- there is no ELBO or variational bound (the variational
bound of \cite{LargeHolmes2026tkfdp} applies only to the Potts
coupled-CTMC bridge, which the field construction does not use).

\paragraph{Strong lumpability.}
\emph{Lemma (Exact lumping of F81-on-DP).}
For any partition of $\fieldalph$ into blocks, the F81-on-DP chain
\eqref{eq:dynfield-gen-off}--\eqref{eq:dynfield-gen-diag} is strongly
lumpable, and the lumped chain is itself an F81 chain with the same
uniform decay $e^{-\fieldrate\, t}$ and with stationary equal to the
block-summed weights.  In particular, lumping onto $\occset \cup \{*\}$
introduces no approximation.

\emph{Proof.}
Strong lumpability requires the aggregated rate $\sum_{\fieldsym' \in
B} \fieldgen(\fieldsym \to \fieldsym')$ into each block $B$ to be
independent of the source $\fieldsym$ within its block $A$.  For $A \neq
B$, $\fieldsym \notin B$ so $\sum_{\fieldsym' \in B} \fieldgen(\fieldsym
\to \fieldsym') = \fieldrate \sum_{\fieldsym' \in B}
\fieldweight_{\fieldsym'}$, independent of $\fieldsym$.  For $A = B$, the
diagonal \eqref{eq:dynfield-gen-diag} gives $\sum_{\fieldsym' \in A}
\fieldgen(\fieldsym \to \fieldsym') = -\fieldrate(1 -
\fieldweight_{\fieldsym}) + \fieldrate(\sum_{\fieldsym' \in A}
\fieldweight_{\fieldsym'} - \fieldweight_{\fieldsym}) = -\fieldrate(1 -
\sum_{\fieldsym' \in A} \fieldweight_{\fieldsym'})$, again independent of
$\fieldsym$. \qquad$\square$

The single scalar rate $\fieldrate$ used in
\eqref{eq:dynfield-gen-off}--\eqref{eq:dynfield-gen-diag} is reversible
with respect to $\fieldweight$ and admits this exact lumping.  A
\emph{rank-1} rate variation $S_{\fieldsym\fieldsym'} = a_{\fieldsym}\,
a_{\fieldsym'}$ on the off-diagonal preserves reversibility; a per-state
exit multiplier $\eta_{\fieldsym}\,\fieldweight_{\fieldsym'}$ does
\emph{not} (its detailed-balance residual is $\fieldweight_{\fieldsym}\,
\fieldweight_{\fieldsym'}(\eta_{\fieldsym} - \eta_{\fieldsym'})$) and is
not used; the production model uses the single scalar $\fieldrate$.

\paragraph{Reduction to existing models.}
The dynamic-field block likelihood recovers limits parallel to those of
\secref{tkfdp-reduction}, but the field-frozen limit is $\fieldrate \to
0$, \emph{not} $\nfield = 1$:
\begin{itemize}
\item $\fieldrate \to 0$: the field never jumps, every column evolves
  under its initial-field generator $\Qfield{\siteclass}{\fieldsym_0}$
  throughout, and the block likelihood factorises into per-class GTR
  singletons (no coupling).  (At $\nfield = 1$ the field is a single atom
  but, under the no-self-jump CTMC at unit rate, residues still refresh
  --- a covarion-like model, not plain per-class GTR --- so $\nfield = 1$
  is \emph{not} the per-class-GTR reduction.)
\item $\fieldrate \to \infty$: the field jumps continuously, every
  half-edge is a jump, and the emission collapses to the field-marginal
  joint product $\fieldjoint \otimes \fieldjoint$ at the leaves.
\end{itemize}
As with the cap-2 reduction, $\nclasses = 1$ together with $\fieldrate
\to 0$ recovers plain TKF92.

\paragraph{Parameters, priors, and training.}
The dynamic-field coupling owns the global parameters
$\{\pifield{\siteclass}{\fieldsym}\}$ (the $(\nclasses, \nfield, k)$
stationary tensor), the field weights $\fieldweight$ (via
stick-breaking $\mathrm{Beta}(1, \fieldconc)$ draws), the field
concentration $\fieldconc$, and the field rate $\fieldrate$.  We place a
$\mathrm{Gamma}(a, b)$ prior on $\fieldrate$ (default $a = 1.5$, $b = 5$,
prior mean $0.3$) and sample it by Metropolis--Hastings on $\log
\fieldrate$; each $\pifield{\siteclass}{\fieldsym}$ row takes a conjugate
Dirichlet update from per-(class, field) residue counts; the
stick-breaking $\mathrm{Beta}$ weights take their conjugate update; and
$\fieldconc$ takes an Escobar--West auxiliary-variable update.  These are
the same shared-parameter, full-corpus pooled coordinate-ascent updates
the TKF-DP corpus trainer \cite{LargeHolmes2026tkfdp} uses; all global
parameters are shared across blocks (one field DP, one
$\{\pifield{\siteclass}{\fieldsym}\}$ tensor) and across families when
pooled.  The block-level scratch (per-block field assignment and the
field trajectory) is integrated out by the Hierarchical Felsenstein
recursion and is never stored.

\paragraph{Composition with the joint target and tempering.}
The dynamic field plugs into the joint target
\eqref{eq:tkfdp-joint-target} as the per-block substitution-likelihood
factor, replacing $p_{\mbox{\tiny p-marg}}$ for blocks of size $\geq 2$
(and matching $p_{\mbox{\tiny s-marg}}$ for singletons).  The
coupling-excess decomposition of \eqref{eq:tkfdp-coupling-excess} carries
over per block, $\Delta_{\coupterm}(\mathrm{block}) = \log
P(\mathrm{block}) - \sum_{s \in \mathrm{block}} \log p_{\mbox{\tiny
s-marg}}(c_s \mid \history)$, so the separable coupling-factor tempering
of \secref{tkfdp-tempering} applies without modification.  At $\pottsmat
\equiv 0$ the cap-2 model has $\Delta_{\coupterm} \equiv 0$; the
field analogue is $\fieldrate \to 0$ (or all $\pifield{\siteclass}{\fieldsym}$
equal across $\fieldsym$), at which $\fieldjoint$ factorises and every
$\Delta_{\coupterm}$ vanishes.
```

---

## 3. Why this amendment is necessary

1. **It is the spec the LF-1..LF-7 implementation must match.**  The dynfield plan
   (`doc/archive/proposals/latent-dynamic-field-cap-gt-2.md`) is approved in scope, and LF-0 is explicitly
   "LaTeX-first" (a new algorithm/likelihood in `main.tex` → propose, await approval, then implement).
   There is currently no cap-`m` coevolution likelihood anywhere in `main.tex`: the TKF-DP appendix
   stops at the cap-2 Potts pair CTMC. The categorical-mediator field is genuinely new model content,
   not a re-statement of existing equations.

2. **The corrected model form must be pinned before any TS code is written.** The `~/tkf-dp`
   reference corrected its own model twice (commits `7bab9e9` Interp-2 / `1989c81` 4-case) after the
   first dynfield draft. The old "instant re-equilibration ⇒ `CLV = ∏ clv` ⇒ leaf-at-stationary"
   form is wrong at finite branch length (it discards the dominant no-jump cherry correlation). The
   LaTeX states the corrected Interp-2 / 4-case form (`\eqref{eq:dynfield-cherry-4case}`) so the TS
   port cannot regress to the wrong model — the same footgun-safety rule the project applies to stale
   code.

3. **It records the no-Sinkhorn distinction from cap-2.** The field-marginal joint `J` is
   marginal-consistent by construction (`\eqref{eq:dynfield-marginal-consistency}`), so the dynamic
   field needs no Sinkhorn / IPF side-potential step — a structural contrast with
   `\secref{tkfdp-pair-ctmc}` (`\eqref{eq:tkfdp-pair-marginal-consistency}`) that is load-bearing
   for the indel-seam reversibility argument and must be in the spec, not just in code comments.

4. **It is additive and strictly localised.** No existing equation, algorithm, or claim changes; the
   subsection slots at the end of the existing `\secref{tkfdp}` appendix and ties into its joint
   target and tempering by cross-reference only. This is the lowest-risk class of LaTeX change.

5. **It keeps EvolMoves' "full likelihood, never composite/pseudo" stance.** The block likelihood is
   the exact joint Felsenstein over the lumped field — not a DCA-style pseudo-likelihood — and the
   LaTeX states the exactness (Proposition + Lemma) with the strong-lumpability proof, so the
   exactness claim is auditable.

---

## 4. Numerical confirmation of the load-bearing equations (done before drafting)

To avoid spec'ing a wrong constant, the following were checked against `scipy` / `numpy` (and against
`~/tkf-dp/src/tkfdp/coupling/dynfield/dp_field.py`):

- `\eqref{eq:dynfield-gen-diag}` diagonal `−ρ_chain(1−ρ_θ)` matches `Q_F = ρ_chain(𝟙ρᵀ − I)`. ✓
- Spectrum is `{0} ∪ {−ρ_chain}^{L−1}` (one zero, the rest all `−ρ_chain`). ✓
- Closed form `\eqref{eq:dynfield-transition}` equals `expm(Q_F·t)` to machine precision. ✓
- Detailed balance `ρ_θ P_F(θ→θ';t)` symmetric in `(θ,θ')`. ✓

---

## 5. TypeScript / tests / docs this LaTeX would imply (the LF-1..LF-7 increment deltas)

The implementation is held until this LaTeX is approved. These mirror §"Increment deltas" of the
plan's Reconciliation Update. The three reusable layers from the #232 `CovariationModel` extraction
(A `PartitionPrior`, B `CovariationModel`/`BlockScorer`, C generic partition sampler) host the field
variant: A and C generalise, B gets a second implementor.

- **LF-1 (A — general Ewens density).** Restore the general `(|b|−1)! = Γ(|b|)` Ewens factors behind
  a `maxBlockSize` switch in `ts/cluster/cap2-crp.ts`; keep `crpCap2LogDensity` as the bit-identical
  cap-2 specialisation. **Unchanged by the reconciliation.** Gate: cap-2 bit-identical regression.

- **LF-2 (C — general block-id codec).** Replace reciprocal `partner[]`/`Cap2Partition` with a
  general block-id codec (`membersOf`, `sorted(member coordKeys)` block id), migrating the
  `column.partition` `StringMap` slot reader/writer; keep the lossless `columnCoordsKey` keying and
  the #231 collision-safety invariant. **Unchanged.** Gate: cap-2 path bit-identical
  (migration-playbook golden).

- **LF-3 (B — the 4-case cherry emission). MAJOR, reconciliation-driven.** Port
  `emission.cherry_doublet_4case` (the `β`/`α`/`J`/`J'`/`Σ` building blocks of
  `\eqref{eq:dynfield-sigma}`–`\eqref{eq:dynfield-cherry-4case}` plus the four einsum terms and the
  `(0,2,1,3)` consumer transpose), **NOT** the Form-0 `CLV = ∏ clv` leaf-at-stationary form.
  **SKIP Sinkhorn** (`J` is marginal-consistent by `\eqref{eq:dynfield-marginal-consistency}`). The
  equality gate must be **4-case-aware** — a Form-0 brute-force MC carries the same bug, so the gate
  enumerates `(θ_P, per-half-edge jump status, end-state)` trajectories (port
  `~/tkf-dp/tests/dynfield/test_math_precompute.py` tests 3–5). At `L=1` the rank-1 product must agree
  with the brute Kronecker expm to ≤1e-14.

- **LF-4 (B — F81-on-DP field + lumping + ρ_chain). REORDERED to the production form.** Implement the
  F81-on-DP closed-form transition (`\eqref{eq:dynfield-transition}`, no `expm`), the exact lumping
  onto occupied-atoms+tail (`lumped_rho`), and the new global scalar `ρ_chain` parameter and its
  operator (Gamma prior + MH on `log ρ_chain`). Gate: F81-on-DP detailed balance (≤1e-12), lumped vs
  un-lumped transition agreement to machine precision, Ewens-marginal check, and the
  `ρ_chain → 0` per-class-GTR reduction (`\eqref{eq:}` reduction bullet — **not** `L=1`).

- **LF-5 (C — generic reseat + born-only repair).** Generalise the Gibbs reseat sweep and the #231
  born-only column-changing repair from pairs to arbitrary blocks (an orphaned member of a size-`m`
  block becomes a member of the size-`(m−1)` block, not a forced singleton). **Unchanged.** Gate:
  exact-oracle partition-sampler DB with size-3 blocks (general partition enumerator), TV at floor.

- **LF-6 (perf).** Rust/WASM port of the field-pruning loop (Ian-gated). Lighter than the cap-2 pair
  CTMC: table-independent, `L`-small. **Unchanged.**

- **LF-7 (CLI + term + SBC). Reconciliation-driven.** Add a `variant ∈ {pair, field}` registry /
  `--sample-tkfdp-field` (field at `m=2` is a peer, not bit-identical to Potts — no Sinkhorn). The
  field term owns slots `{π_field (K_c,L,A), ρ/tsb_betas, α_field, ρ_chain, π_class}` with their
  operators and worker codec. The **generative SBC simulator must simulate Interp-2** (real-jump-only,
  partial re-equilibration via `J'`), not Form-0 — otherwise it validates the wrong model.

- **F2.8 poolability (per Ian's directive).** All covariation variants (Potts and dynfield) — and
  indeed all models — must be poolable under F2.8 full-corpus training (the pooled coordinate-ascent
  regime from `~/tkf-dp`). The dynfield term must therefore own its global parameters
  (`{π_field, ρ/tsb_betas, α_field, ρ_chain, π_class}`) as **F2.8-global-scoped slots**
  (`stateSchema.scope: 'global'`), so a pooled multi-family run trains one shared field DP and one
  shared `(K_c,L,A)` stationary tensor across the corpus, with per-family/per-block field state
  integrated out. This is the mode-(a) regime of the (separately proposed) F2.8 linkage section
  (`doc/archive/proposals/linkage-multifamily-latex-amendment.md`).

- **No change** to `makeTargetLogLikelihood`/`makeTargetLogLikelihoodComponents` — the field model is
  a `CovariationModel` `blockLogLik` behind the existing pluggable-target seam; `couplingExcess` and
  the separable `f_sub`/`f_coupExcess` tempering carry over with any-size blocks.

---

## 6. Equations where the reference and the plan's summary disagreed (flagged for Ian, not guessed)

These are written the **reference-correct** way in §2 above; flagging so Ian can confirm.

1. **F81-on-DP spectrum.** The task brief's D1 stated the spectrum as `{0, −ρ_chain(L−1)}`. That is
   **incorrect**: `Q_F = ρ_chain(𝟙ρᵀ − I)` has eigenvalues `{0} ∪ {−ρ_chain}` with the `−ρ_chain`
   eigenvalue of multiplicity `L−1` (verified numerically in §4, and matching
   `dp_field.py:11-14`). The decay constant in the closed form is `ρ_chain` (so
   `e^{−ρ_chain·t}`), **not** `ρ_chain(L−1)`. I wrote `\{0\} \cup \{-\fieldrate\}^{\nfield-1}` and
   `e^{-\fieldrate t}`. (The "ρ_chain·t" decay also matches the brief's own
   `P_F(θ→θ';t)=ρ_{θ'}+(δ−ρ_{θ'})e^{−ρ_chain t}` line, so the brief is internally inconsistent — the
   spectrum line is the wrong one.)

2. **Interp 1 vs Interp 2 in the `~/tkf-dp` sources.** `state.py` (lines 41–46) and the
   `cherry_doublet_4case` docstring (`emission.py` lines 268–271) still describe the *Interp-1*
   simplified `p_nj = exp(−ρ_chain·t/2)` (uniform, self-jumps counted). These are **stale docstrings**:
   `dynfield_math.md` §3 and the actual `emission.py` code body (`jump_weights`, line 215:
   `beta = exp(−r·(1−rho)·s)`) implement **Interp-2** with the state-dependent
   `β(θ_P)=exp(−ρ_chain(1−ρ_{θ_P})·t/2)`. I followed Interp-2 (the code + math doc + the brief's D3),
   which is authoritative. Flagging only so it is clear the two `~/tkf-dp` docstrings were not used.

3. **F81-on-DP rate convention (minor, not a disagreement — a noted choice).** `dynfield_math.md` §1
   derives the kernel with `ρ_chain` factored out (decay `exp(−t)`, mentioning an optional overall
   renormalisation by `1−Σρ²`); the production code (`dp_field.py`) and the brief carry the explicit
   global scalar `ρ_chain` (decay `exp(−ρ_chain·t)`) with no `1−Σρ²` renormalisation. I used the
   production convention (explicit `ρ_chain`, no renormalisation), consistent with the
   `Gamma(1.5,5)`-prior `ρ_chain` learning the brief specifies in D9. No further action needed unless
   Ian wants the `1−Σρ²` rate normalisation called out.
