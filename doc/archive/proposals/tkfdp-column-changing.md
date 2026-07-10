# LaTeX amendment proposal — cap-2 TKF-DP column-changing moves (DP-6)

**Status: APPROVED (IHH, 2026-06-25) and APPLIED to `doc/tex/main.tex` as the
new `\seclabel{tkfdp-column-changing}` subsection (between `tkfdp-other-moves`
and `tkfdp-reduction`).** The applied text tightens §3's "Repair" paragraph with
an explicit "Why the prior cancels" paragraph: by the CRP chain rule the repair
proposal cancels the region prior factor, leaving the outside-region CRP marginal,
which is identical forward/reverse by CRP projectivity (de-Finetti) — so no
`Γ(α)/Γ(α+M)` column-count factor survives, and the alignment's own dimension
change rides on `Q_align` (no separate Jacobian). The region symbol is `\mathcal{W}`
(`\mathcal{R}` was already taken by the reassignment sweep set). The TypeScript
implementation follows.

Per the project rule (CLAUDE.md, "LaTeX is the definitive specification"), this
document (1) quotes the insertion point, (2) gives the new LaTeX in full, (3)
explains why it is necessary, and (4) lists the downstream TypeScript / test /
doc changes. Nothing under `doc/tex/` is staged, committed, or pushed.

This formalises the design **already resolved on paper** by IHH in
`doc/archive/ais-partition-reinstantiation.md` §R.3 (the adopted joint-sampling
scheme) and `doc/archive/f25b-dp-column-clustering.md` §4bis. It transcribes that
resolved design into spec house style; it does **not** introduce new design.

---

## 1. Why this is necessary

`\secref{tkfdp}` currently specifies only **column-preserving** partition moves:
the CRP-Gibbs reassignment (`\algoref{tkfdp-reassign}`) and the Potts/concentration
moves (`\secref{tkfdp-other-moves}`). All are exact **at a fixed alignment** (the
shipped DP-5 freezes the alignment for exactly this reason). To sample the
alignment and topology jointly with the coevolution partition, a move that
changes the MSA column set must re-instantiate the coupling structure $B$ over
the new columns **with a strictly correct acceptance**.

The naive route — accept an alignment/topology move, then deterministically
re-singleton the orphaned pair partners and re-equilibrate with a
`reassignColumns` sweep — **breaks detailed balance**. Re-singletoning is not an
involution ($g(g(B))\neq B$: destroying a paired column makes its partner a
singleton; reversing the move returns the column as a *fresh* singleton, the
pairing lost), so the reverse proposal has zero density at the originating state.
A $\pi$-invariant post-hoc sweep cannot repair a biased acceptance. The fix is to
make the partition repair **part of the accepted composite move**.

## 2. Insertion point

Insert a new subsection **after** `\secref{tkfdp-other-moves}` (Potts slide +
concentration slice) and **before** `\seclabel{tkfdp-reduction}` (model limits)
— i.e. immediately preceding the line

```latex
\seclabel{tkfdp-reduction}
```

(currently main.tex line ~6220). No existing text is modified; this is a pure
insertion.

## 3. Proposed new LaTeX (in full)

```latex
\subsection{Column-changing moves: the joint \texorpdfstring{$(A,B)$}{(A,B)} decomposition}
\seclabel{tkfdp-column-changing}

The moves of \secref{tkfdp-reassign}--\secref{tkfdp-other-moves} hold the
alignment $A$ (the columns of $\msa$) fixed and resample the partition
$\columnpartition$, the Potts coupling $\pottsmat$, and the concentration
$\dpconcentration$.  To sample $A$ (and the tree) jointly with the coevolution
partition we keep $\columnpartition$ \emph{in the state} and target the joint
\begin{equation}
\targetdistribution(\history, \columnpartition)
\;\propto\;
P(\tree,\branch)\;
L_{\mbox{\tiny TKF92}}(\history)\;
\dpdensity(\columnpartition \mid \dpconcentration)\;
\ell(\history, \columnpartition),
\label{eq:tkfdp-joint-AB}
\end{equation}
where $\ell(\history, \columnpartition) = \exp\bigl[\sum_{\text{singletons}}
\log p_{\mbox{\tiny s-marg}} + \sum_{\text{pairs}} \log p_{\mbox{\tiny
p-marg}}\bigr]$ is the cluster-aware Felsenstein sum
(\eqref{eq:tkfdp-psingle-marg}--\eqref{eq:tkfdp-ppair-marg}) and $A \equiv \msa$.
Column-\emph{preserving} moves (\algoref{tkfdp-reassign}; the Potts and
concentration moves; and a \emph{pinned} realignment that churns only singleton
columns) are ordinary exact joint Metropolis--Hastings on
\eqref{eq:tkfdp-joint-AB}.

A move that changes the column set so as to invalidate a covariant pairing — a
topology change, or a realignment that may delete a paired column — is
\emph{decomposed} into one composite Metropolis--Hastings move,
$\textbf{unpair} \to \textbf{realign} \to \textbf{repair}$, accepted against
\eqref{eq:tkfdp-joint-AB} with a single ratio.

\paragraph{Unpair (deterministic, by region).}
A stochastic realignment can keep or destroy any given column, so the columns it
will invalidate cannot be known in advance; only the perturbed \emph{region}
$\region$ can (for a topology change, $\region$ is the whole sequence).  The
forward move therefore removes \emph{every} coupling edge of $\columnpartition$
both of whose columns lie in $\region$, reducing $\columnpartition$ to
$\columnpartition_{\mathrm{red}}$ in which every column of $\region$ is a
singleton.  This is a deterministic map (no proposal density); the same
deterministic reduction defines the reverse move's intermediate state.

\paragraph{Realign (fixed reduced partition).}
With no edge spanning $\region$, the realignment $A \to A'$ is an ordinary
alignment move (\alignsubtree, \secref{alignsubtree}) whose acceptance scores the
cluster-aware likelihood $\ell(\history', \columnpartition_{\mathrm{red}})$ at the
reduced partition.  The realignment is confined between the term's covariant
columns as anchors (\secref{alignsubtree}'s local envelope, pinned on
$\columnpartition$'s pair members), so a covariant column outside $\region$
keeps its identity and $\columnpartition$ outside $\region$ stays well typed.

\paragraph{Repair (propose the region's couplings).}
On the realigned columns of $\region$, propose new couplings
$\columnpartition'_{\region} \sim \proposal(\cdot \mid \history',
\columnpartition_{\mathrm{red}})$ and accept or reject the entire composite
$(\history, \columnpartition) \to (\history', \columnpartition')$ with one
Hastings ratio.  Taking $\proposal$ to be the \textbf{CRP prior draw} — seat the
$\region$ columns from the CRP predictive conditional on the partition outside
$\region$ — makes the prior factor of $\proposal$ \emph{cancel} the CRP prior
$\dpdensity$ in \eqref{eq:tkfdp-joint-AB}.  Because the CRP is projective
(exchangeable: the marginal law of the columns outside $\region$ does not depend
on how many columns $\region$ contributes), the outside-region CRP factor is
identical forward and reverse and cancels; the acceptance reduces to
\begin{equation}
\alpha
= \min\!\left(1,\;
\frac{P(\tree',\branch')\,L_{\mbox{\tiny TKF92}}(\history')\,\ell(\history',\columnpartition')}
     {P(\tree,\branch)\,L_{\mbox{\tiny TKF92}}(\history)\,\ell(\history,\columnpartition)}
\cdot
\frac{\proposal_{\mathrm{align}}(A \mid A')}{\proposal_{\mathrm{align}}(A' \mid A)}
\right),
\label{eq:tkfdp-column-changing-accept}
\end{equation}
i.e.\ the ordinary alignment/topology-move acceptance of \secref{alignsubtree}
under the cluster-aware likelihood $\ell$, with $\columnpartition'$ drawn from the
prior.  No annealed importance weight and no stored normaliser appear: the move
is exact at the prior-draw repair.  It is \emph{unlikely to be accepted when a
well-supported coupling already exists}, precisely because the likelihood ratio
$\ell(\history',\columnpartition')/\ell(\history,\columnpartition)$ penalises a
prior draw that discards a real pairing.  This is not the discarded
deterministic-carry route: the unpairing is part of a correctly-accepted
composite, never a fixup after an already-accepted move.

\paragraph{Annealed repair (efficiency, optional).}
Because the prior rarely re-proposes a strong coupling, \eqref{eq:tkfdp-column-changing-accept}
can accept near zero for any coupling-active move.  As an efficiency variant the
repair proposal $\proposal$ may instead \emph{anneal} $\columnpartition'_{\region}$
from the prior toward the conditional given $A'$ as a within-move
tempered-transitions step (Neal's form: symmetric, a single accept, \emph{no
stored weight}).  The tempering correction is settled in that one accept and
nothing is carried between moves; the scheme remains exact for any number of
annealing rungs, and the general Hastings ratio
\eqref{eq:tkfdp-column-changing-accept} then retains the explicit
$\proposal(\columnpartition_{\region} \mid \cdots)/\proposal(\columnpartition'_{\region}
\mid \cdots)$ factor (the prior no longer cancels).  This complements, and is
distinct from, the replica coupling temperature $T_{\coupterm}$ of
\secref{tkfdp-tempering}: annealing acts \emph{within} a single move on the cold
chain; $T_{\coupterm}$ flattens the coupling \emph{across} replica rungs.
```

(Macro notes for review: `\region`, `\proposal_{\mathrm{align}}`, and
`\columnpartition_{\mathrm{red}}` are new notations local to this subsection. If
you prefer existing macros — e.g. reuse `\proposal` for the alignment proposal
and spell "reduced partition" in prose — say so and I will adjust before any
`doc/tex/` edit. No new `\newcommand` is strictly required.)

## 4. Why \eqref{eq:tkfdp-column-changing-accept} is correct (for the review)

The composite kernel is a standard Metropolis--Hastings move on the augmented
state $(\history, \columnpartition)$ with proposal = (deterministic unpair) ∘
(alignment proposal $\proposal_{\mathrm{align}}$) ∘ (CRP-prior repair
$\proposal$). The deterministic unpair contributes a unit factor (the same
reduction $\columnpartition_{\mathrm{red}}$ is the forward image and the reverse
pre-image; its "density" is a delta shared by both directions). The repair's
proposal density is the CRP predictive of the $\region$ columns given the rest;
in the target, $\dpdensity(\columnpartition' \mid \dpconcentration)$ factors —
by CRP projectivity — into (CRP of the outside-region columns) × (CRP predictive
of the $\region$ columns given the outside). The latter equals the repair
proposal and cancels; the former is identical forward and reverse (same outside
columns, same residues) and cancels. What remains is the indel/tree factor, the
cluster-aware substitution likelihood $\ell$, and the alignment-proposal ratio —
exactly \eqref{eq:tkfdp-column-changing-accept}. This is the **same de-Finetti
exchangeability** that the Model-B concentration-sampling decision
(`\secref{tkfdp-other-moves}` footnote) relies on; it is the crux the review
should check.

## 5. Downstream TypeScript / test / doc changes (after approval)

| Area | Change |
|---|---|
| **F5.5 hook (R-1)** | New extension: a `LogTargetTerm` may supply `proposeEnvCoords` / `logEnvCoordsProposalProb` so the realign anchors on the term's covariant columns (today `MCMCConfig.proposeEnvCoords` is a global, uniform option — `ts/envelope.ts`, `AlignSubtree`). Single-ownership enforced like `validateLikelihoodOverrideOwnership`. (`ais-partition-reinstantiation.md` R.4.) |
| **Kernel** | A `columnChangingMove` composing unpair (region edge-removal on `column.partition`) → realign (`AlignSubtree` with the term anchors) → repair (CRP-prior draw via `cap2-crp.ts`), accepted by \eqref{eq:tkfdp-column-changing-accept}. Region = perturbed nodeset (topology) or churned span (realign). |
| **Membership test (R-2)** | Assert each pinned covariant column's `columnCoordsHash` is invariant across the anchor-confined realign. |
| **Term** | `columnCRPCap2Prior.isValidHistory?` already guards topology; add the move + its weight to the term's `operators` (or a runner move), default-off until validated. |
| **Validation** | Joint-sampling DB / SBC over $(A, \columnpartition)$ on a small fixture — the prior-draw repair **proves** the decomposition's detailed balance (the DP-6a gate). Then the annealed repair (DP-6b) is gated only on an acceptance-lift measurement vs DP-6a (efficiency, not correctness). |
| **CLI** | Drop the DP-5 fixed-alignment freeze (un-zero the alignment/topology move weights) when the column-changing move is enabled; add `--weight-tkfdp-column-changing`. |
| **Roadmap** | Flip F2.5b's "column-changing (DP-6)" from pending to shipped once DP-6a's DB gate passes. |

## 6. Sequencing

DP-6a (prior-draw repair) first — it is the exact baseline and its joint-sampling
DB gate proves the decomposition. DP-6b (annealed repair) second, gated on a
measured acceptance lift. DP-7 ($T_{\coupterm}$ ladder) is independent and
already specified (`\secref{tkfdp-tempering}`).

---

# Amendment 2 (PROPOSAL) — expand the annealed repair; Amendment 3 — temper only the coupling-excess

**Status: PROPOSAL — awaiting approval. No `doc/tex/` edit made.** Amendment 3
revises the shipped DP-7 tempering section; Amendment 2 (the annealed repair) is
written assuming Amendment 3 (apex = CRP prior). On approval I'll also add a
`\cite{neal-tempered-transitions-1996}` + `references.bib` entry (Radford M. Neal,
"Sampling from multimodal distributions using tempered transitions", *Statistics
and Computing* 6:353–366, 1996).

## Amendment 3 — `\secref{tkfdp-tempering}`: the coupling axis tempers only $\Delta_{\coupterm}$

**Why.** The repair anneal's apex is the CRP prior only if the CRP partition prior
is the *untempered base* (anneal the data-fit $\Delta\Sigma$ on top). The current
`\eqref{eq:tkfdp-fcoup}` tempers the CRP density too, which (a) makes the repair
apex the uniform partition, not the CRP prior, and (b) flattens the CRP parsimony
on hot rungs. The cold target is unchanged either way.

Replace `\eqref{eq:tkfdp-fcoup}`
```latex
f_{\coupterm}(\columnpartition, \pottsmat, \dpconcentration, \history)
&= \log \dpdensity(\columnpartition \mid \dpconcentration)
   + \sum_{\{i,j\} \in \columnpartition} \Delta_{\coupterm}(c_i, c_j)
```
with
```latex
f_{\coupterm}(\columnpartition, \pottsmat, \history)
&= \sum_{\{i,j\} \in \columnpartition} \Delta_{\coupterm}(c_i, c_j)
```
i.e. the coupling factor is the data-driven coupling-excess alone; the CRP
partition prior $\log\dpdensity(\columnpartition \mid \dpconcentration)$ moves into
the **untempered** prior block of the tempered-target equation (the line
`+ \log p(\pottsmat, \dpconcentration)` becomes
`+ \log \dpdensity(\columnpartition \mid \dpconcentration) + \log p(\pottsmat, \dpconcentration)`).
Consequent edits in the same section:
- **Reassignment under $T_{\coupterm}^c\neq1$**: the singleton weight's
  $\dpconcentration^{1/T_{\coupterm}^c}$ becomes $\dpconcentration$ (the CRP
  seating prior is untempered); the pair weight's $\exp(\Delta_{\coupterm}/T_{\coupterm}^c)$
  is unchanged. (Identical at $T_{\coupterm}=1$.)
- **Swap criterion**: $f_{\coupterm}^c = \sum \Delta_{\coupterm}$ (the now-untempered
  CRP density carries the same temperature on every rung and cancels out of the
  swap, so the additive three-axis form is unchanged in shape).
- **Limits along $T_{\coupterm}$**: at $T_{\coupterm}\to\infty$ the chain samples
  the CRP prior over partitions (parsimony intact), not the uniform.

## Amendment 2 — replace `\paragraph{Annealed repair (efficiency, optional).}` in `\secref{tkfdp-column-changing}`

```latex
\paragraph{Annealed repair (efficiency, optional).}
Because the prior rarely re-proposes a strong coupling,
\eqref{eq:tkfdp-column-changing-accept} accepts near zero for any coupling-active
move.  The annealed repair replaces the single prior draw with a \emph{tempered
transition} (Neal, 1996) along the coupling axis: it melts the region's couplings
off, realigns in the decoupled state, and re-freezes them on under the data,
gradually, settling the whole excursion in one accept with no stored weight.

\emph{Ladder.}  Over the region couplings $\columnpartition_{\mathcal W}$ set
$f_\beta(\columnpartition_{\mathcal W}) \propto
\dpdensity(\columnpartition_{\mathcal W} \mid \columnpartition_{\mathrm{red}},
\dpconcentration)\,\exp[\beta\,\Delta\Sigma_{\mathcal W}]$,
$\Delta\Sigma_{\mathcal W} = \sum_{\{i,j\}\in\columnpartition_{\mathcal W}}
\Delta_{\coupterm}(c_i,c_j)$ (\eqref{eq:tkfdp-coupling-excess}).  The apex
$\beta = 0$ is the bare CRP prior; the foot is the conditional the chain targets.
\emph{The ladder stacks on the replica rung} (\secref{tkfdp-tempering}): on rung
$c$ the foot is $\beta = 1/T_{\coupterm}^c$, so the cold chain anneals
$0\!\to\!1$ and a hot rung only $0\!\to\!1/T_{\coupterm}^c$ (degenerating to the
prior draw as $T_{\coupterm}^c\!\to\!\infty$).  The apex is the CRP prior on every
rung because the CRP factor is untempered (\secref{tkfdp-tempering}).

\emph{Up--down trajectory.}  From the current coupled state, heat
$\beta : 1/T_{\coupterm}^c \to 0$ along rungs $\beta_0,\dots,\beta_n$ (melting the
couplings under the old alignment); at the apex perform the ordinary realignment
$A\to A'$ and draw the modified columns' couplings from the CRP prior; then cool
$\beta : 0 \to 1/T_{\coupterm}^c$ (re-freezing under $A'$) to the candidate
$\columnpartition'_{\mathcal W}$.  Each rung applies one or more partition kernels
(cap-2 reassignment, edge add/remove) leaving $f_{\beta_k}$ invariant; \emph{a
single application per rung suffices} --- a full sweep per rung, or more rungs,
only lowers $\mathrm{Var}(\log R)$ and is never required for correctness (no rung
is equilibrated).  The up traversal is what removes the need for an importance
weight: it supplies, in place of the weight, the terms the reverse move's cooling
pass would contribute, making the proposal reversible.

\emph{Single acceptance.}  The move accepts once on
\begin{equation}
R = \prod_{k=1}^{n} \frac{f_{\beta_k}(x_{k-1})}{f_{\beta_{k-1}}(x_{k-1})}
  \;\cdot\;
    \prod_{k=1}^{n} \frac{f_{\beta_{k-1}}(y_k)}{f_{\beta_k}(y_k)},
\label{eq:tkfdp-annealed-R}
\end{equation}
over the up-pass states $x_{k-1}$ (scored under the old alignment) and down-pass
states $y_k$ (under $A'$), folded into the composite Hastings ratio alongside
$\mathcal{Q}_{\mathrm{align}}$ and the indel/tree factors; nothing is carried
between moves.  Two cancellations make $R$ computable from the unnormalised
$f_\beta$: the per-rung kernel transition densities cancel (each $T_k$ run forward
on the way up and as its $f_{\beta_k}$-reverse on the way down, by detailed
balance $f_{\beta_k}(a)\,T_k(a\!\to\!b) = f_{\beta_k}(b)\,\tilde T_k(b\!\to\!a)$),
and the per-rung normalisers $Z_{\beta_k}$ telescope between the two passes.  The
construction is exact for any $n$ --- at $n=0$ it is exactly the prior-draw repair
--- so $n$ trades cost for acceptance, not bias.  It is the within-move
counterpart of the across-rung coupling temperature $T_{\coupterm}$
(\secref{tkfdp-tempering}): both melt and re-freeze the same coupling-excess, one
inside a move, one across the ladder.
```
