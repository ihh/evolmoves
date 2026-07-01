# LaTeX-amendment proposal: the CAT model (F2.5 — Dirichlet-process site-profile mixture)

**APPLIED 2026-07-01** — the `\secref{cat}` section + `Neal2000` bib entry are in `main.tex` / `refs.bib`; PDF rebuilt (143 pp, no undefined refs). Moved to archive. Now implementing the CAT-Poisson code to match.

**Status:** PROPOSED — awaiting explicit approval before any edit to `doc/tex/main.tex`.
**Author:** agent, 2026-07-01.  **Task:** #23 (F2.5 CAT plugin), spec-first per Ian's direction.

## 1. Summary & why this is needed

F2.5 implements **CAT** (Lartillot & Philippe 2004, `\cite{LartillotPhilippe2004}`), the
PhyloBayes site-heterogeneity model: each alignment column (site) evolves under its own
equilibrium distribution over residues, with columns sharing an equilibrium clustered by a
**Dirichlet process** whose number of occupied classes is inferred from the data.

This is a **new algorithm** for EvolMoves, so — per the LaTeX-is-definitive rule — it needs a
spec section before the code. Two existing sections already frame it exactly:

- **`\secref{subparamgibbsmix}`** (the finite site-class mixture, LG+C / empirical
  profile-mixture) is CAT's *fixed-`\nclasses`* special case; CAT replaces the fixed class
  count + mixing-weight simplex with a CRP over per-column class assignments.
- **`\secref{tkfdp}`** already *names* CAT: it says the full TKF-DP carries "a site-class DP
  (concentration `\alpha_c`) clustering MSA columns into substitution-equilibrium classes"
  which it then truncates to the finite mixture, "the standard finite-truncation of a
  stick-breaking representation `\cite{LartillotPhilippe2004}`". **CAT is precisely that
  site-class DP.** So the proposed section is the un-truncated model TKF-DP approximates.

Scope (per roadmap F2.5 recommendation, confirmed by Ian): **CAT-Poisson** first — per-class
equilibria with uniform (Poisson/F81) exchangeabilities; **CAT-GTR** (shared sampled
exchangeabilities across DP classes) is noted as the escalation, not specified in detail here.

All notation used already exists in `main.tex`: `\alphabet` (Ω), `\submat` (Q), `\eqm` (π),
`\columnprob`, `\nclasses` (N), `\qsingleclass{c}` (Q^(c)), `\columnpartition` (𝒞),
`\dpdensity` (P_CRP), `\history`, `\params`, `\msa`, `\prob{}`, `\targetdistribution`,
`\secref{}`. Citations `LartillotPhilippe2004`, `Ewens1972`, `Aldous1985`, `Neal2003` are
already in `refs.bib`; **one new entry (`Neal2000`, Algorithm 8) is proposed in §4.**

## 2. Insertion point (exact anchor)

Insert a new `\section` **immediately before** the TKF-DP appendix. The current text at
`doc/tex/main.tex:5887–5889` is:

```latex


\section{Coevolutionary column clustering — cap-2 approximation to the TKF-DP}
\seclabel{tkfdp}
```

The new CAT `\section` (§3 below) is inserted so that it precedes this `\section{...}`
line — i.e. CAT (the site-class DP) appears just before TKF-DP (which truncates it). No
existing text is modified; this is a pure insertion.

## 3. Proposed new text (in full)

```latex
\section{The CAT model: a Dirichlet-process mixture of site-specific equilibria}
\seclabel{cat}

The finite site-class mixture of \secref{subparamgibbsmix} fixes the number of
substitution classes $\nclasses$ in advance and marginalises each column over the
$\nclasses$ classes with sampled mixing weights.  The CAT model of Lartillot \&
Philippe \cite{LartillotPhilippe2004} instead lets the number of classes be
inferred: each alignment column draws an equilibrium distribution over residues
from a base measure, and columns that share an equilibrium are clustered by a
Dirichlet process whose concentration controls how readily a new class is opened.
This is the \emph{site-class DP} that \secref{tkfdp} truncates to a finite mixture;
here we specify it directly.

We give the \emph{CAT-Poisson} form --- per-class equilibria with uniform
exchangeabilities --- which captures most of CAT's empirical gain on deep
phylogenies; the \emph{CAT-GTR} generalisation (a single exchangeability matrix
shared across all classes, sampled as in \secref{subparamgibbsmix}) is noted at the
end.

\subsection{Model}
\seclabel{cat-model}

The MSA built from $\history$ (\algoref{buildmsa}) has columns $c_1,\ldots,c_M$
with $M=|\msa|$.  A \emph{site-class assignment} $\siteassign:\{1,\ldots,M\}\to
\{1,2,\ldots\}$ maps each column to a class label; it induces a partition
$\columnpartition$ of $\{1,\ldots,M\}$ into occupied classes, with class
occupancies $n_\siteclass=|\{i:\siteassign_i=\siteclass\}|$.  Unlike
\secref{tkfdp}, blocks are unrestricted in size and there is no pairing: a block is
simply the set of columns sharing one equilibrium.

\paragraph{DP (CRP) prior on the partition.}  The assignment follows a Chinese
restaurant process \cite{Aldous1985} of concentration $\alpha_c$, so
$\columnpartition$ has the Ewens sampling density \cite{Ewens1972}
\[
  \dpdensity(\columnpartition\mid\alpha_c)
    = \frac{\Gamma(\alpha_c)}{\Gamma(\alpha_c+M)}\;
      \alpha_c^{\,|\columnpartition|}\;
      \prod_{B\in\columnpartition}\Gamma(|B|),
\]
identical in form to the key-class CRP of \secref{tkfdp} but over the site-class
partition (uncapped).  The number of occupied classes $|\columnpartition|$ is
random and grows as $\alpha_c\log M$; $\alpha_c$ carries a
$\mbox{Gamma}(a_\alpha,b_\alpha)$ hyperprior.

\paragraph{Per-class equilibria and rate matrices.}  Each occupied class
$\siteclass$ carries an equilibrium $\eqm^{(\siteclass)}$ on the residue simplex
$\Delta(\alphabet)$, drawn i.i.d.\ from the symmetric Dirichlet base measure
$G_0=\mbox{Dirichlet}(a_\pi\mathbf{1})$.  The class rate matrix is the
Poisson/F81 form with uniform exchangeabilities,
\[
  \qsingleclass{\siteclass}_{ij}
    = \eqm^{(\siteclass)}_j \quad (i\neq j),
  \qquad
  \qsingleclass{\siteclass}_{ii}
    = -\sum_{j\neq i}\qsingleclass{\siteclass}_{ij},
\]
rescaled to unit expected substitution rate at $\eqm^{(\siteclass)}$ (so branch
lengths stay in expected substitutions per site independent of the class,
matching the convention of \secref{subparam}).  This is the special case of the
empirical profile-mixture form $\submat^{(\siteclass)}_{ij}=\rho_{ij}
\eqm^{(\siteclass)}_j$ of \secref{subparamgibbsmix} with all exchangeabilities
$\rho_{ij}$ equal.

\paragraph{Substitution likelihood.}  Given the assignment $\siteassign$ and the
class equilibria $\{\eqm^{(\siteclass)}\}$, the substitution factor is the
per-column Felsenstein product with each column scored under its assigned class,
\[
  L_{\mathrm{sub}}\big(\history\mid\tree,\{\eqm^{(\siteclass)}\},\siteassign\big)
    = \prod_{i=1}^{M}\columnprob{c_i}{\history,\qsingleclass{\siteassign_i}},
\]
i.e.\ the sum-over-columns substitution factor of \secref{likelihood} with a
per-column rate matrix in place of the single $\submat$.  The CAT target
$\targetdistribution$ multiplies this by the indel pair-HMM factor (unchanged, as
in \secref{subparamgibbsmix}), the DP prior $\dpdensity$, the per-class Dirichlet
priors, and the $\alpha_c$ hyperprior; the assignment $\siteassign$, the class
equilibria, and $\alpha_c$ are explicit sampled auxiliary state (as the key
partition and Potts matrix are in \secref{tkfdp}).

\subsection{Inference}
\seclabel{cat-inference}

Three Gibbs moves resample the CAT state; all reduce to no-ops or to
\secref{subparamgibbs} at a single class.

\paragraph{Site reassignment (Dirichlet-process mixture Gibbs).}  For each column
$i$ in turn, remove it from its class (decrement $n_{\siteassign_i}$; delete the
class if it empties), then draw a new assignment from the DP-mixture conditional
\[
  \prob{\siteassign_i=\siteclass\mid\cdots}
    \;\propto\;
    \begin{cases}
      n_\siteclass^{-i}\;
        \columnprob{c_i}{\history,\qsingleclass{\siteclass}}
        & \text{existing class }\siteclass,\\[4pt]
      \alpha_c\displaystyle\int
        \columnprob{c_i}{\history,\submat(\eqm)}\,\mathrm{d}G_0(\eqm)
        & \text{a fresh class,}
    \end{cases}
\]
where $n_\siteclass^{-i}$ is the occupancy with column $i$ removed.  The
fresh-class integral has no closed form --- the Felsenstein column likelihood is
not conjugate to the Dirichlet base measure $G_0$ --- so we evaluate it by Neal's
Algorithm~8 \cite{Neal2000}: draw $m$ auxiliary equilibria
$\eqm^{(\star,1)},\ldots,\eqm^{(\star,m)}\sim G_0$, give each auxiliary a candidate
weight $(\alpha_c/m)\,\columnprob{c_i}{\history,\submat(\eqm^{(\star,j)})}$, and
draw $\siteassign_i$ from the augmented set of existing plus auxiliary classes; if
an auxiliary is chosen it is instantiated as a new occupied class with that
equilibrium.  This is an exact, $\targetdistribution$-invariant Gibbs update of the
DP-mixture posterior; a full sweep over columns is one reassignment move.  The
weights use the \emph{same} $\qsingleclass{\siteclass}$ and $\columnprob$ the
substitution factor above uses, so the sweep targets the model's own conditional.

\paragraph{Per-class profile resampling.}  For each occupied class $\siteclass$,
resample $\eqm^{(\siteclass)}$ from the uniformization--Dirichlet conditional of
\secref{subparamgibbs}, evaluated with the expected-count statistics
$(N^{(\siteclass)},T^{(\siteclass)},r^{(\siteclass)})$ accumulated over the columns
assigned to $\siteclass$ and that class's own $\qsingleclass{\siteclass}$,
\[
  \eqm^{(\siteclass)}\mid(N^{(\siteclass)},T^{(\siteclass)})
    \;\sim\;
    \mbox{Dirichlet}\!\big(a_\pi + r^{(\siteclass)}_x
      + N^{(\siteclass)}_{\cdot x}
      + \eqm^{(\siteclass)}_x(M^{(\siteclass)}-G^{(\siteclass)}_x)\big),
\]
with $G^{(\siteclass)}_x$, $M^{(\siteclass)}$ as in \secref{subparamgibbsmix}.  This
is the CAT-Poisson case of that section's per-class frequency move, over the live
DP classes with the hard assignment $\siteassign$ supplying the per-class column
statistics; as there it is a data-informed Metropolis--Hastings move whose reverse
proposal density recomputes the statistics at the proposed state.

\paragraph{Concentration.}  The DP concentration $\alpha_c$ is resampled by slice
sampling \cite{Neal2003} on $\log\alpha_c$ against
$\dpdensity(\columnpartition\mid\alpha_c)\cdot\mbox{Gamma}(a_\alpha,b_\alpha)$,
exactly as the key-class concentration is resampled in \secref{tkfdp}.

\subsection{Reduction and scope}
\seclabel{cat-scope}

With a single occupied class ($|\columnpartition|=1$) whose equilibrium equals the
base model's, $\qsingleclass{1}=\submat$ and $L_{\mathrm{sub}}$ reduces to the base
TKF92 substitution factor of \secref{likelihood} exactly, so registering the CAT
term at that state is a substitution-likelihood no-op --- matching the
$\nclasses=1$ reduction of \secref{subparamgibbsmix}.

EvolMoves ships the CAT-Poisson form under a \emph{fixed alignment}: the
reassignment, profile, and concentration moves are live, while
alignment- and topology-changing moves are held at weight zero in this version, as
in \secref{tkfdp}.  Two extensions are deferred: (i) the column-changing repair
that re-seats columns created by realignment via the CRP predictive (the born-only
bookkeeping of \secref{tkfdp}), enabling a moving alignment; and (ii) the
\emph{CAT-GTR} escalation, in which the classes share one sampled exchangeability
matrix $\rho$ (the empirical profile-mixture form $\qsingleclass{\siteclass}_{ij}=
\rho_{ij}\eqm^{(\siteclass)}_j$ of \secref{subparamgibbsmix}, with $\rho$ resampled
by that section's pooled-flux Gamma conditional over the live DP classes).
```

## 4. Bibliography addition

Add to `doc/tex/refs.bib` (Neal's Algorithm 8 for non-conjugate DP mixtures — the
fresh-class Gibbs step):

```bibtex
@ARTICLE{Neal2000,
  title     = "Markov chain sampling methods for {Dirichlet} process mixture models",
  author    = "Neal, Radford M",
  journal   = "J. Comput. Graph. Stat.",
  volume    =  9,
  number    =  2,
  pages     = "249--265",
  year      =  2000
}
```

## 5. Downstream TS / test / doc updates to match (after approval + LaTeX edit)

The spec drives, then the code follows. On approval I will (in order): apply the LaTeX
insertion + bib entry, rebuild the PDF, then implement to match:

- **New `ts/cluster/cat.ts`** — `catPoissonPrior(base, opts): LogTargetTerm`, a third sibling
  of `columnCRPCap2Prior` / `columnDynfieldPrior`. Owns `column.catClass` (per-column
  assignment, `columnCoordsKey`-keyed StringMap), `cat.profiles` (growable per-class π),
  `cat.alphaZ`; overrides `'substitution-felsenstein'` with the per-column loop of
  `\eqref`(L_sub) (one `precomputeFelsensteinParams` per occupied class, `ColumnLogProb` per
  column — the MixDom per-class-prefels pattern); `logProb` = `crpLogDensity` +
  Σ Dirichlet(π^(c)) + Gamma(α_c).
- **Operators** — site-reassignment Gibbs sweep (Neal Alg-8 fresh classes; reuse the
  `reassign.ts` free/weigh/seat shape with class-shaped candidates), per-class profile MH
  (reuse `uniformizationAlpha` / `proposeFreqSubSimplex` from `block-gibbs.ts`, as MixProfile
  does), α slice (reuse `alphaZSliceOperator`).
- **Reused wholesale** — `crpLogDensity` (Ewens), `buildClusterContext` / `columnCoordsKey`,
  `buildGtrRateMatrix(ones, π_c)` for the F81 Q^(c), `sampleDirichlet` / `logDirichletDensity`.
- **Tests** — `cat.test.ts` (F81 Q correctness + reversibility, no-op reduction at 1 class =
  base `computeLogSub` bit-identical, override == per-column sum, Neal-Alg-8 weight math) +
  `_stat_cat_*` (Gibbs-invariance / vs exact-enumerated on a tiny fixture; a synthetic
  two-profile recovery).
- **CLI** — `--sample-cat` (+ weights), term-codec variant, mutual-exclusion with the other
  substitution-factor owners (`--gtr` / `--sample-cmixture` / `--mixdom` / `--sample-tkfdp` /
  `--sample-dynfield` / `--sample-gy-omega`). Fixed-alignment posture in v1.
- **Docs** — `CLAUDE.md` landmark, roadmap F2.5 row `✗ → ✓` (CAT-Poisson; CAT-GTR + moving
  alignment noted deferred), README capability, plugin-guide (CAT as the DP-mixture exemplar).
- **`doc/plans/competitive-platform-roadmap.md`** — the `\secref{tkfdp}` cross-reference to
  the "site-class DP" now resolves to `\secref{cat}` (a real section rather than a forward
  mention).

No existing LaTeX is modified; no code changes until this proposal is approved.
