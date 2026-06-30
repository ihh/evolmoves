# Proposal: LaTeX section for the MASCO / MASCOT structured coalescent (F3.6b)

**Status: APPROVED + APPLIED 2026-06-30** (Ian).  Added to `main.tex` as `\secref{masco}`
(`\section{Structured coalescent (MASCO / MASCOT)}`) after `\secref{trait-ctmc}`, before
`\secref{linkage}`; builds clean (140pp, `\eqref{eq:coalescentdensity}` resolves).  The
term is built + validated (`ts/timetree/mascot.ts`, `mascot.test.ts`); this section matches it.  Mirrors the Lemey
`\secref{trait-ctmc}` style.  Bib entry `MullerEtAl2017masco` already added (commit `d20988f`).
Proposed placement: a new `\section` after `\secref{trait-ctmc}` (Discrete-trait phylogeography),
before `\secref{linkage}`.

## Proposed text

```latex
\section{Structured coalescent (MASCO / MASCOT)}
\seclabel{masco}

\providecommand{\ndeme}{K}
\providecommand{\dememig}{M}
\providecommand{\demene}{N_e}

This is a Mode-2 genealogy (tree) prior --- the structured coalescent of
\cite{MullerEtAl2017masco} --- replacing the unstructured coalescent of
\secref{coalescent} when the leaves carry a discrete \emph{deme} (the same
per-leaf annotation the trait CTMC of \secref{trait-ctmc} reads).  Lineages
coalesce within a deme $k$ at rate $1/\demene^{(k)}$ and migrate between demes at
rate $\dememig_{kl}$.  The exact structured coalescent marginalises the
per-lineage deme states by a sum over all deme labellings of the lineages, which
is intractable; MASCOT is the standard first-order approximation that instead
propagates, backward in time, a per-lineage deme-\emph{probability} vector
$\mathbf{p} \in \Delta^{\ndeme-1}$ --- the point of the approximation.

\paragraph{Backward walk.}
Going backward from the present, at each leaf a lineage enters as a one-hot
$\mathbf{p}$ at its observed deme.  Over an interval of width $w$ between events
each lineage's probability migrates,
\[
  \mathbf{p} \;\leftarrow\; \exp\!\big(w\, G^{\top}\big)\, \mathbf{p},
  \qquad G_{kl} = \dememig_{kl}\ (k \neq l),\quad G_{kk} = -\!\sum_{l \neq k}\dememig_{kl},
\]
($G$ the backward migration generator; $\mathbf{p}$ a probability column vector
evolves under $G^{\top}$), and the log-density accrues the no-coalescence
penalty
\[
  -\int_0^{w} \sum_{k} \frac{1}{\demene^{(k)}}
    \sum_{a<b} p_{a,k}(t)\, p_{b,k}(t)\, dt .
\]
At a coalescence of lineages $a, b$ the density accrues
\[
  +\log \sum_{k} \frac{1}{\demene^{(k)}}\, p_{a,k}\, p_{b,k},
\]
and the merged lineage takes $p_k \propto \demene^{(k)\,-1}\, p_{a,k}\, p_{b,k}$
(the deme posterior given the coalescence).

\paragraph{Reduction.}
At $\ndeme = 1$ every $\mathbf{p}$ is $[1]$, migration is trivial, the penalty
over an interval with $j$ lineages is $\binom{j}{2}\,w/\demene$ and each
coalescence contributes $-\log \demene$, so the density collapses \emph{exactly}
to the Kingman coalescent \eqref{eq:coalescentdensity}.  In the
high-migration limit with equal $\demene$ the lineages equilibrate to the
uniform deme distribution and the genealogy is a panmictic coalescent with
effective size $\ndeme\,\demene$.

\paragraph{Parameters, priors, moves.}
The term owns the per-deme sizes $\demene^{(k)}$ and the $\ndeme(\ndeme-1)$
off-diagonal migration rates $\dememig_{kl}$, with priors
$1/\demene^{(k)} \sim \mathrm{Exp}$ and $\dememig_{kl} \sim \mathrm{Exp}$, each
resampled by a log-scale random walk; the timed genealogy (node ages, topology)
is moved by the built-in Mode-2 moves.  As the unstructured coalescent does, the
$1/\demene$ term fixes the time scale, so MASCO is a self-contained Mode-2 time
calibration source (\secref{calibration}).  It \emph{owns the tree prior}: at
most one genealogy prior (coalescent / Yule / birth--death / FBD / MASCO) may be
active, enforced at chain start.  The no-coalescence integral is evaluated by
sub-stepping the interval (exact at $\ndeme = 1$, where $\mathbf{p}$ is
constant).  Lineage deme states are never sampled --- they are marginalised in
the probability vectors; ancestral deme reconstructions for reporting come from
a post-hoc stochastic map.

The first cut assumes contemporaneous tips (all leaves at age 0) and constant
$\demene$, $\dememig$; serially-sampled tips (tip dates as additional sampling
events) and skyline $\demene(t)$ are later increments.
```

## TS / tests this matches

`ts/timetree/mascot.ts`: `mascotLogDensity` (the walk), `mascotTerm` (`ownsTreePrior` +
`providesTimeCalibration`, `mascot.Ne` / `mascot.migration` slots, log-scale-RW moves),
`migrationGenerator`, `leafDemes`.  `mascot.test.ts`: the exact $K=1$ collapse, the high-migration
panmictic limit, single-ownership, and the move-DB.
