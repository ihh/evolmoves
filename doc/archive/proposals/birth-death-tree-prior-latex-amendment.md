# LaTeX-amendment proposal: the constant-rate birth-death tree prior (F3, increment 2)

**APPLIED 2026-07-01** — `\secref{bdpriors}` crBD density + macros `\deathrate`/`\samplefrac` are in `main.tex`; PDF rebuilds clean. Origin+survival conditioning. Implementing `ts/timetree/birth-death.ts`. FBD deferred.

**Status:** PROPOSED — awaiting explicit approval before any edit to `doc/tex/main.tex`.
**Author:** agent, 2026-07-01.  **Task:** #24 (F3), companion to the approved Yule
proposal (`doc/archive/proposals/yule-tree-prior-latex-amendment.md`).

## 1. Summary & why

This fills the **birth-death** half of the `\secref{bdpriors}` placeholder (created by
the Yule amendment) with the constant-rate reconstructed birth-death (crBD) tree-prior
density — "the Stadler sampled-tree density" the original F3 placeholder named.  It is
the diversification prior with a death rate: lineages split at rate `λ` and go extinct at
rate `μ` (`0 ≤ μ < λ`), with a present-day sampling fraction `ρ ∈ (0,1]`; extinct and
unsampled lineages are pruned from the reconstructed tree.  It generalises the Yule
(`\secref{yuleprior}`, `μ=0, ρ=1`) and slots into the SAME `ownsTreePrior` seam.

**Correctness anchor.** The density below is assembled by the standard pruning
telescope over the reconstructed tree and is pinned by two checks: (i) the extinction/
propagator functions `p_0,p_1` are quoted verbatim from the crBD literature
(`\cite{Nee1994,Stadler2009}`; cross-checked against the closed forms in the recent
branch-length-statistics treatment); (ii) at `μ=0, ρ=1` the assembled density reduces
**exactly** to the origin-conditioned Yule of `\eqref{eq:yuledensity}` — a derived
consistency check with the already-approved section.

Notation reuses the F3 macros (`\nseqs`, `\nodeage`, `\yulerate`=λ, `\treelen`=L) plus
three additions (§4): `\deathrate`=μ, `\samplefrac`=ρ, and the propagator functions.
`\cite{Nee1994,Stadler2009}` are already in `refs.bib` (added by the Yule amendment).

## 2. Insertion point

Replace the placeholder created by the Yule amendment at `\secref{bdpriors}`
(`main.tex`, currently):

```latex
\subsubsection{Birth-death and fossilised birth-death (placeholders)}
\seclabel{bdpriors}
The constant-rate birth-death prior (the Stadler reconstructed sampled-tree density
\cite{Nee1994,Stadler2009}, generalising \eqref{eq:yuledensity} with a death rate
$\mu>0$ and a present-day sampling fraction $\rho$) and the fossilised birth-death
prior (which additionally requires the sampled-ancestor moves of
\secref{timetreemoves} and the tip dates of \secref{calibration}) are specified
when their moves land.
```

with the text of §3 (the FBD paragraph is kept, shortened, at the end).

## 3. Proposed new text (in full)

```latex
\subsubsection{Constant-rate birth-death prior}
\seclabel{bdpriors}

The constant-rate birth-death (crBD) process generalises the Yule with a death rate:
each extant lineage splits at rate $\yulerate$ and goes extinct at rate $\deathrate$
($0\le\deathrate<\yulerate$), and each extant lineage at the present is sampled
independently with probability $\samplefrac\in(0,1]$.  Extinct and unsampled lineages
are pruned; we score the resulting {\em reconstructed} tree
\cite{Nee1994,Stadler2009}.  Write $r=\yulerate-\deathrate$.  Two functions of a
lineage age $\nodeage$ carry the process (for $\samplefrac=1$):
\begin{equation}
p_0(\nodeage) = \frac{\deathrate\,(1-e^{-r\nodeage})}{\yulerate-\deathrate e^{-r\nodeage}},
\qquad
p_1(\nodeage) = \frac{r^2\,e^{-r\nodeage}}{(\yulerate-\deathrate e^{-r\nodeage})^2}
             = e^{-r\nodeage}\,\big(1-p_0(\nodeage)\big)^2,
\eqnlabel{bdfunctions}
\end{equation}
$p_0$ the probability a lineage of age $\nodeage$ leaves no sampled descendant
(extinction by the present), $p_1$ the single-sampled-descendant propagator; for
$\samplefrac<1$ replace $\yulerate\!\to\!\samplefrac\yulerate$ and
$\deathrate\!\to\!(1-\samplefrac)\yulerate+\deathrate$ in the denominators
(\cite{Stadler2009}).

For the reconstructed tree with $\nseqs$ tips, internal-node ages
$\nodeage_1>\nodeage_2>\cdots>\nodeage_{\nseqs-1}$ ($\nodeage_1$ the root), the
pruning likelihood --- each tip contributes $\samplefrac$, each edge multiplies by
$p_1(\text{top})/p_1(\text{bottom})$, each of the $\nseqs-1$ internal nodes by
$\yulerate$ --- telescopes to
\begin{equation}
\log\prob{\tree,\{\nodeage_n\}\mid\yulerate,\deathrate,\samplefrac}
 = \nseqs\log\samplefrac + (\nseqs-1)\log\yulerate
   + 2\log p_1(\nodeage_1) + \sum_{i=2}^{\nseqs-1}\log p_1(\nodeage_i),
\eqnlabel{bddensity}
\end{equation}
conditioned on the root being the origin (the single ancestral lineage first splits
at $\nodeage_1$).  Conditioning additionally on {\em survival} --- both root
children leaving $\ge1$ sampled descendant, the usual choice --- subtracts
$2\log\!\big(1-p_0(\nodeage_1)\big)$.  At $\deathrate=0,\samplefrac=1$ we have
$p_1(\nodeage)=e^{-\yulerate\nodeage}$ and \eqref{eq:bddensity} collapses to
$(\nseqs-1)\log\yulerate-\yulerate\treelen$ (using
$2\nodeage_1+\sum_{i\ge2}\nodeage_i=\treelen$), i.e.\ the origin form of the Yule
\eqref{eq:yuledensity} --- the two sections agree in the pure-birth limit.

The sampled parameters are $\yulerate$ and $\deathrate$ (or the identifiable
reparameterisation net diversification $d=\yulerate-\deathrate$ and turnover
$\epsilon=\deathrate/\yulerate$ \cite{Nee1994}); $\samplefrac$ is fixed at the known
sampling fraction (default $1$).  Priors default to $d\sim\mbox{Exp}$,
$\epsilon\sim\mbox{Uniform}(0,1)$, resampled by Metropolis slides; $\yulerate$ has no
closed-form conjugate under $\deathrate>0$ (unlike the Yule), so both are Metropolis
moves.  The root-age treatment and time-scaling are as in the Yule
(\secref{yuleprior}); the prior is validated by simulation-based calibration against
a crBD simulator.  The {\em fossilised} birth-death (serially-sampled, with
sampled-ancestor moves of \secref{timetreemoves} and tip dates of
\secref{calibration}) is a later increment.
```

## 4. Bibliography / macros

No new bib entries (`Nee1994`, `Stadler2009` were added by the Yule amendment).

New macros beside the F3 block (`main.tex:~366`):
`\newcommand\deathrate{\mu}` (birth-death death rate, `\secref{bdpriors}`),
`\newcommand\samplefrac{\rho}` (present-day sampling fraction).
(The functions `p_0,p_1` are written inline, as the coalescent writes `\binom{k}{2}`.)

## 5. Downstream TS / test / doc updates (after approval + LaTeX edit)

- **`ts/timetree/birth-death.ts`** — `birthDeathTerm(opts): LogTargetTerm`,
  `ownsTreePrior: true`; `logProb` = `\eqref{eq:bddensity}` (with the survival
  conditioning) from the Mode-2 `nodeTimes` (reuse `yuleTreeStats` for N / ages /
  root); owns `bd.diversification` + `bd.turnover` slots (the identifiable
  reparameterisation) with Metropolis slides; the Yule reduction gives a shared
  `p_1` helper.  Reuse the Yule root-age prior.
- **CLI** `--birth-death` (Mode-2; mutually exclusive with `--yule` / `--masco` /
  coalescent — all own the tree prior) + `--bd-sampling-fraction` / weights;
  term-codec `birthDeath` variant.
- **Tests** — `birth-death.test.ts` (p_0/p_1 vs closed form; density vs a hand tree;
  **Yule-reduction bit-check** — `birthDeathTerm(μ=0,ρ=1).logProb == yule origin
  logProb`) + `_stat_bd_sbc` (SBC against a crBD simulator, shared with the deferred
  Yule SBC).
- **Docs** — roadmap F3 (BD ✓; FBD + tip-dating remaining), CLAUDE.md F3 landmark.

No LaTeX edited beyond the `\secref{bdpriors}` replacement + the two macros; no code
until this proposal is approved.
```
