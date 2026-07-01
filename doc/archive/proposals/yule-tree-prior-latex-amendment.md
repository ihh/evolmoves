# LaTeX-amendment proposal: the Yule (pure-birth) tree prior (F3, increment 1 of "Yule + birth-death")

**APPLIED 2026-07-01** — `\secref{yuleprior}` + Yule1925/Nee1994/Stadler2009 bib entries are in `main.tex`/`refs.bib`; PDF rebuilds clean. Option 1 (crown + root-age hyperprior) taken. Implementing `ts/timetree/yule.ts`. BD = companion proposal.

**Status:** PROPOSED — awaiting explicit approval before any edit to `doc/tex/main.tex`.
**Author:** agent, 2026-07-01.  **Task:** #24 (F3 remaining tree priors), spec-first per Ian.

## 1. Summary & why

F3 has the Mode-2 time-tree machinery + the constant-size / skyline **coalescent** tree
priors (`\secref{coalescent}`, `\secref{skyline}`), but the diversification (birth-death
family) tree priors are still a labelled placeholder: `\secref{otherpriors}` reads
*"Specified at implementation time: Yule (pure-birth, one rate); birth-death (Stadler
sampled-tree density); fossilised birth-death (requires the sampled-ancestor moves …
and the tip dates …)."*

This amendment fills the **Yule** part of that placeholder with a real subsubsection.
It is the cleanest diversification prior (pure birth, one rate) and slots straight into
the existing tree-prior seam — a `LogTargetTerm` with `ownsTreePrior: true` and a
`logProb` over the timed genealogy, exactly like `constantCoalescentTerm`
(`ts/timetree/coalescent.ts`), validated as the single tree-prior owner by
`validateTreePriorOwnership`.

**Scoping note (surfaced, not silent):** the constant-rate **birth-death** and
**fossilised birth-death** remain placeholders here.  The BD *reconstructed* density (the
"Stadler sampled-tree density" the placeholder names) has conditioning subtleties I want
to pin exactly against Stadler (2009) / Gernhard (2008) before committing it to the
definitive LaTeX; it will be a **companion proposal** (increment 2).  FBD additionally
needs the sampled-ancestor moves (`\secref{timetreemoves}`) + tip dates
(`\secref{calibration}`), i.e. tip-dating (F3.5), so it stays deferred.

All notation used already exists: `\nseqs` (N leaves), `\nodeage` (node age), `\nlin`
(lineage count in an interval), `\dur` (branch duration), `\tree`, `\rootnode`,
`\params`, `\prob{}`, `\secref{}`, `\eqnlabel{}`.  One citation is proposed (§4).

## 2. Insertion point (exact anchor)

Replace the placeholder subsubsection at `doc/tex/main.tex:4582-4588`:

```latex
\subsubsection{Yule / birth-death / fossilised birth-death (placeholders)}
\seclabel{otherpriors}
Specified at implementation time: Yule (pure-birth, one rate); birth-death
(Stadler sampled-tree density); fossilised birth-death (requires the sampled-
ancestor moves of \secref{timetreemoves} and the tip dates of
\secref{calibration}).
```

with the new text of §3.  (The Yule becomes its own subsubsection with the existing
`\seclabel{otherpriors}` **renamed** to `\seclabel{yuleprior}`; BD/FBD keep a short
placeholder paragraph so the `\secref{otherpriors}` forward-reference at
`main.tex:4508` still resolves — I retarget that reference to `\secref{yuleprior}` in
the same edit, a one-line change quoted in §5.)

## 3. Proposed new text (in full)

```latex
\subsubsection{Yule (pure-birth) prior}
\seclabel{yuleprior}

The Yule process \cite{Yule1925} is the pure-birth ($\mu=0$) special case of the
diversification family: every extant lineage splits independently at a constant
rate $\yulerate$, and no lineage goes extinct.  We score the same labelled, ranked,
timed tree as the coalescent (\secref{coalescent}), reusing its interval backbone:
the $\nseqs$ sampling times and $\nseqs-1$ internal-node ages partition time into
consecutive intervals, interval $i$ carrying a constant lineage count $\nlin_i$ and
duration $w_i$.  For contemporaneous data $\nlin_i$ runs $2,3,\ldots,\nseqs$ from
the root down to the present.

Conditioning on the root (crown) age $\nodeage_\rootnode$, each of the $\nseqs-2$
non-root internal nodes is a birth of a {\em specific} lineage (rate $\yulerate$),
and within interval $i$ the $\nlin_i$ lineages each avoid splitting for its duration
(survival $e^{-\nlin_i\yulerate w_i}$).  The product gives
\begin{equation}
\log\prob{\tree,\{\nodeage_n\}\mid\yulerate}
 \;=\; (\nseqs-2)\log\yulerate
   \;-\; \yulerate\sum_i \nlin_i\,w_i
 \;=\; (\nseqs-2)\log\yulerate \;-\; \yulerate\,\treelen,
\eqnlabel{yuledensity}
\end{equation}
where $\treelen=\sum_i\nlin_i w_i=\sum_{n\neq\rootnode}\dur_n$ is the total
time-length of the tree (the sum of all branch durations).  The birth rate
$\yulerate$ is a sampled scalar with a hyperprior (default
$\yulerate\sim\mbox{Exp}(\cdot)$, conditionally conjugate given the bracketed
length: the full conditional of $\yulerate$ is $\mbox{Gamma}(\nseqs-1,\,\treelen)$).

\paragraph{The root age.}  Unlike the coalescent --- whose oldest ($\nlin=2$)
interval scores the root age through the coalescence rate $1/\popsize$ ---
\eqref{eq:yuledensity} conditions on the crown and therefore does {\em not} itself
score $\nodeage_\rootnode$.  A Yule tree prior is made a proper, time-scale-setting
Mode-2 prior (\secref{calibration}) in one of two standard ways:
\begin{enumerate}
\item {\em crown $+$ root-age hyperprior:} keep \eqref{eq:yuledensity} and add an
  explicit prior on $\nodeage_\rootnode$ (a calibration density, or a default
  $\nodeage_\rootnode\sim\mbox{Exp}$); or
\item {\em origin-conditioned:} introduce a sampled origin (stem) age
  $\nodeage_\origin\ge\nodeage_\rootnode$ with its own prior, above which a single
  lineage waits to give the root a birth.  The root then becomes the
  $(\nseqs-1)$-th birth and a stem interval ($\nlin=1$) contributes, giving
  \begin{equation}
  \log\prob{\tree,\{\nodeage_n\}\mid\yulerate,\nodeage_\origin}
   = (\nseqs-1)\log\yulerate
     - \yulerate\big(\treelen+(\nodeage_\origin-\nodeage_\rootnode)\big).
  \end{equation}
\end{enumerate}
The implementation takes option (1) by default (no extra origin slot; the root-age
prior composes with any calibration of \secref{calibration}); option (2) is
available when an explicit origin is wanted.  The pure-birth prior is validated by
simulation-based calibration against a Yule simulator.
```

Plus a short retained placeholder for the rest of the family (so BD/FBD are still
named where they will live):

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

## 4. Bibliography additions

Add to `doc/tex/refs.bib` (Yule 1925 is used by \eqref; Nee 1994 / Stadler 2009 are
named by the BD placeholder for the companion proposal):

```bibtex
@article{Yule1925,
  author  = {Yule, George Udny},
  title   = {A mathematical theory of evolution, based on the conclusions of {Dr. J. C. Willis, F.R.S.}},
  journal = {Philos. Trans. R. Soc. Lond. B},
  volume  = {213},
  pages   = {21--87},
  year    = {1925}
}
@article{Nee1994,
  author  = {Nee, Sean and May, Robert M. and Harvey, Paul H.},
  title   = {The reconstructed evolutionary process},
  journal = {Philos. Trans. R. Soc. Lond. B},
  volume  = {344},
  number  = {1309},
  pages   = {305--311},
  year    = {1994}
}
@article{Stadler2009,
  author  = {Stadler, Tanja},
  title   = {On incomplete sampling under birth-death models and connections to the sampling-based coalescent},
  journal = {J. Theor. Biol.},
  volume  = {261},
  number  = {1},
  pages   = {58--66},
  year    = {2009}
}
```

New macros needed (propose adding beside the F3 macros near `main.tex:360`):
`\newcommand\yulerate{\lambda}`, `\newcommand\treelen{L}`,
`\newcommand\origin{\mathrm{or}}` (origin subscript).

## 5. Downstream TS / test / doc updates to match (after approval + LaTeX edit)

- **`ts/timetree/yule.ts`** — `yuleTerm(opts): LogTargetTerm` with `ownsTreePrior: true`,
  `logProb` = `\eqref{eq:yuledensity}` from the Mode-2 `nodeTimes` (reuse the coalescent's
  interval walk / total-length computation), + an `\yulerate` slot with a Gamma-conjugate
  Gibbs resample + the optional root-age hyperprior (option 1).
- **term-codec** `yule` variant + **CLI** `--yule` (Mode-2 only; mutually exclusive with
  the coalescent / MASCO tree-prior owners via `validateTreePriorOwnership`).
- **Tests** — `yule.test.ts` (density vs a hand-computed small tree; conjugate-Gibbs
  invariance) + `_stat_yule_sbc` (SBC against a Yule simulator).
- **Docs** — roadmap F3 row (Yule ✓, BD/FBD still remaining), CLAUDE.md F3 landmark.
- **Retarget** the forward reference at `main.tex:4508` (`\secref{otherpriors}` →
  `\secref{yuleprior}`) in the same edit.

No existing LaTeX is modified beyond the placeholder replacement + that one reference
retarget; no code until this proposal is approved.
```
