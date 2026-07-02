# Proposed LaTeX amendment — F3.5 tip-dating via the heterochronous (serial) coalescent

**Status:** PROPOSAL — awaiting approval before any `doc/tex/` edit (spec-first, per CLAUDE.md).
**Date:** 2026-07-01.  **Task:** #24 (F3.5, tip-dating).

Tip-dating lets leaves carry fixed nonzero **sampling ages** (dated tips) instead of all
sitting at the present.  An investigation (workflow `tipdating-f35-understand`) found the spec
and code are **already heterochronous-ready everywhere except two spots**:

- **Already there:** the time-order constraint `\eqref{eq:timeorder}` admits nonzero leaf ages
  (`\secref{timetree}` L4497–4500 "Leaf ages are fixed input … the tip dates of
  `\secref{calibration}` otherwise"); `\secref{calibration}` item (1) names tip dates as a
  calibration source; `\secref{timescalingmoves}` (L5141) already excludes fixed leaf ages from
  the up-down Jacobian; the `\eqref{eq:coalescentdensity}` density is written generically over
  intervals with `$\nlin_i$` lineages; and (in code) `nodeTimes`/`deriveBranchLengths` handle
  nonzero leaf ages, the calibration-mandate validator detects a `t>0` leaf, and **every
  node-time move already holds leaves fixed**.
- **The only "leaves at 0" assumptions:** (a) the CLI Mode-2 seeder hard-sets leaves to 0 and
  ignores the loaded `sampling.date`; (b) `coalescentIntervals` walks internal ages only with
  `k=N, prev=0` (the contemporaneous Kingman timeline).

So the density's **functional form is unchanged** — `\eqref{eq:coalescentdensity}` already reads
`$-(\nseqs-1)\log\popsize - \frac1\popsize\sum_i\binom{\nlin_i}2 w_i$`; only the *interval
backbone* `$\{(\nlin_i,w_i)\}$` becomes the merged sampling+coalescence timeline, and the
conjugate `$\popsize$`-Gibbs is preserved verbatim.  The amendment is therefore a **one-sentence
generalisation** of `\secref{coalescent}` plus citations.

**Scope (v1):** fixed tip dates + the Rodrigo–Felsenstein **heterochronous constant-`$\popsize$`
coalescent**.  Explicitly deferred (named, per the don't-silently-reduce rule): the **FBD /
birth-death-sampling** prior (dated tips under birth-death need Stadler's sampling-through-time
density + sampled-ancestor moves — a genuinely different process, NOT the reconstructed
Yule/crBD); **sampled tip-date uncertainty** (a leaf-age prior + bounded leaf-age move).

---

## 1. Exact passages to change

### 1a. `\secref{coalescent}` — generalise the interval backbone (main.tex L4558–4561)

**Current:**
```latex
Order the event times of the timed tree --- the $\nseqs$ sampling times (all $0$
for contemporaneous data) and the $\nseqs-1$ internal-node ages --- into
consecutive intervals.  Within interval $i$ the number of extant lineages
$\nlin_i$ is constant and its duration is $w_i$.
```
**Proposed:**
```latex
Order the event times of the timed tree --- the $\nseqs$ sampling times (the tip
dates of \secref{calibration}; all $0$ for contemporaneous data) and the
$\nseqs-1$ internal-node ages --- into consecutive intervals.  Within interval $i$
the number of extant lineages $\nlin_i$ is constant and its duration is $w_i$;
sweeping the merged timeline from the youngest sample, $\nlin_i$ increases by one
at each sampling event and decreases by one at each coalescence
\cite{RodrigoFelsenstein1999,DrummondEtAl2002} (for contemporaneous data all
$\nseqs$ samples enter at time $0$, so $\nlin_i$ runs $\nseqs,\nseqs-1,\ldots,2$
and \eqref{eq:coalescentdensity} is the classical Kingman case).
```
The density `\eqref{eq:coalescentdensity}`, the `$-(\nseqs-1)\log\popsize$` prefactor (exactly
`$\nseqs-1$` coalescences in either case), and the conjugate-Gamma `$\popsize$` note are
**unchanged**.

### 1b. `\secref{bdpriors}` — cite the sampling-through-time / FBD on the existing deferral (main.tex L4730–4732)

**Current:**
```latex
The {\em fossilised} birth-death (serially-sampled, with sampled-ancestor moves of
\secref{timetreemoves} and tip dates of \secref{calibration}) is a later increment.
```
**Proposed:**
```latex
The {\em fossilised} birth-death \cite{Stadler2010,HeathHuelsenbeckStadler2014}
(serially-sampled, with sampled-ancestor moves of \secref{timetreemoves} and tip
dates of \secref{calibration}) is a later increment: serially-sampled tips under a
birth-death process require the sampling-through-time density \cite{Stadler2010}
(a Poisson sampling rate through time), a genuinely different process from the
present-day-$\samplefrac$-sampling reconstructed crBD above --- so tip-dating v1
pairs with the serial coalescent (\secref{coalescent}), not this prior.
```

### 1c. `doc/tex/refs.bib` — four new entries (§3 below)

`RodrigoFelsenstein1999` + `DrummondEtAl2002` are cited in §1a (this increment);
`Stadler2010` + `HeathHuelsenbeckStadler2014` in §1b (the deferred FBD).

---

## 2. Why this change is necessary

- **Fills the tip-dating density gap.** `\secref{calibration}` already *names* tip dates as a
  calibration source, but no tree-prior density scores dated tips.  The serial-coalescent
  interval rule (`$\nlin_i$` up at samplings, down at coalescences) is the missing spec.
- **Corrects the implicit contemporaneous assumption** where it is load-bearing (the interval
  backbone), without touching the density, whose form is already general and reduces exactly to
  Kingman.
- **Names the FBD deferral with its citations** so the birth-death tip-dated case is not
  silently conflated with the reconstructed crBD (feeding dated tips into `\eqref{eq:bddensity}`
  would be *wrong*, not merely approximate).

## 3. New `refs.bib` entries

```bibtex
@incollection{RodrigoFelsenstein1999,
  author    = {Rodrigo, Allen G. and Felsenstein, Joseph},
  title     = {Coalescent Approaches to {HIV} Population Genetics},
  booktitle = {The Evolution of {HIV}}, editor = {Crandall, Keith A.},
  publisher = {Johns Hopkins University Press}, pages = {233--272}, year = {1999},
}
@article{DrummondEtAl2002,
  author  = {Drummond, Alexei J. and Nicholls, Geoff K. and Rodrigo, Allen G. and Solomon, Wiremu},
  title   = {Estimating Mutation Parameters, Population History and Genealogy Simultaneously from Temporally Spaced Sequence Data},
  journal = {Genetics}, volume = {161}, number = {3}, pages = {1307--1320}, year = {2002},
}
@article{Stadler2010,
  author  = {Stadler, Tanja},
  title   = {Sampling-through-time in Birth-Death Trees},
  journal = {Journal of Theoretical Biology}, volume = {267}, number = {3}, pages = {396--404}, year = {2010},
}
@article{HeathHuelsenbeckStadler2014,
  author  = {Heath, Tracy A. and Huelsenbeck, John P. and Stadler, Tanja},
  title   = {The Fossilized Birth-Death Process for Coherent Calibration of Divergence-Time Estimates},
  journal = {Proceedings of the National Academy of Sciences}, volume = {111}, number = {29}, pages = {E2957--E2966}, year = {2014},
}
```

## 4. TypeScript / test / doc impact (implemented AFTER approval)

- **`ts/timetree/coalescent.ts`** (the one new density piece) — generalise `coalescentIntervals`
  (+ `coalescentLogDensity`) to build the **merged event timeline**: collect the nonzero leaf
  ages (currently discarded) as sampling events, merge with the internal (coalescence) ages,
  sort by age, sweep with `$\nlin$` +1 at each sampling and −1 at each coalescence, accumulate
  `$S=\sum_i\binom{\nlin_i}2 w_i$`.  `coalescentLogDensity` returns `$-(N-1)\log Ne - S/Ne$`
  unchanged; `neGibbsOperator` unchanged in form (Gamma(N, S+rate) — only `$S$` changes).
  **Contemporaneous (all-zero leaf ages) stays bit-identical** (regression gate).
- **`ts/cli/evolmoves.ts`** Mode-2 seeder (~L1560) — consume `initialHistory.leafAnnotations`'s
  `'sampling.date'`: seed nonzero leaf `nodeTimes` (offset so the most-recent tip = 0, older
  tips positive), and floor internal ages above their (now possibly nonzero) dated children.
  This also auto-satisfies the calibration mandate via source (1).  No new CLI flag — `--dates`
  already loads the data; this wires it into the time tree.  (Optional `--tip-dating` gate /
  status line.)
- **Moves** — reused verbatim (all already hold leaves fixed).  No move-kernel change.
- **Tests** — (i) contemporaneous **bit-identical regression** (no dates ⇒ current output);
  (ii) **Kingman-reduction** unit test (a single sampling time ⇒ the contemporaneous density);
  (iii) a **heterochronous DB gate** (node-height slide + times-scaling on a small dated-tip
  fixture against `constantCoalescentTermFixedNe`); (iv) a tip-dated Mode-2 **SBC** (Ne-Gibbs +
  node-time moves) reusing the recovery-harness pattern with nonzero seeded leaf ages.
- **Docs** — CLAUDE.md landmark + roadmap F3 row (F3.5 serial coalescent shipped); the
  `--dates` help updated to note it now drives the tip-dated coalescent.

## 5. Deferred (named, not dropped)

- **FBD / birth-death-sampling** tip-dated prior (Stadler 2010 / Heath–Huelsenbeck–Stadler 2014)
  — needs the sampling-through-time density + sampled-ancestor (degree-2) topology moves.  A
  separate increment; shares the conditioned-tree machinery flagged in `\secref{nodecalibration}`.
- **Sampled tip-date uncertainty** — a leaf-age prior + a bounded leaf-age move (BEAST2-style);
  additive, orthogonal to the coalescent-vs-FBD choice.
- **Serially-sampled MASCO** (already flagged deferred at main.tex L8047–8049) and calendar-date
  string parsing (numeric/decimal-year dates only in v1).

## 6. Open question for the reviewer

The `\secref{coalescent}` amendment keeps everything in place (no new subsection) since the
density is unchanged — the merged-timeline rule is a one-sentence generalisation.  Prefer that,
or a dedicated `\subsubsection{Serial (heterochronous) coalescent}` `\seclabel{serialcoalescent}`?
I lean the in-place amendment (minimal, and it mirrors how the density already anticipated it).
