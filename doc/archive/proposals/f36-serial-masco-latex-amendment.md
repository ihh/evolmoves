# Proposed LaTeX amendment — serially-sampled MASCO (`\secref{masco}`)

**Status:** PROPOSAL — awaiting approval before any `doc/tex/` edit (spec-first, per CLAUDE.md).
**Date:** 2026-07-01.  **Task:** #24 F3.6(b) serial MASCO (the structured-coalescent analogue of
the F3.5 serial coalescent just shipped).

Serially-sampled MASCO lets the structured-coalescent tips carry **dated** sampling ages (the
same `--dates` tip dates the serial coalescent now consumes), instead of all sitting at the
present.  As with the serial coalescent, this is a **small** change: the MASCOT density
(migration + no-coalescence penalty + coalescence) is **unchanged**; only the *backward-walk
event timeline* gains sampling events — a leaf-lineage enters as a one-hot **p** in its deme at
its dated age (going back in time), exactly the merged sampling+coalescence timeline of
`\secref{coalescent}`, now structured per deme.

The `\secref{masco}` "Backward walk" paragraph **already** describes this ("at each leaf a
lineage enters as a one-hot $\mathbf{p}$ at its observed deme"); the only contemporaneous
assumption is the closing deferral paragraph.  So the amendment is a one-paragraph edit.

**Scope (v1):** serially-sampled tips under constant $\demene$, $\dememig$.  Still deferred
(named): **skyline** $\demene(t)$ (time-varying per-deme size).

---

## 1. Exact passage to change

### `\secref{masco}` closing paragraph (main.tex L8057–8059)

**Current:**
```latex
The first cut assumes contemporaneous tips (all leaves at age 0) and constant
$\demene$, $\dememig$; serially-sampled tips (tip dates as additional sampling
events) and skyline $\demene(t)$ are later increments.
```
**Proposed:**
```latex
Serially-sampled tips (\secref{calibration}) enter the backward walk as additional
events: going back in time a leaf-lineage appears at its sampling age as a one-hot
$\mathbf{p}$ in its deme, exactly the merged sampling+coalescence timeline of
\secref{coalescent} structured per deme.  The migration, no-coalescence penalty, and
coalescence contributions above are unchanged; only the event set they run over gains
the sampling events.  For contemporaneous data all leaves enter at time $0$, leaving
only coalescences, which recovers the plain structured coalescent.  This first cut
takes constant $\demene$, $\dememig$; skyline $\demene(t)$ is a later increment.
```

No new equations, no new citations (`\cite{MullerEtAl2017masco}` already covers MASCOT, which
handles serial sampling).  The reduction paragraph (`\ndeme=1`) still reduces to the (now
serial-general) Kingman `\eqref{eq:coalescentdensity}`.

## 2. Why this change is necessary

- **Fills the serial-MASCO gap** the deferral paragraph names.  The density is already written
  serial-general; the deferral was the only contemporaneous statement, and it is now false for
  the shipped code (a small amendment brings the spec into line with the implementation, as the
  serial coalescent did for `\secref{coalescent}`).
- **Keeps skyline explicitly deferred** (time-varying $\demene(t)$ is a genuinely larger change —
  a per-interval size, not just a richer event timeline).

## 3. TypeScript / test / doc impact (implemented AFTER approval)

- **`ts/phylogeo/mascot.ts`** `mascotLogDensity` — the one code change.  Currently it marks
  every leaf extant at age 0 and walks only the sorted internal (coalescence) ages from
  `prevAge = 0`.  Generalise to the **merged event timeline**: build a sorted list of SAMPLING
  events (dated leaf ages — add the leaf's one-hot **p** to the extant set) and COALESCENCE
  events (internal ages — merge two lineages); between consecutive events migrate the extant
  **p**'s and accrue the no-coalescence penalty; at a sampling add the lineage, at a coalescence
  merge.  Contemporaneous (all leaf ages 0) is **bit-identical** (all samplings collapse at time
  0 with `w=0`, then only coalescences remain — a regression gate).
- **Moves** — reused unchanged (the same Mode-2 node-time moves; the tip-date out-of-support
  guard added in F3.5 already protects the scale-about-origin moves).
- **CLI** — no new flag: `--masco` + `--dates` already coexist; the seeder seeds nonzero leaf
  ages, and `mascotLogDensity` now scores them.  Update the `mascot.ts` `v1:` docstring.
- **Tests** — (i) a contemporaneous **bit-identical regression** (the current mascot tests must
  pass unchanged); (ii) a **`K=1` reduction** check that serial MASCO equals the serial
  coalescent `S` density on a dated fixture (the `\ndeme=1` reduction, extended to serial tips);
  (iii) a small **DB/recovery** check on a 2-deme dated fixture (or at minimum a finite-density
  smoke + the K=1 reduction, given the MASCOT density has no conjugate move — its Ne/M are
  Metropolis, like the contemporaneous DB gate already covers).
- **Docs** — CLAUDE.md F3.6 landmark + roadmap (serial MASCO shipped, skyline deferred).

## 4. Deferred (named, not dropped)

- **Skyline** $\demene(t)$ (time-varying per-deme effective size) — a per-interval size vector,
  a larger increment.
- Everything the F3.5 note defers (FBD, tip-date uncertainty) is orthogonal.

## 5. Open question

The amendment keeps `\secref{masco}` in place (no new subsection) — the serial generalisation is
one paragraph, mirroring the in-place `\secref{coalescent}` serial amendment.  OK, or prefer a
dedicated note?
