# AnchorWalk / `logSampledMidpointAlignProb` — `ID`-anchor undercount, localized

_2026-06-09 · Lambda · read-only diagnosis (deterministic probe, reverted)._

Continues the §7 "secondary finding" of `math-review-auxpath-elimination.md`:
`logSampledMidpointAlignProb` under-counts phantom-m / `ID`-anchor splits by
~0.3–0.6 nats. Three independent references agree (`SampleMidpoint` freq ≈
`Σ logSampledMidpointPathProb` ≈ direct triad-path enum ≈ **0.0088** on the
fixture `l="ACG"`, `n="-CG"`, `t_lm=t_mn=0.5`, λ=0.3 μ=0.4 r=0.5); only the
gap-block machinery disagrees (**0.0059**).

## What the deterministic probe established (numbers are exact, no sampling)

Built `TriadHMM(params, 0.5, 0.5)`, raw log-transition matrix `T`, numerator
anchor set `{MM,MD,IM,ID}`. For the `ID→MM` block at `d=1, s=0`:

- `TriadGapBlockMatrix.getLogProb(1,0)` = **−4.332203**.
- `Σ_{k∈{Ds,Dm,Di,Dd}} T[ID][k]+T[k][MM]` = **−4.332203** (Δ = 0).
  → **`buildTriadGapHMM` is NOT mis-wired.** It faithfully sums over its D-type
  gap states; §7 hypothesis (b) [`S^gap`/`E^gap` wiring for `X=ID`] is **false**.
- Raw transitions out of the phantom `ID`: `ID→Ds = ID→Dm = ID→Di = −∞`,
  **only `ID→Dd = −2.825`** is a reachable pure-l-deletion; and **`ID→MD = −3.088`
  is nonzero** but `MD` is excluded from the block (it is a numerator anchor).
- `Σ` including `MD` (`{MD,Ds,Dm,Di,Dd}`) = **−3.793** → the dropped `ID→MD→MM`
  path is worth **0.539 nats**, the right order of magnitude for the §7 gap.

## Sharp remaining question (this is the whole bug, reduced to one decision)

The missing mass is exactly the **`ID→MD→MM`** path. Semantically:
- `Dd` realizes "delete l0 with **no** m-residue" → keeps `Lm=3` (the target bucket).
- `MD` realizes "l0 matches a phantom m′ that is then deleted rel. n" → an **extra
  m-residue**, i.e. `Lm=4`, a *different* split.

So either:
- **(A) gap-block is correct**, and §7's enumeration/sampler conflated the `Lm=4`
  `MD` configuration into the `Lm=3` bucket (no kernel bug — a probe artifact); or
- **(B) gap-block under-counts**, because that l0-deletion ordering legitimately
  belongs to the `Lm=3` split and the anchor decomposition (pinning the phantom as
  an anchor with `d` attributed to the `ID→MM` block) cannot express it.

## Next step (the arbiter)

Compare, on the SAME concrete `(a_lm, a_mn)` phantom split (`Lm=3`):
1. `logSampledMidpointAlignProb` (gap-block, suspect), vs
2. `Σ_{φ : split(φ)=(a_lm,a_mn)} exp(logSampledMidpointPathProb(φ))` — the
   **validated** path-level density (`_stat_kernel_q_density` Measurement 2b).

If (1) < (2) on the m-length-pinned split → **(B)**, real kernel undercount; the
fix is in how the `ID` anchor's adjacent l-deletions are decomposed (anchor-walk
`d`-attribution / the gap-block's inability to carry an `MD`-routed deletion that
preserves `Lm`), and it likely needs a **LaTeX `\samplemidpointalignprob` /
`\triadgaphmm` amendment proposed first** (per CLAUDE.md). If (1) == (2) → **(A)**,
the kernel is fine and §7's secondary finding was a probe artifact; close it.

Reusable probe skeleton (reverted from tree): import `TriadHMM`,
`TriadStateIndex`, `buildTriadGapHMM`, `logTriadGapBlockProb` from `ts/tkf`;
`logSumExp` from `ts/mathutil`. The 1-step localization is just `T[from][k] +
T[k][to]` lookups vs `getLogProb(d,s)`.

## RESOLVED — the bug is REAL (empirical arbiter, z=15.9, N=300k)

Decisive test: on the fixture, fix `phi_ln` (a_ln = `[[1,0],[2,1]]`), run
`SampleMidpoint` N=300k times, bucket by the **alignment** the density actually
sees (matched-pairs of `(a_lm,a_mn)` + `Lm`; `PairwiseAlignment` is gap-order /
multiplicity-agnostic, so this is the exact granularity of `anchorWalkLM`), and
compare each bucket's empirical frequency to `exp(logSampledMidpointAlignProb)`.

Result: **most buckets match (|z|<3); a structured family of phantom-m buckets —
one per `Lm=3..8` — has `freq > density` by a near-constant +0.40 nats** (Δlog
≈ +0.37…+0.44; z up to **15.9**). The sign and ~0.40-nat magnitude match §7's
`0.0088` (truth) vs `0.0059` (gap-block) exactly. (An earlier run bucketed by the
finer `(phi_lm,phi_mn)` and showed the mirror-image `freq < density` at z=−34 —
an artifact of phi being finer than the density; e.g. phi counts 1774+814 merge
into the one `Lm=3` matched-pairs bucket of count 2588.)

**Conclusion: `logSampledMidpointAlignProb` under-counts `ID`-anchor phantom-m
splits by ~0.40 nats.**

**Mechanism — VALIDATED to +0.368 vs empirical +0.374 (a deterministic probe).**
Around a phantom-m (`ID`) anchor, an adjacent `l`-only deletion (or `n`-only
insertion) can be attributed to the gap block *before* the phantom (`SS→ID`) OR
*after* it (`ID→MM`): both are valid triad-path families producing the **same**
`PairwiseAlignment` (which is gap-order/multiplicity-agnostic). `anchorWalkLM`
deterministically attributes it to ONE block (here `ID→MM`, `d=1`), so
`logSampledMidpointAlignProb` sums only that attribution. Summing BOTH
attributions —
`[SS→ID(d=0),ID→MM(d=1)]` (`exp=8.72e-6`) `⊕` `[SS→ID(d=1),ID→MM(d=0)]`
(`exp=3.88e-6`) = `1.26e-5` — gives ratio **1.4453 (Δlog +0.3683)**, matching the
empirical under-count **+0.374** to ~0.006 nats. (NB: `SS→Dd = −∞`; the
alt-attribution paths route through other `D`-emitters in the `(SS,ID)` block, so
the earlier "`ID→MD→MM`" guess was wrong — `MD` would give `Lm=4`, a different
bucket.)

## Fix is spec-level → needs a LaTeX amendment PROPOSED first (CLAUDE.md)

The TS faithfully implements the LaTeX anchor-decomposition. `doc/tex/main.tex`
line 3013 (`\algoref{samplemidpointalignprob}`) specifies
`\anchorset_{\mbox{num}} = \{\matmat,\matdel,\insmat,\insdel\}` and the claim that
the numerator is "summed over **all** triad paths consistent with both
alignments" — but the deterministic single-`(d,s)`-attribution `anchorWalkLM`
(\algoref{anchorwalklm}) feeds it does NOT realize that sum when a phantom `\insdel`
anchor sits between blocks whose emissions could be re-attributed across it. So
this is an **algorithm bug in `\samplemidpointalignprob`/`\anchorwalklm`, not a
TS↔LaTeX divergence.**

**Proposed fix direction (for a LaTeX amendment — NOT yet applied, needs the
author's approval per CLAUDE.md):** sum the numerator over the ways to distribute
each maximal run of `l`-only/`n`-only emissions among the gap blocks separated
only by phantom `\insdel` anchors (which emit nothing in the `(l,n)` view). The
`Lm` (phantom count) stays pinned; only the `(d,s)` partition is marginalized.
Equivalently: collapse consecutive `\insdel`-flanked blocks and let the gap-block
DP carry the emissions across the phantom. Needs care so the denominator and the
non-phantom anchors are untouched, and so the `\triadgaphmm` DP still amortises.

Impact is bounded: §7 notes production `PruneGraft` uses this for BOTH `h_1` and
`h_2` (partial fwd/rev cancellation) and its per-state DB passes, so this is a
latent ~0.4-nat bias on rare phantom splits, not a gross DB break. Confirm the
fix with the same empirical arbiter (freq vs density per alignment bucket should
collapse to |z|<3 everywhere).
