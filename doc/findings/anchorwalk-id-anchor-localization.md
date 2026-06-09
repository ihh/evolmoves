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
