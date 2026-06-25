# HR facility surface audit — the C-mixture sampler as a "resample any target" exemplar

*2026-06-24.  Closes the Holmes–Rubin facility program (#193–197).*

## What was built

A **data-informed block-Gibbs sampler for an immutable site-class substitution
mixture** (LG+C / CAT profile mixtures), end-to-end:

LaTeX spec (`\secref{subparamgibbsmix}`, approved) → mixture Holmes–Rubin E-step
→ three moves (mixing weights, per-class profiles, shared exchangeabilities) →
detailed-balance validation → CLI flag.  It resamples **every** parameter of the
profile-mixture target — `w_c`, `π^{(c)}`, and the shared `ρ` — and composes with
the existing indel/branch terms.

Commits: `a4e6f7b` (engine), `4665b5b` (fold), `3fe27cf` (moves), `82030ca`
(DB), `e1753bd` (CLI).  Files: `ts/substmodels/{block-gibbs,cmixture}.ts`,
`ts/substmodels/holmes-rubin.ts` (mixture E-step), `ts/tkf.ts` (fold),
`ts/options-spec.ts` + `ts/term-codec.ts` + `ts/cli/evolmoves.ts` (surface).

This is the program's reference exemplar: **a kernel that resamples an arbitrary
substitution target was built with NO new framework mechanism** — only the
existing extension surfaces, plus one small reusable primitive (the block-Gibbs
conditional engine) that two consumers now share.

## The surfaces it exercised (the audit)

| Surface | Used for | Verdict |
|---|---|---|
| **Slot-fold (R2)** — `mix.*` slots folded by `tkf92ParamsFromState` into a `BlockyRateMatrix` | The C-mixture is a *static* sub-model, so the fold (not a `boundExtra`-read override) is the right home — same pattern as GTR. | Sufficient & clean. Confirms the R2 rule "slot-fold when the model is a deterministic function of the sampled params; override when it isn't (TKF-DP)." |
| **Block-Gibbs engine** (`block-gibbs.ts`: `gammaBlock*`, `uniformizationAlpha`, `*FreqSubSimplex*`) | The Gamma-block and Dirichlet-sub-simplex conditional families, shared by GTR and the mixture. | **"Second consumer pins the abstraction" confirmed.** The engine extracted from GTR was *exactly* what the mixture needed, with zero shape changes; GTR was refactored onto it byte-identically (golden-pinned). The abstraction is now correct because two consumers drive it. |
| **Mixture E-step / `RateMatrix` seam (R5)** — `BlockyRateMatrix.getNumClasses/getClassWeight/getClassDense` | The mixture E-step reads per-class generators + weights off the folded blocky. | The R5 accessor seam was the precise API needed. The single-class `holmesRubinEStep` stayed byte-untouched (the mixture column body is a parallel helper). |
| **Term registry (C5)** + **OptionSpec (C1/C4)** | `cMixtureBlockGibbs` spec variant + builder; `--sample-cmixture` + weights + `--no-cmixture-normalize`. | A new sampler is ~3 mechanical additions; the registries gave drift-free CLI + manifest + worker-codec wiring (cli-manifest-drift green, clone-safe round-trip pinned). |
| **Operator adaptation hook (F5.5-F)** | Adaptive `K`/`S` on the profile + exch block moves. | Reused unchanged (mirrors GTR's FreqBlock/ExchBlock). |
| **Ref-keyed E-step memo** (`makeRefKeyedCache`) | One shared current-state mixture-E-step cache across the three operators. | A facility primitive reused as-is. |

**Surfaces NOT needed:** no new likelihood-factor override (the fold sufficed);
no Extension B/G/H; no new tempering axis.  The sampler is a pure additive term
+ slots + a shared engine — the cleanest possible shape.

## Reusable findings (the non-obvious ones)

1. **`getRepresentativeDense()` is the single-class mapping carrier when building
   per-class blocks from a blocky base.**  `baseSub.getAlphabetMapping()` on a
   `BlockyRateMatrix` returns the *augmented* `C·A` mapping; feeding that to a
   per-class `buildGtrRateMatrix` mis-sizes the class and felsenstein then
   over-indexes the augmented alphabet (block-index overflow).  Any plugin that
   rebuilds per-class generators from a mixture base must use the
   representative-dense (A×A) mapping.  (Sibling of the #148 mixture warm-start
   fix.)

2. **Mixture label-switching makes per-class means invalid DB statistics.**  With
   near-symmetric class weights the label-permuted posterior modes are
   degenerate; a faster-mixing move collapses the *per-class* mean toward the
   global average, so comparing per-class means across two samplers reads as a DB
   failure when it is not.  Use a **label-invariant** statistic (post-hoc relabel
   by a separating coordinate, here `π[0]`-descending) for any mixture-parameter
   DB test.  The clean weight-move pass on identical infrastructure independently
   corroborated correctness — a useful cross-check when one statistic looks off.

3. **Data-informed M-H block-Gibbs is detailed-balance-exact regardless of how
   good the conditional approximation is** — the conditional quality only moves
   the *acceptance rate*, because the reverse density recomputes the E-step at the
   proposed state.  This is what makes "resample any target" tractable: you write
   the best closed-form conditional you can from the expected sufficient
   statistics, and the M-H correction makes it exact for free.  (Already in the
   spec; restated as the design principle.)

## Conclusion

The extension-surface tidy (R1–R8) plus the block-Gibbs facility primitives
(HR-P0) were sufficient to build a complete, DB-validated, CLI-exposed
data-informed substitution-parameter sampler **without inventing a new framework
mechanism** — validating the program's "tidy the surfaces first, then build the
samplers on them" sequencing.  The one new reusable primitive (the block-Gibbs
conditional engine) emerged from, and is now shared by, two consumers.

Usable now: `evolmoves mcmc -m lg-c10.json --sample-cmixture` (weights + profiles
default-on; `--weight-cmixture-exch >0` to also sample the shared exchangeabilities).
