# Sub-1 Dirichlet / concentration prior audit (2026-07-02)

> **UPDATE (2026-07-02, later same day) — the dynfield archetype fix is REVERSED.** Ian confirmed the
> archetype-stationary base MUST stay SPARSE (pseudocount **0.5**, NOT the Laplace 2.0 recommended
> below): the sparsity is load-bearing — it keeps the archetype stationaries distinct, and a flat/Laplace
> base (α≥1) blurs them so the shared vocabulary COLLAPSES. The α<1 fractional-count singularity is
> instead handled by CLAMPING: `block-gibbs.ts:subSimplexBlockAlpha` now floors the effective
> concentration `α+count` at 1e-300 (was a throw) and `logDirichletDensity` floors the density argument x
> at 1e-12 for α<1 — both symmetric ⇒ DB-safe. The clamp, not the inflated pseudocount, is the fix. The
> repo-wide sweep below still stands (no OTHER live sub-1 hazard); only the dynfield-archetype recommendation
> changed. Split-merge MH (Jain-Neal 2004) is the companion move that lets the sparse base escape a
> collapsed-archetype mode (pending, to match the ~/tkf-dp trainer).

Triggered by the dynfield archetype-stationary prior blowing up at pseudocount 0.5 with fractional
data counts (originally fixed → 2.0 Laplace +1; see the UPDATE above — now 0.5 + clamp). A read-only
sweep of all of `ts/` for sparsity-inducing (<1) Dirichlet/Beta/Gamma-shape priors that can hit a
singularity when counts are low.

## Bottom line — NO shipped production default is sub-1

Every Dirichlet/Beta/Gamma-shape prior ships with pseudocount/shape ≥ 1, and every crash-path
(`sampleGamma`/`sampleDirichlet`) is fed `prior + count > 0`. So there is **no live bug** in default
configs. The hazard is a *latent pattern*: a **fractional (soft-EM / responsibility) count** + a
prior a user/driver can push below 1.

## The real hazard class — fractional-count consumers

The dynfield archetype prior (H1/H2, `ts/cluster/dynfield-field-moves.ts`) is the one place the
pattern is EXPOSED (soft HR state-entry counts + the archetype Dirichlet). **Fix: `piArchConc`/
`alphaPrior` = 2.0 (Laplace +1), not 0.5** — protects both the density (`(α−1)·log(x)` boundary
spike) and the sampler (`sampleGamma` throw at `α+N<0`).

The SAME shape, safe ONLY because their default α = 1 (would become live crashes if defaulted <1):
- `cmixture.ts` `MixWeightOperator` `alphaW` (fractional E-step class masses) — the cleanest second instance.
- `cmixture.ts` `MixProfileOperator` / `gtr-pooled.ts` / `gtr-blockgibbs.ts` `aPi` via `uniformizationAlpha`
  (all added terms ≥ 0 ⇒ α stays ≥ aPi ⇒ sampler safe for any aPi>0; the RW *density* can still spike
  near the boundary at aPi<1).
- `mixdom-train.ts` `aPi`/`alphaNu` (fractional E[n^dom]/E[D]).
- `phylogeo/trait-ctmc.ts` `exchConc`/`freqConc`.

## SAFE (integer counts or guarded) — do not touch

codon-site-ω / raser-persite δ (integer grid counts, `δ+n>0`); CAT a_π; dynfield `piClassConc` (integer
column counts); CRP/CAT α_z (log-space slice ⇒ α>0 structural, no `1/α` or `(α−1)` singularity, SAFE
even for a sparse shape<1 DP prior); invariable / mixdom-train Beta (shape-1 boosting in `sampleGamma`
+ boundary `-Infinity` guards); yule/coalescent/growth Erlang (integer shapes); all rate priors
(Exp/LogNormal/Uniform, singularity-free); +Γ shape α (guarded >0). `calibration.ts` user `gamma`
shape<1 is a documented user-config caveat (density→∞ as MRCA age→offset), guarded at exact 0.

## Two hardenings recommended beyond the 0.5→2.0 fix (footgun-throw discipline)

1. **A guard at the fractional-count α-construction sites** (`block-gibbs.ts subSimplexBlockAlpha` /
   `proposeFreqSubSimplex`, `cmixture MixWeightOperator` `aF`): `max(α, ε)` floor OR a config-time
   `if (conc < 1) warn/throw` — so a future sub-1 default surfaces as a clear message, not a cryptic
   mid-run `sampleGamma: shape must be positive`.
2. **`logDirichletDensity` (`gtr.ts`) `x[i]<=0` guard does NOT catch `x→0⁺` with α<1** (the
   `(α−1)·log(x)` finite spike). If a sub-1 prior is ever intentionally kept, clamp `x` to a small
   floor (mirror the `π_j` 1e-300 floor in `uniformizationAlpha`).

Applied alongside the dynfield review (so as not to interfere with the running dynfield agent's use
of `block-gibbs.ts`).
