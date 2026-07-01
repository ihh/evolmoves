# Generative SBC for the Yule / crBD tree priors, and a normalization subtlety

**Date:** 2026-07-01
**Scope:** F3 diversification tree priors (`\secref{yuleprior}`, `\secref{bdpriors}`).
**Artifacts:** `ts/__tests__/_stat_yule_sbc.test.ts`, `ts/__tests__/_stat_bd_sbc.test.ts`,
`ts/__tests__/__test_helpers__/tree-prior-sbc.ts`.

## TL;DR

Both the Yule (`yuleTerm`) and constant-rate birth-death (`birthDeathTerm`) priors now
have a **generative simulation-based calibration** test (rank-uniformity of the truth
parameters among posterior draws). Getting a *valid* SBC required first settling a
normalization fact about the crown-conditioned densities — **not a spec bug**, but a
subtlety that makes a naïve "θ⁰ ~ hyperprior, tree⁰ ~ forward process" recipe target the
wrong joint.

## The subtlety: the joint's parameter-marginal is NOT the hyperprior

SBC's identity requires drawing the truth `(θ⁰, tree⁰)` from **exactly** the joint the
term defines, `T(θ, tree) ∝ exp(term.logProb)`, then checking that the sampler's posterior
ranks of `θ⁰` are uniform. The trap: for these priors the joint's parameter-marginal is
*not* the clean hyperprior, because the crown-conditioned density's times-integral
`Z_times(θ) = ∫ exp(density(times;θ)) d(times)` is **θ-dependent**:

- **Yule.** Measured `log Z_times(λ)` drops by exactly `−log 2` per doubling of λ ⇒
  `Z_times(λ) ∝ 1/λ` (confirms the analytic interval-cone integral). So the properly
  normalized times-density carries `λ^{N-1}`, and the term's `(N-2)logλ − λL` is that
  divided by λ — i.e. the crown-conditioned density is scale-improper in `t_1` on its own,
  which is exactly why the **Option-1 root-age `Exp` prior** is needed (it makes the joint
  proper and fixes the Mode-2 time scale). The λ-Gibbs `Gamma(N-1, L+rate)` is the exact
  λ-conditional of the term's joint (Z_times cancels — it is λ-dependent but the Gibbs
  conditions on fixed times).
- **crBD.** `Z_times(d, ε)` varies non-trivially with `(d, ε)` (measured), because `p_1`'s
  shape depends on both. So even conceptually there is no clean forward process whose
  parameter-marginal is `Exp(d)·Uniform(ε)`.

Consequence: a standard SBC recipe would silently target a different joint and could pass
or fail for the wrong reason.

## The fix: draw truth from the term's joint by importance resampling

Instead of a bespoke (and error-prone) reconstructed-process simulator, draw
`(θ⁰, tree⁰)` from `T ∝ exp(term.logProb)` by **self-normalised importance resampling** —
guaranteed consistent with whatever density the term actually computes, for both priors,
with no Stadler-formula risk. `θ` is proposed from its hyperprior and the N-1 ranked-tree
interval widths `w_k` (duration with `k` lineages) from an envelope; the weight is
`exp(density + rootPrior − logEnvelope)` (the hyperprior cancels).

### The envelope matters — and a single rate is not enough for the crBD

The exact Yule times-conditional is `w_k ~ Exp(λk + rootRate)`, so a **single-rate**
envelope gives near-unit efficiency for the Yule (weights `∝ λ^{N-2}/Π(λk+r)`, ess≈K).

For the crBD it is a trap: the peak time-scale runs from `~1/d` (low turnover, Yule-like)
to `~1/λ = ~(1−ε)/d` (high turnover — the `(λ−μe^{−rt})²` denominator pins times to
`~1/μ`). A `λ`-shaped envelope collapses the worst-case ess to **~10** at ε→1; a
`d`-shaped one to **~1** (both measured). A **2-component uniform mixture** of
`Exp(dk+r)` and `Exp(λk+r)` per interval covers both regimes:

(ess over 300 truth draws, K=50k importance proposals, fixed seeds; measured through the
actual harness):

| envelope | min | p05 | p10 | median |
|---|---|---|---|---|
| single `d` | 2 | 18 | 37 | 311 |
| single `λ` | 2 | 53 | 124 | 1074 |
| **mixture {d, λ}** | **10** | **928** | **1439** | **4202** |

The mixture beats single-rate by ~17× at the 5th percentile and ~4× at the median. The
single `min` (~10) is unavoidable: it comes from the rare near-critical draw `ε→1` (μ→λ)
where the density is pathologically peaked and no fixed envelope is efficient — a lone
low-ess truth draw, diluted 1/300 in the rank histogram. The `_stat_bd_sbc` gate is on the
**median (>2000)** and **p05 (>400)** — both catch a single-rate regression with margin —
not the min.

## Results

- **Yule** (exact λ-Gibbs): `R=300`, rank counts `[68,86,68,78]`, **χ²=3.04** (≪ 16.27),
  min IS ess 33076/40000.
- **crBD** ((d, ε) Metropolis slides — the discriminating case, since the slides must
  *equilibrate*, not just match a Gibbs formula): rank χ² small for both `d` and `ε`
  (see the test log), min IS ess in the hundreds with the mixture envelope.

## Takeaways (reusable)

1. For a crown/origin-conditioned tree prior, **check whether the density's times-integral
   is parameter-dependent before designing an SBC** — if it is, the joint's parameter
   marginal is not the hyperprior, and truth must be drawn from the joint itself.
2. **Importance resampling of `exp(term.logProb)`** is a simulator-free, density-consistent
   way to draw SBC truth for any owned-target term — no separate generative code to keep in
   sync with the density.
3. When the target's peak scale spans regimes (here low- vs high-turnover crBD), a
   **mixture importance envelope** avoids catastrophic ess collapse that a single rate
   silently suffers.
