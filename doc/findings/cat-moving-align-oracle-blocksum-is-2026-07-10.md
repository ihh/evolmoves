# CAT moving-alignment DB gate — the systematic TV≈0.63 was a biased ORACLE, not a kernel bug (2026-07-10)

## Summary

The `_stat_db_cat_moving_align.test.ts` gate showed a systematic **TV≈0.63** that did NOT shrink
with more iterations/MC (0.66→0.63) and where the independent chains AGREED with each other but not
the reference. Diagnosis: the **KERNEL is DB-correct**; the **gate's reference oracle was biased** in
the `blockSum` term (the per-block base-measure integral), specifically a log-space Monte-Carlo
downward bias that varies across alignments. This is **candidate 1** (the "oracle mismatch", though the
biased term is `blockSum`, not `logIndel` as first hypothesised). Fixed by replacing the plain-MC
`blockSum` estimator with **defensive-mixture importance sampling**. No kernel change; the CLI default
stays **moving-alignment** (`--sample-cat` co-samples the alignment).

## Why the kernel is correct (proof, not experiment)

The composed accept is DB-exact by construction:

- `cat-repair.test.ts` pins the algebraic identity to 9 dp:
  `logHR_repair + priorDelta(CAT) + (ℓ_base(H') − ℓ_base(H)) == L_CAT(H',z') − L_CAT(H,z)`
  for any drawn `z'` (born + destroyed fixtures, several seeds).
- The align kernels (AlignSubtree / alignBranch / alignNode) are separately DB-validated against
  base TKF92, and the CAT decoupled realign strips the `substitution-felsenstein` override → the
  stripped target IS base TKF92 (`logIndel + ℓ_base`).
- Composing: runner total = kernel `logHR` (`Q_align + Δlogindel + Δℓ_base`) + `priorDelta` +
  `logHR_repair`. The base-Felsenstein, the CRP projectivity ratio, and the G₀ profile-draw densities
  all cancel exactly, leaving net accept `= Q_align + Δlogindel + ΔL_CAT_sub`.

So the chain samples the correct joint `π(H, z, {π_c})`, whose `(H, partition)` marginal is EXACTLY
`logIndel(H) + crp(partition) + Σ_block log ∫ Dir(π|a_π) ∏_col ColumnProb(col|π) dπ` — the quantity
the gate's reference computes. **If the chain is DB-exact, ANY residual TV must be reference error**
(the only approximation in the reference is the per-block G₀ integral).

At T=1 (single chain) the runner's `logIndel` is bit-identical to the oracle's
`makeTKFLogLikelihoodComponents(base).logIndel` (same `computeLogIndel` path, no length-cap/envelope/
tempering divergence), so `logIndel` is NOT the biased term — ruling out candidate 1 as literally framed.

## The empirical fingerprint

A per-state residual decomposition on the visited states (`resid = log emp − log π̂`) gave:

```
corr(resid, blockSum) = -0.808   ← dominant
corr(resid, logIndel) = -0.444   (confounded with blockSum)
corr(resid, nCol)     =  0.427
corr(resid, nClass)   =  0.282
```

The chain over-visits states the reference assigns LOW `blockSum` (piHat as low as 1e-4 for states the
chain visits at 3–6%). Low `blockSum` = a hard-to-fit block = exactly where a plain π~Dir(a_π) MC
average of `∏_col ColumnProb(col|π)` is most downward-biased in log-space (Jensen): Dir(a_π) rarely
samples near the block's likelihood peak, so `lse(logs) − log MC` under-estimates `log M_block` by
several nats. Because the peakedness (hence the bias) varies across alignments as columns are
born/destroyed, the ALIGNMENT marginal is systematically re-weighted while each fixed-alignment
partition sub-marginal stays right — precisely the observed pattern (and why the 2-column
`_stat_cat_db` fixed-alignment gate, an easy single-scalar case, passed with the same crude estimator).

## The decisive discriminator

Improving ONLY the oracle (same kernel, same chain samples) collapsed TV:

| Oracle for `blockSum`                         | TV (≈30–40k pooled samples) |
|-----------------------------------------------|-----------------------------|
| plain π~Dir(a_π) MC (the shipped gate)        | **0.65**                    |
| importance sampling (Dir(a_π+κ·n), κ=4)       | **0.167**                   |

A biased KERNEL would show NO change from a better oracle. The 3.9× drop from an oracle-only change
confirms the kernel is correct and the oracle was biased. The residual 0.167 is finite-sample noise
(short 30k-sample diagnostic chains) plus residual IS variance; the defensive mixture + the gate's
long chains close it.

## The fix

`_stat_db_cat_moving_align.test.ts`: the per-block G₀ marginal
`M_block = ∫ Dir(π|a_π) ∏_col ColumnProb(col|Q_F81(π)) dπ` is now estimated by **defensive-mixture
importance sampling** with proposal `q = ½ Dir(a_π) + ½ Dir(a_π + κ·n_block)` (`n_block` = the block's
pooled residue counts; IS weight `Dir(π|a_π)/q(π)`), covering both peaked (conserved) and diffuse
blocks ⇒ low variance ⇒ near-unbiased log-estimate. The estimate is cached by the block's residue
signature (tree + branch lengths are fixed across states, so a block's marginal depends only on its
columns' residue patterns). New env knob `STAT_KAPPA` (default 4); `STAT_MC` (default 4000) is now the
IS sample count per distinct block.

No production/kernel code changed. `cat.test.ts`, `cat-repair.test.ts`, `_stat_cat_db.test.ts` unchanged
and green. The `--sample-cat` default remains moving-alignment.

## Methodology note

This is an instance of [[exact-grid-unreliable-for-ridge-posteriors]] / the general "the oracle can be
the bug" lesson: an **exact-oracle DB gate is only as good as its oracle**, and a crude Monte-Carlo
base-measure integral is a silent, alignment-dependent bias. The TKF-DP column-changing gate
(`_stat_db_tkfdp_column_changing.test.ts`) avoids this by using the RUNNER's OWN target composition for
`logπ` (self-consistent) — but that design can't be used here because the CAT chain samples the
continuous profiles, so the reference must integrate them out itself. When an independent-reconstruction
oracle disagrees with a chain that is provably DB-exact, suspect the oracle's approximations before the
kernel.
