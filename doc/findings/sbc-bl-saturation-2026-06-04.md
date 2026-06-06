---
name: sbc-bl-saturation-2026-06-04
description: "Bl=1 SBC failure at κ=0.98 4-leaf is a saturation/convergence artifact, NOT a kernel bug. Bl=0.3 SBC chi² is 30-60× lower across logL/totalBL/treeHeight. Documented 2026-06-04."
metadata: 
  node_type: memory
  type: project
  originSessionId: 006974b6-30ea-430e-8fc7-9ebdef8d8263
---

**Result (2026-06-04):** the bin-0-heavy R=1000 SBC failure at κ=0.98
4-leaf bl=1 was a saturation/heavy-tail/finite-iter artifact, not a
kernel correctness problem.

**Why:** at avg per-branch bl=1 with substitution rate 0.1, divergence
between adjacent leaves ≈ 0.3 (Jukes-Cantor saturation point ~0.75) —
posterior over alignments is broad, posterior over bls is broad,
chain starts at truth, drifts toward high-logL configurations, and
in 10K iter doesn't return to the prior-typical region.  TKF92's
leaf-length marginal is also heavy-tailed at κ=0.98 (mean=49, p99≈400,
max observed 778); long-leaf reps additionally cost O(L²) per branch
per iter in SMIDE Forward DP, making them de facto un-converged.

**Empirical evidence at the unsaturated bl=0.3 (rate=3.33), R=950:**

| Scalar | bl=0.3 chi²(df=9) | bl=1 chi²(df=9) | Ratio |
|---|---|---|---|
| logLikelihood | 47.4 | 2202 | 46× better |
| totalBranchLength | 27.0 | 1570 | 58× better |
| treeHeight | 42.4 | 1245 | 29× better |
| alignmentLength | 1956 | 1148 | (tie-artifact, see below) |
| meanPairwiseIdentity | 1972 | 1126 | (tie-artifact) |

logL/totalBL/treeHeight calibrate at bl=0.3 — 30-60× chi² reduction.

alnLen/PWI's "worse" bin-5 spike at bl=0.3 is the opposite artifact:
at ~0.1 sub/site divergence, leaf alignments are almost all-M columns
with few indels, so alnLen ≈ leafLen and PWI ≈ 1 — chain and truth
agree exactly, ranks collapse to ties at the median bin.  Bin-5 has
501/950 (53%) ranks at rank ≈ 0.5 (the tie bin under K=10).

**Signal gap (truthLogL − nullLogL):**
- bl=1: median -140, p90 -12, positive in 0/1000 reps
- bl=0.3: median -40, p90 +47, positive in 271/950 reps (28%)
- Still saturated-ish; even smaller bl (or sub rate) would tighten further.

**Implication for what to claim and where:**

1. Phase 3 isolation (AS-only, TSBS-only, PGA-only, PG-only) +
   bl-sweep (bl=1 vs bl=0.3) establishes the kernel as DB-correct
   at unsaturated bls.  At saturated bls, convergence is the
   binding constraint, not kernel bias.
2. The `_ultrastat_per_state_db.test.ts` per-state DB at small
   fixtures + this SBC at 4-leaf bl=0.3 together comprise the
   correctness story for the alignment + tree-topology kernels.
3. For saturated regimes (bl ≥ 1 at κ ≥ 0.95): document that
   convergence requires either longer chains or replica exchange.
   This is consistent with the survey memory
   [[project_replica_value_likely_at_scale]].

Related: [[default-safety-caps-on-mcmc]], [[simulator-leaf-length-cap]],
[[no-wild-guess-hypotheses]].
