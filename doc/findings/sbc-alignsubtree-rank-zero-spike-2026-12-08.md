# An unexplained rank-0 spike in `alignSubtree` SBC — OPEN, measured, not isolated (2026-12-08)

**Status: OPEN CANDIDATE.** Measured while attempting the W5 port of `_stat_sbc.test.ts`. The port
was **reverted rather than shipped**, because the only configuration in which it passed was one whose
replicate count was low enough to have lost the power to fail — which is precisely the defect the
2026-12-06 port-faithfulness audit (`port-debt-register.md` §H) exists to stop.

⚠ **This is a CANDIDATE, not a finding about the kernel.** It is equally consistent with a subtlety in
the harness built here. It is recorded so the next attempt starts from the measurements rather than
re-deriving them. ⛔ Do not quote it as a known kernel defect.

## The construction

Simulation-based calibration of the alignment-sampling kernel, `alignSubtree` only:

1. draw a truth history `H⁰` with `analysis::simulator::simulate_history` under TKF92;
2. strip the internal-node sequences (the target sums them out, keeping only lengths) — its leaf
   sequences are the data `y`;
3. run `run_mcmc_native` with `w_align_subtree = 1` and every other weight zero, **started at `H⁰`**;
4. rank `H⁰`'s joint log-likelihood (`engine_log_indel + engine_log_sub`) among the thinned
   post-burn-in samples' and bin the ranks.

The construction's validity rests on `H⁰ ~ p(H)` and `y = leaves(H⁰)` ⇒ `(H⁰, y) ~ p(H, y)` ⇒
`H⁰ | y ~ p(H | y)`, so the chain starts in stationarity and the rank of one exact draw among `S`
more is uniform on `0..=S`.

## What was measured

Fixture: the reference's own `((a:0.3,b:0.2)e:0.1,(c:0.25,d:0.15)f:0.1)g;`, DNA, λ 0.05 / μ 0.07 /
r 0.3, with **branch lengths scaled ×8** — ✔ necessary, because at the reference's own lengths ~74 %
of simulated histories are GAPLESS, the alignment posterior is a point mass, and every sample ties
with the truth. At ×8, **93 % of replicates have a posterior that visits more than one history**.

Ties are broken **at random**, not by the reference's midrank (`sbc.ts:404`): with heavy tying every
midrank is exactly `S/2` and the whole histogram collapses into one bin. A uniform tie-break restores
the exact uniform null for any amount of tying.

```text
  chain                                   replicates   rank histogram (7 bins of 3)     chi2 / crit
  n=1500 burn=500 thin=50, band 12               190   [59,22,27,25,19,23,15]  exp 27.1   47.04 / 22.68
  n=1500 burn=500 thin=50, FULL envelope         190   [57,23,27,28,17,23,15]  exp 27.1   43.36 / 22.68
  n=30000 burn=10000 thin=1000, FULL              52   [17, 8, 5, 9, 6, 3, 4]  exp  7.4   18.00 / 22.68
```

★ The shape is a **spike in bin 0** with a mild downward slope — NOT the U-shape that correlated
posterior draws produce. A rank-0 spike means the truth's joint log-likelihood is systematically
LOWER than the samples', i.e. the chain climbs away from the state it was started in.

★ A 20× longer chain with 20× heavier thinning reduces χ² from 43.4 to 18.0 — but the **spike itself
does not go away**: 17 of 52 replicates (33 %) in bin 0 against an expected 14 %. The pass is a loss
of power (52 replicates instead of 190), not a resolution.

## What has been EXCLUDED, by measurement

- **The banded envelope.** Running at `band_width = 12` versus a full envelope moves χ² only
  47.04 → 43.36. Not the cause. (The band was a real suspicion: at ×8 branch lengths the sequences
  diverge enough for band 12 to bind, which is the asymmetric-support class
  [[no-band-for-hard-alignments]] warns about.)
- **A degenerate fixture.** 93 % of replicates have ≥ 2 distinct posterior histories.
- **Tie-handling.** Ties are broken uniformly at random, so the null is exactly uniform on `0..=S`
  for any amount of tying.
- **Unequal bins.** 7 bins of 3 over 21 possible ranks; equal by construction. ⚠ Separately noted:
  the reference's own `K = 4` over 21 ranks gives bin sizes 5 / 5 / 5 / 6, so its χ² is compared
  against a null that is not uniform over its own bins.

## What has NOT been excluded — the two live hypotheses

1. **The simulator and the target are not the same measure.** If `simulate_history`'s induced law on
   (lengths, pairwise alignments) differs from `exp(engine_log_indel)` — for instance in the root
   length law, or in how the per-node `−(deg−1)·rootLengthLogProb` correction corresponds to a
   top-down draw — then `H⁰` is not a draw from the chain's posterior and the rank is biased with no
   kernel defect at all. ★ Note that W5-45 validated the TARGET's assembly against Machine Boss
   (`rust/src/engine/indel.rs::boss_log_z_tests`), so if the two disagree it is the SIMULATOR that is
   wrong — which would matter well beyond this cell, since every generated fixture inherits it.
2. **A genuine calibration defect in `align_subtree_move`.** Flux balance and the W5-33 occupancy
   cell both pass, but neither compares the chain against the GENERATIVE model; SBC is the only
   instrument here that does.

## The decisive next experiment

Compare the two measures directly, with no chain: draw N histories with `simulate_history` on a tiny
fixture whose history space can be enumerated, and compare the empirical frequencies to
`exp(engine_log_indel + engine_log_sub)` normalised over that enumeration — the W5-45 machinery
already enumerates and normalises exactly this space. A mismatch settles hypothesis 1 immediately
and localises it to the simulator; agreement leaves hypothesis 2 and makes the SBC cell shippable.
