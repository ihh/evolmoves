# A rank-0 spike in `alignSubtree` SBC — ✔ **RESOLVED: NOT a kernel defect** (2026-12-08)

> ## ⛔⛔ SETTLED, 2026-12-09 — THE CAUSE IS TIE HANDLING.  THE EXPLANATION BELOW IS REFUTED.
>
> **The rank-0 spike was `stat_harness::normalised_rank`'s strict-`<` convention, not the kernel and
> not exchangeability.**  On this fixture 76 % of simulated histories are GAPLESS, so the alignment
> posterior is an atom and **89 % of thinned samples equal the truth exactly**; the histogram is then
> decided by the tie rule alone.  Three conventions, same 400 chains, 7 bins:
>
> ```text
>   midrank            (the TS reference)   [0,0,19,1] of 20        χ²  52.40   one bin
>   strict #{x < t}    (the first port)     [59,22,27,25,19,23,15]  χ²  47.04   spike at rank 0
>   fair coin per tie  (the obvious fix)    [14,9,90,168,95,13,11]  χ² 403.53   central hump
>   U₀ jitter          (CORRECT)            [57,55,63,56,48,59,62]  χ²   2.64   flat
> ```
>
> **The start-coupling explanation is refuted by direct measurement.**  The chain's autocorrelation
> time for this scalar is **τ = 2.74 iterations** (ESS 21 871 of 60 000).  The reference burns in 500
> (**182 τ**) and thins by 50 (**18 τ**), so the chain has forgotten `H⁰` many times over.  A target
> mismatch — the W5-47 failure mode — is excluded too: `|cur_ll − recomputed| = 0.000e0` and the
> prior spread over 60 000 iterations is `0.000e0`.
>
> **And the cell still does not ship, for a different and better reason: it has NO POWER.**
> Tempering the alignSubtree accept to `π^1.30` — a gross defect that demonstrably applies
> (acceptance 363936 → 363452) — leaves the histogram at **χ² 2.11**; scaling the rewind Hastings by
> 0.90 moves not a single bin.  Both are invisible because 89 % of ranks are set by the tie-break,
> which is uniform by construction however the sampler behaves.  A powered alignSubtree SBC belongs
> on the larger fixture of `_ultrastat_sbc_long.test.ts`, a separate register row.
>
> What IS gated: `engine::align::moves::align_subtree_sbc_tests` pins τ and the target identity, and
> `stat_harness::normalised_rank_with_ties` plus its guard pins that a fair coin is wrong and that
> `BINS` must divide `n+1` (the reference's `K = 4` over 21 ranks is 5/5/5/6 — non-uniform by
> construction, independently of the sampler).
>
> ⚠ Everything below this banner is kept as the investigation trail.  Its measurements stand; its
> **conclusion does not**.
>
> ## ⛔ CORRECTION, 2026-12-09 — THE REFERENCE WAS NEVER RUN, AND IT IS RED
>
> This finding was written up as though the TypeScript suite PASSED and only the Rust port spiked.
> **That comparison was never made.**  Run on 2026-12-09, `_stat_sbc.test.ts` **FAILS** in 80 s:
>
> ```
> SBC summary (R=30, K=4, χ²_crit=11.34, elapsed=79.1s):
>   FAIL scalar="logLikelihood" chi2=52.40 bins=[0,0,19,1] (n=20)
> ```
>
> Its failure is a DIFFERENT artifact from the one investigated below — a **midrank tie collapse**.
> At this fixture's branch lengths ~74 % of simulated histories are gapless, so the alignment
> posterior is a point mass, every sample ties with the truth, and the midrank rule assigns nearly
> every replicate the same middle rank.  The suite's own header anticipates it: the prior *"produces
> alignments too short for discrete or ratio-based scalars to escape tie-handling artifacts."*
>
> ⇒ **there is no cross-tier disagreement here and there never was.**  Both tiers are red for two
> different harness reasons; nothing in this document is evidence that Rust differs from TypeScript.
> The port used a random tie-break instead of midrank, which removes the collapse and exposed the
> start-coupling artifact analysed below — that analysis stands, but its framing did not.
>
> ⚠ The cost of skipping the control is the point: the investigation below spent a 4 000 000-draw
> simulator check and a 2 000 000-iteration occupancy check reaching a conclusion that one 80-second
> command would have reframed.  ⇒ **run the TypeScript original FIRST when porting a test.**
> `_stat_` suites are excluded from the default jest config, so use
> `npx jest --testPathIgnorePatterns "/node_modules/" --runTestsByPath ts/__tests__/<suite>.test.ts`.


**Status: CLOSED.** ✔ `align_subtree_move`'s stationary law is MEASURED CORRECT on this very
fixture; the rank-0 spike is an **autocorrelation artifact of taking all S posterior draws from one
chain started at the truth**. ⛔ **Do not re-open it as a kernel defect**, and do not re-derive the
measurements — they are below.

The W5 port of `_stat_sbc.test.ts` was **reverted rather than shipped**, and that disposition stands:
the only configuration in which the cell passed was one whose replicate count had dropped low enough
to lose the power to fail, which is the defect the 2026-12-06 port-faithfulness audit
(`port-debt-register.md` §H) exists to stop. See "What this means for the row" at the end.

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

## ★★ UPDATE, same day: hypothesis 1 is EXCLUDED by direct measurement

The decisive experiment named below was run. **The simulator and the target are the SAME measure, in
both halves**, so `H⁰` really is a draw from the chain's posterior and the SBC premise holds.

The test needs no normaliser and no truncation: draw N histories with `simulate_history`, key them
canonically, and compare the FREQUENCY RATIOS of the most-visited states to their DENSITY RATIOS.

```text
  N = 4 000 000 draws, ((A:0.25,B:0.55)P:0.12,C:0.80)R, λ 0.08 / μ 0.11 / r 0.37, binary alphabet

  (a) key = (lengths, pairwise alignments);  density = engine_log_indel
      576 549 distinct states; over the top 12, |log(freq ratio / density ratio)| ≤ 0.0068

  (b) key = (lengths, pairwise alignments, LEAF RESIDUES);  density = engine_log_indel + engine_log_sub
      1 559 835 distinct states; over the top 12, |log(freq ratio / density ratio)| ≤ 0.0088
```

Both are within Monte-Carlo error at these counts. ⇒ `simulate_history` draws exactly from
`exp(engine_log_indel + engine_log_sub)`.

**And the scalar is the chain's own target, bitwise.** Recomputing `engine_log_indel + engine_log_sub`
from each recorded `HistoryRecord` and comparing to the chain's `log_likelihood_untempered_thinned`
gives `diff = 0.000e0` on every sample. So the ranking is done under the measure the chain samples.

## ★ UPDATE: the spike shrinks with chain length, but only slowly

Re-run at MATCHED replicate count (190), 20× the chain and 20× the thinning:

```text
  n=1500  burn=500   thin=50     190 reps  [59,22,27,25,19,23,15]  exp 27.1  χ² 43.36
  n=30000 burn=10000 thin=1000   190 reps  [52,28,22,29,23,22,14]  exp 27.1  χ² 31.86
```

Bin 0 falls 59 → 52 against an expectation of 27.1. Twenty times the chain removes about a fifth of
the excess. ⚠ That is the shape of SLOW MIXING rather than a fixed bias — but a rank-0 SPIKE is not
the signature autocorrelation usually produces (that is a U), and the rate is slow enough that a
residual bias cannot be ruled out from this alone.

## ⚠ The tension that has to be resolved, and it cuts the other way

`analysis::trace_diag::visit_ratio_tests::align_subtree_occupancy_matches_the_target_ratios` (W5-33)
drives the SAME move and compares its stationary OCCUPANCY to `π` directly — 19 rows over 318
distinct states, worst `|logErr|` 0.2285, **zero violations**. If the stationary law were wrong, that
cell is the one built to see it, and it passes. ⇒ the weight of evidence now favours SLOW MIXING over
a wrong stationary law, and the open question is why the departure from uniformity takes the form of
a one-sided spike.

## The next experiment, revised

Do not use rank statistics. Take the W5-45 fixture, whose normalised posterior is ENUMERABLE
(`rust/src/engine/indel.rs::boss_log_z_tests` already enumerates 445 916 histories and the target
integrates to the Machine-Boss `log_z`), and compare the chain's EMPIRICAL occupancy to the exact
normalised posterior — once started AT a high-probability state and once started at a low-probability
one. Agreement from both starts, with the convergence rate visible, separates "wrong stationary law"
from "slow mixing" without any reliance on independence of the draws.

## ★★★ THE RESOLUTION — occupancy on the SBC's OWN fixture

The revised experiment was run. One `alignSubtree`-only chain, **2 000 000 iterations**, full
envelope, on a simulated truth from the SBC fixture itself (4-leaf DNA, ×8 branch lengths), counting
visits per canonical history key and comparing VISIT RATIOS to DENSITY RATIOS — which needs no
normaliser, no enumeration and no truncation.

```text
  1 980 000 samples, 2 631 distinct states; top 15, |log(visit ratio / density ratio)|:
    0.0000  0.0017  0.0068  0.0077  0.0164  0.0157  0.0052  0.0154
    0.0043  0.0001  0.0290  0.0075  0.0074  0.0249  0.0165        ⇒ worst 0.029
```

★ **The chain samples the right measure.** That is the property SBC was being used to test, measured
directly and without rank statistics — and it agrees with W5-33's occupancy cell on a different
fixture.

⇒ **the spike is an artifact of the DRAWS, not of the kernel.** SBC's uniformity needs
`(H⁰, H_1, …, H_S)` to be EXCHANGEABLE. Taking all S draws from a single chain started at `H⁰` gives
a stationary *Markov* sequence, which is reversible but not exchangeable; the samples remain coupled
to the start. ✔ Consistent with everything measured: the spike SHRINKS as the chain lengthens
(59 → 52 at 20×, χ² 43.36 → 31.86) because longer runs approach independence, and it is ONE-SIDED
rather than U-shaped because this posterior has a broad near-modal plateau (the top 12 states lie
within a factor of 2 of each other) with a long tail — a truth drawn from the tail is quickly left
behind and the S samples all sit on the plateau.

## What this means for the row

`_stat_sbc` is **not economically portable as a single-chain rank test**, and neither is its own
reference: R = 20 replicates × 1500 iterations cannot give draws independent enough for the rank null
to hold. Making it valid needs either draws spaced well beyond the autocorrelation time (measured:
20× the chain removed only a fifth of the excess, so the required factor is large) or a construction
that restores exchangeability. ⇒ the row stays unported with this finding as its blocker.

⚠⚠ **SCOPE CORRECTION — this does NOT automatically block the three sibling SBC rows**, and an
earlier version of this file said it did. That was an INFERENCE, not a measurement. `_stat_bd_sbc`,
`_stat_masco_sbc` and `_stat_fbd_sa_sbc` differ structurally from `_stat_sbc`: they rank CONTINUOUS
SCALAR parameters (`d`, `ε`, `ψ`, `Ne`, migration) sampled by Metropolis slides, whose autocorrelation
time is plausibly orders of magnitude shorter than an alignment kernel's on a combinatorial space;
they use **300** replicates rather than 20; and their truth is drawn by self-normalised importance
RESAMPLING from the term's own joint (`drawTreePriorTruthSNIS`), not by a forward simulator. The
exchangeability premise is the same one and must be CHECKED rather than assumed — thin against a
MEASURED autocorrelation time, never an inherited one — but nothing measured here says it fails for
them.

⚠ **What IS worth keeping from the attempt**, and is recorded here rather than in code: the two
fixture facts below (gapless simulations, midrank collapse), the unequal-bin flaw in the reference's
`K = 4`, and the ratio-comparison technique — which settled two separate questions in this
investigation without needing a normaliser.

## The hypotheses as they stood before the resolution

1. ~~The simulator and the target are not the same measure.~~ ✔ **EXCLUDED** — see the update above.
2. **Slow mixing of `align_subtree_move` from a truth start**, making 20 thinned draws far from
   independent and violating SBC's own premise. ★ Now the favoured reading, because W5-33's
   occupancy cell passes. What is unexplained is the ONE-SIDED shape.
3. **A residual calibration bias too small for W5-33's fixture to resolve** (its worst `|logErr|` is
   0.2285 against a simultaneous bound, so a bias well under that would pass). Not excluded.

## The decisive next experiment

Compare the two measures directly, with no chain: draw N histories with `simulate_history` on a tiny
fixture whose history space can be enumerated, and compare the empirical frequencies to
`exp(engine_log_indel + engine_log_sub)` normalised over that enumeration — the W5-45 machinery
already enumerates and normalises exactly this space. A mismatch settles hypothesis 1 immediately
and localises it to the simulator; agreement leaves hypothesis 2 and makes the SBC cell shippable.


## ⚠ What this does NOT say about SBC

Nothing here is an argument against simulation-based calibration. SBC is the only instrument in this
estate that tests the whole composition — prior, likelihood and sampler — against the GENERATIVE
model in one shot. Every other statistical gate here (flux balance, occupancy, the recovery family)
compares the chain to a density computed with the SAME code the chain scores, and so cannot see a
target that is self-consistently wrong.

What is disputed is one FLAVOUR: taking all `S` posterior draws from a single chain started at the
truth, with a thinning interval chosen for cost rather than measured against the autocorrelation
time, and then treating the rank χ² as a pass/fail gate. The premise that fails there is
exchangeability, and it fails silently.

★ **For this kernel there is a strictly more informative decomposition**, and it is what closed the
question. SBC's claim factors into two halves, each measurable without rank statistics and without
any independence assumption, by comparing RATIOS (which need no normaliser):

1. the simulator draws from the target measure — ✔ 4 000 000 draws, ≤ 0.0088 in log over the top 12
   of 1 559 835 states;
2. the chain's stationary occupancy IS the target measure — ✔ 2 000 000 iterations, worst 0.029 over
   the top 15 of 2 631 states.

Together those are SBC's claim, and the third leg — that the target IS the model, which occupancy
alone cannot see because it shares code with the target — is supplied independently by W5-45's
Machine-Boss comparison. **When the decomposition fails you know WHICH half failed**; the rank test
said only "something is wrong" and cost a session to localise.

⇒ the decomposition is available wherever the state space can be visited often enough to count, i.e.
discrete or effectively-discrete spaces. Where it cannot — continuous parameter spaces with no
states to tally — SBC's rank remains the natural statistic, which is exactly the regime of the three
sibling rows.