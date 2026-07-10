# M3 Stage 1 — Plackett-Burman coarse screen

_2026-06-08 · Lambda · doc/archive/post-webgpu-experimental-plan.md §M3 Stage 1_

## Setup

12-run Plackett-Burman fractional factorial over the 7 screen axes (4 free
move-weight dims relative to a fixed `branchSlide=0.5` pivot, +
`subtreeExpansionProb`, `bandWidth`, `logScaleBound`), each at high/low.
Factors occupy PB columns 0–6; the 4 unassigned columns (7–10) are inert
"phantom" axes whose computed effects estimate the noise floor.

- **Fixture:** F-std (protein LG, λ=0.475 μ=0.5 r=0.90, treeHeight 1.0, 4-leaf,
  mean leaf L≈174, `maxBranchLength=10`).
- **Sizing:** R=2 truths × numChains=4 × 2000 iter (burnIn 500, thin 10),
  `gpuPolicy=neither` (CPU — cleanest per-setting cost timing), shared
  `seedBase=20260609` so all 12 points see the same truths/seeds
  (common-random-numbers variance reduction).
- **Figure of merit:** ESS_LL/sec = ESS(logL) / wall-clock-sec, mean over reps.
- Ran in **37 min**, 0 chain failures.

## Marginal effects on ESS_LL/sec

Noise floor (RMS of the 4 phantom-column effects) = **0.033**; max |phantom| =
0.055.

| factor | low→high | Δ ESS/sec | Δ log ESS/sec | \|Δ\|/noise | verdict |
|---|---|---|---|---|---|
| **wAlign** (alignSubtree wt) | 0.5→4   | **−0.144** | −0.79 | 4.38 | survives |
| **subExp** (subtreeExpansionProb) | 0.3→0.8 | **−0.105** | −0.54 | 3.20 | survives |
| **wPGA** (pruneGraftAlign wt) | 0.25→2 | **−0.091** | −0.35 | 2.77 | survives |
| wTS (treeScale wt) | 0.25→2 | +0.044 | +0.29 | 1.34 | borderline |
| wPG (pruneGraft wt) | 0.25→2 | −0.023 | +0.15 | 0.71 | drop |
| logScl (treeScale A) | 0.25→1 | −0.010 | −0.08 | 0.30 | drop |
| band (bandWidth) | 24→64 | −0.007 | −0.01 | 0.22 | drop |

## Interpretation

1. **The three expensive alignment moves dominate, all negatively.** Increasing
   `wAlign`, `subtreeExpansionProb`, or `wPGA` *lowers* ESS_LL/sec. Each makes
   the average MCMC step more expensive (AlignSubtree Forward cost grows with
   subtree size and weight; PGA likewise), so fewer iterations run per second and
   the cheap LL-mixing moves get crowded out. `wTS` (cheap treeScale) is the
   only positive axis — it mixes the log-likelihood cheaply.

2. **`band` is free at this scale** (|Δ|/noise = 0.22). Banding to 24 vs 64
   costs nothing in ESS/sec and (per M2) doesn't clip at L≈174 — so Stage 2 holds
   `bandWidth=24`. `logScaleBound` and `wPG` are likewise inert; held at 0.5.

3. **ESS_LL/sec alone is a trap for a joint tree+alignment sampler.** Taken
   literally it says "starve the alignment moves" — but a chain that rarely
   proposes alignment/topology changes does no structural work; it just rides the
   cheap branch-length moves. The LL trace mixes, but the *posterior over
   alignments and topologies* does not. Stage 1's pTopo was non-discriminating
   (0.88–1.00 across all points) precisely because it is **truth-initialised** —
   a chain that never leaves the truth topology scores pTopo≈1 whether or not it
   can mix. So ESS_LL/sec must be balanced against a genuine structural-mixing
   metric, which Stage 1 cannot supply.

## Survivors → Stage 2

Top-3 by SNR: **wAlign, subExp, wPGA** (clear); **wTS** borderline. Stage 2 grids
the two strongest, **wAlign × subExp (4×4)**, holding wPGA=0.5 (pivot), wTS=1.0
(its + effect), band=24, logScl=0.5, wPG=0.5.

Crucially, Stage 2 switches to **displaced-init chains** (2 truth + 2 displaced,
5 forced PGA moves off truth) so that pTopo becomes a real topology-**mixing**
test — "can the chain recover the true topology from a wrong start?" — which
*penalises* the starve-the-alignment-moves degeneracy that ESS_LL/sec alone
rewards. The Stage-2 Pareto is over (ESS_LL/sec, displaced-pTopo), evaluated
across F-easy/F-std/F-hard/F-big (the 8-leaf F-big captures the
subtreeExpansion × tree-size interaction, plan question 7).

Raw artifacts: `/tmp/evolmoves-m3/stage1/{summary.md,effects.json,results.json}`.
