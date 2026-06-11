# M3 Stage 1 — Plackett-Burman coarse screen (F-big)

Fixture **F-big**: protein LG, λ=0.475 μ=0.5 r=0.9, treeHeight=1, nLeaves=8, mean leaf L≈174, maxBranchLength=10.

Sizing: R=2 truths × numChains=4 × 2000 iter (burnIn 500, thin 10), gpuPolicy=neither, seedBase=20260609 (shared across all 12 points → common random numbers).

Figure of merit: **ESS_LL/sec** = ESS(logL) / wall-clock-sec, per replicate, mean over replicates.

## Design points

| run | wAlign | wBranch | wNode | wPGA | wPG | wTS | subExp | band | logScl | ESS/sec | ±SE | pTopo | R̂_LL | meanL | fail |
|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|
| 0 | + | + | − | + | + | + | − | − | − | 0.788 | 0.012 | 0.542 | 1.01 | 85 |  |
| 1 | − | + | + | − | + | + | + | − | − | 0.473 | 0.144 | 0.603 | 1.01 | 85 |  |
| 2 | + | − | + | + | − | + | + | + | − | 0.381 | 0.081 | 0.388 | 1.01 | 85 |  |
| 3 | − | + | − | + | + | − | + | + | + | 1.008 | 0.064 | 0.458 | 1.00 | 85 |  |
| 4 | − | − | + | − | + | + | − | + | + | 1.183 | 0.002 | 0.641 | 1.00 | 85 |  |
| 5 | − | − | − | + | − | + | + | − | + | 0.494 | 0.257 | 0.607 | 1.00 | 85 |  |
| 6 | + | − | − | − | + | − | + | + | − | 0.623 | 0.088 | 0.545 | 1.00 | 85 |  |
| 7 | + | + | − | − | − | + | − | + | + | 1.190 | 0.036 | 0.463 | 1.00 | 85 |  |
| 8 | + | + | + | − | − | − | + | − | + | 0.496 | 0.013 | 0.588 | 1.00 | 85 |  |
| 9 | − | + | + | + | − | − | − | + | − | 0.698 | 0.094 | 0.362 | 1.00 | 85 |  |
| 10 | + | − | + | + | + | − | − | − | + | 1.035 | 0.138 | 0.598 | 1.01 | 85 |  |
| 11 | − | − | − | − | − | − | − | − | − | 0.647 | 0.212 | 0.497 | 1.00 | 85 |  |

## Marginal effects on ESS_LL/sec (ranked by |effect| / noise)

Noise floor (RMS of 2 phantom-column effects) = **0.0534**; max |phantom| = 0.0755.

| factor | low→high | Δ ESS/sec | Δ log ESS/sec | Δ pTopo | \|Δ\|/noise | survives? |
|--|--|--|--|--|--|--|
| subExp (subtreeExpansionProb) | 0.2→0.8 | -0.3446 | -0.488 | 0.0143 | 6.46 | **yes** |
| logScl (logScaleBound (treeScale A)) | 0.25→1 | 0.2993 | 0.366 | 0.0696 | 5.61 | **yes** |
| wPG (pruneGraft weight) | 0.25→2 | 0.2006 | 0.290 | 0.0804 | 3.76 | **yes** |
| band (bandWidth) | 24→64 | 0.1916 | 0.224 | -0.0965 | 3.59 | **yes** |
| wNode (alignNode weight (R-S)) | 0.5→4 | -0.0806 | -0.150 | 0.0113 | 1.51 | **yes** |
| wBranch (alignBranch weight (HB Gibbs)) | 0.5→4 | 0.0479 | 0.084 | -0.0437 | 0.90 | no |
| wPGA (pruneGraftAlign weight) | 0.25→2 | -0.0346 | -0.035 | -0.0632 | 0.65 | no |
| wAlign (alignSubtree weight) | 0.5→4 | 0.0018 | -0.016 | -0.0071 | 0.03 | no |
| wTS (treeScale weight) | 0.25→2 | 0.0004 | -0.065 | 0.0329 | 0.01 | no |

Phantom-column effects (inert axes, for reference): c9=-0.0755, c10=0.0014

**Survivors (|effect|/noise ≥ 1.5): subExp, logScl, wPG, band, wNode**

_Note: with R=2 truths the phantom noise floor is coarse; borderline axes carry into Stage 2 rather than being dropped, per the plan's "reduce 7 → 2-3" guidance._