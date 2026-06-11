# M3 Stage 1 — Plackett-Burman coarse screen (F-big)

Fixture **F-big**: protein LG, λ=0.475 μ=0.5 r=0.9, treeHeight=1, nLeaves=8, mean leaf L≈174, maxBranchLength=10.

Sizing: R=2 truths × numChains=4 × 2000 iter (burnIn 500, thin 10), gpuPolicy=neither, seedBase=20260609 (shared across all 12 points → common random numbers).

Figure of merit: **ESS_LL/sec** = ESS(logL) / wall-clock-sec, per replicate, mean over replicates.

## Design points

| run | wAlign | wBranchFull | wNode | wPGA | wPG | wTS | subExp | band | logScl | ESS/sec | ±SE | pTopo | R̂_LL | meanL | fail |
|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|
| 0 | + | + | − | + | + | + | − | − | − | 0.552 | 0.104 | 0.512 | 1.00 | 85 |  |
| 1 | − | + | + | − | + | + | + | − | − | 0.362 | 0.010 | 0.516 | 1.00 | 85 |  |
| 2 | + | − | + | + | − | + | + | + | − | 0.067 | 0.003 | 0.453 | 1.01 | 85 |  |
| 3 | − | + | − | + | + | − | + | + | + | 0.417 | 0.015 | 0.605 | 1.00 | 85 |  |
| 4 | − | − | + | − | + | + | − | + | + | 0.254 | 0.010 | 0.393 | 1.00 | 85 |  |
| 5 | − | − | − | + | − | + | + | − | + | 0.331 | 0.004 | 0.480 | 1.00 | 85 |  |
| 6 | + | − | − | − | + | − | + | + | − | 0.350 | 0.012 | 0.431 | 1.01 | 85 |  |
| 7 | + | + | − | − | − | + | − | + | + | 0.574 | 0.020 | 0.623 | 1.00 | 85 |  |
| 8 | + | + | + | − | − | − | + | − | + | 0.286 | 0.019 | 0.797 | 1.00 | 85 |  |
| 9 | − | + | + | + | − | − | − | + | − | 0.406 | 0.046 | 0.551 | 1.00 | 85 |  |
| 10 | + | − | + | + | + | − | − | − | + | 0.428 | 0.014 | 0.439 | 1.00 | 85 |  |
| 11 | − | − | − | − | − | − | − | − | − | 0.211 | 0.025 | 0.564 | 1.01 | 85 |  |

## Marginal effects on ESS_LL/sec (ranked by |effect| / noise)

Noise floor (RMS of 2 phantom-column effects) = **0.0794**; max |phantom| = 0.1105.

| factor | low→high | Δ ESS/sec | Δ log ESS/sec | Δ pTopo | \|Δ\|/noise | survives? |
|--|--|--|--|--|--|--|
| wBranchFull (alignBranchFull weight (unbanded HB Gibbs)) | 0.5→4 | 0.1593 | 0.573 | 0.1406 | 2.01 | **yes** |
| wNode (alignNode weight (R-S)) | 0.5→4 | -0.1056 | -0.394 | -0.0108 | 1.33 | maybe |
| subExp (subtreeExpansionProb) | 0.2→0.8 | -0.1018 | -0.362 | 0.0333 | 1.28 | maybe |
| wPG (pruneGraft weight) | 0.25→2 | 0.0814 | 0.387 | -0.0956 | 1.02 | maybe |
| logScl (logScaleBound (treeScale A)) | 0.25→1 | 0.0569 | 0.302 | 0.0519 | 0.72 | no |
| wAlign (alignSubtree weight) | 0.5→4 | 0.0457 | -0.031 | 0.0244 | 0.58 | no |
| wPGA (pruneGraftAlign weight) | 0.25→2 | 0.0275 | -0.038 | -0.0475 | 0.35 | no |
| band (bandWidth) | 24→64 | -0.0169 | -0.180 | -0.0419 | 0.21 | no |
| wTS (treeScale weight) | 0.25→2 | 0.0071 | -0.144 | -0.0683 | 0.09 | no |

Phantom-column effects (inert axes, for reference): c9=0.0201, c10=0.1105

**Survivors (|effect|/noise ≥ 1.5): wBranchFull**  ·  borderline (≥1.0): wNode, subExp, wPG

_Note: with R=2 truths the phantom noise floor is coarse; borderline axes carry into Stage 2 rather than being dropped, per the plan's "reduce 7 → 2-3" guidance._