# M3 Stage 1 — Plackett-Burman coarse screen (F-hard)

Fixture **F-hard**: protein LG, λ=0.475 μ=0.5 r=0.92, treeHeight=2, nLeaves=4, mean leaf L≈249, maxBranchLength=20.

Sizing: R=2 truths × numChains=4 × 2000 iter (burnIn 500, thin 10), gpuPolicy=neither, seedBase=20260609 (shared across all 12 points → common random numbers).

Figure of merit: **ESS_LL/sec** = ESS(logL) / wall-clock-sec, per replicate, mean over replicates.

## Design points

| run | wAlign | wBranchFull | wNode | wPGA | wPG | wTS | subExp | band | logScl | ESS/sec | ±SE | pTopo | R̂_LL | meanL | fail |
|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|
| 0 | + | + | − | + | + | + | − | − | − | 0.740 | 0.042 | 0.992 | 1.02 | 127 |  |
| 1 | − | + | + | − | + | + | + | − | − | 0.471 | 0.036 | 1.000 | 1.02 | 127 |  |
| 2 | + | − | + | + | − | + | + | + | − | 0.136 | 0.011 | 0.950 | 1.03 | 127 |  |
| 3 | − | + | − | + | + | − | + | + | + | 0.593 | 0.050 | 0.755 | 1.01 | 127 |  |
| 4 | − | − | + | − | + | + | − | + | + | 0.524 | 0.015 | 1.000 | 1.00 | 127 |  |
| 5 | − | − | − | + | − | + | + | − | + | 0.399 | 0.039 | 0.908 | 1.01 | 127 |  |
| 6 | + | − | − | − | + | − | + | + | − | 0.435 | 0.110 | 0.993 | 1.02 | 127 |  |
| 7 | + | + | − | − | − | + | − | + | + | 0.574 | 0.061 | 1.000 | 1.00 | 127 |  |
| 8 | + | + | + | − | − | − | + | − | + | 0.449 | 0.022 | 0.897 | 1.01 | 127 |  |
| 9 | − | + | + | + | − | − | − | + | − | 0.512 | 0.018 | 0.952 | 1.00 | 127 |  |
| 10 | + | − | + | + | + | − | − | − | + | 0.475 | 0.098 | 0.994 | 1.02 | 127 |  |
| 11 | − | − | − | − | − | − | − | − | − | 0.657 | 0.238 | 1.000 | 1.01 | 127 |  |

## Marginal effects on ESS_LL/sec (ranked by |effect| / noise)

Noise floor (RMS of 2 phantom-column effects) = **0.0328**; max |phantom| = 0.0387.

| factor | low→high | Δ ESS/sec | Δ log ESS/sec | Δ pTopo | \|Δ\|/noise | survives? |
|--|--|--|--|--|--|--|
| subExp (subtreeExpansionProb) | 0.2→0.8 | -0.1662 | -0.414 | -0.0725 | 5.06 | **yes** |
| wNode (alignNode weight (R-S)) | 0.5→4 | -0.1382 | -0.343 | 0.0239 | 4.21 | **yes** |
| wBranchFull (alignBranchFull weight (unbanded HB Gibbs)) | 0.5→4 | 0.1190 | 0.326 | -0.0417 | 3.63 | **yes** |
| wPG (pruneGraft weight) | 0.25→2 | 0.0854 | 0.261 | 0.0047 | 2.60 | **yes** |
| band (bandWidth) | 24→64 | -0.0697 | -0.214 | -0.0236 | 2.12 | **yes** |
| wAlign (alignSubtree weight) | 0.5→4 | -0.0578 | -0.217 | 0.0353 | 1.76 | **yes** |
| wTS (treeScale weight) | 0.25→2 | -0.0464 | -0.197 | 0.0433 | 1.41 | maybe |
| wPGA (pruneGraftAlign weight) | 0.25→2 | -0.0425 | -0.191 | -0.0564 | 1.29 | maybe |
| logScl (logScaleBound (treeScale A)) | 0.25→1 | 0.0105 | 0.131 | -0.0556 | 0.32 | no |

Phantom-column effects (inert axes, for reference): c9=0.0257, c10=-0.0387

**Survivors (|effect|/noise ≥ 1.5): subExp, wNode, wBranchFull, wPG, band, wAlign**  ·  borderline (≥1.0): wTS, wPGA

_Note: with R=2 truths the phantom noise floor is coarse; borderline axes carry into Stage 2 rather than being dropped, per the plan's "reduce 7 → 2-3" guidance._