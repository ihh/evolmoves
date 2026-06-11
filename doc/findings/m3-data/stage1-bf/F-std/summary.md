# M3 Stage 1 — Plackett-Burman coarse screen (F-std)

Fixture **F-std**: protein LG, λ=0.475 μ=0.5 r=0.9, treeHeight=1, nLeaves=4, mean leaf L≈174, maxBranchLength=10.

Sizing: R=2 truths × numChains=4 × 2000 iter (burnIn 500, thin 10), gpuPolicy=neither, seedBase=20260609 (shared across all 12 points → common random numbers).

Figure of merit: **ESS_LL/sec** = ESS(logL) / wall-clock-sec, per replicate, mean over replicates.

## Design points

| run | wAlign | wBranchFull | wNode | wPGA | wPG | wTS | subExp | band | logScl | ESS/sec | ±SE | pTopo | R̂_LL | meanL | fail |
|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|
| 0 | + | + | − | + | + | + | − | − | − | 0.778 | 0.192 | 0.819 | 1.00 | 103 |  |
| 1 | − | + | + | − | + | + | + | − | − | 0.737 | 0.171 | 0.748 | 1.00 | 103 |  |
| 2 | + | − | + | + | − | + | + | + | − | 0.618 | 0.012 | 0.786 | 1.00 | 103 |  |
| 3 | − | + | − | + | + | − | + | + | + | 0.582 | 0.081 | 0.858 | 1.00 | 103 |  |
| 4 | − | − | + | − | + | + | − | + | + | 0.642 | 0.146 | 0.868 | 1.01 | 103 |  |
| 5 | − | − | − | + | − | + | + | − | + | 0.709 | 0.071 | 0.881 | 1.01 | 103 |  |
| 6 | + | − | − | − | + | − | + | + | − | 0.514 | 0.013 | 0.818 | 1.01 | 103 |  |
| 7 | + | + | − | − | − | + | − | + | + | 1.048 | 0.105 | 0.818 | 1.01 | 103 |  |
| 8 | + | + | + | − | − | − | + | − | + | 0.521 | 0.061 | 0.877 | 1.00 | 103 |  |
| 9 | − | + | + | + | − | − | − | + | − | 0.516 | 0.042 | 0.875 | 1.01 | 103 |  |
| 10 | + | − | + | + | + | − | − | − | + | 0.380 | 0.123 | 0.900 | 1.00 | 103 |  |
| 11 | − | − | − | − | − | − | − | − | − | 0.693 | 0.258 | 0.908 | 1.01 | 103 |  |

## Marginal effects on ESS_LL/sec (ranked by |effect| / noise)

Noise floor (RMS of 2 phantom-column effects) = **0.0452**; max |phantom| = 0.0629.

| factor | low→high | Δ ESS/sec | Δ log ESS/sec | Δ pTopo | \|Δ\|/noise | survives? |
|--|--|--|--|--|--|--|
| wTS (treeScale weight) | 0.25→2 | 0.2211 | 0.346 | -0.0525 | 4.89 | **yes** |
| wNode (alignNode weight (R-S)) | 0.5→4 | -0.1516 | -0.231 | -0.0081 | 3.35 | **yes** |
| wBranchFull (alignBranchFull weight (unbanded HB Gibbs)) | 0.5→4 | 0.1042 | 0.150 | -0.0278 | 2.30 | **yes** |
| wPGA (pruneGraftAlign weight) | 0.25→2 | -0.0953 | -0.143 | 0.0133 | 2.11 | **yes** |
| wPG (pruneGraft weight) | 0.25→2 | -0.0790 | -0.120 | -0.0222 | 1.75 | **yes** |
| subExp (subtreeExpansionProb) | 0.2→0.8 | -0.0629 | -0.058 | -0.0369 | 1.39 | maybe |
| band (bandWidth) | 24→64 | 0.0170 | 0.023 | -0.0183 | 0.38 | no |
| logScl (logScaleBound (treeScale A)) | 0.25→1 | 0.0043 | -0.028 | 0.0411 | 0.10 | no |
| wAlign (alignSubtree weight) | 0.5→4 | -0.0032 | -0.051 | -0.0200 | 0.07 | no |

Phantom-column effects (inert axes, for reference): c9=-0.0629, c10=0.0116

**Survivors (|effect|/noise ≥ 1.5): wTS, wNode, wBranchFull, wPGA, wPG**  ·  borderline (≥1.0): subExp

_Note: with R=2 truths the phantom noise floor is coarse; borderline axes carry into Stage 2 rather than being dropped, per the plan's "reduce 7 → 2-3" guidance._