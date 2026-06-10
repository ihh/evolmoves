# M3 Stage 1 — Plackett-Burman coarse screen (F-hard)

Fixture **F-hard**: protein LG, λ=0.475 μ=0.5 r=0.92, treeHeight=2, nLeaves=4, mean leaf L≈249, maxBranchLength=20.

Sizing: R=2 truths × numChains=4 × 2000 iter (burnIn 500, thin 10), gpuPolicy=neither, seedBase=20260609 (shared across all 12 points → common random numbers).

Figure of merit: **ESS_LL/sec** = ESS(logL) / wall-clock-sec, per replicate, mean over replicates.

## Design points

| run | wAlign | wBranch | wNode | wPGA | wPG | wTS | subExp | band | logScl | ESS/sec | ±SE | pTopo | R̂_LL | meanL | fail |
|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|
| 0 | + | + | − | + | + | + | − | − | − | 0.171 | 0.041 | 0.902 | 1.59 | 127 |  |
| 1 | − | + | + | − | + | + | + | − | − | 0.169 | 0.061 | 1.000 | 1.68 | 127 |  |
| 2 | + | − | + | + | − | + | + | + | − | 0.199 | 0.070 | 0.970 | 1.01 | 127 |  |
| 3 | − | + | − | + | + | − | + | + | + | 0.250 | 0.124 | 1.000 | 1.16 | 127 |  |
| 4 | − | − | + | − | + | + | − | + | + | 0.254 | 0.062 | 1.000 | 1.15 | 127 |  |
| 5 | − | − | − | + | − | + | + | − | + | 0.143 | 0.064 | 0.983 | 1.31 | 127 |  |
| 6 | + | − | − | − | + | − | + | + | − | 0.243 | 0.009 | 1.000 | 1.15 | 127 |  |
| 7 | + | + | − | − | − | + | − | + | + | 0.505 | 0.187 | 1.000 | 1.03 | 127 |  |
| 8 | + | + | + | − | − | − | + | − | + | 0.070 | 0.002 | 0.903 | 1.64 | 127 |  |
| 9 | − | + | + | + | − | − | − | + | − | 0.198 | 0.108 | 1.000 | 1.23 | 127 |  |
| 10 | + | − | + | + | + | − | − | − | + | 0.182 | 0.003 | 1.000 | 1.57 | 127 |  |
| 11 | − | − | − | − | − | − | − | − | − | 0.246 | 0.027 | 0.993 | 1.72 | 127 |  |

## Marginal effects on ESS_LL/sec (ranked by |effect| / noise)

Noise floor (RMS of 2 phantom-column effects) = **0.0629**; max |phantom| = 0.0784.

| factor | low→high | Δ ESS/sec | Δ log ESS/sec | Δ pTopo | \|Δ\|/noise | survives? |
|--|--|--|--|--|--|--|
| band (bandWidth) | 24→64 | 0.1115 | 0.528 | 0.0315 | 1.77 | **yes** |
| wNode (alignNode weight (R-S)) | 0.5→4 | -0.0808 | -0.356 | -0.0010 | 1.28 | maybe |
| subExp (subtreeExpansionProb) | 0.2→0.8 | -0.0801 | -0.373 | -0.0065 | 1.27 | maybe |
| wPGA (pruneGraftAlign weight) | 0.25→2 | -0.0575 | -0.123 | -0.0068 | 0.91 | no |
| wTS (treeScale weight) | 0.25→2 | 0.0420 | 0.171 | -0.0068 | 0.67 | no |
| logScl (logScaleBound (treeScale A)) | 0.25→1 | 0.0296 | -0.025 | 0.0035 | 0.47 | no |
| wAlign (alignSubtree weight) | 0.5→4 | 0.0184 | -0.056 | -0.0337 | 0.29 | no |
| wBranch (alignBranch weight (HB Gibbs)) | 0.5→4 | 0.0160 | -0.073 | -0.0238 | 0.25 | no |
| wPG (pruneGraft weight) | 0.25→2 | -0.0156 | 0.082 | 0.0088 | 0.25 | no |

Phantom-column effects (inert axes, for reference): c9=-0.0784, c10=0.0420

**Survivors (|effect|/noise ≥ 1.5): band**  ·  borderline (≥1.0): wNode, subExp

_Note: with R=2 truths the phantom noise floor is coarse; borderline axes carry into Stage 2 rather than being dropped, per the plan's "reduce 7 → 2-3" guidance._