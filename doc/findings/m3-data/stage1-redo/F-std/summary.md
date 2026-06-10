# M3 Stage 1 — Plackett-Burman coarse screen (F-std)

Fixture **F-std**: protein LG, λ=0.475 μ=0.5 r=0.9, treeHeight=1, nLeaves=4, mean leaf L≈174, maxBranchLength=10.

Sizing: R=2 truths × numChains=4 × 2000 iter (burnIn 500, thin 10), gpuPolicy=neither, seedBase=20260609 (shared across all 12 points → common random numbers).

Figure of merit: **ESS_LL/sec** = ESS(logL) / wall-clock-sec, per replicate, mean over replicates.

## Design points

| run | wAlign | wBranch | wNode | wPGA | wPG | wTS | subExp | band | logScl | ESS/sec | ±SE | pTopo | R̂_LL | meanL | fail |
|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|
| 0 | + | + | − | + | + | + | − | − | − | 0.260 | 0.170 | 0.897 | 1.13 | 103 |  |
| 1 | − | + | + | − | + | + | + | − | − | 0.214 | 0.116 | 0.967 | 1.08 | 103 |  |
| 2 | + | − | + | + | − | + | + | + | − | 0.145 | 0.006 | 0.984 | 1.07 | 103 |  |
| 3 | − | + | − | + | + | − | + | + | + | 0.213 | 0.093 | 0.826 | 1.07 | 103 |  |
| 4 | − | − | + | − | + | + | − | + | + | 0.151 | 0.056 | 0.857 | 1.07 | 103 |  |
| 5 | − | − | − | + | − | + | + | − | + | 0.182 | 0.076 | 0.946 | 1.10 | 103 |  |
| 6 | + | − | − | − | + | − | + | + | − | 0.113 | 0.033 | 0.910 | 1.07 | 103 |  |
| 7 | + | + | − | − | − | + | − | + | + | 0.340 | 0.016 | 1.000 | 1.03 | 103 |  |
| 8 | + | + | + | − | − | − | + | − | + | 0.183 | 0.077 | 1.000 | 1.03 | 103 |  |
| 9 | − | + | + | + | − | − | − | + | − | 0.212 | 0.000 | 0.857 | 1.09 | 103 |  |
| 10 | + | − | + | + | + | − | − | − | + | 0.155 | 0.070 | 0.854 | 1.22 | 103 |  |
| 11 | − | − | − | − | − | − | − | − | − | 0.133 | 0.012 | 0.787 | 1.05 | 103 |  |

## Marginal effects on ESS_LL/sec (ranked by |effect| / noise)

Noise floor (RMS of 2 phantom-column effects) = **0.0195**; max |phantom| = 0.0219.

| factor | low→high | Δ ESS/sec | Δ log ESS/sec | Δ pTopo | \|Δ\|/noise | survives? |
|--|--|--|--|--|--|--|
| wBranch (alignBranch weight (HB Gibbs)) | 0.5→4 | 0.0907 | 0.472 | 0.0349 | 4.65 | **yes** |
| wTS (treeScale weight) | 0.25→2 | 0.0472 | 0.228 | 0.0693 | 2.42 | **yes** |
| subExp (subtreeExpansionProb) | 0.2→0.8 | -0.0336 | -0.143 | 0.0632 | 1.72 | **yes** |
| wNode (alignNode weight (R-S)) | 0.5→4 | -0.0301 | -0.100 | 0.0254 | 1.54 | **yes** |
| logScl (logScaleBound (treeScale A)) | 0.25→1 | 0.0246 | 0.132 | 0.0132 | 1.26 | maybe |
| wAlign (alignSubtree weight) | 0.5→4 | 0.0151 | 0.025 | 0.0676 | 0.77 | no |
| wPG (pruneGraft weight) | 0.25→2 | -0.0146 | -0.063 | -0.0440 | 0.75 | no |
| band (bandWidth) | 24→64 | 0.0082 | 0.001 | -0.0029 | 0.42 | no |
| wPGA (pruneGraftAlign weight) | 0.25→2 | 0.0055 | 0.078 | -0.0260 | 0.28 | no |

Phantom-column effects (inert axes, for reference): c9=-0.0168, c10=0.0219

**Survivors (|effect|/noise ≥ 1.5): wBranch, wTS, subExp, wNode**  ·  borderline (≥1.0): logScl

_Note: with R=2 truths the phantom noise floor is coarse; borderline axes carry into Stage 2 rather than being dropped, per the plan's "reduce 7 → 2-3" guidance._