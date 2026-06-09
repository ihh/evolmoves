# M3 Stage 1 — Plackett-Burman coarse screen (F-std)

Fixture **F-std**: protein LG, λ=0.475 μ=0.5 r=0.9, treeHeight=1, nLeaves=4, mean leaf L≈174, maxBranchLength=10.

Sizing: R=2 truths × numChains=4 × 2000 iter (burnIn 500, thin 10), gpuPolicy=neither, seedBase=20260609 (shared across all 12 points → common random numbers).

Figure of merit: **ESS_LL/sec** = ESS(logL) / wall-clock-sec, per replicate, mean over replicates.

## Design points

| run | wAlign | wPGA | wPG | wTS | subExp | band | logScl | ESS/sec | ±SE | pTopo | R̂_LL | meanL | fail |
|--|--|--|--|--|--|--|--|--|--|--|--|--|--|
| 0 | + | + | − | + | + | + | − | 0.075 | 0.010 | 0.928 | 1.19 | 103 |  |
| 1 | − | + | + | − | + | + | + | 0.163 | 0.030 | 0.911 | 1.11 | 103 |  |
| 2 | + | − | + | + | − | + | + | 0.214 | 0.064 | 0.908 | 1.03 | 103 |  |
| 3 | − | + | − | + | + | − | + | 0.210 | 0.070 | 1.000 | 1.06 | 103 |  |
| 4 | − | − | + | − | + | + | − | 0.206 | 0.027 | 0.952 | 1.02 | 103 |  |
| 5 | − | − | − | + | − | + | + | 0.414 | 0.035 | 0.912 | 1.06 | 103 |  |
| 6 | + | − | − | − | + | − | + | 0.055 | 0.010 | 0.981 | 1.06 | 103 |  |
| 7 | + | + | − | − | − | + | − | 0.120 | 0.018 | 0.965 | 1.06 | 103 |  |
| 8 | + | + | + | − | − | − | + | 0.128 | 0.014 | 0.883 | 1.24 | 103 |  |
| 9 | − | + | + | + | − | − | − | 0.244 | 0.090 | 0.907 | 1.13 | 103 |  |
| 10 | + | − | + | + | + | − | − | 0.189 | 0.090 | 0.925 | 1.10 | 103 |  |
| 11 | − | − | − | − | − | − | − | 0.409 | 0.013 | 0.939 | 1.04 | 103 |  |

## Marginal effects on ESS_LL/sec (ranked by |effect| / noise)

Noise floor (RMS of 4 phantom-column effects) = **0.0329**; max |phantom| = 0.0548.

| factor | low→high | Δ ESS/sec | Δ log ESS/sec | Δ pTopo | \|Δ\|/noise | survives? |
|--|--|--|--|--|--|--|
| wAlign (alignSubtree weight) | 0.5→4 | -0.1443 | -0.789 | -0.0050 | 4.38 | **yes** |
| subExp (subtreeExpansionProb) | 0.3→0.8 | -0.1054 | -0.536 | 0.0303 | 3.20 | **yes** |
| wPGA (pruneGraftAlign weight) | 0.25→2 | -0.0912 | -0.348 | -0.0036 | 2.77 | **yes** |
| wTS (treeScale weight) | 0.25→2 | 0.0442 | 0.286 | -0.0083 | 1.34 | maybe |
| wPG (pruneGraft weight) | 0.25→2 | -0.0233 | 0.147 | -0.0397 | 0.71 | no |
| logScl (logScaleBound (treeScale A)) | 0.25→1 | -0.0098 | -0.082 | -0.0036 | 0.30 | no |
| band (bandWidth) | 24→64 | -0.0072 | -0.007 | -0.0100 | 0.22 | no |

Phantom-column effects (inert axes, for reference): c7=-0.0548, c8=0.0180, c9=-0.0303, c10=-0.0096

**Survivors (|effect|/noise ≥ 1.5): wAlign, subExp, wPGA**  ·  borderline (≥1.0): wTS

_Note: with R=2 truths the phantom noise floor is coarse; borderline axes carry into Stage 2 rather than being dropped, per the plan's "reduce 7 → 2-3" guidance._