# The topology-mixing gap: EvolMoves vs BAli-Phy on globins (2026-07-13)

A quantified, reproducible characterisation of why EvolMoves mixes tree topology worse than BAli-Phy,
using the instrumented BAli-Phy dumps + the frozen attachment-locus fixtures. All numbers are from the
committed tooling; no narrative beyond them.

## Setup
- Data: globins, 10 taxa (leaves of `/tmp/bp-spr-globins/move_0.before`), LG + TKF92 (λ=0.02 μ=0.021 r=0.5).
- EvolMoves: 3 replicates (seeds 1-3), 4000 iters each, joint alignment+tree, default moves, full envelope,
  `--reattach-attach likelihood` β=0.1 (the default). `ts/experiments/topo-coverage.ts` +
  `--diagnostics-json`.
- BAli-Phy: the 50 accepted single-SPR moves dumped by the instrumented fork (19 distinct topologies).

## 1. Chain-level: topology acceptance is the bottleneck, NOT alignment
EvolMoves per-move acceptance (3 seeds pooled, 4000 iters each):

| move | proposed | accepted | rate |
|---|---|---|---|
| alignBranch (Gibbs) | 1080 | 1080 | **100 %** |
| alignNode | 1086 | 659 | 61 % |
| treeScale | 692 | 436 | 63 % |
| branchSlide | 1016 | 361 | 36 % |
| alignSubtree (realign) | 1752 | 507 | 29 % |
| **pruneGraft (SPR)** | 1071 | 17 | **1.6 %** |
| **pruneGraftAlign (SPRA)** | 1064 | 15 | **1.4 %** |
| **nniAlign (NNIA)** | 2057 | 29 | **1.4 %** |
| **nni** | 2182 | 23 | **1.1 %** |
| **TOPOLOGY combined** | **6374** | **84** | **1.32 %** |

Alignment + branch-length + scale moves mix well (29-100 %); every TOPOLOGY move is stuck at ~1.3 %.
So the gap is specifically topology-move ACCEPTANCE, confirming [[baliphy-topology-mixing]] /
[[attachment-selection-bottleneck]] with a concrete number (it is ~1.3 %, low but nonzero — not literally 0).

## 2. Chain-level: topologies reached
- EvolMoves distinct topologies visited: **5 / 21 / 4** per replicate; **union 22**.
- BAli-Phy dumps: **19** distinct topologies.
- **BAli-Phy topologies EvolMoves NEVER reached across all 3 replicates: 14 / 19.**

So EvolMoves is not frozen (it does move — seed 2 reached 21 topologies), but its low topology acceptance
means each replicate explores a small, largely disjoint neighbourhood, and it misses most of the topologies
BAli-Phy visits. This is the reproducible "moves BAli-Phy makes that we don't" at the chain level.

## 3. Why: proposal shape (from the frozen attachment-locus fixtures + BAli-Phy source)
- BAli-Phy selects the attachment edge ∝ the **FULL Felsenstein likelihood** at β=1 (untempered,
  near-deterministic best edge); it does not temper the proposal (`doc/findings/baliphy-spr-proposal-2026-07-13.md`).
- EvolMoves selects ∝ `exp(β·carried-logSub-surrogate)` with the **default β=0.1**.
- On the frozen agreement fixtures (globins-7/13/15), the tempered surrogate at the default β=0.1 is measurably
  too FLAT vs the true edge posterior (`p_true ∝ exp(truthEdge)`): TV **0.19-0.24**; the TV-minimising
  **β\*≈0.3-0.5** collapses TV to **0.001-0.04** and lifts the accepted edge's proposal prob from ~0.6-0.8 to
  ~0.81-0.997. The surrogate over-separates the top edges ~3×, so it needs β≈0.3, not 0.1
  (`ts/experiments/analyze-tempering.ts`).

**CAVEAT (open):** those three fixtures all already rank the accepted edge TOP under the surrogate (surrRank 0),
so sharpening there only sharpens an already-correct pick. Whether sharpening HELPS overall depends on the MISS
cases (moves where the surrogate mis-ranks the accepted edge) — under construction (a spread of globins fixtures
+ SYFA). If the carried-logSub surrogate mis-ranks vs the full likelihood on those, sharpening would propose the
wrong edge confidently and HURT — in which case the fix is to score with the full likelihood (BAli-Phy's choice),
not just to re-temper. That distinction is exactly what the `--full` column of the surrogate-miss finder and the
miss-case fixtures are being built to resolve.

## Reproduce
```
# chain level
for s in 1 2 3; do evolmoves mcmc -i globins.sto -n 4000 -s $s --alphabet protein --subst-model lg \
    --diagnostics-json diag-s$s.json --samples samples-s$s.sto; done
npx tsx ts/experiments/topo-coverage.ts --evol samples-s1.sto,samples-s2.sto,samples-s3.sto --bp /tmp/bp-spr-globins
# proposal shape
npx tsx ts/experiments/analyze-tempering.ts
```
