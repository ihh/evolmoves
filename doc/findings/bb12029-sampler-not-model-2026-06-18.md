# BB12029 topology freeze is a SAMPLER failure, not the TKF92 model (2026-06-18)

> **⚠ Superseded on the BAli-Phy comparison (2026-09-24).** Any reading here that EvolMoves' topology moves accept less often, or mix worse per attempt, than BAli-Phy's is a known false alarm: see `doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md`. In short, BAli-Phy's SPR `X0` statistic is not a topology-change rate, per-sample lag-RF compares one full BAli-Phy sweep with single EvolMoves moves, and the only measured gap is runtime per attempt. The measurements below stand as recorded; the cross-tool interpretation does not.

## Question
Our topology moves accept ~0% on the divergent protein family BB12029 (NNI 0/342,
SPRA 0/174, reattach-MTM 0/152, time-valid-slide #111 reach=1 0/101, reach=∞ 0/28),
on a fully equilibrated alignment.  bali-phy mixes BB12029 topology freely (555
sampled trees, distinct).  Is our TKF92 topology posterior genuinely peaked on one
tree (a MODEL difference vs bali-phy's RS07+sampled-indel-rates), or can our SAMPLER
just not cross to competitive topologies?

## Test (decisive)
Take bali-phy's actual sampled topologies (`~/baliphy/exp/BB12029-1/C1.trees`),
equilibrate each one's alignment + branch lengths under OUR TKF92 model, and compare
the marginal logL to our frozen topology's.  In-process via `parseTreeAndMSA` (the
CLI re-estimates BioNJ on a leaf-only Stockholm; `parseTreeAndMSA` honours the given
Newick).  Script: `ts/experiments/diag-topo-loglik.ts`.  All from the same all-gap
start, equal wall-clock (900 s) — the comparison is fair even though none fully
plateaued (in-process equilibration from the gappy start is slow).

## Result (900 s/topology)
| topology              | max logL | plateau mean | Δ vs ours |
|-----------------------|---------:|-------------:|----------:|
| ours (frozen)         |  −12914  |   −12963     |     0     |
| **t380** (bali-phy)   | **−12768** | **−12814** |  **+146** |
| t555 (bali-phy)       |  −12901  |   −12937     |    +13    |
| t200 (bali-phy)       |  −13172  |   −13214     |   −258    |

Our topology's established (CLI, fully burned-in) equilibrium is **−12818**; t380's
plateau mean (−12814) matches it, and its max (−12768) beats it.

bali-phy's OWN histories span only ~180 nats (range) / ~80 nats (10–90 pct) under
RS07; its reported likelihood median is −11468 (not directly comparable to our
−12818 — different model).

## Conclusion
**SAMPLER, not model.**  Under our own TKF92 likelihood there exist alternative
topologies (t380 ≥ ours, t555 ≈ ours) that are as good as or better than the one our
sampler is frozen on — the very topologies bali-phy visits.  Our topology moves
nonetheless accept them 0%.  The TKF92 topology posterior on BB12029 is
multimodal/flat; we are stuck in one mode.

Ruled out along the way: the #103 graft-offset (multiple-try explores fine); the
augmented-MH alignment-resampling Hastings `q` (a burn-in artifact of the FSA
warm-start being ~1132 nats off-mode — equilibrate and q→0); proposal locality
(#111 reach=1 also 0%); and now the model.

## Next
Dissect ONE bali-phy topology-changing move between two TKF92-competitive trees and
compute the exact acceptance ratio OUR move would assign to that transition — the
target / proposal-Hastings / carried-alignment breakdown will show which factor we
get wrong.  (Move + peeled likelihood committed efed83e; Mode-2 guard c96fe17.)
