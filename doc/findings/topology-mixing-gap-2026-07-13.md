# The topology-mixing gap: EvolMoves vs BAli-Phy on globins (2026-07-13)

> **⚠ Superseded on the BAli-Phy comparison (2026-09-24).** Any reading here that EvolMoves' topology moves accept less often, or mix worse per attempt, than BAli-Phy's is a known false alarm: see `doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md`. In short, BAli-Phy's SPR `X0` statistic is not a topology-change rate, per-sample lag-RF compares one full BAli-Phy sweep with single EvolMoves moves, and the only measured gap is runtime per attempt. The measurements below stand as recorded; the cross-tool interpretation does not.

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

## 4. Does tempering the proposal help? Move-dependent — NOT a universal win (11 frozen globins fixtures)
The `(surrRank, truthRank)` pair per BAli-Phy-accepted move (rank of the accepted edge under the
carried-logSub SURROGATE vs the exact true MARGINAL; 0 = top) separates the regimes:

| regime | moves | surrRank | truthRank | what sharpening (β↑) does |
|---|---|---|---|---|
| AGREEMENT | 7,12,13,15,22,40,45 | 0 | 0 | HELPS — β≈0.3-0.5 matches truth (TV 0.001) |
| SURROGATE MIS-RANK | 16 | 1 | 0 | HURTS — accepted edge IS marginal-best, surrogate ranks it 2nd; sharpening concentrates on the surrogate's WRONG top pick |
| STOCHASTIC MOVE | 25, 30 | 1 | 1 | HURTS — our OWN target agrees the accepted edge is 2nd-best; P_q(accepted) 0.43/0.21 at β=0.1 drops further as β↑ |
| OUTGROUP ANOMALY | 35 | 8 | 13 | flat surrogate (spread 24 vs truth 102); accepted edge is our marginal's WORST |

Aggregate (`analyze-tempering.ts`, 11 fixtures): median β\* = 0.5, median TV@β\*=0.001, median TV@β=0.1=0.235.

**Conclusion:** the default β=0.1 is too flat for the COMMON (agreement) case — sharpening to β≈0.3-0.5 there
matches the true edge posterior and would raise topology acceptance toward BAli-Phy's. But sharpening does NOT
close the TAIL: on 4/11 moves the accepted edge is not the point-substitution score's (16,35) or even our
marginal's (25,30,35) top pick, and a sharper proposal proposes those LESS.

**IMPORTANT (Ian, 2026-07-13):** the "surrogate" `scoreCarriedEdgeSub` is NOT an approximation of the
substitution likelihood — it IS the full-tree Felsenstein substitution logSub of the carried regraft
(`pruneGraftCarriedLogSub`), the SAME quantity BAli-Phy selects by. So the surrogate-vs-truth gap here is the
gap between the point SUBSTITUTION logSub and the full MARGINAL (`truthEdge` = +indel +∫pendant-align +∫split),
which BAli-Phy ALSO does not use at propose time. Thus the tail fixes are: (a) for the mis-rank case 16, propose
by the MARGINAL `deferredWeight` (a lever EvolMoves has via the BMTR deferred-pendant weight, BAli-Phy lacks) —
NOT "use the full likelihood", which both already do; (b) 25,30 are stochastic BAli-Phy moves to the 2nd-best
edge (our target agrees); 35 is an outgroup whose placement is param-sensitive — the fixture truth is under FIXED
LG+λ=0.02 while BAli-Phy sampled its own params, so move 35's divergence is confounded with a parameter difference
and is NOT clean evidence of a proposal defect.

All eleven are frozen fixtures pinned by `ts/__tests__/attach-locus-ratchet.test.ts` (surrogate re-scored live),
so these regime claims cannot be silently exaggerated: a change to the surrogate moves the pinned ranks/Spearman.

## 5. Chain-level payoff of re-tempering (does the fixture prediction hold in a real chain?)
Re-ran the 3-seed globins MCMC at `--reattach-attach-beta` ∈ {0.1, 0.3, 0.5} (β drives SPRA/SPR/reattachMTM
selection; NNI/NNIA are symmetric and ignore it). Topology-move acceptance (3 seeds × 4000 iters pooled):

| β | combined TOPO | SPRA | SPR | NNIA | NNI | sumRfJump |
|---|---|---|---|---|---|---|
| 0.1 (default) | 84/6374 = 1.32 % | 1.41 % | 1.59 % | 1.41 % | 1.05 % | 174 |
| **0.3** | **105/6374 = 1.65 %** | **2.07 %** | **2.15 %** | 1.60 % | 1.24 % | 216 |
| 0.5 | 93/6374 = 1.46 % | 1.69 % | 1.96 % | 1.51 % | 1.05 % | 192 |

The fixtures PREDICTED this: the β-driven moves (SPRA, SPR) improve most (~40-50 % relative at β=0.3), combined
acceptance rises 1.32→1.65 %, and **β=0.5 REGRESSES vs 0.3** — over-sharpening lets the miss-case tail (§4) bite,
matching "median β\*≈0.5 for the TV-match but the tail hurts". Caveat: modest absolute counts (84 vs 105 accepts),
but the pattern is consistent across the directly-affected move breakdown and the 0.3-optimum/0.5-regression is
robust. **Verdict: re-tempering the edge-selection to β≈0.3 is a real, fixture-predicted improvement but a SMALL
one — it does not close the topology bottleneck. Closing it needs either scoring by the full MARGINAL
`deferredWeight` instead of the point substitution logSub (NOT "the full likelihood" — both proposals already
use that; §4 correction), the edge-length weighting / U-vs-midpoint split BAli-Phy uses, and/or a different
topology-move mechanism — not just a temperature.**

Reproduce: `for b in 0.1 0.3 0.5; do for s in 1 2 3; do evolmoves mcmc -i globins.sto -n 4000 -s $s
--alphabet protein --subst-model lg --reattach-attach-beta $b --diagnostics-json diag-b$b-s$s.json; done; done`

## 6. Second family (SYFA) — on DIVERGENT data the indel term dominates and the substitution proposal is
##    nearly orthogonal to the marginal
The 4 SYFA fixtures (BB11018 family, 12 taxa, ~485-residue divergent/gappy alignment; 76-84 % of sampled
midpoints GAPPED vs globins' ~20 %) show a QUALITATIVELY DIFFERENT regime from globins:

| move | surrRank (substitution) | truthRank (marginal) | Spearman surr↔truth | spread surr / truth (nats) |
|---|---|---|---|---|
| syfa-0 | 0 | 14/18 | +0.06 | 240 / 3032 |
| syfa-5 | 0 | 6/18 | −0.52 | 376 / 3829 |
| syfa-10 | 0 | 6/18 | −0.52 | 302 / 3284 |
| syfa-15 | 0 | 7/18 | −0.43 | 317 / 3350 |

The surrogate (= the full substitution logSub, = BAli-Phy's proposal score) ranks the accepted edge TOP on all
four, but the true MARGINAL ranks it 6-14th, and the two ANTI-CORRELATE. The cause is in the spreads: the
marginal varies ~3000-3800 nats across candidate edges vs the surrogate's ~300 — the **INDEL term dominates** the
attachment preference on divergent data, and it is ABSENT from the substitution-only score that BOTH tools
propose by. The marginal favours minimal-displacement (indel-cheap) attachments near the pruned subtree's origin;
BAli-Phy made a real displacement (substitution-favoured, under its own params).

**Two conclusions, one caveat.** (a) The "propose by the MARGINAL `deferredWeight`" lever (§4/§5) matters MOST on
exactly this divergent regime, where substitution and marginal diverge — a place EvolMoves could beat BAli-Phy's
substitution-only proposal. (b) BUT the fixed-param marginal is a CLEAN oracle for BAli-Phy's move quality only
when the indel term does not dominate AND params match (globins); on divergent SYFA the ~3000-nat indel spread is
under FIXED LG+λ=0.02 while BAli-Phy sampled its own indel params, so the SYFA truthRanks are HEAVILY confounded
with a parameter difference — they cleanly show only that substitution ≠ marginal here, NOT that BAli-Phy's moves
are marginal-bad. Pinned (surrRank, truthRank, Spearman) by `attach-locus-ratchet.test.ts` (15 fixtures, 2
families). Follow-up to de-confound: recompute the SYFA marginal under BAli-Phy's sampled indel params.

## Reproduce
```
# chain level
for s in 1 2 3; do evolmoves mcmc -i globins.sto -n 4000 -s $s --alphabet protein --subst-model lg \
    --diagnostics-json diag-s$s.json --samples samples-s$s.sto; done
npx tsx ts/experiments/topo-coverage.ts --evol samples-s1.sto,samples-s2.sto,samples-s3.sto --bp /tmp/bp-spr-globins
# proposal shape
npx tsx ts/experiments/analyze-tempering.ts
```
