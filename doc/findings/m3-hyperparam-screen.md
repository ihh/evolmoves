# M3 — hyperparameter screen (the result)

_2026-06-08 · Lambda · doc/archive/post-webgpu-experimental-plan.md §M3. Deliverable: the
top-3 hyperparameter settings that feed Phase B0 / Phase B._

## Method

Three-stage screen on simulated protein-LG controls (single site class), built
on the unmodified Tier-2.1 recovery harness (`runRecovery`). Infrastructure:
`ts/experiments/benchmarks/m3/` (`design.ts`, `run-screen.ts`, `run-sweep.ts`,
`calibrate-fixtures.ts`, `pick-seed.ts`).

- **Figure of merit: ESS_LL/sec** = ESS(log-likelihood trace) / wall-clock-sec.
- **Structural guardrail: displaced-init pTopo** = fraction of post-burn-in
  samples at the true topology, for chains started 5 forced-PGA moves *off*
  truth. This is a topology-**mixing** test (can the chain recover truth from a
  wrong start), unlike truth-init pTopo which just rewards a chain that never
  proposes a topology change. ESS_LL/sec alone would drive toward starving the
  alignment moves (degenerate for a joint tree+alignment sampler); displaced
  pTopo is the counter-pressure.
- **Fixtures** (`doc/findings/m3-fixture-calibration.md`): F-easy (r0.80, TH0.5,
  4-leaf), F-std (r0.90, TH1.0, 4-leaf = V3 regime), F-hard (r0.92, TH2.0,
  4-leaf), F-big (r0.90, TH1.0, 8-leaf), F-holdout (r0.90, TH1.0, 12-leaf).
  `maxBranchLength = 10×treeHeight` (truth support strict subset).

The 7 candidate axes: 4 free move-weight dims (alignSubtree, pruneGraftAlign,
pruneGraft, treeScale — relative to a fixed branchSlide=0.5 pivot) +
subtreeExpansionProb + bandWidth + logScaleBound.

## Stage 1 — Plackett-Burman coarse screen (F-std)

12-run PB design, R=2 × numChains=4 × 2000 iter, all-CPU. (Full table:
`doc/findings/m3-stage1-screen.md`.) Marginal effects on ESS_LL/sec, ranked by
|effect|/noise (phantom-column noise floor 0.033):

| factor | low→high | Δ ESS/sec | \|Δ\|/noise | verdict |
|---|---|---|---|---|
| **wAlign** | 0.5→4 | −0.144 | 4.38 | survives |
| **subExp** | 0.3→0.8 | −0.105 | 3.20 | survives |
| **wPGA** | 0.25→2 | −0.091 | 2.77 | survives |
| wTS | 0.25→2 | +0.044 | 1.34 | borderline |
| wPG / logScl / band | — | <0.024 | <0.8 | drop |

All three expensive alignment moves (wAlign, subExp, wPGA) lower ESS/sec; the
cheap treeScale move raises it. `band` is free at this scale (hold 24).

## Stage 2 — focused 4×4 sweep (wAlign × subExp)

wAlign × subExp grid (top-2 survivors), wPGA=0.5/wTS=1/wPG=0.5/band=24/logScl=0.5
held; **2 truth + 2 displaced chains**, 5000 iter, all 4 fixtures, seedBase
20260612 (verified non-degenerate via `pick-seed.ts`). 5.4 hr, 0 failures.
Pareto over (mean ESS/sec, mean displaced-pTopo). Full table:
`/tmp/evolmoves-m3/stage2/summary.md`.

**Clear winner: `wAlign=0.5, subExp=0.2` — the sole strict Pareto point**
(highest mean ESS/sec 0.152 AND highest mean displaced-pTopo 0.594).

Trends:
- **↑wAlign hurts both** ESS/sec and pTopoD (at subExp=0.2, pTopoD collapses
  0.594→0.489→0.466→0.152 as wAlign 0.5→1→2→4). Over-weighting the expensive
  AlignSubtree move starves PGA/treeScale of proposals *and* burns wall-clock —
  fewer, costlier steps that mix topology *worse*.
- **↑subExp hurts ESS/sec** monotonically (bigger subtrees → costlier Forward).
- The low-wAlign optimum is **not** the starve-the-moves degeneracy: pTopoD
  stays high (0.59) because the held wPGA=0.5 + wTS=1 supply structural mixing.
  The displaced-pTopo guardrail is what distinguishes "lean and efficient" from
  "degenerate" — exactly its intended job.

**Top-3** (joint ESS/sec + displaced-pTopo rank-sum over all grid points):

| rank | setting (wAlign, subExp) | mean ESS/sec | mean pTopoD |
|---|---|---|---|
| 1 | wAlign 0.5, subExp 0.2 | 0.152 | 0.594 |
| 2 | wAlign 1.0, subExp 0.4 | 0.101 | 0.500 |
| 3 | wAlign 2.0, subExp 0.2 | 0.110 | 0.466 |

(All hold wPGA=0.5, wTS=1.0, wPG=0.5, branchSlide=0.5, bandWidth=24,
logScaleBound=0.5.)

## Stage 3 — robustness on the 12-leaf F-holdout

The top-3 on F-holdout (12-leaf, fresh instance seedBase 20260611, L≈307),
5000 iter, ~11 min/cell:

| finalist (wAlign, subExp) | ESS/sec | pTopoD | pTopoT | R̂ |
|---|---|---|---|---|
| pt0 (0.5, 0.2) | 0.0126 | 0.000 | 0.478 | 6.38 |
| pt5 (1.0, 0.4) | 0.0143 | 0.000 | 0.666 | 6.77 |
| pt8 (2.0, 0.2) | 0.0124 | 0.000 | 0.334 | **11.23** |

**Displaced-pTopo saturates to 0 for all three** — a 12-leaf tree has ~10⁷
topologies, and 5000 iter from a 5-PGA-move displacement cannot find truth.
This is itself a key finding: **topology mixing is the scaling bottleneck**, and
it is hyperparameter-independent at this iteration budget. So the ESS/sec
differences (0.0124–0.0143, ESS≈8–12) are noise-level and don't separate the
finalists.

The signals that **do** discriminate at 12-leaf — R̂ and truth-init topology
stability (pTopoT) — confirm the Stage-2 conclusion: **pt8 (high wAlign 2.0) is
robustly the worst** (R̂ 11.2 vs ~6.5; lowest pTopoT 0.33). pt0 and pt5 are
co-optimal and statistically indistinguishable. The ranking's *substance* (lean
low-wAlign mix best, high wAlign worst) is preserved across 4/8/12 leaves; only
the pt0↔pt5 order is noise-sensitive.

## Recommendation (for Phase B0 / Phase B)

**Use the lean mix.** Primary and robust-alternate settings (all share
branchSlide=0.5 pivot, bandWidth=24, logScaleBound=0.5; weights are relative):

| | alignSubtree | pruneGraftAlign | pruneGraft | treeScale | branchSlide | subtreeExpansionProb |
|---|---|---|---|---|---|---|
| **B-primary (pt0)** | 0.5 | 0.5 | 0.5 | 1.0 | 0.5 | 0.2 |
| **B-alt (pt5)** | 1.0 | 0.5 | 0.5 | 1.0 | 0.5 | 0.4 |
| ~~pt8~~ (deprioritised) | 2.0 | 0.5 | 0.5 | 1.0 | 0.5 | 0.2 |

pt0 is the efficiency winner at 4–8 leaves and co-optimal at 12; pt5 is its
robust alternate (marginally better large-tree topology stability). pt8 is
carried as the third Stage-2 finalist but is robustly dominated at 12-leaf —
**do not raise alignSubtree weight at scale.**

**B-phase caveat — UPDATED (2026-06-08, later).** The Stage-3 pTopoD=0 was first
read as "topology recovery infeasible at scale." That was wrong: it failed because
the M3 move mix never **set** the NNI weights — `MCMCMoveWeights` has had optional
`nniAlign`/`nni` fields all along and the async harness dispatches them; the M3
screen just left them at the default 0. **Adding NNI restores topology mixing at
12 leaves** — the displaced chain recovers the true topology and the truth-init
chain mixes around it (see `doc/findings/m3-topology-mixing{,-plan}.md`). So the
B-phase recommendation is: **lean mix + NNI** (moderate weight ~2; NNI+SPR beats
either alone), and the campaign configs should just SET the NNI weights (no code
change — the fields already exist and the async harness dispatches them).
Longer chains help (concentration climbs with length) but replica-tempering is NOT
needed. The move-weight screen here still stands for per-step efficiency; NNI is
the missing structural move it couldn't include.

## Caveats

- **Single-truth instances.** R=1 per fixture (heavy-tailed TKF92 lengths make a
  "representative mean" fixture impractical at R=1). Stage 2 thus screens on
  specific non-degenerate instances; Stage 3 (a fresh 12-leaf instance) is the
  cross-instance robustness check. See memory `recovery-harness-truth-degeneracy`.
- **Boundary optimum.** The winner sits at the low end of both tested ranges
  (wAlign 0.5 was Stage-1's low level; subExp 0.2 near its floor). A future
  refinement could probe lower, but going much lower risks under-realignment
  (alignSubtree/PGA still needed); held wPGA=0.5 already supplies a structural
  floor.
- **F-big low signal.** The 8-leaf F-big instance (L≈89) has a spread topology
  posterior (pTopoT < 1 even truth-init), so its pTopo is noisy; the winner's
  dominance rests on F-hard/F-std/F-easy.
- **ESS/sec is CPU, gpuPolicy='neither'** — clean per-setting cost timing. The
  hyperparameter *ranking* is expected to transfer to GPU execution; the
  absolute ESS/sec figures would shift.
