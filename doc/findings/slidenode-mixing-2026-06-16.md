# SlideNode family breaks the 12-leaf topology-mixing ceiling (2026-06-16)

**Question.** The 12-leaf topology-mixing ceiling (`doc/findings/replica-exchange-mixing-2026-06-15.md`)
concluded that *the bottleneck is the move kernel, not tempering* — single-chain
beat replica exchange, and the recommendation was "build better SPR/NNI." The
SlideNode family (this session, §3.10.6–7) is that better kernel. Does it beat
the single-chain ceiling?

**Setup.** `ts/experiments/benchmarks/topo-mixing-compare.ts`, fixture `F-holdout`
(n=12, protein, treeHeight 1, L≈174), R=5 replicates, 2 displaced-init chains,
equal **240 s/chain** wall, seed base 20260709, `gpuPolicy='neither'`. Metric:
`pTruthTopologyDisplaced` (`pTopoDisp`) — probability a chain started *away* from
the true topology returns to it. Higher is better.

**Result.**

| config | pTopoDisp ↑ | rHatTopo | samp/chain |
|---|---|---|---|
| `single` (baseline ceiling) | 0.136 | 1.07 | 293 |
| `+ gibbsSPR` (realign-marginal MTM, reach=∞) | **0.227** | 1.03 | 122 |
| `+ slicedSlideNodeAlign` (reach 3) | **0.229** | 1.06 | 157 |
| `slicedSlideNodeAlign` (reach 3) as **sole** topo mover | 0.047 | 1.05 | 120 |

**Reads.**

1. **Adding the realign-marginal MTM lifts topology recovery ~1.7×** (0.136 →
   0.227–0.229) over the single-chain baseline — i.e. it breaks the ceiling that
   replica exchange could not. This confirms the replica-study conclusion ("the
   ceiling is the move kernel") *and* delivers the kernel that fixes it.
2. **The DB-correct LOCAL reach-3 variant matches full gibbsSPR** (0.229 ≈ 0.227)
   while getting *more* samples per chain (157 vs 122) — scoring a reach-3 ball is
   cheaper than all ~2n−3≈21 branches. At 12-leaf the locality is free; at larger
   n the local version should *win* on cost (gibbsSPR's all-branch scoring grows
   linearly in tree size). This is the payoff of #95's reach-d gibbsSPR.
3. **As the SOLE topology mover the local slide fails** (0.047 ≪ baseline): a
   purely-local mover can't make far jumps; it needs the global NNI/SPR moves
   alongside it. **Recommendation: ADD the realign-marginal MTM (local or full),
   do not replace the baseline topology moves.**

**Confidence.** R=5 carries real noise (per-replicate `pTopoDisp` spanned
0.02–0.09 on the worst config). The two independent realign-MTM mixes landing on
the same ~0.228 (vs single's 0.136) argues the effect is real, but a larger
**R≥10** run is warranted to pin the magnitude before headlining a number.
`essLL` is lower for the added-mover configs (5–6 vs 9) — they take fewer, costlier
steps per wall-second — but `pTopoDisp` is the relevant axis for the ceiling and
it is clearly up. `rHatTopo`≈1.0 across the board (chains agree).

**Next.** (a) R≥10 confirmation at 12-leaf; (b) the same comparison at larger n
(16/20-leaf) where the reach-d local version's cost advantage over full gibbsSPR
should show as a *wider* margin; (c) consider making `slicedSlideNodeAlign` (or
gibbsSPR) part of the default CLI move mix once the magnitude is confirmed.
