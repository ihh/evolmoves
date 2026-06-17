# SlideNode topology-mixing: modest 12-leaf gain, inconclusive at scale (2026-06-16)

**Question.** The 12-leaf topology-mixing ceiling
(`doc/findings/replica-exchange-mixing-2026-06-15.md`) was attributed to the move
kernel ("build better SPR/NNI"). Does the SlideNode family (this session,
§3.10.6–7) — specifically the realign-marginal MTM `gibbsSPR` (reach=∞) and its
DB-correct local variant `slicedSlideNodeAlign(reach3)` — improve it?

**Setup.** `ts/experiments/benchmarks/topo-mixing-compare.ts`, protein,
treeHeight 1, equal **240 s/chain** wall, seed base 20260709 (paired truths
across configs), `gpuPolicy='neither'`. Metric `pTruthTopologyDisplaced`
(`pTopoDisp`): probability a displaced-init chain returns to the true topology.

## Results

**A first R=5 / nChains=2 probe LOOKED dramatic — and was noise.** It reported
single 0.136 → gibbsSPR 0.227 / local 0.229 (~1.7×). The tighter confirmation
below retracts that magnitude.

**12-leaf, R=10, nChains=4 (40 displaced trajectories/config):**

| config | pTopoDisp | vs single | samp/chain |
|---|---|---|---|
| `single` | 0.121 | — | 295 |
| `+ gibbsSPR` (reach=∞) | 0.141 | +17% | 107 |
| `+ slicedSlideNodeAlign(reach3)` | **0.159** | **+31%** | 141 |

The ordering local ≥ gibbsSPR ≥ single is consistent with the probe, and the
local variant is best — but the effect is **modest, and within the per-replicate
noise**: the local config's 10 replicates spanned pTopo 0.004–0.282. So even R=10
does not cleanly resolve a +31% gain. (`rHatTopo` 1.06–1.15; `essLL` lower for the
added movers — they take fewer, costlier steps per wall-second.)

**16-leaf (R=8) and 20-leaf (R=8): budget-floored, inconclusive.**

| config | 16-leaf pTopoDisp | 20-leaf pTopoDisp |
|---|---|---|
| `single` | 0.005 | ~0 |
| `+ gibbsSPR` | 0.012 | ~0 |
| `+ slicedSlideNodeAlign(reach3)` | 0.009 | ~0 |

Per-replicate pTopo is mostly **0.000** — at n≥16 a displaced chain essentially
never recovers the true topology within 240 s, so all configs sit at the
recovery floor and the comparison is uninformative (a lone 20-leaf rep of 0.154
had `rHat_LL≈10`, a non-converged chain — noise, not signal).

## Honest conclusions

1. **The "~1.7× breaks the ceiling" claim was wrong** — an artifact of R=5 noise.
   The real 12-leaf gain is modest (~+30% for the local variant, ~+17% for full
   gibbsSPR) and not cleanly resolved even at R=10.
2. **The local reach-d variant is the best performer where measurable**, and
   gets more samples/chain than full gibbsSPR (141 vs 107) — consistent with its
   lower per-move cost — but this is the only support for the "locality helps at
   scale" hypothesis, which is **not demonstrated**.
3. **The scaling test failed by design, not by kernel:** `pTopoDisp` at n≥16 with
   a 240 s wall is budget-floored. The experiment cannot discriminate movers when
   nothing recovers.
4. The kernels themselves are **correct and DB-validated** (separate result);
   only the *mixing payoff* is smaller and less certain than first reported.

## What a real answer needs (next, not done here)

- A metric that does **not** require full topology recovery — per-iteration
  topology-jump rate / topology autocorrelation / lag-1 SPR-distance ESS — so
  n≥16 isn't floored.
- Much longer wall (≥1000 s/chain) and/or a gentler displacement
  (`initPerturbationMoves` ≪ 6) if keeping `pTopoDisp`.
- Only then revisit "make `slicedSlideNodeAlign`/`gibbsSPR` a default move."
  For now the family stays OFF by default (`--weight-*` all 0).
