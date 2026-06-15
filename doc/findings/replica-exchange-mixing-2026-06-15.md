# Replica exchange vs single chain at 8-leaf protein scale (R=10)

**Date:** 2026-06-15
**Driver:** `ts/experiments/benchmarks/topo-mixing-compare.ts`
**Log:** `/tmp/topo-mixing-r10-6rung-20260709.log`

## Question

After fixing the model-wide-tempering length runaway (#76: length cap in
proposal helpers + `indelTemperFraction`), does replica exchange — with a
properly-swapping ladder, auto-adjusting rung spacing (`adaptLadder`), and
auto-adjusting move weights (`adaptMoveWeights`) — beat a single chain at
**equal wall-clock** on a hard displaced-init topology-recovery task?

## Setup

- Fixture **F-big**: 8-leaf protein, treeHeight 1.0, λ=0.475 μ=0.5 r=0.90, L~174.
- Seed **20260709** — verified non-degenerate: all 10 replicate truths have
  mean leaf length ≥ 85 (the heavy-tailed TKF92 length dist makes a careless
  seed draw degenerate truths; see the seed-scan note below).
- **R=10** truths, **2 displaced chains** each (init 6 perturbation moves from
  truth), **300 s/chain**, `gpuPolicy:'neither'` (CPU, deterministic).
- **6-rung** geometric ladder 1→4 `[1, 1.32, 1.74, 2.30, 3.03, 4.00]` (the prior
  3-rung `[1,2,4]` ladder under-swapped at 0–9%; a 60 s probe of the 6-rung
  ladder lifted adjacent-swap acceptance to 17–41%).
- `burnIn` 100 (a 6× costlier ladder starves the recorded portion at equal
  wall-clock; same for all configs ⇒ fair).

## Result

| config | pTopoDisp | rHatTopo | essLL | samp/chain | swapAcc (0↔1…4↔5) |
|---|---|---|---|---|---|
| **single** | **0.415** | 1.024 | **17.2** | **562** | — |
| replica (sub-only) | 0.178 | 1.240 | 5.1 | 79 | 10 / 12 / 26 / 17 / 16 % |
| replica + adaptLadder (model-wide, indel0.3) | 0.243 | 1.186 | 6.2 | 78 | 16 / 16 / 12 / 9 / **0** % |
| + adaptWeights | 0.166 | 1.069 | 5.2 | 72 | 15 / 31 / 13 / 7 / 2 % |

**Single chain wins decisively, and it is statistically real (not per-truth noise).**
Pairing on the 10 shared truths (single − model-wide): single wins 8, ties 1,
loses 1; mean paired Δ = **0.172 ± 0.063** SE (t ≈ 2.7, p ≈ 0.01). Single also
beats sub-only (Δ 0.24) and +adaptWeights (Δ 0.25) by more. Within-replicate
`rHat_LL` is ~1.0 for nearly all reps, so the chains converged enough for the
comparison to be clean.

## Why replica exchange loses here (mechanism)

It is **not** that the ladder fails to improve mixing — it does. Per-sample
efficiency (essLL / samp) is **higher** for the replica configs (~0.07–0.08)
than for the single chain (~0.03). The ladder produces better-mixed samples.

The problem is the **sample-count penalty at equal wall-clock**: 6 rungs × 2
chains means the cold chain records only ~72–79 samples in 300 s versus the
single chain's **562**. The ~2× per-sample efficiency gain cannot overcome the
~7× sample-count deficit, so total essLL (5–6 vs 17) and topology recovery
(0.17–0.24 vs 0.42) both favor the single chain.

The deeper reason: **at 8 leaves the single chain already mixes well**
(essLL 17.2, rHat 1.024). It is not stuck, so the ladder's escape mechanism
has little to buy. Replica exchange earns its overhead only when a single chain
is genuinely trapped (larger trees / sharper multimodality).

## Secondary observations

- **Swap acceptance decays from burn-in to equilibrium.** The 60 s probe showed
  17–41 %; the 300 s run shows lower (top rung 4↔5 back to ~0 % for the
  adaptLadder configs). Swaps are easier during the high-diversity burn-in than
  once the cold chain settles into a tight mode. `adaptLadder` repositioning 6
  fixed rungs did not maintain a healthy top-rung swap — it may need to *grow*
  the rung count (not just reposition), or a lower hotTemp, to keep the hot rung
  coupled at equilibrium.
- **model-wide + damped-indel is the best replica variant** (0.243), consistent
  with the earlier R=5 finding — but still loses to single at this scale.
- **Seed degeneracy is real and stride-aliased.** The harness draws truth r from
  `seedBase + 100·r`; bases offset by 100 sample the *same* heavy-tailed draws.
  A 45-base scan found `20260709` as a clean 10-rep window (min mean-L 85);
  several nearby bases hit an L≈21 degenerate truth.

## Conclusion & recommendation

At **8-leaf** protein, equal wall-clock, **replica exchange does not beat a
single chain** — the single chain isn't stuck, so the ladder's 6×-cost overhead
isn't repaid. This closes the 8-leaf question.

The case for replica exchange should be retested where a single chain
**actually struggles** — **12-leaf (F-holdout)** or harder, which is the regime
that originally motivated it (topology-mixing failure at 12 leaves, #34/#36). If
the single chain's essLL/rHat degrade badly at 12 leaves while the ladder holds
up, replica exchange may finally pay off. If the single chain still mixes, the
honest conclusion is that the move kernel mixes well enough at these scales that
tempering is unnecessary overhead.
