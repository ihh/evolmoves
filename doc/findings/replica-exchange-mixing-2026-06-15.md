# Replica exchange vs single chain at 8- and 12-leaf protein scale (R=10)

**TL;DR — a single chain beats replica exchange at equal wall-clock at both 8 and
12 leaves. But tempering is NOT a dead mixing tool: at an adequate budget (1800 s,
where the diffusive swap-relay can actually fire) the stuck cold chain unfroze
(pTopoDisp 0.008→0.218), closing the gap ratio 17×→1.5×. It still trails single,
throttled by (a) the ~6× sample-count penalty and (b) equilibrium swap collapse
(24–44 %→1–14 %). Two move-free leads before new moves: fix adaptLadder to hold
equilibrium swaps, and/or fewer rungs (relay descent ∝ rungs²). If those don't
close it, the ceiling is the move kernel. Don't default replica on (#69) yet.**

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

## 12-leaf: the decisive test (F-holdout, same settings)

The 8-leaf result left one out: maybe replica exchange only earns its overhead
when the single chain is genuinely *stuck*. A single-chain probe at 12-leaf
confirmed it is: pTopoDisp **0.139** (vs 0.415 at 8-leaf), essLL **8.8** (vs
17.2), recovery near-0 on 8/10 truths. So 12-leaf is exactly the stuck regime
replica exchange was meant for. The full comparison there:

| config | pTopoDisp | rHatTopo | essLL | samp/chain | swapAcc |
|---|---|---|---|---|---|
| **single** | **0.139** | 1.024 | **8.8** | **389** | — |
| replica (sub-only) | 0.034 | 1.056 | 4.3 | 53 | 24 / 38 / 38 / 35 / 27 % |
| replica + adaptLadder (model-wide) | 0.008 | 1.007 | 4.5 | 53 | 19 / 44 / 17 / 17 / 8 % |
| + adaptWeights | 0.038 | 1.018 | 3.8 | 56 | 8 / 19 / 36 / 14 / 14 % |

**Replica exchange loses again — more badly, and now swaps are healthy (24–44 %).**
The replica configs almost never recover the true topology (pTopoDisp ≈ 0; most
replicates exactly 0.000), while the single chain at least sometimes does (0.139,
reps up to 0.547). It is not a swap-rate problem this time. It is the
sample-count penalty: ~53 cold samples vs 389. At 12 leaves the topology space is
huge (~1.4×10⁷ unrooted trees) and a 300 s budget buys too few iterations for a
good state to propagate down 6 rungs to the cold chain (≈31 swap attempts total;
a state must clear ~5 consecutive swaps to descend). The single chain spends all
its compute on one walker and gets 7× more attempts at the truth.

## The relay-budget correction (1800 s) — replica IS a mixing tool

The 300 s verdicts above have a flaw, flagged by IH: the swap relay is
**diffusive** — a good topology random-walks the ladder, so delivering it from
the hot rung to the cold chain takes ~(rungs)² ≈ 100+ swap blocks for 6 rungs.
At 300 s the cold chain saw only ~31 swap blocks, so **the relay never fired even
once.** That tests "single beats replica at a short budget," not "replica fails
to mix." Re-running single vs replica+adaptLadder at **1800 s/chain** (~190 swap
blocks), F-holdout, R=5:

| budget | single pTopoDisp | replica pTopoDisp | gap ratio |
|---|---|---|---|
| 300 s | 0.139 | 0.008 | 17× |
| **1800 s** | **0.336** (essLL 30, 2250 samp) | **0.218** (essLL 7, 340 samp) | **1.5×** |

**The cold chain unfroze** — replica went from ~never recovering (0.008) to 0.218
once the relay had budget to fire. So tempering *does* mix topology; the earlier
dismissal measured a dead relay. But replica still **trails** single at equal
wall-clock (0.218 vs 0.336), throttled by two things: (a) the ~6× sample-count
penalty persists (340 vs 2250), and (b) **swap acceptance collapses at
equilibrium** — 24–44 % at 300 s → **14/9/6/4/1 %** at 1800 s (hot rung
re-decouples). `adaptLadder` equalizes swaps during burn-in but the cold chain
then tightens into a sharp mode 6 rungs can't bridge, so the relay throttles just
when it should deliver. The gap *ratio* closed (17×→1.5×) but the absolute gap
held (~0.12), and single is not plateaued — so on this evidence replica does not
overtake single by simply running longer.

## Move-free alternative: diverse-init multi-start (does NOT help)

The other move-free lever — "lots of parallel replicates" — run head-to-head at
equal total compute (`topo-multistart-compare.ts`, F-holdout, 1800 s budget, R=5):
1 long chain vs K=6 independent chains from progressively more diverse starts
(force-accepted PGA perturbations), pooled.

| config | pTopoDisp (pooled) | essLL | samp/chain |
|---|---|---|---|
| **single** (1 × 1800 s) | **0.335** | **31.8** | 2277 |
| multistart-6 (disp 6) | 0.156 | 8.5 | 293 |
| multistart-6 (disp 15) | 0.148 | 5.2 | 298 |
| multistart-6 (disp 30) | 0.095 | 5.1 | 292 |

**One long chain beats K pooled short chains by 2–3.5×, and more init-diversity
makes it monotonically worse.** This 12-leaf posterior is **unimodal** (one
truth): recovery needs to *accumulate mass* on the true mode, which grows with
chain length (depth); splitting the budget into short, scattered chains just
spends each chain's time walking back from a bad start (breadth without payoff).
`P(findTruth)` saturated at 1.0 for every config — every pool *touched* truth, but
touching ≠ mass, and a consensus needs mass. **Depth beats breadth for a unimodal
topology posterior.** Multi-start would only pay if the posterior had multiple
well-separated modes — which a single-truth synthetic cannot exhibit, but real
BAliBASE families with conflicting phylogenetic signal might; that is the one
regime where "parallel replicates" could still be the right BAliBASE strategy and
is worth a separate multimodal test.

## Conclusion & recommendation

**At equal wall-clock, a single chain beats replica exchange at both 8 and 12
leaves, and beats diverse-init multi-start at 12 leaves.** But the *reason* is now
precise, and it is NOT "tempering can't mix topology" — it provably can (the cold chain unfroze at 1800 s). It is that the
ladder's mixing gain (better-decorrelated samples + relay delivery) is outweighed
by (a) the ~6× sample-count penalty and (b) equilibrium swap collapse. Tempering
is a *working but inefficient* mixing tool here, not a dead one.

Two live, move-free leads fall out of this — both worth trying before new moves:

0a. **Fix the equilibrium swap collapse** — make `adaptLadder` target the
    *equilibrium* adjacent-swap rate (not the burn-in rate), and/or add rungs at
    the cold end where the sharp posterior needs finer spacing. If swaps held at
    ~25 % through equilibrium the relay would deliver far more; replica might then
    close the remaining 1.5× gap.
0b. **Fewer rungs** — the relay descent is ∝ rungs²; 3–4 rungs deliver faster AND
    cut the sample-count penalty (1/3–1/4 vs 1/6), at the cost of per-swap
    acceptance. There may be a rung-count sweet spot that beats single.

If neither closes the gap, the ceiling lives in:

1. **Better / cheaper topology proposals** (guided SPR, parsimony-informed
   reattachment, larger NNI neighbourhoods) so the *single* chain explores more
   per second. This is where the leverage is.

1. **Better / cheaper topology proposals** (guided SPR, parsimony-informed
   reattachment, larger NNI neighbourhoods) so the *single* chain explores more
   per second. This is where the leverage is.
2. **More budget** for hard instances (the single chain's pTopoDisp would climb
   with a longer run; it isn't fundamentally stuck, just under-sampled).
3. **Do not** wire replica exchange on by default (re #69) — it is net-negative
   at these scales. Keep it opt-in for future very-large-tree / multimodal cases
   where a single chain may truly trap, but it is not the 12-leaf answer.

The earlier #34/#36 recommendation of "replica exchange for 12-leaf mixing" is
**superseded** by this measurement: tempering does not help; the move kernel
does.
