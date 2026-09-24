# bali-phy's SPR vs. our time-valid MTM — why ours froze on BB12029

> **⚠ Superseded on the BAli-Phy comparison (2026-09-24).** Any reading here that EvolMoves' topology moves accept less often, or mix worse per attempt, than BAli-Phy's is a known false alarm: see `doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md`. In short, BAli-Phy's SPR `X0` statistic is not a topology-change rate, per-sample lag-RF compares one full BAli-Phy sweep with single EvolMoves moves, and the only measured gap is runtime per attempt. The measurements below stand as recorded; the cross-tool interpretation does not.

> **CORRECTION (2026-06-18, after reading the full SPR source).** My first pass
> below called the *length slice* bali-phy's move. That is its **minority (25%)**
> variant. bali-phy's **main** SPR (`sample_SPR_flat_one`→`sample_SPR`,
> `sample-topology-SPR.cc:602,450`) is: pick **ONE** target (`choose_SPR_target`,
> not all edges); 75% of the time call **`sample_tri_multi`** — resample the
> **around-node 3-way alignment** (a small LOCAL DP) for BOTH the old and new
> tree and pick ∝ prob among {stay, old-tree+new-align, **new-tree+new-align**};
> 25% of the time the fixed-alignment length slice. `sum_out_A` (full alignment
> marginalisation) defaults **OFF** (`:1454`). It is fast via incremental
> likelihood (`cache_likelihood_branches`). So bali-phy = **single-target SPR with
> a local around-node alignment resample**, NOT the enumerate-all DP of our MTM
> and NOT (only) the length slice. The open question — why ours accepts ~0% vs
> bali-phy's 22–30% — is **not yet pinned** (model/posterior peakedness vs move
> design vs a home-dominance in our weight); needs a per-edge-weight diagnostic on
> one MTM move, not more building. The §"bali-phy's move" below is about the
> *slice* variant only; read it with this correction.


**TL;DR.** bali-phy and our MTM are *different moves*. bali-phy slice-samples the
**branch length** (many tries, conditioned on the fixed alignment, no DP) jointly
with the topology choice. Our MTM searches over **attachment edges** (one
**blind prior-drawn** length each) and marginalises the alignment with a **DP per
edge**. We never try multiple lengths and never condition the length on the
alignment — the blind length is the #103 bottleneck and why topology froze at 0%
on BB12029 (full envelope) while bali-phy's SPR accepts 22–30%.

## bali-phy's move — `sample_SPR(…, slice=true)`

Source: `~/baliphy/src/mcmc/sample-topology-SPR.cc` and `mcmc/slice-sampling.cc`.

1. `sample_SPR(P, b1, b2, slice=true)` (`:450`): propose ONE SPR — prune subtree
   at `b1`, regraft at target `b2`. Builds `p[0]` (old topology T1) and `p[1]`
   (new topology T2 via `do_SPR`, which **fuses** the pruned edge's pairwise
   alignment — no DP). The **alignment is held fixed**; the around-node alignment
   is resampled by SEPARATE moves (`sample_tri`/`sample_cube`).
2. `topology_sample_SPR_slice_slide_node(p, b1)` (`:160`): `slice_sample_multi`
   over `slide_node_slice_function` for **both** `p[0]` and `p[1]`. The slide-node
   function (`slice-sampling.cc:234`) slides the connecting node along its two
   adjacent branches (`x+y` fixed, bounded `[0, x0+y0]`) and re-scores
   `P.probability()` — a **fixed-alignment re-score, NO DP** (it is a
   `context_slice_function`). For node-times mode `set_lengths_at_location` (`:648`)
   places the node at `T2 = T1 + U·(T3−T1)` — exactly our age window.
3. The slice sampler tries **multiple lengths** and lands on a `(topology, length)`
   ∝ the conditional density. **That landing IS the accept/reject** — postponed
   until after several lengths. Cost: ~K cheap re-scores, **0 DP**.

So bali-phy = cheap topology+length slice (no DP) **+** separate alignment
resampling (DP). It **decouples** length-search from alignment-search. Branch
lengths are then further polished by 14424 plain `branch-length (slice)` moves/run.

## Our move — `tryTimeValidSlideMTM` (`ts/mcmc-runner.ts:1612`)

1. Enumerate multiple **attachment edges** (the time-valid set, optionally reach-d).
2. For EACH edge, `timeValidCandidateWeight` draws ONE `(age, 3 rates)` **blindly
   from the prior** (`tM = windowLo + rng()*width`; rates `~ lognormal` — NOT
   conditioned on the alignment, drawn *before* the DP), runs a **full realignment
   DP** (`pruneGraftAlignForward`), and weights by that edge's alignment-**marginal**.
3. Select an **edge** ∝ weight (Liu–Liang–Wong).

So we search over **edges with one blind-prior length each** and a **DP per edge**.

## The difference

| | bali-phy SPR-slice | our MTM |
|---|---|---|
| Multiple guesses over… | **branch length** (slice, many tries), one topology | **edges**, one length each |
| Length proposal | **slice-sampled, conditioned on the alignment** | **blind from the prior**, before the DP, never re-conditioned |
| Alignment | **fixed** (re-score); resampled by separate moves | **marginalised** (DP per edge) |
| Cost / move | K cheap re-scores, **0 DP** | `\|edges\|` × **1 DP** |
| "Try lengths, then accept" | **yes** | **no** |

## BB12029 benchmark (200s/chain, full envelope, commit 940d83a)

| design | moves/s | topo-attempts | topo-accept% | unique topos |
|---|---|---|---|---|
| single-MH (1 DP) | 2.5 | 164 | **0.0%** | 1 (frozen) |
| MTM reach=1 | 1.5 | 104 | 1.0% | 1 (frozen) |
| MTM reach=∞ | 0.5 | 26 | 0.0% | 1 (frozen) |
| *bali-phy bar* | *237* | *105/s* | *SPR 22–30%* | — |

The slowest part (MTM's per-edge DP) is wasted: dropping it (single-MH) loses no
acceptance. The frozen topology is the blind length, not the move shape.

## Fix (chosen: option (a)) — port `topology_sample_SPR_slice_slide_node` to Mode 2

Build a Mode-2 SPR-slice: ONE SPR proposal, establish the new topology's alignment
(one DP), then **fix that alignment** and `slice_sample_multi` over
(topology ∈ {old, new}, connecting node age) — a fixed-alignment re-score, NO DP
per length — so the topology accept is taken over multiple lengths. Reuse the
`SliceSampleMulti`/`SliceBranch` engine (#93) and the Mode-1 `SlicedSlideNode`
(#94, `slide_node` re-score) / `SlicedSlideNodeAlign` (#95) scaffolding. DB-gate
with a flux-balance test before trusting BB12029 numbers.
