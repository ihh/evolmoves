# Per-move callgrind, both binaries: our KERNEL is FASTER; the move-level gap is 1.3x-8.9x

**2026-12-13.**  Closes the open item left by
`baliphy-per-move-cost-decomposition-2026-12-11.md` §6: *"BAli-Phy exposes no per-move timing …
closing this properly needs a profiler run on their binary."*  It has now been run, on both binaries.

⛔ **This file was REWRITTEN after an adversarial review refuted four of its first draft's claims.**
The retractions are in §8; they are kept rather than deleted because three of them are errors a reader
could easily repeat.

## 0. Instrument

`callgrind --cache-sim=no` on BOTH binaries, same fixture (BB12029, 12 seqs x 444 res, warm MSA 695
cols), same substitution model (LG08).  **Ir, not wall clock** — deterministic, so the two profiles
ran CONCURRENTLY and neither CPU isolation nor a quiet box is required
([[timed-ab-needs-cpu-isolation]] governs clocks, not instruction counts).

- BAli-Phy: `--iterations=25`, its own default schedule ⇒ **355.39e9 Ir**.
- EvolMoves: `-n 200`, the bench move mix ⇒ **198.82e9 Ir**.  Warm start generated OUTSIDE the profile.

✔ Call counts come from the callgrind call graph, and on our side reproduce `--move-stats` EXACTLY
(51 reattachMtm, 46 slideNodeAlign, 22 alignBranch, 17 nniAlign, 12 alignSubtree, 5 alignNode).

⚠ **Ir is a CPU-WORK ratio, NOT a wall-time ratio.**  ✔ MEASURED: **8.69 %** of our Ir runs on
non-main threads (`start_thread` inclusive 17.28e9 / 198.82e9; the rayon bridge 86.3e9 at recursion
level 2), while BAli-Phy's profile has no comparable parallel work.  A first draft of this file
argued "identical IPC (11.6 vs 11.8 GIPS) ⇒ an Ir ratio IS a time ratio"; that is UNSUPPORTED, both
because of the thread asymmetry and because the two GIPS figures come from different runs and
configurations.

## 1. ★★ THE HEADLINE: per DP cell WE ARE FASTER

Their `DPmatrixSimple::forward_cell` is called once per cell (`dp-matrix.cc:149 forward_band()`; the
state loop is INSIDE the cell function), so callgrind's call count IS the cell count: **211,569
cells/call**, and `yboundaries_everything` confirms no banding without `--bandwidth`.

⛔ **Our DP is inlined, so our cell count must be measured INDIRECTLY — and the first draft got it
wrong** by using `(mean warm-start length + 1)^2 = 202,009`.  The warm-start mean is not the mean at
the call sites, and lengths drift upward during the chain.  ✔ The correct route reads the ROW loop
off the call graph: `build_probspace_forward_matrix` calls `dexp` once per row and `dln` once per row
plus once at the end, so the two edge counts must differ by exactly 1 — and they do:

| edge | calls / invocation | identity |
|---|---|---|
| `build_probspace_forward_matrix` → `libm::exp` | **458.7007** | `lx + 1` |
| `build_probspace_forward_matrix` → `libm::log` | **459.7007** | `lx + 2` |
| `probspace_prep` → `calloc` | 922.691 | `lx + ly + 1` |
| `probspace_prep` → `libm::log` | 921.691 | `lx + ly` |

⇒ `lx = 457.70`, `ly = 463.99`, **(lx+1)(ly+1) = 213,291 cells/call** (a lower bound: `cov(lx,ly) ≥ 0`).

✔ **And the band-compact worry is REFUTED**: the CSR path is a DIFFERENT function,
`build_probspace_forward_matrix_enveloped`, which appears **0 times** in the profile.  All 822 calls
run the unconditional full rectangle.

| boundary (like-for-like) | ours | theirs | ratio |
|---|---|---|---|
| DP loop body, EXCLUSIVE | 46.52e9/822/213,291 = **265** | `forward_cell` excl = **367** | **0.72x** |
| full build, INCLUSIVE | 66.30e9/822/213,291 = **378** | `sample_alignment_forward` incl/cell = **420** | **0.90x** |

⇒ **We are 1.1x-1.4x FASTER per DP cell.**  ✔ And the two DPs are the same SIZE — 213,291 vs
211,569, **within 0.8 %** — so neither side bands and the comparison is like-for-like.
**Our alignment kernel is not slow.**

## 2. ★★ THE MOVE-BY-MOVE TABLE — the mix-independent result

| role | ours (Ir/attempt) | theirs (Ir/attempt) | ratio |
|---|---|---|---|
| 2-D alignment DP cell | 265 | 367 | **0.72x** |
| **3-way node realign** | `alignNode` 2.317e9/5 = **463e6** | `sample_tri_one` 31.19e9/85 = **367e6** | **1.26x** |
| 2-way branch realign | `alignBranch` 5.851e9/22 = **266e6** | `sample_alignments_one` 41.76e9/440 = **94.9e6** | **2.8x** |
| **SPR / regraft** | `reattach_mtm_move` 132.95e9/51 = **2607e6** | ALL THREE SPR entries 159.19e9/289 = **551e6** | **4.7x** |
| realigning NNI | `nni_move_impl` 2.549e9/17 = **150e6** | `three_way_NNI_sample` 24.92e9/1485 = **16.8e6** | **8.9x** |
| node slide | `slide_node_move` 13.33e9/46 = **290e6** | `slide_node` 6.12e9/670 = **9.13e6** | 31.8x |

★ **The gap is GRADED, not uniform**: at the DP kernel we are ahead, at the 3-way node realign we are
essentially at parity (1.26x), and the gap widens with how much the move is restricted.

⚠ **Their NNI attempt evaluates THREE topologies; ours evaluates ONE** ⇒ per topology the NNI ratio
is **27x**, not 8.9x.
⚠ The slide row is the least like-for-like (theirs is not a realigning move) and should not be
quoted as an engine comparison.

## 3. ★★★ WHY the NNI row is 8.9x: a 1-D DP, not a 2-D one

| their sampler | DP class | dim | cells/call | Ir/cell |
|---|---|---|---|---|
| `sample_alignment` (2-way) | `DPmatrixSimple` | **2-D** | 211,569 | 367 |
| `sample_tri` (3-way) | `DPmatrixConstrained` | **2-D** | 226,236 | **1548** |
| **`sample_A5` (5-way, NNI)** | **`DParrayConstrained`** | **1-D** | **564** | 3263 |

✔ `DParray` is `data[i*s2+j]` over **length x nstates** (`dp-array.H:33-104`) — one sequence index;
and `set_length` is called exactly 4,627 times for 4,627 `sample_A5_base` calls (from the
constructor), so it cannot grow into a 2-D sweep.

★ `NNI (3-way)` — which calls `sample_A5_multi` under the comment *"Resample alignments and select
topology"* — is **1282 of their 1652 topology attempts (78 %)**, and does **ZERO** 2-D DP work.

⛔ This CORRECTS the standing claim that "their NNI is cheap because it does not realign".  It DOES
realign.  It is cheap because it realigns with a 1-D DP.

⚠ **"564 vs 211,569 = 375x" is arithmetically right and semantically EMPTY**: the units differ (a 1-D
column costs 3263 Ir, a 2-D cell 367), so the WORK ratio is ~42x, not 375x.  The honest per-topology
statement is `sample_A5_base` 3.55e6 vs `sample_alignment_forward` 88.8e6 = **25x**.

## 4. ⛔ WHAT A5 RESTRICTS — read from source, not inferred

`sample_A5_base` (`sample-A5.cc:59-94`):

```
auto a123456_remapped = remap_bitpath(a123456, compute_mapping(order0.nodes, order.nodes));
vector<HMM::bitmask_t> a1234 = remove_silent(a123456_remapped, ...);
shared_ptr<DParrayConstrained> Matrices ( new DParrayConstrained(a1234.size(), m12345) );
Matrices->states(c2+1) = allowed_states_for_mask[a1234[c2].raw()];
```

and their own comment, verbatim:

> *"what does it mean to get the column order from the first alignment?  I guess it means that we
> used (A0,T0,nodes0) to get an order.  We then keep that order for use with (A[i],T[i],nodes[i])."*

⇒ **The column ordering of the 4 surrounding sequences is PINNED from the current alignment; only the
hidden/internal node's placement into that ordering is resampled** (silent states admissible at every
position, observed states only where they match the fixed mask).

★★ **That is a pinned, constrained realign — the same FAMILY as our F2.10 minimal realign envelope.**

## 5. ⛔⛔ "COPY A5" IS NOT AN OBVIOUS WIN, and we have already measured why

We shipped a restricted realign and MEASURED it: the minimal realign envelope is **1.18x cheaper per
move and 0.34x on RFdist/sec** — a 3x MIXING LOSS ([[minimal-envelope-topology-mixing-loss]]).

⚠ **That does NOT predict A5 would fail.**  The restrictions differ in KIND: ours pins *persistent
matched columns across the realigned region* (measured to collapse the reachable alignment space
3428 → 32 distinct states); theirs pins only the *outer 4 sequences' mutual order* and resamples the
internal node FULLY.  What our result establishes is that **cost is not the deciding metric** —
RFdist/sec is.  ⇒ the decision needs the step-(2) measurement, not a code change.

## 6. ⛔ THE PER-ATTEMPT MEAN IS NOT A USABLE STATISTIC — for either side

The first draft reported "Ir/attempt 994e6 vs 56.0e6 = 17.8x".  Three independent defects:

1. **The denominator double-counted.**  `NNI_inc` and the branch-length movers call `Stats.inc(name)`
   AND `Stats.inc(name + "-<bin>")` for the SAME attempt.  ✔ Verified: the `NNI (3-way)` bins sum
   1089+115+40+11+3+2+3+19 = **1282** = the total row.  Correct total is **4619**, not 6348.
2. **525 attempts are MISSING from MoveStats entirely** — `sample_alignments_one` (440) and
   `sample_tri_one` (85) record no `Stats.inc` (`moves.cc:216-226`), yet
   `walk_tree_sample_alignments` is **72.96e9 Ir = 20.5 % of their runtime**.  So the denominator
   omits expensive moves while double-counting cheap ones.
3. **★ One move with FOUR attempts is 14.9 % of their runtime**: `realign_from_tips`, 53.07e9 Ir over
   **4 calls** = 13.3e9 Ir/attempt — larger than any single move on either side.

⇒ **Use §2's move-by-move table.  Do not quote a mean over either side's attempt mix.**

## 7. Our own profile, for the record

| our function (exclusive) | Ir | share |
|---|---|---|
| `build_probspace_forward_matrix` | 46.52e9 | 23.4 % |
| `prune_column_probspace_into` | 22.70e9 | 11.4 % |
| `updown_column_probspace_prob_into` | 17.90e9 | 9.0 % |
| **`libm::math::exp`** | **15.92e9** | **8.0 %** |
| `probspace_prep` | 14.45e9 | 7.3 % |
| `CarriedClvScorer::score_edge` | 10.50e9 | 5.3 % |
| `pull_up_prob_mat` | 10.30e9 | 5.2 % |

⚠ `libm::exp` at 8.0 % is the det-math seam, unchanged from the 2026-12-11 finding and still not
ExecMode-gated.  Named, not acted on — it would re-baseline the Throughput tier.

## 8. ⛔ RETRACTIONS from this file's first draft (adversarial review, same day)

1. **"17.8 = 21.5 x 0.83, the arithmetic closes exactly" — RETRACTED as a TAUTOLOGY.**
   `(Ir/attempt ratio) / (cells/attempt ratio)` IS `(Ir/cell ratio)` BY DEFINITION.  It cannot fail
   and carries zero information; presenting it as independent corroboration was wrong.
2. **SPR ratio 11.2x → 4.7x.**  The draft priced `sample_SPR_all` (40.18e9) alone; there are THREE
   top-level SPR entry points — `sampleSPRFlatRaw` 61.51e9 and `sampleSPRNodesRaw` 57.50e9 as well.
3. **Our cell count 202,009 → 213,291** (derived from the warm start vs measured at the call sites),
   and consequently per-cell parity **"0.76x-1.09x" → "0.72x-0.90x"** — the draft compared OUR
   INCLUSIVE against THEIR EXCLUSIVE.  Both corrections move in our favour.
4. **"Ir ratio IS a time ratio" → CPU-WORK ratio** (8.69 % of our Ir is on rayon threads; theirs has none).
5. **§2's "Ir per DP cell 367" was Simple-only while its cell count summed Simple + Constrained.**
   Their blended 2-D cost is **1028 Ir/cell**; their 3-way DP costs **4.2x** their 2-way per cell.

## 9. ⛔ What this does NOT establish

- **Nothing about mixing.**  Every number here is cost.  Whether their cheap restricted NNI mixes
  better per second than our expensive full one is step (2), RFdist/sec, and is NOT answered here.
- **Nothing about K.**  The 7-realigns-at-K=4 multiplier from the 2026-12-11 finding is unchanged and
  is a SEPARATE lever from the 1-D/2-D distinction.
- ONE 25-iteration run at one seed on one fixture.  Per-call means are over 1485 NNI / 289 SPR / 511
  2-way-DP calls and are stable, but the FIXTURE is n=1.
