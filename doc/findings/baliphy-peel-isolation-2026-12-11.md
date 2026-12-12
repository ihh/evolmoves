# The peel, isolated: a 13.3x VOLUME gap and a 2.6x PER-UNIT gap (2026-12-11)

Ian: *"Can you isolate the code for a peel from both tools (purely for the purpose of a
benchmarking experiment) and just measure that?"*  Done, and it settled a contradiction that
three turns of in-situ profiling could not — **because the contradiction was an artifact of my
own instrument.**

## 1. The measurement trap: `calls=` is inflated 8.8x under `--toggle-collect`

⛔ **In a callgrind profile taken with `--collect-atstart=no --toggle-collect=<fn>`, the
`calls=` lines are NOT the number of times a function was entered.**  Measured on their NNI
profile: `general_matrix_vector_product` claims `calls=3,667,612`, but its **function prologue
(`endbr64`, `push`x5) executes only 417,008 times**.  A prologue runs exactly once per entry by
definition, so the true count is 417,008 and the claimed one is **8.8x too large**.

✔ **Our own profiles are unaffected** — `calls=` equals the prologue count exactly (ratio 1.00)
for every EvolMoves function measured.  The inflation appears only in the toggled profile.

⇒ **Ground truth for "how many times was this entered" is the prologue execution count**, not
`calls=`.  Every per-call figure I reported from their profile before this was wrong by 8.8x.

## 2. What the inflation manufactured, and what it hid

With the bad denominator their gemv read **126.8 Ir/call**, which is arithmetically impossible
for a 20x20 matvec (400 MACs needs >=200 `mulpd` at the SSE2 2-lane floor).  I spent three turns
hunting a mechanism for a number that did not exist.

Corrected: **464,963,920 / 417,008 = 1,115 Ir per call**.

✔ **Confirmed independently by isolation.**  Their `propagate_toward_root_fixed<20>` extracted
verbatim from `src/substitution/ops.H:228`, compiled with their own flags (`-O3 -funroll-loops
-fno-math-errno -fno-signed-zeros`, `cpu-arch=baseline` => SSE2) against their own Eigen:

| their peel kernel | Ir per branch-column |
|---|---|
| in-situ (prologue-corrected) | **1,239** (gemv 1,115 + propagate 124) |
| isolated benchmark | **1,234** |

**0.4% apart.**  Their kernel was never anomalous.

★ The two profiles also agree on the mechanism: inner-loop trips per call are **8.00** isolated
vs **0.91** live -- exactly the 8.8x -- i.e. the live profile reports the same total work spread
over 8.8x too many nominal calls.

## 3. The corrected head-to-head

BB12029, 12 taxa, protein LG, their 3-way NNI (`three_way_topology_sample`) vs our `nniAlign`.
Each side's branch-column count measured from its OWN profile and its own alignment.

| per NNI attempt | BAli-Phy | EvolMoves | ratio |
|---|---|---|---|
| branch-columns peeled | 1,539 | 20,434 | **13.3x** |
| Ir per branch-column | 1,239 | 3,235 | **2.61x** |
| total Ir per attempt | 23.2M | 210.9M | 9.1x |

⇒ **two independent factors**, one of volume and one of per-unit cost.

## 4. ⛔ RETRACTION: "the work volume is equal" was WRONG

The 2026-12-11 per-kernel finding claimed *"2.41 vs 2.34 full peels per NNI attempt -- equal
work"* and concluded the gap was per-unit efficiency.  **That rested on the inflated count**
(13,534 branch-columns/attempt instead of 1,539).  Corrected, **they peel 13.3x LESS tree per
attempt than we do**, and volume is the dominant term, not per-unit cost.

★ This also revives the caching/locality reading that the same finding had dismissed: at 1,539
branch-columns per attempt against a full peel of ~8,975, **they peel ~0.17 of a tree per NNI
attempt** where we peel ~2.2.

## 5. Our own kernel, isolated

`rust/examples/peel_bench.rs` (22 nodes, 20 states, full column, 21 propagations, non-degenerate
-- asserts `logP` finite and negative).  **5,970 Ir per branch-column** on a 22-node column,
against **3,235** in-situ on the live 14-present columns; the live columns are cheaper because
fewer nodes are present.  The in-situ figure is the one to compare, and it is the 2.61x above.

⚠ Our isolated figure includes the child-combine, leaf fill, scaling and root read-out amortised
over 21 propagations; theirs is the propagate alone (their combine is `peel_branch_toward_root`).
Scaling theirs by its measured in-situ 1.78x combine overhead puts the isolated comparison at
~2.7x, consistent with the in-situ 2.61x.

## 6. What is NOT yet established

- **Why** they peel 13.3x less.  Their `Likelihood_Cache_Branch` / `SparseLikelihoods` are the
  obvious candidates and the A5 DP walks the existing alignment column-by-column with the outer
  four nodes FIXED -- but neither is measured, and this file does not claim a mechanism.
- **Where our 2.61x per-branch-column goes.**  A gamma fit earlier gave 2,848 Ir fixed + 7.45
  Ir/MAC, i.e. 93% MAC-scaling, but that was fitted with the same era of instrument and should be
  re-derived.

---

# 7. The 13.3x VOLUME gap, decomposed by measurement (2026-12-11)

Ian: *"Keep measuring."*  The volume factor is the dominant one, so it was measured next.

## 7.1 Their peel call structure, prologue-true, per NNI attempt

| function | entries / attempt |
|---|---|
| `peel_branch_toward_root` | **3.2** |
| `calc_prob_at_root` | 3.2 |
| `propagate_toward_root_fixed<20>` | 1,538.8 |
| `DParrayConstrained::forward` (the A5 DP) | 2.6 |
| `Likelihood_Cache_Branch` accessor | **14,745.9** |

1,538.8 / 3.2 = **481 propagations per branch peel** = their alignment width in columns.

⇒ **They recompute 3.2 BRANCHES per NNI attempt**, of ~21 in a 12-taxon tree.  Their 3-way NNI
evaluates three topologies, so that is **~1 dirty branch per topology evaluated** — and the cache
accessor runs 14,746 times per attempt, i.e. the branches they do NOT recompute are read back.

## 7.2 Ours

`prune_column_probspace_into`: 1,572 column peels per attempt x 13 propagations (the mean present
node count) = 20,434.  Our warm-start MSA is **695 columns**, so **2.26 passes over the alignment
per attempt** (forward realign, reverse density, target recompute).

## 7.3 The decomposition

Normalised per column of alignment, per attempt:

| | BAli-Phy | EvolMoves | ratio |
|---|---|---|---|
| branch propagations per column | 3.2 | 29.4 | **9.2x** |

= **4.1x** (we recompute all 13 present nodes; they recompute ~3.2 dirty branches)
x **2.26x** (our peel passes per attempt vs their 1).

A further **1.45x** comes from alignment width (ours 695 columns vs theirs 481) — a state
difference, not an algorithmic one — giving the 13.3x total.

## 7.4 ✔ MEASURED: our peel has NO CLV reuse

`prune_column_probspace_into` **zeroes the whole CLV array at the top of every call**
(`for v in scratch.clv.iter_mut() { *v = 0.0 }`) and walks the full postorder.  Our only CLV
cache, `CarriedClvScorer::clv_x_cache` (`engine/topology/carried_clv.rs:837,964`), serves
ATTACHMENT SELECTION, not the likelihood peel.

⇒ **Per-branch CLV caching is the single largest lever available: 4.1x on peel volume.**  It is
the answer to the question that opened this thread (*"So we need to cache CLVs? I had thought
typescript did this already"*) — no, and the peel is where it is missing.

⚠ The two engines nest the loops oppositely: ours is *for each column, peel every branch*; theirs
is *for each dirty branch, process every column*.  A per-branch cache wants their nesting, so this
is a restructuring of the peel, not a memo bolted onto the current one.

## 7.5 Not yet measured

- What fraction of branches is genuinely dirty for each of OUR moves (3.2/21 is THEIR number for
  a 3-way NNI; our `nniAlign` and `reattachMtm` dirty different sets).
- Whether the 2.26 passes can be reduced (the base-history peel memo shipped earlier this session
  removed one such pass for `reattachMtm`, worth -9.1%).

---

# 8. ⛔ CORRECTION: the peel is NOT the largest lever — the ALIGNMENT DP is (2026-12-11)

§7.4 called per-branch CLV caching "the single largest lever".  ✔ MEASURED against the whole
move, that is **wrong**: the peel is only ~35% of our `nniAlign`, so even a perfect cache buys
~33% of the gap, not most of it.

⚠ Two instrument faults had to be fixed first, both mine:
- My raw-file parser **ignores `ob=` lines**, so addresses from different shared objects collide.
  It reported "50% of nniAlign is unknown address 0x4879580" -- an address 76 MB outside our
  `.text` (0x13ef50..0x809794), i.e. a libc function merged into our address space.
  ⇒ **use `callgrind_annotate` for self cost**; it resolves objects correctly.
- `forward` is TWO functions in their binary: `DParrayConstrained::forward(int)` (the per-column
  step, 1,573 entries/attempt) and `DParrayConstrained::forward()` (the driver, 2.6/attempt).
  Matching on `forward` alone conflates them by a factor of 370.

## 8.1 Component breakdown per NNI attempt

| component | BAli-Phy | EvolMoves | ratio | excess | share of gap |
|---|---|---|---|---|---|
| **alignment DP** | 8.6M | 91.0M | **10.6x** | **82.4M** | **47%** |
| substitution peel | 4.25M | 70.0M | 16.5x | 65.8M | 37% |
| everything else | 10.3M | 38.3M | 3.7x | 28.0M | 16% |
| **total** | **23.2M** | **199.3M** | **8.6x** | 176.1M | |

⇒ **two levers of comparable size.**  The peel has the worse RATIO; the DP has the larger
ABSOLUTE excess and is the bigger component on both sides (~45% of each engine's attempt).

## 8.2 The structural difference in the DP, from the call structure

| | BAli-Phy | EvolMoves |
|---|---|---|
| entry point | `DParrayConstrained::forward(int)` | `build_probspace_forward_matrix` |
| calls / attempt | **1,573** (= ~481 columns x 3 topologies) | **1.2** |
| Ir / call | 3,697 | **52,887,188** |

⇒ their NNI realignment is a **1-D DP that walks the EXISTING alignment column by column**, with
the outer four nodes' alignment held FIXED and the per-column state set restricted by the
residue-presence mask (`allowed_states_for_mask`); ours builds a **2-D pairwise forward matrix**
over the envelope.  Theirs is O(L); ours is O(L^2).

★ This is the "LOCALITY" conclusion of `baliphy-per-move-parity-table-2026-12-11.md` quantified at
the per-call level.

⛔ **The sentence that stood here -- "a band shrinks a 2-D DP; it does not make it 1-D" -- is FALSE
and is corrected in §9.**  A width-k band is O(L·k), the same complexity class as their 1-D DP, and
measured it brings our DP to within 1.6x of theirs.

## 8.3 What a CLV cache is still worth

✔ MEASURED on OUR warm-start tree (12 taxa, 22 nodes, 21 branches): an NNI dirties the path from
the interchange edge to the root, **mean 3.78 of 21 branches (18%)** over the 9 NNI-able internal
edges (min 2, max 6).  ⇒ a per-branch CLV cache offers **5.6x on peel volume**, i.e. 70.0M ->
~12.5M per attempt, **~33% of the total gap**.

⚠ Their 3.2 branch peels per attempt covers THREE topologies (~1.07 each) -- better than our 3.78
per topology.  Not investigated; re-rooting the peel at the changed edge would explain it, and
that is a hypothesis, not a measurement.

## 8.4 Ranked, measured

1. **Alignment DP, 10.6x / 82.4M excess** -- needs a 1-D column-walking realignment DP, not a
   narrower 2-D one.  Largest absolute lever; also the largest redesign.
2. **Peel CLV cache, 5.6x available / ~57M excess recoverable** -- a restructuring (their loop
   nesting is *per dirty branch, all columns*; ours is *per column, all branches*).
3. **Everything else, 28.0M** -- malloc/memset/memcpy alone is 16.1M/attempt against their 1.1M.

---

# 9. ⛔ CORRECTION to §8.2: "a band does not make it 1-D" is FALSE (Ian, 2026-12-11)

Ian: *"A narrow band is effectively 1D"*.  **Correct, and §8.2's explanation was wrong.**  A band
of width k makes a 2-D DP **O(L·k)** — for fixed small k that is linear in L, the SAME complexity
class as their per-column DP.  So dimensionality cannot be why banding failed to close the gap.

✔ **MEASURED (already recorded in `baliphy-per-move-parity-table-2026-12-11.md` §3b; §8.2 was a
regression from it):**

| `nniAlign` | band inf | band 5 |
|---|---|---|
| realign DP | 69.00M | **13.88M (-80%)** |
| full-tree peel | 68.48M | **68.48M (UNCHANGED)** |
| total Ir/attempt | 210.95M | 145.28M |
| our DP vs their DP (8.6M) | 10.6x | **1.6x** |

⇒ **banding very nearly closes the DP gap on its own.**  The DP was never a complexity-class
problem; it is that our DEFAULT is the full envelope.

## 9.1 The actual distinction: exactness, not dimensionality

Their 1-D DP is **EXACT for the move they make** — `sample_A5_multi` holds the four outer nodes'
alignment FIXED and resamples only the fifth node's placement through the existing columns, so
O(L·S) is the true cost of that move, not a restriction of a larger one.

Our band is an **APPROXIMATION of a larger move** (`SplitAndAlign` over the whole neighbourhood),
and it is paid for in mixing: F2.10 measured a restricted realign at **1.18x cheaper per move but
RFdist/sec 0.34x — a 3x mixing LOSS** ([[minimal-envelope-topology-mixing-loss]]), which is why it
is default-OFF.

⇒ **the DP fix is a MOVE REDESIGN (an A5-style fixed-outer-alignment resample), not an envelope
setting.**  Same cost as banding, without the mixing penalty, because nothing is restricted.

## 9.2 ⇒ the ranking in §8.4 is regime-dependent; the PEEL is the robust lever

| | band inf | band 5 |
|---|---|---|
| peel share of our attempt | 35% | **47%** |
| peel vs theirs | 16.5x | **14.2x** |
| DP vs theirs | 10.6x | **1.6x** |

**The peel is 14-16x theirs under BOTH regimes and grows to half the move under a band**, while
the DP gap is removable by a band (at a mixing cost) or by a move redesign (at no mixing cost).
★ At band 5, **our peel ALONE is 2.95x their ENTIRE NNI move**.

⇒ revised ranking: **(1) localise the likelihood update (CLV cache, 5.6x available, dominant in
both regimes); (2) the A5-style move redesign, which buys the DP without the F2.10 mixing loss.**

---

# 10. Ian: *"that's precisely what our minimal alignment envelope does: constrain the outer alignment"*

**Right about the idea; MEASURED, our implementation of it gives back 60% of the saving and
constrains strictly more than A5 does.**

## 10.1 The cost measurement

`nniAlign` alone, band=Infinity, 12 attempts, same seed, with and without
`--minimal-realign-envelope`:

| per attempt | full env | minimal env | change |
|---|---|---|---|
| alignment DP | 91.0M | **52.0M** | **-43%** |
| substitution peel | 70.0M | 70.0M | -0% |
| **TOTAL** | **199.3M** | **193.6M** | **-3%** |
| vs their 23.2M | 8.6x | 8.3x | |

⇒ the DP really does get much cheaper, and **almost none of it reaches the bottom line.**

## 10.2 Where the saving goes — function-by-function diff

| per attempt, minenv MINUS full | |
|---|---|
| `build_probspace_forward_matrix` | **-61.7M** |
| `build_probspace_forward_matrix_enveloped` | **+22.6M** |
| **`visits`** (envelope membership machinery) | **+14.6M** |
| `prune_graft_align_forward` | +5.3M |
| `log_split_and_align_prob` | +4.9M |
| `build_msa` (computing the pin set) | +3.4M |
| allocator churn (malloc/free/realloc/grow) | +3.2M |
| **net** | **-5.6M** |

The DP kernel itself is **2.7x cheaper** (61.7M -> 22.6M).  The **envelope's own bookkeeping costs
23M/attempt** and cancels it.

★ **A5 pays none of this overhead because its "envelope" IS the existing alignment**: the DP walks
real columns (`DParrayConstrained(a1234.size(), ...)`, 1,573 per-column steps/attempt), so there is
no separate membership structure to build or consult.  Our enveloped DP carries a `visits`
structure that costs **more than half of what the enveloped DP kernel itself costs**.

⇒ effective enveloped DP = 22.6M + 14.6M = **37.2M vs their 8.6M = 4.3x** — better than the
unbanded 10.6x, far from parity, and the gap is now BOOKKEEPING, not arithmetic.

## 10.3 ⚠ Our pin is STRICTLY MORE RESTRICTIVE than A5's

`cross_topology_persistent_pin_columns` (`engine/topology/regraft.rs:48`) pins a column only when
**all five** of `{j, x, e, i, k}` carry a residue — and **`x` is the MOVING subtree root**:

```rust
!(col_has(col,j) && col_has(col,x) && col_has(col,e) && col_has(col,i) && col_has(col,k))
```

A5 fixes the four OUTER nodes' mutual alignment (`a1234`) and leaves the fifth node's placement
**free to be resampled through every column**.  **Ours pins the moving node as well.**

⇒ a candidate mechanism for the F2.10 mixing loss that is testable and fixable: pin the outer
columns, let `x` float.  Not yet measured.

## 10.4 ⚠ And the F2.10 loss may not apply to NNI at all

[[minimal-envelope-topology-mixing-loss]]'s measured mechanism is that the pin **blocks BIG
regrafts** — `RF/accept` collapses to the NNI-scale **2.00** on every dataset.  **An NNI's
RF/accept IS 2.00 by construction**, so for `nniAlign` the pin has nothing larger to block.

⇒ the 3x loss was measured on SPR-scale moves and should not transfer to NNI.  **Measurement in
flight** (nniAlign-only, 3 seeds x 60 s, full vs minimal env, proposed/accepted); this file does
not claim the result in advance.
