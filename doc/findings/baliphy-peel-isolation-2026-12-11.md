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
