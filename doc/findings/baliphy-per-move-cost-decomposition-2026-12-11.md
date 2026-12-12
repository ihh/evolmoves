# The 16× attempt-rate gap vs BAli-Phy is NOT an engine-speed gap — per-move cost, decomposed

**2026-12-11.**  Prompted by Ian, on the previous day's measurement:

> *"'they simply make 16× more attempts' — There should be no reason for this, and it demands
> performance profiling as soon as the test base is strong enough to perform profiling.  BaliPhy is
> in C++.  EvolMoves is (now) in Rust.  They use virtually identical algorithms.  There is no reason
> the code shouldn't run as fast in our hands as theirs.  Have you checked that this is with matched
> kernel weights (ie number of topology moves proposed per second is the same, and both are using
> the same type of prune-graft-reattach move with the same hyperparams concerning number of pendant
> branch lengths etc)?"*

⛔ **The answer to the direct question is NO: the 2026-12-10 comparison was NOT matched**, on three
axes, and the 16.5× figure recorded in CLAUDE.md overstates the engine gap.  This finding supplies
the matched numbers.

## 1. The three unmatched axes

| axis | BAli-Phy | EvolMoves (as benchmarked) |
|---|---|---|
| topology attempts/s | 107.9 | 6.55 |
| move MIX | 83 % plain NNI | `--weight-nni 0`; every attempt a REALIGNING move |
| regraft hyperparameters | multi-try over ATTACHMENT POINTS, 1 realign | multi-try over PENDANT LENGTHS, **7** realigns |

⚠ **The move-mix excuse is much weaker than it first looks, and I checked the source only after
making it.**  BAli-Phy's 2-way NNI calls `sample_A5_multi` — it **resamples the alignment** over a
5-node neighbourhood — so it is comparable to our `nniAlign`, not to our non-realigning `nni`.
Their `SPR (all)` likewise scores every attachment point (`LLL[C]` per candidate).  Neither is a
"cheap move we happen to disable".

## 2. Per-move cost, MEASURED in isolation

BB12029 (12 seqs × 444 residues; warm-start MSA 695 columns), 30 s per configuration, one move at a
time at weight 1, box idle:

| move | ms/attempt |
|---|---|
| `nni` (no realign) | 1.18 |
| `nniAlign` | 14.49 |
| `alignBranch` | 23.87 |
| `slideNodeAlign` (reach ∞) | 29.91 |
| **`reattachMtm` K=1, uniform attach** | **33.30** |
| `pruneGraftAlign` | 85.47 |
| `reattachMtm` K=1, likelihood attach | 127.12 |
| `reattachMtm` K=4, uniform attach | 211.27 |
| **`reattachMtm` K=4, likelihood (THE DEFAULT)** | **312.50** |

★ **Our regraft costs 33 ms; we configure it to cost 312 ms.**  On the benchmark mix `reattachMtm`
is 25.7 % of attempts and therefore **~73 % of total wall clock** (0.247 × 312.5 = 77 ms of the
105 ms mean per move).

## 3. Why K=4 costs 9.4× K=1 — it is SEVEN realigns, not four

`rust/src/engine/topology/moves.rs:316` loops `k_tries` FORWARD realigns and `:391` loops
`k_tries − 1` REVERSE realigns (the Liu-Liang-Wong multiple-try balance requirement).  So:

| K | full realigns per attempt |
|---|---|
| 1 | 1 fwd + 0 rev = **1** |
| 4 | 4 fwd + 3 rev = **7** |

✔ The arithmetic closes: (211.3 − 33.3)/6 = **29.7 ms per realign**, and 7 × 29.7 = 208 ≈ the
measured 211.3 at K=4/uniform.  ⚠ An earlier draft of this analysis said "~59 ms per extra pendant
try"; that conflated a try with its reverse partner and is wrong by 2×.

⇒ **the matched statement**: *we run 7 full realigns and an uncached attachment scan per topology
attempt; BAli-Phy runs 1 realign (`sample_tri_multi`, called once per SPR attempt) and an attachment
scan served from cached per-branch CLVs (`P.cache_likelihood_branches()`, `sample-topology-SPR.cc:470`).*

## 4. ⛔ The K=1-vs-K=4 comparison is CONFOUNDED, and in our favour

`moves.rs:282` sets `enough = k_tries >= k_star(branches)`, and `enough` gates TWO optimizations —
`use_edge_peel` (:283) and `use_fast_logsub` (:302).  For a 12-taxon tree `k_star ≈ 3`, so **K=4
runs WITH the edge-peel and carried-CLV fast paths while K=1 runs WITHOUT them.**  K=1's 33.3 ms is
paying an un-amortized exact peel ⇒ the 9.4× configuration multiplier is a **lower bound**.

⚠ Separately: a user who sets `--pendant-tries 1` to save time silently loses both fast paths.
That interaction is undocumented.

## 5. What is NOT the explanation (each measured, not assumed)

- **MSA width.**  Both tiers are 22 rows at comparable width — ours 695 columns, BAli-Phy's sampled
  alignments 531–858.  Ruled out.
- **Banding.**  Neither bands: we run `--band-width Infinity`; BAli-Phy's `bandwidth` is a
  `std::optional<int>` defaulting to empty (`alignment-sums.H:83`).  Same O(L²) DP on both sides.
- **The move mix alone.**  See §1 — their NNI realigns too.

## 6. The honest residual

At matched hyperparameters (K=1, uniform attach) we are at **33.3 ms/attempt**.  BAli-Phy's mean
across all 146 000 attempts is 4.1 ms; its topology moves are necessarily above that, realistically
~5–15 ms.  ⇒ **the residual engine gap is roughly 2–6×, not 16×.**

⚠ **That residual is an ESTIMATE, not a measurement.**  BAli-Phy exposes no per-move timing and its
build has no move-weight controls, so a per-move cost for their SPR/NNI could only be bounded, not
measured: SPR ≤ 53.8 ms and NNI ≤ 11.2 ms, each assuming that move consumed 100 % of wall clock.
Closing this properly needs a profiler run on their binary.

## 7. The PROFILE — where the 3.69e9 instructions per attempt go

callgrind on the DEFAULT config (K=4, likelihood attach), **startup subtracted** by differencing an
`-n 4` run against an `-n 1` run (3 clean attempts, 11.069e9 Ir total ⇒ **3.690e9 Ir per attempt**):

| group | Ir / 3 attempts | share |
|---|---|---|
| **REALIGN** — `build_probspace_forward_matrix` 2.64e9 + `probspace_prep` 0.79e9 + `log_align_nodes_prob` 0.38e9 | 3.81e9 | **34 %** |
| **ATTACH SCAN** — `updown_column_probspace_prob_into` 1.12e9 + `pull_up_prob_mat` 0.61e9 + `score_edge` 0.53e9 | 2.26e9 | **20 %** |
| Felsenstein peel — `prune_column_probspace_into` + `column_log_profile_into` | 1.62e9 | 15 % |
| **`libm::exp` 0.89e9 + `libm::log` 0.41e9** | 1.30e9 | **12 %** |
| allocator — `memset` 0.34e9 + `_int_malloc` 0.24e9 + `_int_free` 0.20e9 | 0.77e9 | 7 % |

★ **3.69e9 instructions in a measured 312 ms is ~11.8 GIPS — i.e. very high IPC.**  ⇒ the inner
loops are NOT stalling on memory; we are slow because we EXECUTE a great many instructions.  That
rules out cache layout as the lever and points at doing less work.

⚠ **A named, measurable overhead that is NOT algorithmic: the det-math seam.**
`rust/src/numerics/detm.rs` routes every transcendental to `libm::exp`/`libm::log` (the fdlibm Rust
crate) **unconditionally — it is NOT ExecMode-gated.**  So the Throughput tier, which by its own
contract is *"DB-correct + deterministic per-binary, but NOT cross-tier bit-identical"*, still pays
the software fdlibm `exp` that exists to buy native⇔wasm bit-identity for the AUDIT tier.  That is
**12 % of instructions** spent on a guarantee the default tier does not make.

⛔ **NOT acted on, and it is the owner's call**: gating `dexp`/`dln` on ExecMode would move every
Throughput trajectory (permitted by the ExecMode contract, but a re-baseline of the default tier),
and ⚠ the perf gate shipped 2026-12-10 measures the **Audit** ExecMode, so it would not see the
change at all.  Realistic upside is ~8-10 % of total, not a 3× lever.

## 8. ⛔ What this does NOT establish

The 9.4× configuration multiplier is only WASTE if K=4 + likelihood attach does not buy
proportionate mixing.  It presumably buys some.  The deciding metric is **RF distance per second**,
never moves/sec — the exact error the minimal-envelope A/B made
([[minimal-envelope-topology-mixing-loss]]: a 1.14× win on ms/iter was 0.34× on RFdist/sec).
`scripts/aws/balibase/reattach-cost-benefit.sh` is written for this and has NOT been run.

⛔ **CORRECTED 2026-12-11 — "`K = 4` is a bare default with no derivation" was WRONG.**  The STRATEGY is
documented and MEASURED: `doc/archive/proposals/regraft-offset-resample.md` (task #103) drives the real
`pruneGraftAlignForward` on BB12029 and re-optimises branch-length subsets — random split −21.7,
offset-only −20.4 (**+1.3**, *"the offset is NOT the lever"*), **+ pendant ⇒ +11.0 (+31)**.  So "pick one
branch by carried likelihood, then sample split positions and pendant lengths" is a VALIDATED choice.
⚠ What is NOT recorded is a sweep fixing the VALUE 4 — a far narrower claim than the one I made.
