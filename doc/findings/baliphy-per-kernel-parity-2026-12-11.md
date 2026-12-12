> ⛔ **SUPERSEDED IN PART (2026-12-11) — see `baliphy-peel-isolation-2026-12-11.md`.**
> Every per-call figure taken from BAli-Phy's toggled profile in this file is **inflated 8.8x**:
> callgrind's `calls=` under `--toggle-collect` is not the entry count (their gemv claims
> 3,667,612 calls; its prologue executes 417,008 times).  The claim that **work volume is equal
> (2.41 vs 2.34 full peels/attempt) is RETRACTED** — corrected, they peel **13.3x less** tree per
> NNI attempt (1,539 vs 20,434 branch-columns), and their kernel costs **1,239 Ir per
> branch-column** against our 3,235 (**2.61x**, not the 1.59x stated here).  Totals per attempt,
> which need no per-call denominator, are unaffected.

# Per-kernel parity vs BAli-Phy — MEASURED: our peel kernel is at parity, we just run it ~35x more

**2026-12-11.**  Ian: *"There is no reason at all why ANY PART of our kernel should be slower than the
corresponding part of BaliPhy's. Prioritize measuring the fine-grained differences and pursuing parity
(or superior performance)."*  And, on the previous day's analysis: *"what the hell are you even doing,
gazing at source code and hallucinating reasons for a performance difference. INSTRUMENT AND MEASURE."*

Both were right.  This is the measurement.

## 1. Method

**Unit = callgrind retired instructions (Ir), NOT wall clock** — immune to clock speed, core count and
load, so it needs no CPU isolation and both tools can be profiled on a busy box.  Startup is removed by
DIFFERENCING two runs of each tool.  Normalisation comes from each tool's own move counters.

- EvolMoves: `-n 12` minus `-n 4`, reattachMtm-only chain, K=1 + uniform attach (the config that matches
  BAli-Phy's one-realign-per-attempt SPR), BB12029 warm start, 695-column MSA, 22 rows.
- BAli-Phy: `--iterations=2` minus `--iterations=1`, same fixture, `-S lg08 --seed=1`.  Attempt counts
  from a separate NATIVE 50-iteration run with `$BALIPHY_MOVE_STATS` (the instrumented fork), giving
  **320 move attempts and 142.9 topology attempts per sweep**.
- ✔ Their binary is not stripped, so callgrind resolves C++ names (demangle with `c++filt`).

## 2. The headline

| | BAli-Phy | EvolMoves |
|---|---|---|
| Ir per sweep / per topology attempt | 13,092.9M per sweep | **296.96M per attempt** |
| ⇒ Ir per topology attempt | **40.9M - 91.6M** | 296.96M |
| DP share of work | **73.0 %** | 30.0 % |
| substitution-peel share | **5.3 %** | **36.4 %** |
| peel / DP | **0.072** | **1.215** |

⇒ **we are 3.2x - 7.3x theirs per topology attempt.**  The bracket is honest rather than cosmetic: their
sweep's work cannot be isolated to topology moves, so 91.6M attributes ALL sweep work to the 142.9
topology attempts and 40.9M spreads it evenly over all 320.

## 3. ★★ The gap is the PEEL, and our peel KERNEL is not the problem

| | BAli-Phy | EvolMoves | ratio |
|---|---|---|---|
| branch-columns per move attempt | 2,290 | **42,319** | **18.5x VOLUME** (⚠ confounded, see below) |
| Ir per branch-column | 938 | **2,555** | **2.72x PER-UNIT** (clean) |
| ⇒ peel Ir per attempt | 2.15M | 108.12M | **50x** |

⛔⛔ **CORRECTED 2026-12-11 (second pass) — the first split of this 50x was WRONG, and by the SAME
substring-matching error a THIRD time.**  I read "`log_sub_history` is called 7.9x per attempt" off a
SUBSTRING match, which summed ONE call chain at three dispatch levels:
`reattach_mtm_move -> log_sub_history_space` (1.8) + `prune_graft_align_forward -> log_sub_history_space`
(0.9) = **2.7 top-level peels**, then `_space -> _mix` (2.6) and `_mix -> log_sub_history` (2.6) are the
SAME calls counted again.  ⇒ the committed **31.6x / 1.59x** was wrong; the measured split is
**18.5x / 2.72x**.  The PRODUCT (50x) is invariant because it is fixed by the totals, which is exactly why
the error survived a sanity check.  ✔ Settled by explicit caller->callee EDGES, not substring matches:
`prune_column_probspace_into` has exactly TWO callers —
`log_sub_history -> column_log_prob_probspace` (1,995/att) and
`log_history_root_pswm -> column_log_profile_probspace_into` (1,211/att) = **3,206 column peels/attempt**,
x 13.20 propagations/column (14.20 present nodes - 1) = **42,319 branch-columns**.

⛔ **The VOLUME half is CONFOUNDED and must not be quoted as a parity number:** their 2,290 is averaged
over 320 move attempts per sweep INCLUDING cheap parameter moves, while ours is one topology+realign
attempt.  **The PER-UNIT 2.72x is the clean comparison** — the same operation on both sides — and it is
the real kernel-parity defect: **6.4 Ir/MAC against their 2.3**, with our SIMD path LIVE (the profile was
taken in Throughput, not `--reproducible`).  Worth ~23 % of an attempt.

✔ **CONFIRMED 2026-12-11 (this was the one open inference):** `src/substitution/ops.H:228`
`propagate_toward_root_fixed<N>(double* R, int n_models, int& scale, const RVector& transition_P,
const double* S)` maps `r_all(R, n_models * N)` — ONE column's CLV — and loops `r_vec = Q * s_vec` over
models.  ⇒ **one call = one (column, branch) propagation.**  And ✔ the run is `subst rates = constant`
⇒ **n_models = 1**, so one call is exactly one 20x20 matvec.  The 31.6x rests on nothing inferred now.

⚠ Denominators MEASURED, not assumed: our warm-start MSA has **14.20 of 22 nodes present per column**
(gaps), giving **9,171 branch-columns per full peel**, not 695x21.  `log_sub_history` runs **7.9x per
attempt** ⇒ 72,451 branch-columns.  Theirs: 732,951 per sweep / 320 move attempts = 2,290.

★ **Neither side's problem is the matvec.**  Their matvec CORE is **124 Ir** (400 MACs ⇒ 0.31 Ir/MAC,
Eigen AVX-vectorized) against **938 Ir** per branch-column all-in — i.e. **87 % of their peel is
enclosing loop/bookkeeping overhead too.**

Ours: `log_sub_history` (the full-tree peel entry) is called **7.9 times per topology attempt**, each over
695 columns x 21 branches.  Theirs: `propagate_toward_root_fixed<20>` runs 732,951 times per sweep, i.e.
~52 full-peel-equivalents per sweep = **0.16 per move attempt**.

⇒ **Our peel inner loop is within ~1.4x of theirs.  We simply execute ~35x more peel work**, because
`P.cache_likelihood_branches()` (`sample-topology-SPR.cc:470`) amortizes their CLVs across moves and we
rebuild from scratch every attempt.

★ The caching signature is unambiguous: 732,951 / 9,171 = **79.9 full-peel-equivalents per sweep**, i.e.
**0.25 per move attempt**, against our **7.9 per attempt** — a **32x** difference in how often the tree
is re-peeled.

## 4. ⛔ Three of my own claims this measurement KILLED

1. *"83 % of their topology attempts are plain NNI, their cheapest move."*  ✔ FALSE — their 2-way NNI
   calls `sample_A5_multi` and REALIGNS a 5-node neighbourhood.
2. *"~10 % of an attempt is the 2F1 gap-probability sum."*  ✔ FALSE — `log_hypergeom_2f1` runs **3 times
   per attempt** against `log_gap_prob`'s **27,292**.  The 2F1 is reached ~1 call in 9,000 and costs
   nothing.  Ian's *"where in the latex spec does it say to do that?"* exposed this; the 2F1 is correctly
   specced (`\secref{gapprob}`, `main.tex:1084-1087`) and correctly placed in the INDEL LIKELIHOOD, not
   the DP.  **Both DPs are transcendental-free.**
3. *"CLV caching is capped at ~1.5x and cannot be the lever."*  ✔ FALSE, and backwards — the peel is
   36.4 % of our attempt against 5.3 % of theirs and is the dominant difference.

★ All three survived multiple messages for ONE reason: **I read code and narrated a cause instead of
counting calls.**  The rule: attribute a profile line to its CALLER and check its CALL COUNT before
naming a cause.

⚠ A fourth claim — *"our DP is ~2.4x leaner per cell (150 vs 367 Ir)"* — is RETRACTED as unestablished:
their cell count came from a call-count parser that was returning negative deltas, and ours was inferred
from sequence lengths rather than measured.

## 5. Instrument hazards that cost real time here

- **`prune_column_probspace_into` is INLINED** — it appears once in the whole callgrind file and NEVER as
  a `cfn=`, so it has no call count at all.  A substring match on it silently returned another function's
  count.  ⇒ check that a symbol has a recorded call edge before dividing by its "calls".
- **callgrind compresses names**: `fn=(id) name` defines, bare `fn=(id)` references.  A grep for the
  named form alone under-counts to ZERO in the second file.  The parser must track ids; assert that no
  id is unresolved (this one now reports `unresolved cfn ids: 0`).
- **`callgrind_annotate` gives correct SELF cost but no call counts**; the raw file gives call counts.
  Use each for what it is good at — my first hand-rolled parser summed callee INCLUSIVE costs into the
  caller's self cost, so `main` and `_start` both read as the whole attempt.
- **[[pgrep-waiters-match-themselves]] bit twice**: three waiters spun forever on `pgrep -f` patterns that
  matched their own command lines, and a `pkill -f` killed the shell running it (exit 144), taking a
  freshly-launched profile with it.  Kill by PID.

## 6. Shipped alongside: the `log_gap_prob` hoist

`log_gap_prob` converted a LOOP-INVARIANT 5x5 log transition matrix to linear and back on every one of
27,292 calls per attempt — 9 `exp` + 9 `ln`, 491,648 libm calls per attempt, **91 % of all transcendental
cost**.  In a gapless stretch of matches the `i == 0 && j == 0` early return uses exactly ONE of the 18
values computed.  Hoisted into a `GapTables` built once per branch alignment.

✔ **MEASURED: 329.69M -> 296.96M Ir per attempt (-9.9 %); libm exp+log 35.81M -> 5.87M (-84 %).**
✔ **BIT-IDENTICAL**: 6 configs (K=1/uniform, K=4/likelihood, base, Throughput, the bench mix,
`--sample-indel`), `-o` AND full `--trace --thinning 1`, zero differing bytes.
⛔ `lrt` stores the ROUND-TRIPPED `ln(exp(logt))`, **not** `logt` — they differ by up to 1 ULP and the
round trip is what the shipped code computes.  Substituting `logt` would have silently re-baselined every
indel likelihood (the lossy-round-trip class that has bitten this repo three times).

## 7. Next

1. ✔ DONE — `propagate_toward_root_fixed<20>` confirmed as one branch-column, `n_models = 1`.
2. ★ **The LARGEST single lever is the PER-UNIT peel gap (2.72x, ~23 % of an attempt)** — a straight
   kernel optimisation of `prune_column_probspace_into` with NO cache-invalidation semantics to reason
   about.  Bigger than both of 2026-12-11's shipped wins combined.
3. **Cache the peel.**  It need NOT start as Phase-3 dirty-bit CLVs: `log_sub_history` runs 7.9x per
   attempt and ~97 % of attempts are REJECTED (after which `*history` is never assigned, so the history is
   byte-identical), so memoizing the full-peel result on an unchanged history is a BIT-IDENTICAL first cut
   at the same win.
3. Re-run the K/attach RF-per-second A/B (`scripts/aws/balibase/reattach-cost-benefit.sh`), killed to free
   the box for this measurement.  ⚠ Its first arm read `lag1RF = 0` — at 1 % topology acceptance the
   post-burn-in samples are identical and the metric may be degenerate; re-derive from the saved `.trees`.
