# C-mixture native-CLI canary — the `mix.weights` SEED was the raw file weight, not `getClassWeight` (2026-10-30)

## Status: RESOLVED for the briefed canary (exactly `0.00e+0`). One SECOND, independent residual found, named, and left OPEN.

A DEFAULT `--sample-cmixture` run diverged between the native binary and the TypeScript CLI at iteration 12:
native `-114.72678649126301` vs TS `-114.72678649126303` (Δ −1.42e-14 = 1 ULP). Both tiers exited 0, each was
deterministic against itself, and **the output history was byte-identical** — which is why every existing gate
was blind to it.

```
# reproduce (pre-fix); 4-taxon protein, ts/__tests__/__data__/lg-c10.json, seed 42
evolmoves --reproducible mcmc -i in.sto -m lg-c10.json --sample-cmixture \
          --iterations 40 --seed 42 --trace nat.trace --thinning 1 -o nat.sto
npx tsx ts/cli/evolmoves.ts mcmc  (same flags)  --trace ts.trace -o ts.sto
# -o:     byte-identical
# --trace --thinning 1:  11 of 40 rows differ, first at iteration 12
```

## Root cause — one f64, two producers, applied a different number of times

`mix.weights[c]` is a run constant that enters the chain at exactly one place, and the two tiers seeded it
from different formulas:

| tier | source | value |
|---|---|---|
| native | `rust/src/bin/evolmoves/model.rs load_cmixture_model_file` → `weights.push(comp.weight)` | the **raw** `weight` field of the model file |
| TS | `ts/substmodels/cmixture.ts mixtureParamsFromRateMatrix` → `weights.push(blocky.getClassWeight(c))` | `Σ_i eqmProbs[c·A+i]` = `Σ_i (w_c·π^(c)_i)` — the block's **recomputed** equilibrium mass |

`BlockyRateMatrix`'s constructor stores `eqmProbs[c·A+i] = weights[c]·blockEqm[i]` (`ts/submat.ts`), and
`getClassWeight(c)` reads that mass straight back out. The two agree **only when a class's `rootprob` sums to
exactly 1.0 in f64**. `lg-c10.json`'s classes sum to 0.9999999999999997 … 1.0000000000000007, so 8 of its 10
classes differ. Measured ULP distance (TS seed − raw weight), class 0..9:

```
[0, 1, 2, 3, 1, 0, 2, 1, 2, 1]        # classes 0 and 5 agree by coincidence
class 1:  TS 0.08743724548633158  (18edd08d4962b63f)
          raw 0.0874372454863316   (19edd08d4962b63f)   # adjacent doubles
```

### The association is load-bearing, and it uniquely pins the fix

Candidate accumulations of "the block's equilibrium mass" compared hex-for-hex against the value the **live
TS seeder** produces (`blockyRateMatrixFromJSON` → `mixtureParamsFromRateMatrix`), all 10 classes:

| candidate | matches TS |
|---|---|
| raw `w_c` *(the native's pre-fix behaviour)* | 2 / 10 |
| `w_c · Σ_i π_i` (sum-then-multiply) | 4 / 10 |
| **`Σ_i (w_c·π_i)` — mult-first, ascending left-fold from `0.0`** | **10 / 10** |

(The isolation phase additionally scored descending-fold / pairwise / Kahan / exact `fsum` at 4–6 of 10; those
are not re-measured here. The three rows above are.)

`comp.weight * pi.iter().sum::<f64>()` and `pi.iter().map(|p| comp.weight * p).sum::<f64>()` differ by one pair
of parentheses, and only the second reaches 0 — and the isolation phase measured the sum-then-multiply variant
END-TO-END: it zeroes this canary and still leaves three configurations divergent, one of them WORSE than
pre-fix. "Reduces the residual" is not a fix. Pinned by the cargo test
`class_weight_is_mult_first_and_differs_from_the_two_near_misses`.

### Propagation

```
mix.weights[c] → class_w = Σ_i w·π_i  (cmixture_estep)  → logW_c = ln class_w   (5/10 classes, 1 ULP, EVERY column)
               → terms_c = logW_c + logZ_c              → logZmix              (6/39 columns)
               → γ_c = exp(terms_c − logZmix)           → classMass[c]          (5/10, ≤4 ULP)
               → α_fwd = α_w + n_c  → sampleDirichlet   → wNew                  (≤5 ULP)
               → the accepted `cur_ll`                  → the iteration-12 trace row
```

The per-class per-column `logZ_c` was bit-identical over all 39×10 (so the profile-mixture peel, the
`sym_eig` eigensolve and the x86-vs-wasm matmul seam are all ruled out), as were `mix.frequencies` (0 of 200
differ from the raw `rootprob`) and `mix.exchangeabilities`. Only the weight differed.

## ★ PLAN CORRECTION — the fix is NOT in the loader (all three independent isolation passes proposed that, and it regresses TKF-DP)

`load_cmixture_model_file` has **two** consumers with **two different TS conventions**, and they must not be
conflated:

- **`--sample-cmixture`** seeds the `mix.weights` SLOT. TS does that via `mixtureParamsFromRateMatrix`, i.e.
  **pre-folded** — `getClassWeight` applied once at seed time, then recomputed by the E-step off the re-folded
  blocky. ⇒ needs `CMixtureLoaded::seed_weights()`.
- **`--sample-tkfdp`** seeds **no slot at all**. TS `columnCRPCap2Prior` reads `params.sub` — the matrix
  exactly as loaded — and the single `getClassWeight` application happens inside the native's
  `tkfdp_class_weight`. ⇒ needs `m.weights` **RAW**.

Editing the loader would make the TKF-DP path compute `Σ_i (Σ_j w·π_j)·π_i`, applying the `Σπ≠1` factor
**twice**. Measured: `--sample-tkfdp -m lg-c10.json` is **exactly 0 (trace and `-o`) both before and after**
the fix, so that was a live parity a loader edit would have broken. The two conventions are now documented at
`CMixtureLoaded`, at both wire-construction sites, and on `tkfdp_class_weight`, and the TKF-DP case is a
regression test in the new gate.

## The fix

1. **`rust/src/engine/submodels/cmixture.rs`** — new `pub fn class_weight(w, pi)`: the single-source
   mult-first ascending fold, with the "apply exactly once per consumer" warning. The **four** hand-written
   copies of that three-line fold now route through it (`cmixture_estep`, `tkfdp_class_weight`,
   `engine_holmes_rubin_estep_gtrmix`, and the new CLI seed), so a fifth cannot drift — this is the second
   time this exact value has been got wrong (`rust-port-cmixture-estep-eigensolve-1ulp-2026-09-30.md` was the
   first, one level downstream).
2. **`rust/src/bin/evolmoves/model.rs`** — `CMixtureLoaded::seed_weights()`, the `mixtureParamsFromRateMatrix`
   port; `weights` stays documented as RAW.
3. **`rust/src/bin/evolmoves/commands/mcmc.rs`** — the `--sample-cmixture` wire takes `m.seed_weights()`;
   the TKF-DP wire keeps `m.weights` with the reason stated inline.

The fix also moves the native's TARGET density by 1–3 ULP (the class weights are part of
`cmixture_log_sub_h`'s root prior), i.e. it moves the native **onto** TS's target rather than being a
proposal-only change — the correct direction under the faithful-port rule.

## Measured before / after

Native `--reproducible` (Audit tier) vs `npx tsx ts/cli/evolmoves.ts mcmc`, same flags, 4-taxon protein,
`lg-c10.json`, comparing **`--trace --thinning 1` as well as `-o`**. `-o` was byte-identical in every row,
before and after.

| configuration | seed | iters | PRE-FIX differing trace lines | POST-FIX |
|---|---|---|---|---|
| **DEFAULT weights (the canary)** | 42 | 40 | **26** (11 rows, first it 12) | **0** |
| DEFAULT weights | 42 | 100 | 26 | **0** |
| DEFAULT weights | 7 | 300 | 34 | **0** |
| DEFAULT weights | 1 / 11 | 100 | 0 | 0 |
| DEFAULT weights (profile ACCEPTS 2/6/1/0) | 42/1/7/11 | 600 | — | **0** (all four) |
| `mixWeightGibbs` only | 42 | 200 | 36 | **0** |
| `mixProfileGibbs` only | 42 | 200 | 242 | **0** |
| `mixExchGibbs` only | 42 | 200 | 52 | **0** |
| reattachMtm × profiles | 42 | 40 | 80 | **0** |
| reattachMtm × both Gibbs | 42 | 40 | 80 | **0** |
| alignBranch × profiles | 42 | 60 | 0 | 0 |
| alignSubtree, mixture frozen | 42 | 60 | 0 | 0 |
| **`--sample-tkfdp`** (regression guard) | 42 | 4 | 0 | **0** |

`maxΔlogL` on the canary is **exactly `0.00e+0`**, and the whole trace file (every column) is byte-identical,
not just the logL column.

### Byte-neutrality of the engine refactor — MEASURED, not argued

The three engine-side edits are textual-identity-preserving folds (same operands, same ascending order, same
accumulation from `0.0`), and were verified against the pre-fix HEAD binary — independently confirmed to
reproduce the canary byte-for-byte (26 differing lines) before being used as the reference — on 17
configurations — **`-o` AND the full `--trace --thinning 1` byte-identical
in all 17**: base, +Γ4, +I, +I+Γ4, GTR, **GTR+Γ4** (the `engine_holmes_rubin_estep_gtrmix` site), CAT,
partition, RASER-per-site, summed-out, sample-indel, MixFrag, Electric Monk, Electric Monk +I, sliceBranch,
BMTR, Yule.

## ⚠ SECOND, INDEPENDENT RESIDUAL — characterised here, now ROOT-CAUSED AND CLOSED

> **★ RESOLVED the same day.** The cause was the float ASSOCIATION of the outside pass in the mixture
> Holmes-Rubin E-step (`rust/src/kernels/holmes_rubin.rs column_eig_contribs` folded `ov[a]` into the
> sibling-product accumulator; TS seeds that product at `1` and multiplies `ov[a]` in last). All five
> configurations below — including the 2.3e-06 amplified one — are now **exactly `0.00e+0`**, and the
> `OPEN CANARY` describe block is deleted in favour of ordinary parity cells. Neither of the two
> "remaining candidates" named below was the cause: the profile-mixture emission tables and the
> triad/`SampleMidpoint` path were independently measured bit-identical.
> **Write-up: `doc/findings/rust-port-cmixture-holmes-rubin-outside-association-2026-10-30.md`.**
> The characterisation that follows is kept as the record of how it was narrowed.

The seed fix does **not** close everything. A second 1-ULP residual exists and is present **identically at the
pre-fix binary**, so the fix neither causes nor worsens it.

**Trigger is exactly `alignSubtree` (or `alignNode`) × `mixProfileGibbs`.** Every component alone is exactly 0:

| config (post-fix, seed 42, 60 it unless noted) | differing rows |
|---|---|
| alignSubtree × `mixProfileGibbs` | **19** (first it 38, max 1.42e-14) |
| alignNode × `mixProfileGibbs` | **1** (first it 60, max 1.42e-14) |
| alignSubtree, mixture FROZEN | 0 (27/60 realign accepts) |
| `mixProfileGibbs` alone, all structural moves zeroed, 200 it | 0 (**5 accepted** profile moves) |
| alignSubtree × `mixWeightGibbs` | 0 (11 realign + 19 weight accepts) |
| alignSubtree × `mixExchGibbs`, 300 it | 0 (**60** realign accepts) |
| alignBranch × `mixProfileGibbs` | 0 |

**It is a carried-`cur_ll` seam, not a chain desync.** The two tiers stay in exact lockstep:
`tree_height` / `total_tree_length` / `alignment_length` / `tree_distance` / `alignment_distance` are
bit-identical on **every** row and `-o` is byte-identical; only the recorded `cur_ll` differs.

**The divergent event is an accepted realign that post-dates a profile accept — but not every such realign.**
A per-draw `--samples` dump (thinning 1) identifies the state changes: the per-class π moved at iteration 16,
the MSA changed at iterations 11, 29, 38 and 57. The divergence begins at **38** and iteration **29 — also
after the profile move — is clean**. So it is a rounding-boundary crossing, consistent with a ULP-scale
association difference in the realign's `new_ll` under a RESAMPLED per-class π (the file's own π apparently
never crosses it: with the mixture frozen the same move set is exactly 0).

**It is MASKED at default move weights**, which is why the gate above is legitimately 0: `branchSlide` and
`reattachMtm` RECOMPUTE `cur_ll` and heal the drift. Replace them with moves that only carry it and it
survives and amplifies through accept flips:

| masking / amplifying companion to alignSubtree × profiles | result |
|---|---|
| + `branchSlide` | **0** (heals) |
| + `reattachMtm` | **0** (heals) |
| + `treeScale` | 40 rows, first it 21, max **6.0e-08** |
| + `alignBranch` | 28 rows, first it 33, max **1.9e-07** |
| seed 1, 200 it, alignSubtree × profiles | 193 rows, first it 8, max **2.3e-06** |

**Ruled out:** the `mix.weights` seed (identical pre/post), the per-class unit-rate normalisation
(`--no-cmixture-normalize` does not remove it), `mixWeightGibbs`, `mixExchGibbs`, realign alone, alignBranch,
and the profile move's own accepted `cur_ll`.

**Remaining candidates** (NOT guessed at further — two false causes have already been retracted in this area):
the profile-mixture proposal/emission seam `block_log_exp_at` (`rust/src/engine/align/kernels.rs`) and the
triad / `SampleMidpoint` path that `alignBranch` does not use. Both are exercised only by
alignNode/alignSubtree, which is exactly the observed trigger set.

Pinned at its currently measured size — rows, first iteration, and an upper bound on |Δ| — by the
`OPEN CANARY` describe block in `ts/__tests__/native-cli-cmixture-class-weight-seed.test.ts`, which also
asserts the lockstep invariant and non-vacuity. If that block fails *downward* (0 rows), the canary has been
closed: delete the block and move the config into the parity sweep above.

## Gates added

- **`ts/__tests__/native-cli-cmixture-class-weight-seed.test.ts`** (6 tests) — native binary
  (`--reproducible`) vs the TS CLI, comparing the **trace** at `--thinning 1` as well as `-o`:
  the canary at DEFAULT move weights, a 200-iteration run with accepted mixture moves, the two block-Gibbs
  movers in isolation, the **TKF-DP raw-convention regression guard**, and the OPEN-CANARY pin. Non-vacuity is
  read off TS's stderr acceptance table, since the native prints nothing on a successful run.
- **`rust/src/engine/submodels/cmixture.rs`** `class_weight_tests` (2 cargo tests) — the mult-first
  association, pinned as *three distinct f64s* (raw / `w·Σπ` / `Σ(w·π)`) on a profile whose f64 sum is
  `1.0000000000000004`, plus the exactly-normalised and empty reductions.

### ⛔ Why the pre-existing gates could not see any of this

`-o` is byte-identical in **every** configuration in both tables. A 1-ULP weight perturbs `ln w` by ~1e-16,
≈0.01 ULP of a logL of magnitude ~76, so it only flips an accept when a sum sits on a rounding boundary.
Every cmixture gate compared `-o` only (`native-cli-default-weights-parity`, `native-cli-cmixture-moves`), and
`native-cli-parity.test.ts`'s N9 case is a TWO-HOP whose *both* sides take the native loader — blind by
construction. **The lesson is the one already in CLAUDE.md, with a second instance: compare `--trace
--thinning 1`, not just `-o`.**
