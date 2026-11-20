# The symmetrised-basis peel is REFUTED; Padé-on-Q is the uniformly accurate formulation (2026-11-19)

**Status: my own proposed fix for #190 is wrong, twice over, and the measurement that killed it also
found the replacement.** Written before any code was converted. Task #190's approved scope ("all CPU
peels, both tiers") was premised on a derivation of mine that does not survive contact with a tree.

## What was proposed

Tasks #187 (tiny branch length `t`) and #189 (tiny equilibrium frequency `π`) are one pathology —
fixed absolute round-off against a vanishing signal — so I proposed one reformulation to close both,
per Ian's standing instruction to prefer a uniformly accurate formulation over a threshold branch
([[no-invisible-clamps-reformulate-instead]]):

* **(a)** peel in the symmetrised basis. With `L̃[i] = √π_i · L[i]`, Felsenstein becomes
  `L̃_node[i] = Σ_j P_sym[i][j] · L̃_child[j]`, so `1/√π` leaves the recursion entirely.
* **(b)** form `P_sym` identity-explicitly: `exp(S·t) = I + U·diag(expm1(λ_k t))·Uᵀ`, so no O(t)
  entry is obtained by cancelling O(1) terms.

## Refutation 1 — (a) is algebraically wrong for every node with ≥2 children

The recursion I wrote is the **single-message** form. Felsenstein multiplies one message *per child*.
With `P_sym[i][j] = √π_i P[i][j] / √π_j`, one child message is

```
Σ_j P[i][j] L_c[j]  =  (1/√π_i) · (P_sym L̃_c)[i]
```

so a node with `k` children gives

```
L̃_node[i]  =  π_i^((1-k)/2) · Π_c (P_sym L̃_c)[i]
```

Correct at `k = 1`; wrong for every `k ≥ 2`. **Measured** (F81, 4 states, π = (.1,.2,.3,.4), t = 0.3,
k leaves each observing state 0; likelihood ratio to an exact reference):

| children | truth | my recursion | ratio | with `π^((1-k)/2)` |
|---|---|---|---|---|
| k = 1 | 1.000000000000e-01 | 1.000000000000e-01 | 1.000000 | ratio 1.000000000000 |
| k = 2 | 5.939304724846e-02 | 1.893095141566e-02 | **0.318740** | ratio 1.000000000000 |
| k = 3 | 4.509092967586e-02 | 4.512575084885e-03 | **0.100077** | ratio 1.000000000000 |

Factors of 3× and 10× in the likelihood — not a rounding question. The compensator restores exactness
to 12 digits, but `π^((1-k)/2)` is a **negative power of π**: a division by the small quantity at
*every internal node*, strictly worse than the status quo, where the division happens once per branch
matrix.

**There is a general reason no per-state rescaling can work.** A rescaling `f(i)` commutes with a
k-fold product only if `f(i) = f(i)^k` for all `i`, i.e. only `f ≡ 1`. The obstruction is live in the
code at `engine/topology/carried_clv.rs:850,977` and `ts/carried-clv.ts:225,270`, which combine
**three** messages and would need `π^-1`.

## Refutation 2 — (a) would not have helped route π anyway

The whole premise was that `1/√π_i` in the de-symmetrisation `P_ij = (1/√π_i) P_sym_ij √π_j`
*amplifies* the error. It does amplify the absolute error, but **not the relative error, which is
what the peel consumes.** Measured on a 20-state CAT/F81 generator at `t = 0.1`, worst relative error
against an 80-digit reference:

| `π_min` | eigensolve | expm1 form | **Padé-on-Q** |
|---|---|---|---|
| 8.3e-04 | 6.615e-13 | 6.939e-14 | **7.473e-16** |
| 1.3e-09 | 7.214e-10 | 1.605e-10 | **1.028e-15** |
| 9.4e-22 | 3.845e-04 | 8.510e-05 | **6.036e-16** |
| 8.9e-42 | 3.593e+06 | 9.073e+05 | **6.922e-16** |
| 3.6e-62 | 5.595e+16 | 1.756e+16 | **9.801e-16** |

and, directly comparing the two bases at `π_min = 2.7e-62`: `P_sym` relative error **1.657e+17**,
`P` relative error **1.657e+17** — *identical*. De-symmetrisation contributes **nothing**; the damage
is already in `P_sym`, and peeling in that basis merely feeds the peel an already-wrong matrix.

**Mechanism — a degenerate eigenspace, not the `1/√π` factor.** For the F81/Poisson generator that
`--sample-cat` builds (uniform exchangeabilities) the symmetrised `S` has only **2 distinct
eigenvalues of 20**: a 19-fold degenerate `−1` plus `0`. `symmetric_eigen` returns an *arbitrary*
orthonormal basis of that 19-dimensional eigenspace, whose rows at the small-π state are O(1), so the
true tiny `P_sym` entry is reconstructed by cancellation of O(1) summands. ★ **`expm1` cannot help
here**, because the cancellation is *within the degenerate block*, not against the identity — which
is why (b) improves route π by less than one order of magnitude while leaving it 1.8e+16 wrong.

## What survives, and what replaces it

**(b) survives intact, and is excellent.** Route-t relative error, well-conditioned π:

| t | eigensolve | **expm1 form** | Padé-on-Q |
|---|---|---|---|
| 1e-01 | 9.848e-15 | **1.539e-15** | 3.733e-16 |
| 1e-05 | 8.322e-11 | **1.480e-15** | 3.335e-16 |
| 1e-09 | 8.711e-07 | **1.589e-15** | 1.303e-16 |
| 1e-13 | 8.161e-03 | **1.376e-15** | 2.147e-16 |
| 1e-17 | 8.121e+01 | **1.370e-15** | 5.051e-17 |

Flat at ~1.4e-15 across sixteen decades, versus an eigensolve that is 0.8% wrong at `t = 1e-13` and
**8100% wrong** at `1e-17`. It retires #187 entirely and touches **zero CLV consumers**, because
`exp_at`'s contract (return `exp(Q·t)` in the probability basis) is unchanged.

**★ Padé-on-Q is the formulation that satisfies the standing instruction.** It is ~1e-15 relatively
accurate at **every** `π_min` *and* every `t` — one expression, no threshold, no branch, no magic
constant, uniformly accurate through both degenerate limits. That is the "small-epsilon
approximation" the instruction asks for, and it is the *only* candidate measured here that is
accurate in both routes at once. Cost, as a first indication only: 112 vs 95 µs/call for a 20×20
(1.18×) — but that comparison is **unfair to the eigensolve in the real code**, where the
decomposition is CACHED per `(Q, π)` and amortised over many branch lengths while Padé must redo the
work per `t`. The in-situ cost is unmeasured and is the open question.

Independent corroboration already in the tree: `rust/src/fsa/` is an **eighth** CLV family that
never touches `ReversibleExp` — its transition matrices come from `fsa/derivatives.rs:197
expm_pade13`, i.e. Padé on Q directly. Padé-on-Q is therefore already a trusted production route
here, not a novelty.

## Consequences for #190, stated plainly

* **`PI_COND_FLOOR` should NOT be retired as the task instructed.** On this evidence its Padé arm is
  *doing the right computation*; removing it reintroduces the measured `logL = +4817`. The honest
  criticism of it is not that it is wrong but that it is a **threshold**, and that it covers **1 of
  the 7 independent de-symmetrisations** in the tree.
* **There is a LIVE, unguarded #189 instance.** `grep` for the arithmetic (`sqrt(pi[b]/pi[ai])`,
  `dInvHalf`, `/ sq[i]`) finds seven de-symmetrisation sites; `PI_COND_FLOOR` appears in exactly one
  file. The Holmes-Rubin E-step has **two** unguarded copies (`rust/src/kernels/holmes_rubin.rs:104`,
  `:441`) plus `ts/submat.ts:ensureEig`, reached by the CAT-GTR / cmixture / mixdom E-step paths.
  This is the same silent-wrong-answer class as #189, still shipping.
* **`logPi` cannot be redefined in place.** It is a shared field with non-peel readers: the
  root-length sequence prior (`ts/mcmc.ts:1489`, a genuine `ln π` over observed residues, which would
  silently *halve*), `invariable_column_logl`, and the pair-HMM match-emission table
  (`ts/tkf.ts:1120`). This alone makes (a) not a peel-local change.

## Stage 2 outcome — the de-symmetrisations ARE single-sourced now (same day)

`rust/src/numerics/desym.rs` + `ts/desym.ts` are the one place the `√π` basis change is written in
each tier, and `PI_COND_FLOOR` + its predicate live there, so the guard reaches every
transition-matrix site BY CONSTRUCTION instead of one of seven.

**Two corrections to the membership of the "7" above.** (a) `felsenstein_paired.rs` is **not** an
independent de-symmetrisation — it calls `ReversibleExp::new` (`:222`), so it inherits the guard and
always did. (b) **`ts/cluster/dynfield-hr.ts` was MISSED**: `gtrTransitionProb` (`:98`) builds
`P[i][j] = (Dhalf[j]/Dhalf[i])·s`, a genuine unguarded instance, plus four sibling occupancy
de-symmetrisations. The count is still 7, with a different membership.

**Converted** (byte-identical in the well-conditioned arm, now guarded in the ill-conditioned one):
`matexp.rs exp_at` (+ its symmetrisation, moved too, so that file now contains no `√π` arithmetic at
all), `holmes_rubin.rs` ×2, `holmes-rubin.ts` ×2, `submat.ts ensureEig` (which now returns early on
`piIllConditioned`, falling through to `math.expm` — a Padé — exactly as the Rust sibling does).

**Left alone, declared:** `dynfield-hr.ts` (TS-only, cap>2 dynfield is omitted from the port by
directive and refused by the native CLI); and the **eigenbasis-derived HR statistics** `Ot[k]` and
`N_ij` in both tiers — ⛔ a guard cannot fix those, because at tiny `π` the EIGENVECTORS are the
problem (the degenerate-eigenspace mechanism above) and `U` reaches them directly, so substituting
Padé for one factor would leave the others degenerate.

**★ A severity correction to this document's own framing.** The unguarded Holmes-Rubin sites are
*not* the #189 silent-wrong-answer class, although the arithmetic is identical. Their output feeds
`uniformization_alpha` → a block-Gibbs PROPOSAL, and `state.rs` rejects a non-finite `op_log_hr`;
`HrResult.log_l` is not the target likelihood. The reverse-E-step MH firewall makes any
deterministic occupancy statistic DB-correct, so this was a **mixing** hazard, not a wrong-answer
hazard. The genuinely #189-shaped unguarded sites were `submat.ts ensureEig` (feeds the peel; only
reachable when wasm is unavailable) and `dynfield-hr.ts`.

**Evidence.** Byte-neutral 18/18 on a pre-vs-post native A/B (`-o` **and** `--trace --thinning 1`,
8–76 distinct logL per chain) across base TKF92, +Γ4, +I, +I+Γ4, `--gtr`, `--gtr --gamma 4`, LG
protein, `--sample-cat`, `--sample-cmixture`, `--sample-tkfdp`, `--mixdom`, `--sample-mixdom`,
`--sample-raser`, codon `--sample-gy-omega`, `--time-tree --dates`, `--electric-monk`,
`--sample-indel`, codon `--sample-mutsel`. Cross-tier: the `engine-logsub-parity` GTR/Holmes-Rubin
families re-run at **every `maxHRΔ`/`maxGtrΔ`/`maxFreqΔ`/`maxBLΔ` = 0.00e+0**, 0 selection and 0
accept mismatches, and the 25 `native-cli-cmixture-*` native-vs-TS-CLI trace comparisons pass.
**Non-vacuity:** an F81 protein model with one component at the measured `3.3e-61` makes `--gtr`
(whose `termOperator` block-Gibbs fires 3/3) diverge pre-vs-post in **49 of 60 trace rows**, while
the SAME generator with the LG equilibrium (`π_min = 0.012`) is byte-identical — so the discriminator
is the `π` conditioning, the newly-guarded site is CLI-reachable, and the guard fires.

**Drift guards** (both verified to FAIL when the inline copy is reintroduced):
`desym.rs mod desym_source_guards` and `ts/__tests__/desym-single-source.test.ts`. They scan for the
ARITHMETIC — **any division by a `√π`** — because an earlier attempt to exempt the safe forward
direction structurally does not work: `sq[i] * q / sq[j]` and `q * sq[i] / sq[j]` are the same
operation and only the second has the two lookups adjacent. The forward/reverse distinction is
SEMANTIC, so every division is flagged and each exemption is a written entry in an `ALLOWED` table,
with a census test that pins the population and fails on a STALE exemption.

## Method note

The consumer enumeration that produced the refutation did so because it was told to **verify the
derivation, not implement it**, and because the de-symmetrisation sites were found by grepping the
**arithmetic** (`sqrt(pi[b]/pi[ai])`) rather than any name — none of the two unguarded Holmes-Rubin
copies contains the word `CLV`, `peel`, or `felsenstein`, so no name-based search would have returned
them. Every number above I re-measured myself against mpmath at 80 digits before recording it,
because the result overturns a plan that had already been approved.

## Stage 1 outcome — the `expm1` route-`t` fix SHIPPED, and what it does *not* buy (same day)

`rust/src/numerics/matexp.rs ReversibleExp::exp_at` now forms the symmetrised transition matrix
**identity-explicitly**,

```text
exp(S·t) = I + U · diag(expm1(λ_k t)) · Uᵀ        (was: U · diag(exp(λ_k t)) · Uᵀ)
```

— exact because `U` is orthonormal, so `U Uᵀ` *is* the identity and `exp(x) = 1 + expm1(x)`. Two
lines: `.dexp()` → `.dexp_m1()` (the `DetMath` seam already had `dexp_m1 = libm::expm1`; bare
`f64::exp_m1` is clippy-banned here), plus `psym_rm[i·n+i] += 1.0` after the matmul, where it is
written **once** and so covers the detgemm and the nalgebra arm alike.

### ★ The headline claim is confirmed, and its magnitude was overstated

Route `t` is closed in the sense that matters: **the relative error stops growing as `1/t`.** It
does *not* become `1.4e-15` everywhere — that figure came from a 4-state F81 toy. Worst relative
error vs 80-digit mpmath `expm`, over the entries that are reachable in one step (`Q_ij ≠ 0`):

| generator | `t`=1e-9 | `t`=1e-13 | `t`=1e-17 | **expm1 form (flat in `t`)** |
|---|---|---|---|---|
| GTR DNA (A=4) | 9.5e-07 | 9.8e-03 | 8.3e+01 | **3.3e-15** |
| LG08 protein (A=20, real) | 2.2e-03 | 2.1e+01 | 2.1e+05 | **1.3e-12** |
| CAT-Poisson lg-c10 class 0 (A=20) | 5.8e-05 | 5.7e-01 | 5.5e+03 | **1.0e-13** |
| ECM codon (A=61, real) | 1.3e+17 | 1.4e+29 | 1.3e+41 | **2.1e-12** |

**The floor is the generator's own DYNAMIC RANGE, `≈ ε·‖S‖/|Q_ij|`** — predicted 1.0e-11 for LG08
(whose smallest off-diagonal is 4.5e-05), measured 1.3e-12. Not a universal constant.

### ⛔ What it does NOT fix: structural zeros

`exp(Q·t)` off-diagonals where **`Q_ij` is exactly 0** are O(t²)/O(t³) and sit *below* this form's
O(ε‖S‖t) noise floor, so no ADDITIVE reconstruction can resolve them. That is not a corner case:
**3134 of ECM codon's 3660 off-diagonals are exact zeros** (codon pairs needing ≥2 nucleotide
substitutions). Measured on the shipped engine, counting entries `≤ 0` (i.e. the work
`log_exp_at`'s `max(v,0)` clamp still has to do):

| generator | t=1e-2 | t=1e-4 | t=1e-9 | t=1e-17 | of which `Q_ij ≠ 0` |
|---|---|---|---|---|---|
| LG08 (dense) | 0 | 0 | 0 | **0** | 0 |
| lg-c10 class 0 (dense) | 0 | 0 | 0 | **0** | 0 |
| ECM codon (sparse) | 0 | 28 | 795 | 1556 | **0 at every t** |

So: **the `max(v, 0)` clamp must stay.** On a DENSE generator at well-conditioned π it now has zero
work at every `t` down to 1e-17 (it had 126 entries to clamp on LG08 at 1e-17 before), but on a
SPARSE codon generator it is still load-bearing — and it is independently still needed at tiny `π`,
which this change does not touch. Padé-on-Q has **0 negative entries at every `t` on every fixture**,
because squaring composes multiplicatively; that is additional evidence for the Measure phase's
recommendation to route the large-alphabet reversible path through Padé.

### The re-baseline, measured

Not byte-neutral by design. Both artifacts were rebuilt in the same change (`cargo build --release
--features cli` **and** `npm run build:wasm`, which builds `pkg/` and `pkg-web/`), so the TS tier —
which reaches this code over wasm — moved **with** the engine:

* **`matexp.rs diag_133_expat_fingerprint` re-pinned from the WASM side, not from its own failure
  message.** The native bitsum (`2231312022653300164`) was confirmed *equal* to
  `dense_reversible_exp_wasm(lg-c10 class 0).log_exp_at(0.5)` recomputed under the new wasm. Had I
  re-pinned from the native failure, a native-only rebuild would have been indistinguishable from
  success — the exact trap this repo has hit three times.
* **4 golden cells**, `regen --reason` (so the prior answer is in the append-only `history[]`) then
  `mint` (so `oracle` returns to `ts-cli`, i.e. genuinely re-certified against TS, not rubber-stamped):

| cell | native == TS (`-o` **and** `--trace`) | `out.sto` vs frozen | trace logL rows changed | max \|Δ logL\| | **structural/accept rows changed** |
|---|---|---|---|---|---|
| base-dna | yes | **unchanged** | 71/100 | 2.842e-14 | **0** |
| gtr | yes | **unchanged** | 92/100 | 3.553e-14 | **0** |
| gamma4 | yes | **unchanged** | 84/100 | 3.553e-14 | **0** |
| gy94-codon | yes | **unchanged** | 19/20 | 8.527e-14 | **0** |

* **Both logHR goldens** regenerated: `moveType` changed on **0** records, `accepted` on **0**,
  `branchLengths` on **0**; only `logHR_bits`, on 9/30 and 11/40 records, worst \|Δ\| **3.553e-15**
  and **7.105e-15**. Exactly the P0.1 standard (ULP-only, no accept/moveType flip).

### New gates

`matexp.rs` gains two tests. `exp_at_is_relatively_accurate_at_tiny_t` asserts against a
**derivation-free** reference — for `t = 1e-13`, `exp(Q·t)_ij = Q_ij·t` to ~1e-13 relative, which is
elementary calculus, not a second implementation of the thing under test — plus zero negative
entries and rows summing to 1; and it carries its own **non-vacuity leg**, reconstructing the pre-fix
form from the *same* eigendecomposition and requiring it to be O(1)-wrong and to produce negatives.
`the_identity_explicit_form_is_the_same_matrix_at_ordinary_branch_lengths` pins that the rewrite
changed the CONDITIONING and not the VALUE (the two forms agree to <1e-10 relative at t ∈
{0.05, 0.3, 1, 5}).

⚠ The non-vacuity helper routes its de-symmetrisation through the shared `numerics::desym` function
rather than hand-writing it — **because `desym_source_guards` fired on the first draft of this test**,
which is the stage-2 guard working as designed, and because it makes the test's claim exact: the
reference differs from production in exactly one respect, `dexp` vs `dexp_m1` + the identity.

Also hardened: `golden_mcmc.rs`'s digest-perturbation self-test built its "different" digest by
forcing the last hex nibble to `'0'` — a no-op for the 1-in-16 digests that already end in `'0'`, and
the re-baselined base-dna digest (`…9f1ff0`) is one. Its `assert_ne!` caught it; the perturbation now
flips unconditionally.

### ⛔ Deliberately NOT changed in this stage

The **Holmes-Rubin** transition matrix (`desym_exp_ratio_rowmajor`) has the same
`Σ_k U U e^{λt}` shape and would take the same identity-explicit treatment. It is left alone on
purpose: it feeds a block-Gibbs PROPOSAL (MH-firewalled, so its accuracy is a mixing question, not a
correctness one — see the stage-2 severity correction above), and changing it would re-baseline every
E-step on top of the peel re-baseline, making attribution impossible if a gate moved. One
re-baseline per change.

## Stage 3 outcome — Padé-on-Q MEASURED in situ and REJECTED as the blanket formulation (same day)

Ian's decision was "measure Padé's cost, then decide" rather than adopt on the accuracy argument
alone. This records the measurement, because it is the justification for keeping the threshold and it
would otherwise live only in a workflow transcript.

### The verdict

**Do not adopt unconditional Padé-on-Q.** Keep the single-sourced `PI_COND_FLOOR` threshold as the
shipping formulation. Padé's accuracy claim is fully confirmed — ~1e-15 relative at every `π_min`
*and* every `t`, one expression, no branch — but the cost is not affordable as a blanket change.

### End-to-end chain cost (criterion `engine_chain`, ExecMode::Audit)

| cell | A | threshold build | Padé-everywhere | ratio |
|---|---|---|---|---|
| dna4_len20_n100 | 4 | 40.25 ms | 51.57 ms | 1.28× |
| dna8_len30_n100 | 4 | 125.06 ms | 153.30 ms | 1.23× |
| protein6_len20_n100 | 20 | 234.29 ms | 735.59 ms | 3.14× |
| protein8_len24_n100 | 20 | 416.80 ms | 1186.4 ms | 2.85× |
| codon61_len20_n100 | 61 | 1931.0 ms | 11880 ms | **6.15×** |

★ **The primary number is a SAME-BINARY controlled A/B**, not a cross-build ratio: LG protein-8 with
one equilibrium component placed just above vs just below `PI_COND_FLOOR = 1e-14`, so the model is
identical to 1e-14 and only `pi_ill_conditioned` flips — **395.92 ms → 1039.0 ms = 2.62× at A=20**,
with no codegen term. Two self-checks: under Padé-everywhere those two cells become indistinguishable
(1139.6 vs 1137.1 ms, 0.2%) as they must once the route is forced identical; and the same cell on the
same route across the two *builds* differs by 9%, which bounds every cross-build ratio above at ~±10%.

Per-call: A=4 9.2× / A=20 16.8× / A=61 18.1× / **A=400 21.6×** in Audit; **40.3× (A=20) and 87.3×
(A=61) in THROUGHPUT, the native CLI's DEFAULT mode**, where only the eigensolve arm gets BLAS. At
n=400 a single transition matrix goes 32 ms → 691 ms, so `--sample-tkfdp` would become unusable.
Adopting it blanket would hand back more than all of Phase-2 INC-O2's gains (2.18× reattach / 1.76×
mixed chain) at A=20, and ~3× more than all of them at A=61.

### ★ PLAN CORRECTION — amortisation is not the deciding parameter

My brief framed this as a workload-accounting question: `ReversibleExp` caches the eigendecomposition
per `(Q, π)` and amortises it over many branch lengths, while Padé redoes work per `t`, so the
"unfair" microbenchmark had to be replaced by a per-workload one. **That framing was wrong.**
Break-even is `K* = eigensolve_once / (padé_per_t − eig_per_t)` = the distinct-`t` count below which
Padé would win: **0.25 (A=4), 0.23 (A=20), 0.16 (A=61), 0.047 (A=400) — all < 1.** So Padé loses even
at ZERO amortisation, because **one `symmetric_eigen` is 4.5-6.5× cheaper than one Padé evaluation**
(21.8 vs 100.3 µs at A=20). Amortisation only widens the gap from 4.6× to 9-22×. The "112 vs 95 µs,
1.18×" first indication in this file was comparing Padé against eigensolve+`exp_at`, i.e. the
UN-amortised cost; the amortised per-`t` cost is 5.97 µs at A=20, 16.8× cheaper. No better
bookkeeping could have flipped this.

Measured amortisation, for the record (`exp_at` calls per eigensolve actually performed): ~3 000-23 000
for fixed/folded generators at every alphabet size, but only **26 for `--sample-cat`**, where every
profile resample mints a new `(Q, π)` and the 8-entry LRU thrashes. The n=400 TKF-DP pair peel is the
structurally low case — `felsenstein_paired.rs:222` calls `ReversibleExp::new` DIRECTLY, uncached.

### ★ PLAN CORRECTION — the branch-length distribution is irrelevant

The brief anticipated that Padé's cost would depend on `‖Q·t‖` through the squaring count, so a
chain with long branches would be the bad case. Measured with the exact `expm_pade13` doubling rule at
every `exp_at` call the real chains actually made: **96.7-100% of all calls are `s = 0`** (dna8 base
100%, prot18 base 96.8%, codon6 99.7%, `--sample-cat` ~100%). Weighted mean squaring count < 0.05, so
the distributional term contributes <1%. Going from `t=0.3` to `t=30` adds only 1.25×/1.54×/1.68×
(A=4/20/61). **The regime that dominates is ALPHABET SIZE**, through two channels that multiply: the
per-call ratio rises 9.2× → 21.6× with `n`, and `exp_at`'s share of chain time rises with `n` too.
⚠ **CORRECTED 2026-11-19 (same day):** the share figures back-solved in this section (~3-4% at A=4,
~10% at A=20, ~33% at A=61) are **3-10× TOO HIGH**. Directly measured two independent ways in the
#192 investigation: **0.34% / 3.2% / 17.6%** (Audit) and **0.28% / 2.6% / 9.6%** (the production
FAST default). The back-solve divided an end-to-end delta by a per-call delta, which attributes to
`exp_at` every second-order effect of swapping the routine (cache pressure, inlining, allocation).
**Prefer a direct measurement over a back-solve for any share-of-runtime figure.** The Padé verdict
is unaffected — a SMALLER share makes Padé's end-to-end cost ratios smaller but its per-call
penalty and the break-even argument are untouched, and the recommendation was already 'do not
adopt'. See `doc/findings/exp-at-result-memo-declined-2026-11-19.md`.

### ★ What the measurement found instead: a live A=61 accuracy defect (task #191)

Arbiter mpmath `expm` at dps=60 on the REAL dumped production generators. `rel_all == rel_big` on
every row (`rel_big` restricted to entries ≥ 1e-6 × max|P|), so the error reaches entries a peel
leans on — unlike the small-`t` route, whose damage is confined to negligible off-diagonals.

| model | A | `π_min` | t | PRODUCTION Rust rel err | Padé rel err |
|---|---|---|---|---|---|
| lg20 (built-in LG) | 20 | 1.21e-2 | 0.3 | 6.26e-13 | 9.76e-16 |
| **ecm61 (production codon)** | 61 | 4.8e-3 | 0.3 | **9.93e-07** | 1.94e-15 |
| **ecm61** | 61 | 4.8e-3 | 1.0 | **1.20e-08** | 2.11e-15 |
| cat20 @ live `π_min` 3.84e-6 | 20 | 3.84e-6 | 0.3 | 3.62e-12 | 9.02e-16 |

That A=61 figure is **1774× worse than a LAPACK replication of the same algebra** (5.60e-10) and ~100×
above the LAPACK-calibrated backward-stability bound (1.09e-08) — so it is not inherent to the
formulation; nalgebra's `symmetric_eigen` is simply less accurate than LAPACK at n=61. At ORDINARY π
and ORDINARY `t`. Every codon run is affected today. Tracked as **#191**, with **#192** (an `exp_at`
result memo keyed on `(Q bits, t bits)`; measured 7.7-9.7× `t`-reuse in fixed-generator chains) as the
lever that could make a targeted large-`n` Padé route nearly free while also speeding the incumbent.

⛔ **Why no existing gate could see it:** every cross-tier gate is DIFFERENTIAL and TS reaches this
code over wasm, so both tiers take the same inaccurate eigensolve and agree byte-for-byte. A golden
fixture cannot catch it either — a golden freezes whatever the engine said. It needs an ABSOLUTE
reference, which is the same blindness class as #189 and the `+I` zero-generator finding.

### Incidental

One independent confirmation worth recording: the `cat20_degen` row (`π_min` = 3.3e-61, the #189
repro) reads **1.02e-15** for "production Rust" — because that `π_min` trips `pi_ill_conditioned` and
the shipped code ALREADY takes the Padé arm. That is a matrix-level confirmation, from outside the
test suite, that the stage-2 guard works on the original #189 reproduction.

And: the committed `p2-pre` criterion baseline quoted in the bench header and in CLAUDE.md
(dna4 54 ms / protein8 840 ms) is **stale by ~2×** — measured 40.25 / 416.80 ms on this tree.

## ★ CORRECTION to the #191 severity (same day, by independent re-measurement)

Ian asked a clarifying question about the A=61 finding, which prompted me to reproduce it myself
rather than relay it. **The headline number is confirmed; my characterisation of its impact was
wrong, and the task's severity drops accordingly.**

Independently measured — Q built from `ecm-rest.json` exactly as production does (`subrate`
off-diagonals, negative diagonal, #163 unit-rate rescale; reversibility residual 1.7e-18), truth from
mpmath at `dps=60`, and the "production" row taken from the **real wasm kernel**
(`dense_reversible_exp_wasm(...).exp_at(t)`), i.e. the same code the native binary and TS both use:

| t | production rel_all | rel_**reachable** | rel_big | worst ABS err | error in one peel step `P·v` |
|---|---|---|---|---|---|
| 0.3 | **9.926e-07** (✓ confirms 9.93e-07) | **1.638e-10** | 9.926e-07 | 1.198e-11 (1.3e-11 of scale) | **1.79e-15** |
| 1.0 | — | — | — | 4.704e-12 (5.6e-12 of scale) | 3.62e-15 |
| | Padé for comparison: | | 1.609e-15 | 2.220e-16 | **2.46e-16** |

★ **The 1e-6 relative error sits on entries that are themselves ~1e-5 of the matrix scale.** At both
`t` the worst absolute error is on a `Q_ij == 0` (≥2-nucleotide-step) codon pair whose TRUE value is
1.2e-05 / 3.9e-04. Absolute error is therefore ~1e-11, and once summed into a CLV the net effect is
**~1.8e-15 — roughly 7× worse than Padé, not nine orders of magnitude.**

⛔ **Where my reasoning failed, because it is a reusable trap.** The claim I repeated was "`rel_all ==
rel_big` on every row, so the error always reaches entries a peel leans on." It does not follow:
`rel_big`'s threshold is `1e-6 × max|P| ≈ 9.5e-07`, so an entry at 1.2e-05 passes the "big" filter
while contributing almost nothing to a peel sum. **A relative-error metric with a
relative-to-the-maximum threshold is not a proxy for impact on a weighted sum** — the thing a peel
consumes is `Σ_j P_ij L_j`, so the right instrument is the ABSOLUTE error, or better, the error in
`P·v`. That is the same relative-vs-absolute distinction this very document establishes for the π
route, applied in the other direction, and I missed it on first reading.

**Revised framing for #191.** Not "codon answers are 1e-6 wrong". Rather: *the codon transition matrix
carries ~1e-11 absolute error where Padé gives ~1e-16, which reaches a peel step as ~2-7× the ULP
floor.* Still worth fixing on a project that holds a `0.00e+0` cross-tier standard and routinely
chases 1e-14 canaries — accumulated over many nodes and columns, a ~1e-15 per-step error can plausibly
reach the 1e-13..1e-12 scale in a logL, which is exactly the magnitude of canaries chased here. But it
is NOT a correctness emergency, it flips no accept, and it does not justify 6.15× on its own. The
realistic sequencing is #192 (the result memo) first, which both speeds the incumbent and would make
a targeted large-`n` Padé route cheap enough to adopt without a visible cost.

Two other corrections from the same re-measurement, both narrowing earlier claims:
* **ECM's spectrum is NOT degenerate** — 61 distinct eigenvalues of 61 (vs the F81/CAT case's 2 of
  20). So the degenerate-eigenspace mechanism established above for the π route does **not** apply
  here; this is plain implementation quality at n=61, a genuinely separate problem.
* **The LAPACK yardstick holds** (my `rel_big` 4.156e-10 vs the reported 5.60e-10, same order) — but
  note its error is also concentrated on unreachable pairs: `rel_reachable` is only 1.236e-12. And
  ⛔ **LAPACK is not an available fix regardless**: it cannot run in wasm, and the Audit tier's whole
  premise is native⇔wasm bit-identity (the reason `detgemm`/#133 exists), so a LAPACK eigensolve
  natively with nalgebra on wasm would reintroduce precisely the divergence that work removed. Any
  fix must be pure Rust so both tiers compute it identically; Padé qualifies, LAPACK does not.
