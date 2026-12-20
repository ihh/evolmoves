# `--families` (multi-family linkage) — the native port, SIZED

**Status 2026-12-19: SIZED, not started.** The endgame plan carries it as **XL, 0 % ported, ON the
critical path** under D-C. This file sizes it from the reference's PRODUCER
(`ts/multifamily-mcmc.ts runCoupledMultiFamilyMCMC` + `ts/linkage.ts`), not from the flag.

## 1. What it is

`-i` plus each `--families` file is a COLLECTION of families that SHARE the canonical
substitution+indel parameters, each sampling its OWN tree + alignment (`\secref{linkage}`). Shared
("global") parameter moves are accepted over `Σ_f ΔLL`.

## 2. Scope — the reference's OWN first cut, mirrored

✔ MEASURED in `ts/cli/evolmoves.ts runFamiliesMode`, which refuses four things by name:
`--replica` · `--time-tree` · `--auto`/`--target-ess` · `--sample-cmixture`. ⛔ The native port
targets THAT cut. Porting the general case is unbounded scope the reference does not itself have.

## 3. ★★ The architecture is the REPLICA DRIVER's skeleton

✔ MEASURED: `runCoupledMultiFamilyMCMC` is a BLOCK LOOP — `rounds` (default 8),
`blockIters = numIterations / rounds`; per round **(a)** each family `f` gets a FRESH `runMCMC` block
of `blockIters` with the global params FIXED and a POSITIONAL seed
(`seed + (round·N + f + 1)·FAMILY_SEED_STRIDE`), then **(b)** a global sweep of
`globalMovesPerRound` shared-parameter moves, each accepted over `Σ_f ΔLL`.

⇒ that is structurally **`rust/src/bin/evolmoves/replica.rs`**: N block-wise chains, positional
seeds, state carried between blocks, a coupling step between blocks. The port REUSES that skeleton
with `N = families` and the coupling step a shared-parameter MH instead of a swap.

## 4. What the port already has (measured, so the XL is mostly the coupling)

| need | status |
|---|---|
| the block skeleton | ✔ `replica.rs` |
| per-family SAMPLED carry between blocks | ✔ `RungCarry.extra` (the generic slot channel) |
| per-family ADAPTATION carry | ✔ `Snapshot.adapt` (shipped 2026-12-19) |
| the slot vocabulary linkage is expressed IN | ✔ I5/I7 — `LinkageSpec` marks SLOT NAMES `'global'` |
| chain-free scoring for `Σ_f ΔLL` | ✔ `engine_log_sub{,_invariable,_gamma}` + `engine_log_indel` are `pub` ⇒ the parameter-folding first cut needs **NO new engine surface** |

## 5. Increments

- **F-1 — the surface + the MASTER REDUCTION.** CLI ingest of N Stockholm files, the four refusals
  mirrored verbatim, and the anchor gate: **ONE family with no shared slots must be BIT-IDENTICAL to
  a plain `mcmc` run.** ✔ The reference guarantees exactly this and says why — *"N=1, empty extra,
  original seed ⇒ delegate with the ORIGINAL config object (no spread) so the call is a literal
  pass-through to `runMCMC` — the bit-identical guarantee."*
- **F-2 — the UNCOUPLED path** (no global slots): N independent chains. Gate: each family
  byte-identical to its own single-family run.
- **F-3 — the linkage split** (`LinkageSpec` / `splitTermsByLinkage`) over slot names.
- **F-4 — the coupled loop + the `Σ_f ΔLL` global sweep.** Gate: native == TS byte-identical on a
  2-family fixture. ⛔ MIRROR the reference's refusal of a GLOBAL GIBBS operator — *"its single-family
  conditional is not the pooled conditional"* — rather than inventing a pooled one.
- **F-5 — collection operators** (the pooled data-informed moves for GTR/MixDom).  ⛔ The
  *"or refuse by name"* hedge this row carried is WITHDRAWN — see §8: the reference installs
  `gtrPooledFreqCollectionOperator` by DEFAULT, so refusing it would be a D-C capability loss.

## 6. What it buys

✔ MEASURED against the two registers: **23 of the 81 owed W12 unit suites** and **2 of the 30 owed W5
stat suites** cite families/linkage. ⚠ It is the single biggest named unblocker and NOT the majority —
**35 of those 81 cite W6.B capability ports** generally, so the suite is rounded out by several ports.

---

## 7. F-1 SHIPPED, and F-2 collapsed — measured (2026-12-19)

**F-1 shipped** (`03dcc7f9`): the uncoupled cut, byte-identical to the reference on both families of
a 2-family run, with the master reduction (family 0 ≡ a solo run) and its non-vacuity pair gated.

⛔ **F-2 as sized does not exist as CLI work.** The row reads *"the UNCOUPLED path: N independent
chains"* plus the per-family `resumeExtra` the reference threads through `effResumeExtra`.
✔ MEASURED, both halves:

- **N > 2 was already covered** — the uncoupled driver is a loop over `family_seed(f)`, so N=3 worked
  with no change and is **byte-identical to the reference on all three families**, all three distinct.
- **The per-family `resumeExtra` is CLI-UNREACHABLE**: ✔ `runFamiliesMode` never threads `--resume`,
  so `effResumeExtra`'s family branch is reachable only from a LIBRARY caller the native CLI does not
  have. Porting it would be generality with no reachable input — the `slot_names()` shape.

⇒ F-2 is DISCHARGED by an N=3 gate cell. **The remaining `--families` work is the COUPLED half**
(F-3 linkage + F-4 the `Σ_f ΔLL` block loop), which is what the refusal blocks and what the 23 W12
suites citing families/linkage need.

---

## 8. F-3 + F-4 — the COUPLED path, DESIGNED from the producer (2026-12-19)

⛔ F-3 and F-4 land TOGETHER: a linkage split with no coupled loop to consume it would be a
declaration nothing reads.

### ★★ The seam ALREADY EXISTS — the arm is propose/score/accept, already separated

✔ MEASURED in `engine/state.rs`'s indel arm (axes 2|3|4): it is

```rust
let z = sample_normal(rng);
let ([nlam, nmu, nr], op_log_hr) = indel_axis_step(axis, *lambda, *mu, *r, z, sigma_axis);
let new_ll = engine_likelihood(history, …, &new_indel, …);   // then kernel_accept
```

⇒ `indel_axis_step` IS the operator-level propose seam, already extracted and history-independent
(a scalar random walk). The coupled sweep reuses it verbatim rather than re-spelling the slide —
which is what the no-duplication rule requires, and why this increment is tractable at all.

★ And the SCORING needs no new surface: an indel slide does not touch `logSub` (the arm's own comment
says the sub factor cancels in ΔLL), so **`ΔLL_f = Δ engine_log_indel(h_f, λ, μ, r)`** — and
`engine_log_indel` is already `pub`. ⇒ the only lib change is widening three items to `pub`
(`indel_axis_step`, `sample_normal`, `log_indel_rates_prior`), which is behaviour-neutral BY
CONSTRUCTION: no code moves, only visibility.

### The loop, ported exactly

`gRng = MersenneTwister(seed ^ 0x9e3779b9)` — a SEPARATE stream from every family's.
`rounds = 8`, `blockIters = numIterations / rounds`, `globalMovesPerRound = |globalMovers|`.

Per round: **(a)** each family `f` runs a FRESH `run_mcmc_native` of `blockIters` with the CURRENT
global params baked in and their SAMPLING DISABLED (the block samples tree+alignment only), at the
positional seed `seed + (round·N + f + 1)·FAMILY_SEED_STRIDE`; **(b)** `globalMovesPerRound` global
moves, each: a weighted pick `gRng()·Σw`, the op's proposal draws, `Σ_f ΔLL`, then an accept draw —
all from `gRng`, in that order.

### ⛔⛔ CORRECTION (same day): the GTR block ops are **MH**, not Gibbs — I read a NAME, not a kind

⚠ An earlier version of this section said `--gtr --families` is deferred because the GTR block-Gibbs
arms are Gibbs and a per-family conditional would be a silent wrong answer. ✔ MEASURED, that is
FALSE: `ts/substmodels/gtr-blockgibbs.ts` declares BOTH block operators `kind: 'mh'`. They are named
"block-Gibbs" but are Metropolis-Hastings, by this estate's **reverse-E-step firewall** — they
propose from a data-informed conditional and the Hastings ratio recomputes the same statistic at the
PROPOSED point, so *"DB holds for ANY occupancy statistic; its quality only affects mixing, never the
stationary law."* ⇒ a per-family GTR proposal corrected by a `Σ_f ΔLL` accept would be CORRECT, just
worse-mixing. **The lesson: read an operator's declared `kind`, never its name.**

✔ The operators that ARE `kind: 'gibbs'` are the per-column LATENT samplers (site-ω, per-site RASER,
MutSel-sites, branch-site ω, ancestral) and the Yule λ conjugate draw — per-family latent state, which
the linkage makes LOCAL terms. So the global-Gibbs refusal guards a case the canonical shared-param
slots do not produce; mirror it anyway, but do not size anything around it.

### Scope: F-4 is `--sample-indel`; `--gtr` is F-5, for BYTE-IDENTITY not correctness

⇒ **F-5 is REQUIRED, and its row's "or refuse by name" hedge is WITHDRAWN**: ✔
`buildMultiFamilyDefault` installs `gtrPooledFreqCollectionOperator` UNCONDITIONALLY whenever
`gtr.frequencies` is present, so the reference's DEFAULT `--gtr --families` run uses it, and D-C
forbids narrowing a capability the reference ships. ✔ `pooledHolmesRubinStats` sums `N_ij`, `T_i` and
root occupancy across families — *"the corpus statistic is the elementwise sum"* — so the pooled
proposal is informed by ALL the data. The reference runs BOTH channels (`allMovers = globalOps ∪
collectionOps`), so byte-identity needs both.


---

## §9 — F-4 SHIPPED: the coupled path, byte-identical AND acceptance-identical (2026-12-19)

`--families --sample-indel` runs the reference's coupled sampler: 8 rounds of (per-family block,
global sweep), the shared indel rates accepted over `Σ_f ΔLL`.

- **✔ MEASURED on BOTH instruments.** `-o` byte-identical on both families, AND the sweep's own
  acceptance **18/24 on each tier**.  Both are asserted, and the second is the load-bearing one.
- **★ `indel_axis_step` was already the seam**, so the sweep reuses the chain's own proposal rather
  than a re-spelling — which is why the rng matched draw-for-draw on the first run.
- **σ is the INITIAL width, MEASURED not assumed:** ✔ the reference's coupled loop never calls
  `op.adapt` (grep: zero hits in `multifamily-mcmc.ts`), so the global operator's slide width stays
  where it started.  A chain's own σ adapts at iter 99; borrowing that would be a different proposal.
- **Two float details, identified BEFORE coding:** `cur_ll` is the FULL per-family likelihood (the
  reference's `dData` differences full values; `Σ_f Δ logIndel` is the same number in exact arithmetic
  and a different f64 — the Class-E shared-addend fold), and the shared prior is counted ONCE.

### ⛔⛔ THE FINDING: it was byte-identical AND completely broken, and only the acceptance readout saw it

The first working build accepted **0 of 24** shared-parameter moves against the reference's 18 — and
its `-o` output was **BYTE-IDENTICAL on every family**, because the histories do not depend on the
shared rates at this length.

✔ Cause: `log_indel_rates_prior`'s second argument is `kappa_max`, and I passed `0.0`.  Its guard
`kappa < kappa_max` then always fails, both priors return `−∞`, `d_prior` is `(−∞)−(−∞) = NaN`, and
**`log(u) < NaN` is FALSE in IEEE** ⇒ every move silently rejected.  That is the exact class
`kernel_accept` exists to make loud at 94 engine sites, reintroduced in new code that sat outside all
of them.

⇒ three fixes: the real `kappa_max` (with the engine's own `<= 0 ⇒ 1.0` normalisation), the obs table
built by the engine's own rule rather than a `default()` guess, and a **NaN assertion inline** (a
shared-parameter move touches no sequence, so there is no `History`/`CapCfg` to hand `kernel_accept`).

★ **The reusable half is the GATE SHAPE, not the bug.**  A byte-only gate — the obvious choice, and
what F-1 legitimately uses — is GREEN against a completely inert sampler.  The gate therefore asserts
the acceptance counts as the discriminating cell and records the measured 0/24-vs-18/24 beside the
byte cell, so a later reader cannot simplify it back into vacuity.

### What is left: F-5

`--gtr` stays refused, and the refusal now gives the REAL reason rather than "not ported": the
reference installs `gtrPooledFreqCollectionOperator` by default, so a `--gtr --families` run samples
the shared frequencies through a POOLED collection operator whose Holmes-Rubin statistics are summed
over EVERY family.  The per-family move is a different sampler, not an approximation.
⚠ Sizing caveat to settle before building: the native E-step is `pub(crate)` inside the engine, so if
pooling needs real engine surgery rather than a visibility widening this is larger than the plan's
"collection operators" row implies.

## §10 — F-5 sized FROM MEASUREMENT (2026-12-19)

✔ **The mover count is read off the reference, not inferred:** `--gtr` reports `9/16` and
`--gtr --sample-indel` reports `29/40` ⇒ `16/8 = 2` and `40/8 = 5` movers.  With the three indel axes
already measured at 3, `--gtr` contributes exactly **2**.

⛔ **My first inference was wrong and the code settled it.**  `gtr-blockgibbs.ts` registers BOTH
operators, so I expected 3.  ✔ The sweep FILTERS them: `globalMovers = allMovers.filter(m => m.weight
> 0)`, and `ExchBlockOperator` is constructed with `opts.exchWeight ?? 0` — protein exchangeabilities
are weakly identified, so the documented default samples the well-identified frequencies only.
⇒ 2 = `freqBlockGibbs` (single) + `gtrPooledFreq` (collection).  F-4 already applies the same filter,
which is why its 24 matched.

### ★ The sizing caveat RESOLVES FAVOURABLY, with one real addition

All five block-Gibbs pieces are ALREADY `pub` (`pick_block`, `uniformization_alpha`,
`propose_freq_sub_simplex`, `freq_sub_simplex_log_q`, `holmes_rubin_estep`) ⇒ **no engine surgery and
no visibility widening** for the pooled half.  The header is explicit that pooling is the only new
maths: the E-step statistics are ADDITIVE over independent data, so the corpus conditional is the
elementwise sum, and the Dirichlet draw + logHR are reused verbatim from the DB-validated single
operator.

⬜ **What F-5 DOES need: a standalone `freq_block_gibbs_step` seam.**  The reference's second mover is
the ORDINARY single-family `freqBlockGibbs`, proposing from `families[0].history` ALONE, and the Rust
counterpart exists only INLINE in the `run_move` arm (op 15).  Extracting it is the same move
`indel_axis_step` already made for F-4 — the "operator-level propose seam" five W5 rows cite as their
blocker — and it owes a byte-neutrality gate.  ⇒ F-5 is **M-L**, not S.

### ⛔ Two details that will decide byte-identity

1. **The FORK.**  A single operator draws from `gRng` DIRECTLY; a collection operator draws from
   `forkRng(gRng)` — one parent draw, then the child stream.  The engine already single-sources that
   idiom (`MersenneTwister::fork()`).
2. **The REVERSE-E-STEP FIREWALL.**  Forward statistics come from the current π; the reverse are
   RECOMPUTED at the proposed π.  That is what makes the pooled move DB-exact for ANY occupancy
   statistic — its quality affects mixing only, never the stationary law — and it is why pooling is
   legitimate at all rather than an approximation.

## §11 — F-5 SHIPPED, and the measurement standard it forced (2026-12-20)

`--families --gtr` runs the reference's coupled sampler with BOTH of its GTR movers.  ✔ MEASURED at
**n=400**, byte-identical on both families AND on the sweep's acceptance, for all three configs:
`--gtr` **11/16**, `--sample-indel` **24/24**, together **29/40**.  The stderr line matches verbatim,
tie convention included.

### ⛔⛔ THE STANDARD: a byte gate on a coupled sampler is only as strong as its CHAIN LENGTH

✔ At **n=40** the combined config was **BYTE-IDENTICAL to the reference with the mover ORDER WRONG** —
the per-family blocks are too short for a divergence in the shared parameters to reach the written
histories.  The same build **DIFFERS at n=120 and n=400**.  I reported F-5 as working on that false
pass.  ⇒ every coupled cell runs at n=400, with the reason written INTO the test so lowering it reads
as the silent removal of a hole rather than a speed-up.

⚠ And it is a DIFFERENT property from the non-vacuity floor the seam A/B uses: distinct `logL` says
the chain moved, NOT that the quantity under test influenced the output.  Both are needed.

### ★ The bug, and what identified it

The reference's mover order is its TERM order, and that is **GTR BEFORE INDEL** (`run-analysis.ts`
pushes `gtrBlockGibbs` at :650 and `indelRates` at :685); collection operators come after every single
one.  The weighted pick INDEXES that list.

What found it was the SHAPE of the evidence, not reading code: each owner ALONE was byte-identical at
n=400, and only the COMBINATION diverged.  With one owner there is only one ordering, so order cannot
matter — which eliminates the fork accounting, the prior and the seam in one step, since `--gtr` alone
exercises all three.

### ⚠ Two corrections to my own reasoning, recorded because both cost a cycle

1. **The acceptance count is a strong FALSIFIER and a weak CONFIRMER.**  It caught a sweep that
   accepted nothing (0/24 vs 18/24) and a run that silently took the UNCOUPLED path — neither visible
   to the bytes.  But 30/40 against 29/40 read as near-agreement across genuinely different chains.
2. **The Class-E prior fix was right and was NOT the cause.**  The reference differences
   `globalLogPrior` WHOLE, so an indel move in a `--gtr` run carries the unchanged GTR prior through
   the fold; matching that shape is not optional because one number failed to move.

### ⛔ Three bugs were caught by instruments added for OTHER reasons

The NaN assertion written for F-4 caught an unrelated F-5 defect (a `--gtr`-only run picking up indel
movers whose prior `h` is 0 ⇒ `ln(0)` = −∞ both sides ⇒ NaN).  The acceptance readout, ported purely
for faithfulness, caught both the dead sweep and the wrong dispatch.  ⇒ port the reference's own
diagnostics EARLY; they are not cosmetic.

### What is left

Only the **C-mixture** coupled path, plus **a rate mixture on a coupled `--gtr` run**.  Neither is
effort: the C-mixture's shared state is a per-class PROFILE SET, so the pooled conditional is a
different object from the GTR frequency one; and pooling under a mixture needs the mixture's own
LINKAGE settled, since `pooledHolmesRubinStats` sums every family's E-step under ONE `sub` while the
mixture values are per-family state here.  Both are refused BY NAME with those reasons.
