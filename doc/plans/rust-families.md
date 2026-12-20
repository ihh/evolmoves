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
- **F-5 — collection operators** (pooled data-informed moves for GTR/MixDom), or refuse by name if
  the first cut does not need them.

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

### ⛔ Scope: `--sample-indel` only, and `--gtr` is a SEPARATE increment, because the reference says so

✔ MEASURED: `runCoupledMultiFamilyMCMC` REFUSES a global **Gibbs** operator by name — *"its
single-family conditional is not the pooled conditional; use an MH operator, or a collectionOperator
for pooled data-informed sharing."* The GTR block-Gibbs arms ARE Gibbs, so the reference does not run
them per-family either: `buildMultiFamilyDefault` installs `gtrPooledFreqCollectionOperator` for
`gtr.frequencies`. ⇒ **`--gtr --families` needs the POOLED collection operator (F-5), not the block
loop**, and the three indel slides — which are genuine MH — are F-4's whole target. Mirror the Gibbs
refusal rather than inventing a pooled conditional.
