# Implementation plan — site-class substitution mixtures

Status: **proposed** (2026-06-06).  Scopes adding *immutable site-class
substitution mixtures* across all three tiers (TypeScript reference, Rust,
WebGPU/WGSL), implemented in **O(C·A²)** per branch/column (one A-state pass
per class) rather than the **O((C·A)²)** of a dense pass over the augmented
alphabet, threaded to callers with a zero-overhead shim for the existing
single-class (C=1) case.

LaTeX dependency: the spec amendment noting that class weights must be
specified (§"Blockwise matrix exponential for immutable site classes") is
proposed separately and gated on author approval; this plan's notation follows
it.

## 1. Model

Each alignment column independently belongs to one of `C` latent classes.
Class `c` has a prior weight `w_c` (Σ w_c = 1) and its own `A×A` substitution
rate matrix `Q_c` with equilibrium `π_c`, over the **same** observable alphabet
`A`.  Classes are *immutable*: a site never changes class along the tree.  The
column likelihood is the finite mixture

```
P(column) = Σ_c w_c · Felsenstein(column | Q_c, π_c)
```

**Why the weights are a separate parameter.**  Stacking the blocks gives the
reducible generator `Q = diag(Q_1,…,Q_C)`.  Its blocks never interconvert, so
its stationary distribution is not unique — it is the whole simplex of mixtures
`Σ_c w_c π_c`.  The rates fix the *within-class* equilibria `π_c` but **not** the
*between-class* weights `w_c`; those must be supplied explicitly.  The augmented
root prior is `eqm_(c,i) = w_c · π_c[i]`.

## 2. Current state (what already exists — and what doesn't)

**The TS reference already computes this mixture *correctly* — but at
O((C·A)²).**  `BlockyRateMatrix` (`ts/submat.ts:179`) holds `C` `DenseRateMatrix`
blocks + weights, exposes the augmented `CA` alphabet, folds `w_c·π_c` into a
flat `CA` equilibrium (`getEqmProbs`), and assembles a block-diagonal `CA×CA`
sparse `exp(Qt)`.  Felsenstein consumes that densely:

- `ts/felsenstein.ts:64` `rateMatrix.exp(length)` → `CA×CA`, then logs every
  entry (off-block = `log 0 = −∞`).
- `ts/felsenstein.ts:146-160` inner loop is `O((CA)²)` per node per column (it
  iterates all `CA` source × `CA` target states; off-block terms are `−∞` and
  waste work).
- `ts/felsenstein.ts:210-211` root combine = `logSumExp` over `CA` of
  `log(w_c π_c[i]) + L[(c,i)]` — **already the correct weighted mixture**, just
  grouped over the flat vector.
- Leaf init (`:133-137`) maps an observed residue `r` to `{(c,r): all c}` via the
  inverted observed→augmented map — correct C-fold expansion.

So the augmented-alphabet path is correct; the immutable-class semantics are
also already right in the **proposal pair-HMMs** (`ts/tkf.ts:202-204` reads
`pi`/`exp_Qt` over `CA`; block-diagonal `exp_Qt` keeps matches in-class; inserts
emit `(c,r)` with weight `w_c π_c[r]`).  The target substitution likelihood is
Felsenstein over the augmented alphabet (`ts/mcmc.ts:1248-1264`,
`makeTKFLogLikelihood`) — the per-iteration **hot path** and the prime
optimization target.

**Not implemented anywhere:** the *efficient* O(C·A²) block-exploiting path
(`getConnectedComponents()` is computed at `felsenstein.ts:78` and never used —
the natural hook), and **any** mixture support in Rust (`rust/src/submat.rs`,
`felsenstein.rs` are dense single-block) or WebGPU (`felsenstein_*.wgsl`,
dispatchers are dense, alphabet size monolithic).

## 3. Design

### 3.1 Tier-agnostic abstraction: a "mixture view"

A substitution model is a list of blocks `[{ weight: w_c, eqm: π_c (A), exp(t): A×A }]`.
`C=1` is the degenerate case.  Add a cheap *view* over the existing types
instead of a new class hierarchy:

- **TS** (`ts/submat.ts`): add to `RateMatrix`
  ```ts
  // C blocks; each an A×A model with its own weight + equilibrium.
  getBlocks(): { weight: Real; eqm: Real[]; size: SymIndex }[];
  expBlocks(t: Real): math.Matrix[];   // C matrices, each A×A — never assembles CA×CA
  ```
  - `DenseRateMatrix`: returns one block `{weight:1, eqm:this.eqm}`, `expBlocks = [this.exp(t)]`.  (The **C=1 shim**: existing callers untouched.)
  - `BlockyRateMatrix`: returns its `C` blocks with their stored weights + per-block `π_c`; `expBlocks` exponentiates each `A×A` block (it already does this internally at `:254`) and returns them *without* the `CA×CA` assembly.
  - Keep `exp()`/`getEqmProbs()`/`getConnectedComponents()` for back-compat (and the augmented-alphabet pair-HMM path), but Felsenstein stops using them.

### 3.2 Efficient Felsenstein (the core change)

Replace the single `CA`-state pruning with `C` independent `A`-state prunings +
a weighted root combine:

```
for each class c:
    L_c = A-state Felsenstein(column, Q_c via expBlocks(t)[c], leaf r → state r)
ColumnLogProb = logSumExp_c [ log(w_c) + logSumExp_i (log π_c[i] + L_c[root][i]) ]
```

Per branch/column: `C × O(A²)` = **O(C·A²)**.  Identical result to the dense
augmented path (group-by-class of the same sum) → exact f64 regression target.

Precompute (`precomputeFelsensteinParams`) holds `C` per-class log-exp maps and
the per-class `(log w_c, log π_c)` instead of one `CA×CA` map + flat `logPi`.

### 3.3 The proposal pair-HMMs

Leave the augmented-alphabet path (`tkf.ts`) **as-is** for correctness — it is a
*proposal* distribution, MH-corrected against the (now efficient) Felsenstein
target, and block-diagonal `exp_Qt` already enforces immutable classes.
Efficiency here is secondary (the SMIDE forward is dominated by the indel DP,
not the `O(CA)` emission precompute).  *Optional* later optimization: a per-class
emission-odds precompute; out of scope for the first cut.  **No correctness work
needed on the HMM side.**

## 4. Per-tier work

### TypeScript (reference — do first)
1. `ts/submat.ts`: add `getBlocks()` + `expBlocks()` to `RateMatrix`, implement
   in `DenseRateMatrix` (1 block) and `BlockyRateMatrix` (C blocks, no CA×CA).
2. `ts/felsenstein.ts`: refactor `precomputeFelsensteinParams` +
   `computeFelsensteinMatrix` + `ColumnLogProb` to the per-class loop (§3.2).
   `logRootProfile`/`logHistoryRootPSWM` signatures unchanged.
3. `ts/wasm/felsenstein-wasm.ts`: mirror the per-class batch (it shadows the TS
   pruning); keep bit-equivalence with the TS fallback.
4. Callers: none should change — `getBlocks()` makes `DenseRateMatrix` a 1-class
   mixture. Verify `simulator.ts` (root/branch sampling already iterates `eqm`
   by index → works through the flat augmented eqm; add a per-class sampler only
   if we want class-labelled simulation, see §6).

### Rust
5. `rust/src/submat.rs`: add `BlockyRateMatrix` (Vec of dense blocks + weights)
   and a `blocks()` method on the `RateMatrix` trait (`DenseRateMatrix` → 1
   block). Per-block `exp` via the existing nalgebra path.
6. `rust/src/felsenstein.rs`: per-class pruning + weighted root combine
   (mirror §3.2); `FelsensteinParams` gains per-class exps + `(log w_c, log π_c)`.

### WebGPU / WGSL
7. `webgpu/kernels/wgsl/felsenstein_upward.wgsl`: add a class axis. Either (a) a
   `class_id` push-style uniform and dispatch `C` times, or (b) a `C` loop /
   extra batch dimension in the likelihood tensor `(N_nodes × M_cols × C × A)`.
   The per-branch matmul uses `Q_c` (`A×A`) → O(C·A²).
8. `felsenstein_root_pswm.wgsl`: weighted combine `Σ_c w_c Σ_i π_c[i] L[...,c,i]`.
9. `ts/webgpu/dispatchers/felsenstein.ts` + `rust/src/wgpu/felsenstein.rs`:
   upload `C` per-branch `A×A` sub-matrices (not one `CA×CA`) + per-class
   `(w_c, π_c)`; thread `C` as an override/uniform. C=1 path bit-identical to
   today.

## 5. Threading & ergonomics

- **Weights already plumbed at construction:** `blockyRateMatrixFromJSON`
  (`ts/submat.ts:331`) reads block weights from `prot1-4.json`-style files; the
  CLI and `TKF92Params.sub` carry a `RateMatrix`. No new parameter threading
  through the MCMC kernels — the mixture is entirely inside the `RateMatrix`.
- **C=1 shim:** `getBlocks()` on `DenseRateMatrix` returns a single weight-1
  block, so every existing call site (single-class) runs the new per-class loop
  with `C=1` at identical cost/numerics. No call-site edits.
- **Adapter for "I have C dense matrices + weights":** `new BlockyRateMatrix(blocks, weights)`
  already is that adapter; document it as the entry point.

## 6. Out of scope (note, don't build now)
- Explicit per-column class *sampling* as an MCMC move (the model marginalizes
  class analytically; a Gibbs class-label move is a separate feature).
- Class-labelled forward simulation (simulator currently draws from the flat
  augmented eqm — correct as a marginal; a per-class sampler is a small add-on).
- Per-class proposal-HMM emission optimization (§3.3).
- *Mutable* site classes (covarion-style) — that needs off-block rates and is a
  different model.

## 7. Test / parity plan (mirrors #173's 3-tier discipline)
- **Equivalence pin (per tier):** efficient per-class Felsenstein column
  log-prob == the dense augmented-alphabet result for a C=4 fixture (prot1-4),
  f64 bit-tight in TS/Rust, atol ~1e-3 (f32) in WGSL.
- **C=1 regression:** new path == current `DenseRateMatrix` path bit-for-bit on
  the LG fixture (guards the shim).
- **Cross-tier:** TS vs Rust (cargo) vs WGSL (test:gpu) column log-probs agree
  on the prot1-4 fixture, as in `STAT_TESTS.md`'s linear-space parity section.
- **Likelihood smoke:** `makeTKFLogLikelihood` on a small history with a C=2
  model is finite and equals the dense augmented evaluation.

## 8. Efficiency
For prot1-4 (C=4, A=20): augmented dense per-branch transition = (80)² = 6400
mults; per-class = 4·(20²) = 1600 → **4× (= C×)**.  The exp also drops from one
`CA×CA` Padé to `C` `A×A` Padé (already block-wise in `BlockyRateMatrix.exp`,
but the plan stops assembling/reading the `CA×CA`). Felsenstein dominates MCMC
target cost, so this is the headline win.

## 9. Phasing
1. LaTeX note (await approval) → 2. TS abstraction + Felsenstein + WASM + tests
(equivalence + C=1 regression) → 3. Rust port + parity → 4. WGSL kernels +
dispatchers + parity → 5. cross-tier prot1-4 parity + `STAT_TESTS.md` entry.
Each phase committed + validated independently, like the #170–#175 sweep.
