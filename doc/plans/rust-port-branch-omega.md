# Rust-port §A0 — branch-ω (PAML two-ratio branch model) port plan

## STATUS: SHIPPED (2026-09-30, commit 35e6d2f6) — bit-identical, all gates 0.00e+0.
Implemented exactly as planned below. `SubFactor::BranchOmega` + `branch_omega_log_sub_h` (Route-A masked
peel via `FelsensteinParams` `#[derive(Clone)]` + `ProbspaceBranchMatrices::from_params(&merged)`) +
`BranchOmegaResident` (fg_set wire-passed) + C `ClassOmegaSlide` arms (codes 67+c) + the Gamma prior.
Gates §A0-BranchOmega-A (value == TS computeLogSubBranchwise; M0 + degenerate reductions) + -B (chain vs
runMCMC, codon-4/6/8) — 0 sel/accept mismatch, maxHRΔ=maxOmegaΔ=maxBLΔ=0.00e+0, non-vacuous.
**Canary fix:** the reported logHR had a 2.22e-16 residual — the engine computed Δprior as the single-class
`gd(ω'_c)−gd(ω_c)` but the runner reports `sumPrior(proposed)−currentPrior` = a difference of two FULL Σ_c gd
sums (the other class's gd doesn't cancel in FP); `branch_omega_log_prior` computes the full-sum difference ⇒ 0.
**Build lesson:** `cargo build --lib` does NOT compile wasm_api (wasm-target-gated) — a private-import E0603
(`crate::engine::Node`, use the pub `crate::tree::Node`) passed the host build but failed `build:wasm`.
Deferred-by-name: × align/topology (align-proposal emission + topology re-keys fg_set); C>2 branches assigned
to classes ≥2 (TS classOf is {0,1}-only).



Comprehension done 2026-09-30 (TS `ts/substmodels/branch-omega.ts` read in full). The per-BRANCH
generator-dispatch seam — distinct from codon-site-ω's per-COLUMN latent. FIXED-topology + alignment-OK
v1 (κ/branch-class map resolved once). branch-site-ω later reuses this per-branch seam.

## What it is
Each BRANCH is assigned to an ω-class (background 0 / foreground 1); that class's GY94 `Q(ω_c,κ,π)`
supplies the branch's `exp(Q·t)` in the ORDINARY Felsenstein peel. `classOf(b) = fg_set.has(b) ? 1 : 0`
(ALWAYS {0,1} even when C>2 — classes ≥2 exist in the ω vector + get slide ops + enter the PRIOR, but
are NEVER assigned to a branch, so a class-≥2 slide has ΔLL=0). Foreground = `foregroundBranchSet(taxa,
tree, root, mode)`: `stem` = the single edge into the clade MRCA; `clade` = stem + all subtree branches.
Root-DEPENDENT (resolved against the SAME root the peel uses = `canonical_root`).

## Engine approach (Route-A masked params)
- **Wire the fg_set** (avoid porting mrca/Descendants/SubtreeBranches for v1): resolve `fg_set` TS-side
  (branchOmegaPrior already does, against ctx.root == canonical_root == engine root ⇒ identical node ids
  via the cigar id round-trip) and pass it in the wire JSON as a list of `[lo,hi]` BranchKey pairs. It's a
  fixed-topology RUN CONSTANT (like codon_freqs/grid) ⇒ faithful. Topology-move support (re-keying fg_set)
  is the named later increment; porting the clade nav is deferred with it.
- **`SubFactor::BranchOmega(&BranchOmegaResident)`** — new enum variant; `log_sub(h, table)` =
  `branch_masked_felsenstein_params` + Σ_col `column_log_prob_probspace`.
- **`branch_masked_felsenstein_params(grid_q, h, root, table, fg_set)`** (port of TS `branchMaskedPrefels`):
  build `per_class[c] = build_felsenstein_params(h, root, grid_q[c], pi, table).0` for the classes actually
  used (0 and 1; build all C is also fine/faithful); `merged = per_class[0].clone()`; for each child `c`
  with `parent(c)`, if `fg_set.contains(make_branch_key(parent,c))` set
  `merged.log_branch_matrix_per_child[c] = per_class[1].log_branch_matrix_per_child[c].clone()`; then
  `let branch = ProbspaceBranchMatrices::from_params(&merged)` (derives the masked probspace matrices
  automatically) and peel with `(&merged, &branch)`. Class-independent fields (log_pi/block_size/postorder/
  children_of/obs tables) all come from class 0 — EXACT since every GY94 Q is single-component reversible
  w.r.t. the SAME π (the reversibility debug_assert passes for each class).
- **`BranchOmegaResident`**: `grid_omegas: Vec<f64>` (=classParams, the C ω's, MUTATED by the slides),
  `kappa`, `codon_freqs`, `normalize`, `fg_set: FxHashSet<BranchKey>`, `omega_shape`, `omega_rate`,
  `sigma: Vec<f64>` (per class, adapted like GY94), `w_omega: f64` (per-class selection weight, same for all).
- **Slide arms** (C of them, codes 67..67+C? or ONE code with an internal class index — but the runner
  reports each ClassOmegaSlideOperator as a SEPARATE term-op in operators[] order 0..C-1). Each is a
  `kind:'mh'` multiplicative log-space RW on ω_c: `xNew = x·exp(exp(logSigma)·stdNormal)`, opLogHR =
  ln(xNew)−ln(x); rebuild the grid Q's + peel for new_ll; Δprior = Gamma(shape,rate) on ω_c (the OTHER ω's
  cancel). σ adapts in burn-in only (iter-99 for N>99, like GY94). Mirror `ScalarLogSlideOperator`/GY94.
  Selection-order: operators[] = [omegaSlide0, omegaSlide1, …] AFTER core moves (like every term).
  Use ONE arm parametrised by class index (the term_axes push loop `for c in 0..C { push((code_c, w)) }`),
  OR reuse a single code + carry the class in the axis — match the existing GY94/mutsel pattern (distinct
  codes per op). Pick codes 67.. (next free after site-ω 65/66).
- **Prior**: `Σ_c logGammaDensity(ω_c; shape, rate)` (port TS `logGammaDensity`/`GammaPrior` — check if a
  Rust `log_gamma_density` exists [holmes_rubin/gamma.rs likely has lgamma]; the Gamma density =
  `shape·ln(rate) − lgamma(shape) + (shape−1)·ln(x) − rate·x`). Fold into the slide Δprior + a
  `branch_omega_log_prior` for cur_prior init (like site-ω, though for a slide only Δ(one ω's Gamma) matters).
- **Guards (`::new`)**: subst owner ⇒ mutually exclusive with gtr/gy94/raser/mutsel/site_omega (extend the
  n_sub_owners assert to 6). FIXED-topology ⇒ refuse topology weights (Mode-1 pruneGraft/reattach/nni/nnia
  + Mode-2 dated-topo) BUT ALLOW alignBranch/alignNode/alignSubtree (κ is branch-keyed, not column-keyed —
  UNLIKE site-ω which refuses align too). ⚠ but align × branch-ω needs the align PROPOSAL to score under the
  per-branch generator — the align-proposal-emission issue ([[align-proposal-base-vs-current-sub]]). For a
  bounded v1, gate treeScale+branchSlide+ω-slides (fixed-alignment) and DEFER × align BY NAME (like RASER/
  MutSel), even though TS allows it — name the deferral loudly. sub.mix must be trivial.
- **Wire**: `branch_omega_json` = {grid_omegas, kappa, codon_freqs, normalize, fg_set:[[lo,hi]…],
  omega_shape, omega_rate, sigma:[…], w_omega}. Trailing wasm arg (empty ⇒ None ⇒ byte-identical); thread
  through engine_move_chain + engine_handle_new + the TS call sites (append one more `''`).

## Gate (§A0-BranchOmega)
treeScale + branchSlide + ω-slides (C=2, fg = a taxon subset) vs runMCMC {branchOmegaPrior} on codon-4/6/8:
0 sel/accept mismatch, maxHRΔ=0, final ω vector + branch lengths bit-identical, non-vacuous (ω-slides fire,
ω moves off start; the fg vs bg branches genuinely differ ⇒ a degenerate ω_bg=ω_fg reduces to M0/GY94 —
add that reduction bit-check). Value-gate: `engine_branch_omega_logsub` == TS `computeLogSubBranchwise` for
a hand ω vector + fg_set (M0 anchor C=1; degenerate 2-class == M0; genuine 2-class differs).

## Deferred-by-name
× align/topology (align-proposal emission + topology re-keys fg_set — the clade-nav port); C>2 with
classes ≥2 assigned to branches (TS classOf is {0,1}-only, so this is a TS-side limitation, not ours);
moving-topology κ re-derivation (v1 fixed-topology, matching TS v1).
