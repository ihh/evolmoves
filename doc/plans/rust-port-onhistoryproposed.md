All five load-bearing references confirmed against source (buildAlignProposal fold order, applyHistoryProposedHooks registration-order walk, cat-repair drawByWeights/born-seat/logHR grouping, the MixDom reconcile rng placement at engine.rs:10903-10940 with `accept_draw` LAST, and the CAT deferral guard at engine.rs:17266-17272). Plan follows.

---

# Rust-engine port plan: the `onHistoryProposed` reconcile hook + its consumers (Phase-1, every gate EXACTLY 0.00e+0)

> **STATUS (2026-10-12):** INC-1 FULLY SHIPPED — CAT moving-alignment repair for **alignBranch + alignNode
> + alignSubtree** (bespoke arms + `cat_realign_fold` + `cat_column_changing_repair`), commits `979f616e`
> (alignBranch) + `8b067163` (alignNode/alignSubtree, #109 CLOSED), gates §A2-CAT 9/9 + §A2-CAT-NS 6/6 at
> 0.00e+0 (CAT-Poisson + CAT-GTR, non-vacuous). The plan's generic-seam-first was replaced by bespoke arms
> (DRY unification → Phase-2 #32). **#109 root cause was a latent `canonicalizeTree` ledger-reproducibility
> bug** (TS iterated the Tree Set in insertion order, not content; the #12 class), fixed `68f255c7` — NOT
> the multi-branch realign surgery (the engine was correct). See the finding doc.
> **Remaining: INC-2 (indel-ordering generalize), INC-3 (branch-site-ω), INC-4 (standalone ancestral)** —
> see `doc/plans/rust-port-onhistoryproposed-consumers.md` for their precise port plans (all now portable,
> single- AND multi-branch, since the multi-branch coord-key divergence is fixed).

## 0. Thesis

The TS seam has three separable pieces: **(A)** a generic registration-order hook walk (`applyHistoryProposedHooks`, priors.ts:1203-1225) that merges `extraPatch` copy-on-write and sums `logHR`; **(B)** the decoupled-realign scoring (`stripFactorOverrides` + `RepairAccept`, mcmc-runner.ts:2155-2164 / 2124-2126) where the align kernel scores base Felsenstein and the owner re-adds its class-aware likelihood inside the hook; **(C)** the exact fold `logAccept = logHR + priorDelta(on PATCHED extra) + hookLogHR` with `acceptDraw = log(rng())` taken LAST (buildAlignProposal, mcmc-runner.ts:2127-2128).

The engine already contains **one correct, bit-identical precedent** for (A)+(C) inlined into a bespoke move arm — `align_branch_move_mixdom` (engine.rs:10867-10948). It proves the rng placement is exactly: *align-kernel draws → reconcile draws (forward sample consumes rng, THEN rng-free reverse density) → `accept_draw = child.random().dln()` last*. But it **telescopes** the target (`mixdom_new − *cur_ll`, L10936) because MixDom owns both factors; **CAT does NOT telescope** — TS computes `lBaseNew`/`lBaseOld` twice and lets them cancel in float (cat-repair.ts:184,186,195). The port must mirror whichever expression tree the TS consumer uses, verbatim, per the #106 fold-order canary rule.

The right first move is **not** to port CAT. It is to lift the generic seam with a trivial consumer so the mechanism is proven byte-neutral before any numerics ride on it. Then port the smallest *real* consumer. CAT-repair is the smallest with a full prior-cancellation firewall; the indel-ordering/ancestral `withX` consumers are smaller in *draw complexity* but need either the already-inlined MixDom numerics refactored (indel) or a new density + alignment-auxiliary Forward (ancestral), so **CAT-repair is the recommended INC-1** and the `withX` family follows.

---

## 1. Sub-increment ladder

Each increment is gated against the REAL `runMCMC` via `engine_move_chain` / `EngineState::step`, 4/6/8-taxon × DNA/protein, `bandWidth: Infinity` (PIN it), `subtreeExpansionProb` pinned, `burnIn: 0`, N ≥ 120 (so any iter-99 adaptation fires), **NEVER codon** (the gapped-codon alignSubtree/single-branch rewind crash, [[codon-alignment-rewind-bug]]). Assertion bar is `toBe(0)` on maxHRΔ (not `<1e-9`) — any residual is a canary, chase to 0. Each increment is adversarial-review-gated before "done" per [[adversarial-review-gates-increments]].

### INC-0a — the generic seam, NO-OP consumer (byte-neutral proof)
- **Scope.** Introduce the shared call site + a `reconcile_history_proposed(...)` dispatch in the align arms (`align_branch_move` / `align_node_move` / `align_subtree_move`) and the reattach K=1 arm, returning `(extra_patch, log_hr)`. Wire a trivial resident whose hook returns `(empty patch, 0.0)` and draws ZERO rng. The fold is `log_hr_move + 0 + 0`; `accept_draw` moves to AFTER the (no-op) hook call.
- **Integration.** The hook fires at the exact rng slot the MixDom precedent uses (after the kernel's realign/MTM draws, before `accept_draw`). With a no-op consumer the rng stream is untouched.
- **Gate / observable.** The chain with the no-op hook active is **BYTE-IDENTICAL** (per-move move_type/accepted/log_hr hex, final MSA, final branch lengths) to the current hook-absent chain, over the full matrix. This proves the seam fires at the right position and draws nothing.

### INC-0b — wire-test consumer (rng-interleave + fold-position proof)
- **Scope.** A fixed resident hook that draws exactly `k` rng values from the forked `child` and returns a known constant `log_hr = C` with an empty patch.
- **Gate / observable.** Compare against a TS `runMCMC` with a matching stub term (`onHistoryProposed` drawing `k` and returning `C`, `logProb:()=>0` so no priorDelta): 0 selection/accept mismatches, `maxHRΔ = 0`. This isolates the mid-move rng interleave + the `+hookLogHR` fold position from any Hastings algebra.

### INC-1 — CAT moving-alignment born-only repair (PRIMARY first real consumer)
- **Scope.** Port `catColumnChangingRepair` (cat-repair.ts:110-214) and the three CAT-aware align arms (`align_branch_move_cat` / `_node` / `_subtree`) that (i) score the realign DECOUPLED on the base single-Q generator (NOT `cat_log_sub_h`), (ii) fire the repair in the mid-move rng slot, (iii) fold `log_hr_align + prior_delta + hook_log_hr`, (iv) on accept set `cur_ll = lCatNew + indel(H')` and relabel/serialize the z-map + profiles into `CatResident`. Lift the deferral assert (engine.rs:17266-17272) for the alignment weights only (keep CAT topology deferred).
- **New numerics.** `draw_by_weights` (LINEAR subtractive, `u = rng()*Z`, `u -= w[i]`, return first `u <= 0` — inclusive, fallback last; NOT `draw_categorical_log`); the born/persisting/destroyed diff over `column_coords_key`; the born-seat loop with G₀ `sample_dirichlet`; the closed-class `revProfileDraws`; the `(lCatNew − lBaseNew) − (lCatOld − lBaseOld) + (crpOld − crpNew) + (revProfileDraws − fwdProfileDraws)` assembly in that exact grouping; `cat_log_prior(patched) − cat_log_prior(old)` for `prior_delta` (+ any bl/indel prior via `full_prior_from_param`). Expose `final_cat_z` + `final_cat_profiles` wasm read-outs (analogous to `final_psi`).
- **Gate / observable.** Clone the mixdom-B/1 joint-chain gate (engine-logsub-parity.test.ts:13534). Chain = treeScale+branchSlide+alignBranch(+alignNode+alignSubtree) with `catPoissonPrior` + the CAT term-ops (reassignGibbs/profileSlide/alphaZSlice, so K>1 and births actually open/close classes). Assert `toBe(0)` on maxHRΔ, 0 selection/accept mismatches, final MSA byte-identical, final `column.catClass` (coord-key→class) + `cat.profiles` hex-identical, final branch lengths hex-identical. **Reduction anchor FIRST:** single-class / all-same-class fixture ⇒ hook `log_hr` ≡ 0 and chain byte-identical to fixed-alignment CAT. **Non-vacuous asserts:** some seed opens a new class (G₀ draw path fires) AND some seed closes a class (`revProfileDraws` ≠ 0); final K ≠ init K. CAT-Poisson AND CAT-GTR (shared ρ) variants.

### INC-2 — indel-ordering `withIndelOrdering` reconcile, generalized to alignNode/alignSubtree
- **Scope.** Refactor the inlined MixDom single-branch reconcile (engine.rs:10910-10936) into the shared seam, then generalize `reconcileOrdering` (indel-ordering.ts:150-187) to iterate ALL proposed branches (carry iff `old_pairs == new_pairs`, else one `sample_paths` forward + rng-free reverse) — reaching alignNode's 3 branches and alignSubtree's N. This is a telescoping (`withX`) consumer: `logProb:()=>0`, cancellation is the `−baseOwnedLL` likelihood telescope, NOT a priorDelta cancel.
- **Why second.** Proves the shared seam subsumes the existing MixDom fork (the generalization proof, not new numerics) and exercises the multi-branch float-fold order.
- **Gate / observable.** MixDom alignNode/alignSubtree chain vs runMCMC; final ψ (per-branch `(lo,hi,canonical-path)` sorted by branch key, engine.rs:16440) + final MSA + logHR all 0.00e+0. Lift the MixDom alignNode/subtree deferral (engine.rs:17324).

### INC-3 — branch-site-ω moving-alignment repair (finite-mixture sibling, NO G₀ draw)
- **Scope.** Port `branchSiteColumnChangingRepair` (branch-site-omega-repair.ts:102-155): finite 4-class Cat(w) born-seat (`drawByWeights` over the fixed weight vector, NO Dirichlet profile draw), `hookLogHR = (lBsNew − lBaseNew) − (lBsOld − lBaseOld) + (revSeat − fwdSeat)`; `(revSeat − fwdSeat)` cancels the multinomial priorDelta. Restrict to alignBranch/alignNode (branch-site is inherently codon; the CLI already keeps only those for `--branch-site-omega-moving`), using fixtures that do NOT hit the rewind bug.
- **Gate / observable.** Final `branchSite.siteClass` z-map (engine.rs:16396, `final_branch_site_omega`) + final MSA + logHR = 0.00e+0. Validates the same seam with a simpler (no-G₀) born-seat.

### INC-4 — §A7 ancestral `onHistoryProposed` redraw (logHR ≡ 0 telescoping)
- **Scope.** Add `logAncestralSequencesProb` (pinned−free class-summed, ancestral.ts:138-149 — NOT yet ported) + the `historyWithAncestralSeqs` overlay; the `sample_ancestral_sequences` DRAW is already ported (§A7, engine.rs:7102). The term's hook = `logQold (rng-free) → drawAncestralSeqs (rng) → logQnew`, `psiHR = logQold − logQnew`; for the standalone `ancestralSequencesTerm` the logProb is 0 and the slot never feeds the likelihood ⇒ `logHR ≡ 0`.
- **Gate / observable.** The IDENTITY GOLDEN first (tkf92-identity ⇒ logHR ≡ 0 to ~1e-15 is the provable regression) then `final_ancestral` residues (engine.rs:16383) + final MSA under a genuine summed-out model. Flip on via the existing `w_resample_ancestral`/`ancestral_resident` wiring (default OFF ⇒ byte-identical).

---

## 2. Engine integration points

**Where the hook fires (the two seams, mirroring TS):**
- **Align family** — inside each align arm (`align_branch_move` / `align_node_move` / `align_subtree_move`, and the PGA/NNIA variants), at the slot the MixDom precedent occupies (engine.rs:10910-10940): after `align_nodes` fwd/rev + `sample_paths` draws + `log_sampled_paths_prob`, and strictly BEFORE `accept_draw = child.random().dln()`. This is the `buildAlignProposal` analogue.
- **Reattach K=1** — inside `reattach_mtm_move` on the SELECTED candidate (the TS `reattachMTMProposal` fire at mcmc-runner.ts:3600), fold `log_a = log_zf − log_zr + log_attach + hook_log_hr`. The engine must THROW for a `realignDecoupledFactors` term here (matching TS mcmc-runner.ts:3591-3597 — the MTM-weight prior path differs); so column-changing repairs route ONLY through the align arms.

**How the fold composes.** Introduce a shared helper mirroring `applyHistoryProposedHooks`:
```
fn reconcile_history_proposed(owners: &[ReconcileOwner], old: &ChainState, h_prime: &History,
                              child: &mut Mt, region_present: bool, params: &Params)
    -> (ExtraPatch, f64)   // walk owners in FIXED registration order, merge patch copy-on-write, sum logHR
```
Then the align-arm accept becomes (the `buildAlignProposal` analogue, exact order):
```
let (patch, hook_log_hr) = reconcile_history_proposed(...);        // AFTER kernel draws
let prior_delta = sum_prior(h_prime, &patched) - sum_prior(history, &current);  // on PATCHED extra
let log_accept = log_hr_move + prior_delta + hook_log_hr;          // THIS literal order
let accept_draw = child.random().dln();                            // LAST
```
`sum_prior` = `cat_log_prior`/term prior routed through `full_prior_from_param` in CLI flat-sum order (#83). For the `withX` telescoping consumers (indel/ancestral), the owner has `logProb ≡ 0` so `prior_delta` degenerates and the cancellation is the `−baseOwnedLL` likelihood telescope — keep that grouping as in the MixDom arm (`mixdom_new − *cur_ll`, L10936). For born-repair consumers (CAT/branch-site) do NOT telescope — compute both base evaluations and sum in TS order so they cancel in float.

**How the resident owner exposes a reconcile fn.** Each resident (`CatResident`, `MixDomResident`, `AncestralResident`, `BranchSiteResident`) implements a `reconcile(old_state, h_prime, child, region_present, params) -> (ExtraPatch, f64)`. The dispatch in `run_move` builds the owner list in fixed order (same order TS registers the priorTerms). `ExtraPatch` = a small typed enum of slot updates (CatClass map + Profiles list; or Psi map; etc.) merged into a staged copy, adopted into the resident IFF accepted (`if accepted { history = h_prime; cur_ll = ...; cat.z_map = ...; cat.profiles = ... }`).

**Reuse of the precedent.** The MixDom arm IS the template for INC-0/2 numerics (it already draws from the forked `child`, orients ψ via `orient_psi_path` per the canonical root — the Inc-16 phi_ln-transpose landmine — and places `accept_draw` last). The ancestral DRAW (`sample_ancestral_sequences`, engine.rs:7102) is the INC-4 forward-draw primitive.

**Decoupled scoring.** In the engine this is the existing `prop_q`/`scorer_q` base-generator split present on every align move (and the `mix=trivial` decoupled AlignNodes, engine.rs:10903). For CAT the align arm must score the realign on the base single-Q (NOT `cat_log_sub_h`); `strip_factor_overrides` has no literal engine analogue — the arm simply passes base `q/pi` to the realign kernel, exactly as the MixDom decoupled realign already does.

---

## 3. Already-in-engine vs NEW

**ALREADY ported + bit-validated (reuse, no new work):**
- `align_branch_move` / `align_node_move` / `align_subtree_move` kernels (decoupled realign draws).
- `align_branch_move_mixdom` (engine.rs:10867-10948) — the full reconcile-interleaved-mid-move rng + accept-draw-last PRECEDENT (single-branch, telescoped target).
- `column_coords_key` (engine.rs:11833-11860) — lossless/injective born-column identity, byte-matched vs TS + parity export `engine_column_coords_keys` (wasm_api.rs:2328).
- `CatResident` / `cat_log_sub_h` / `build_cat_class_q` / `cat_block_sizes` / `cat_occupied_classes` / `cat_log_prior` / `crp_log_density` (engine.rs:12517-12744) — all fixed-alignment CAT.
- `block_gibbs::sample_dirichlet` / `sample_gamma_dirichlet` (clamped Marsaglia-Tsang) / `log_dirichlet_density` (block_gibbs.rs:22-109) — the G₀ draw + densities.
- `sample_ancestral_sequences` (engine.rs:7102, §A7), `pair_column_log_prob_partial` (TKF-DP marginal, engine.rs:13110), `orient_psi_path` / `sample_paths` / `log_sampled_paths_prob` / `canonical_root` / `directed_topology`.
- `full_prior_from_param` / `engine_prior` (the #83 flat-sum priorDelta).

**NEW (must be ported):**
- The **generic seam**: `reconcile_history_proposed` registration-order walk + the `ExtraPatch` staged-merge + the `log_hr_move + prior_delta + hook_log_hr` fold with `accept_draw` last, lifted out of the MixDom inline (INC-0/2).
- `draw_by_weights` — the LINEAR subtractive sampler (`u = rng()*Z`, `u -= w[i]`, `u <= 0`, fallback last). The engine ONLY has `draw_categorical_log` (log-space, DIFFERENT convention) — do NOT reuse it.
- `cat_column_changing_repair` — born/persisting/destroyed diff over the coord key, born-seat loop, closed-class `revProfileDraws`, the `catrepairhr` grouping, relabel/serialize (INC-1).
- `align_{branch,node,subtree}_move_cat` — decoupled base scoring + fire repair + fold + `cur_ll = lCatNew + indel(H')` on accept + lift the engine.rs:17266 deferral for alignment weights (INC-1).
- `branch_site_column_changing_repair` (INC-3).
- `log_ancestral_sequences_prob` + `history_with_ancestral_seqs` overlay (INC-4).
- wasm read-outs `final_cat_z` / `final_cat_profiles` (INC-1); reuse `final_branch_site_omega` (INC-3), `final_ancestral` (INC-4), `final_psi` (INC-2).

**Matching the refusals (THROW engine-side exactly where TS does, not implement):** dated/Mode-2 + hook (TS mcmc-runner.ts:2928; engine.rs:15788 dated reattach already has no hook term), K>1 + hook (mcmc-runner.ts:2812), BMTR + repair (mcmc-runner.ts:3301/3365), reattachMTM + `realignDecoupledFactors` term (mcmc-runner.ts:3591).

---

## 4. Consolidated landmines + mitigations

1. **RNG stream position (whole-class canary).** Reconcile draws MUST sit between the kernel's realign/MTM draws and the accept draw, on the FORKED `child` rng, walking owners in registration order; the rng-free reverse density is computed BEFORE the forward `sample_paths`/born-seat draw where TS does. `accept_draw` is ALWAYS last. *Mitigation:* copy the MixDom slot verbatim (engine.rs:10903→10921→10940); INC-0b wire-test isolates this before any numerics.

2. **Born-seat draw convention.** `draw_by_weights` is LINEAR subtractive (`u = rng()*Z`; `u -= w[i]`; return first `u <= 0` — INCLUSIVE; fallback last index) — a DIFFERENT convention from `draw_categorical_log` (log-space, logSumExp) and from ancestral's `draw_cat_log`. The OPEN candidate `null` is appended LAST at weight `α_z`; a fresh class draws ONE `sample_dirichlet` (A clamped-Marsaglia gammas) AFTER the open decision; join-existing and all reverse/closed/destroyed densities draw NO rng. *Mitigation:* port `draw_by_weights` as a dedicated fn; assert the categorical is bit-exact (INC-1 reduction) before relying on the draw-dependent per-born rng footprint.

3. **#106-class Hastings fold-order / float association.** Assemble the hook `logHR` as `(lCatNew − lBaseNew) − (lCatOld − lBaseOld) + (crpOld − crpNew) + (revProfileDraws − fwdProfileDraws)` (cat-repair.ts:195-197 grouping) and the runner fold as `logHR + priorDelta + hookLogHR` in THAT order. CAT does NOT symbolically telescope the base (unlike MixDom's `mixdom_new − cur_ll`) — compute `lBaseNew`/`lBaseOld` twice and let them cancel in float, or you get a ~1e-14 canary. `crp_log_density` takes counts SORTED ASCENDING (it does not sort internally); `catSubLogL`/`baseSubLogL` sum `ColumnLogProb` in BuildMSA column order, one prefels per class. *Mitigation:* keep every parenthesization verbatim; drive residual to EXACTLY 0.

4. **Lossless coord-key born/destroyed identity.** Diff on `column_coords_key` (`'K'+count` + sorted `(canonicalId, seqPos)`), injective per history (TS `buildClusterContext` THROWS on collision) — NOT the FNV `columnDataHash` (collides duplicate columns). Born keys iterated ASCENDING as STRINGS (`born.sort()` = JS lexicographic = byte order for ASCII; Rust `String` sort matches — sort the KEY STRINGS, never the numeric fields). *Mitigation:* the coord key is already byte-matched; reuse it; verify Rust String sort on the actual keys in the reduction test.

5. **Hastings sign vs runner priorDelta (the DB firewall).** The hook returns `+(crpOld − crpNew)` and `+(revProfileDraws − fwdProfileDraws)` — OPPOSITE sign to the runner's `priorDelta`, which is taken on the PATCHED extra (mcmc-runner.ts:2124-2126). A flipped sign or the delta on the wrong extra double-counts the Ewens/Dirichlet priors. Born columns seat from the CRP PRIOR predictive (∝ n_c / α_z), NOT the likelihood-informed Neal-Alg-8 conditional — only then does the sequential density telescope to the closed-form Ewens ratio for ANY drawn z′. *Mitigation:* the moving (births-present) gate (not the reduction) catches a sign flip; assert non-vacuous births.

6. **Relabel/serialize order.** Occupied classes renumber to contiguous 0..K′−1 in `occ` insertion order (persisting first-encounter, then newly-opened in open order), which fixes the serialized `cat.profiles` order AND the ascending-class-id summation order of the Dirichlet terms in `cat_log_prior(patched)`. A Rust `BTreeMap` ascending gives a DIFFERENT labeling. *Mitigation:* replicate TS `occ`-Map insertion order exactly (use an insertion-ordered map), else the raw z slot won't bit-match.

7. **Decoupled cur_ll.** A CAT chain's `cur_ll` is the CAT likelihood, so the CAT align arm must recompute BOTH decoupled base endpoints FRESH for `logHR` (cannot reuse the base arm's `cur_ll` reuse). The hook's `baseSubLogL` must use the SAME base-Q, column order, and ObsTable as the realign's base so the two cancel bit-exactly. On accept `cur_ll = lCatNew + indel(H')`.

8. **ψ orientation (INC-2).** `orient_psi_path` must orient anc→desc per the RECONCILE root (canonical for MixDom), not the prune root `sample_paths` used — the Inc-16 phi_ln-transpose bug. *Mitigation:* the MixDom arm already does this (engine.rs:10920-10927); carry it into the generalization.

9. **detm routing.** Every transcendental in the born-seat (`sample_gamma_dirichlet`'s dln/dcos/dpowf/sqrt, `log_dirichlet_density`, `crp_log_density`, `log_gamma`) stays on `crate::detm`/libm ([[rust-detm-libm-seam]]) — already satisfied in `block_gibbs`/`gamma`; do not introduce bare `f64::exp`/`ln`.

---

## 5. DEFER-BY-NAME

- **(a) TKF-DP cap-2 COUPLED born-repair** (`repairBookkeeping` / `reduceToCred` / `apexCredDraw` / `sampleCRPCap2Conditional`, reassign.ts:565-611) — the heaviest: coupled-block (not single-column) generalization with `clusterFactorDecomposition` + the coupling-excess `fCoupExcess` correction + `1/T_coup` hot-rung tempering + the decline→−∞ outcome. The engine deferral (engine.rs:17261) already covers it. Its log-space `sampleCRP*` draw convention ≠ CAT's linear `drawByWeights` — do not cross them.
- **(b) DP-6b annealed variant** (`annealedRepairBookkeeping`, reassign.ts:681-779) — experimental, off by default (nRungs=0 ≡ DP-6a), cap-2-only; the double-count trap (`couplingTerm = logR` for n>0 ELSE `correction` for n=0, NEVER both).
- **(c) `withAncestralSeqs` summed-out-MSA seam** (ancestral-target.ts:207) — the ℓ̃-excess ancestral variant with a NEW residue-marginal density + the Service-A alignment-auxiliary Forward (`tkf92AlignmentAuxTotal` / `logUniformMatchesAuxForAlignment`, not ported); plus the MH independence-sampler `resampleAncestral` variant. Distinct from the INC-4 logHR-0 term. Genuine (non-tkf92-identity) summed-out models + the `'uniform'` Service-A mode defer with it. Mixture/+Γ ancestral DRAW is already deferred-by-name (engine.rs:7098).
- **(d) ALL topology co-sampling under a born-repair** — CAT topology (`tkfdpTopology` NNIA/PGA arm, `--weight-cat-topology`), branch-site/CAT/TKF-DP foreground/z-map/partition re-keying across a tree change, and × Mode-2 dated-topology. reattachMTM THROWS on a repair term (mcmc-runner.ts:3591) ⇒ topology must route through standalone decoupled-realign PGA/NNIA engine variants, not wired here. The cat-topology DB rests on flux balance, not an exact oracle.
- **(e) The refused combinations** (dated+hook, K>1+hook, BMTR+repair) — port only the matching THROW, not an implementation.
- **(f) S-1 pinned-pair realign** (`proposeRealignAnchors` + `relabelPartition`, priors.ts:748-780) + `minimalRealignEnvelope` opt-ins (default OFF) + the logHR-0 `reassignBookkeeping` relabel path for reattachMTM/S-1 (a trivial sub-case — port alongside TKF-DP).
- **(g) Hot-rung (T_coup/T_sub) tempering** of the reconcile correction — the engine has no burnIn/tempering-axis param at this seam; only the cold T=1 target is bit-exact.
- **(h) The plain-hook (non-`realignDecoupled`) reattachMTM consumer** — F3.4 relaxed-clock rate reseat (rjMCMC dimension-matching), not yet a shipped TS term.
- **CODON fixtures** are excluded from every gate above (the gapped-codon alignSubtree/single-branch rewind crash); branch-site-ω (INC-3, inherently codon) runs alignBranch/alignNode only, on fixtures that avoid the rewind path, matching the CLI.

**The underlying DB PROOF stays TS-side** (cat-repair.test.ts born-seat reverse-density symmetry at 9 dp + the `_stat_db_cat_moving_align` exact oracle); the engine gates only prove bit-identity to that validated TS path, per [[reason-dont-experiment-for-db]].