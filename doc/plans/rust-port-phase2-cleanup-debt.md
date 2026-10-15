# Phase-2 cleanup debt — ugly code we wrote to KEEP the port bit-identical

> **NOT a list of divergences.** The Rust port IS bit-identical to TypeScript — every entry below is at
> **0.00e+0** against TS on the `engine-logsub-parity` gates right now. Any actual non-bit-identity is a
> BUG, fixed on the spot, never parked here. This file is the opposite: the **code-cleanliness / perf cost**
> we paid to *achieve* that bit-identity.

Running ledger of places where, during the Phase-1 Rust port, we deliberately chose an **uglier / messier /
less-canonical design in order to PRESERVE bit-identity** with the already-passing goldens + the 0.00e+0
gates — i.e. the *clean* design exists and is known, but adopting it now would reorder a float sum / rescale /
enumeration and force a golden re-baseline (and, for cross-tier code, a paired TS+engine change). The code is
correct and bit-identical as-is; it is just not as clean as it should be.

**Phase-2 (the optimization/re-baseline stage, after the port is bit-identically complete + main-merged):**
go back through this list, adopt the clean design, and re-baseline the affected goldens together. Until
then, each entry is load-bearing — do NOT "tidy" it in isolation, it will break a 0.00e+0 gate.

Append an entry the moment you take such a decision. Keep each entry: what the clean design is, what we
did instead, why (which gate/golden it protects), and the files.

---

## 1. `contentKeyedWholeTreePeel` roots at the **max-id degree≥2** node (not the canonical min-id internal)

- **Clean design:** root the whole-tree outside sweep at a single canonical internal node — the natural
  choice is the **min-id degree≥2** node, which is exactly what the sibling peel `makeCarriedCLVScorer`
  already uses (`ts/carried-clv.ts:141` `[...TpNodeSet].find(v => degreeIn(v,Tp) >= 2)`). Two near-identical
  whole-tree-peel helpers would then share ONE root-selection rule.
- **What we did instead (task #115 fix):** root at the **max-id degree≥2** node
  (`ts/reattach-marginal.ts` `contentKeyedWholeTreePeel`; mirrored in the engine
  `rust/src/engine.rs midpoint_seqm_edge_peel` WHOLE_TREE_PEEL branch).
- **Why:** the OLD rule was "max-id node" (period). When the max-id node is already internal (the common
  case — every current fixture), "max-id degree≥2" == "max-id" ⇒ the root is **unchanged** ⇒ the outside
  sweep's rescale accumulation is identical ⇒ bit-identical, no re-baseline. Switching to "min-id internal"
  would re-root *every* case to a different node, reordering the per-node rescale factors and shifting
  `seqm` by ~1e-15 on cases that currently pass at 0.00e+0 (a new canary) — and would re-baseline the BMTR
  goldens for no correctness gain. The max-id-degree≥2 rule changes the root ONLY in the buggy case
  (max-id is an observed leaf), which is exactly where we WANT the value to change (buggy → exact).
- **Phase-2:** unify the two whole-tree-peel root rules (pick one canonical internal node — likely min-id
  to match carried-clv), update BOTH tiers together, and re-baseline the BMTR goldens + any `seqm`-sensitive
  trajectory pins in one commit.
- **Files:** `ts/reattach-marginal.ts` (`contentKeyedWholeTreePeel`), `rust/src/engine.rs`
  (`midpoint_seqm_edge_peel` + `whole_tree_peel_root`), guard `ts/__tests__/reattach-wholetree-peel.test.ts`
  (Test 2). The `WHOLE_TREE_PEEL` **thread-local** (`engine.rs` ~11021, RAII-set only by
  `batch_reattach_move`) is part of this mechanism — an out-of-band channel to avoid threading a
  "use the whole-tree root" bool through the peel stack; Phase-2 should thread an explicit peel-variant arg.

---

> Entries #2–#10 below were backfilled by a commit-log survey of the whole port (2026-10-15). Items marked
> "(opt-plan item N)" are ALSO tracked in `doc/plans/rust-port-optimization-phase.md`; this ledger is the
> single index of bit-neutrality-driven compromises. Ranked by Phase-2 cleanup effort.

## 2. Bespoke, un-DRY'd `onHistoryProposed` align folds; CAT + branch-site recompute base logSub twice (non-telescoped)

- **Clean design:** ONE generic `reconcile_history_proposed` seam shared by every `onHistoryProposed`
  consumer, with a single fold.
- **What we did:** three bespoke sibling arms (`cat_realign_fold`, `branch_site_realign_fold`, the inline
  MixDom fold) + triplicated `align_branch_move{,_mixdom,_cat}` bodies. CAT + branch-site are deliberately
  **NON-telescoped** — they compute the base substitution logL in BOTH the kernel target and the hook
  (`l_base_new`/`l_base_old`) so the two cancel in float exactly as TS's two independent-but-equal evals;
  the telescoped form left ~1e-14. MixDom telescopes (it owns both factors). Each arm mirrors whichever
  expression tree its TS consumer uses (the #106 fold-order canary rule).
- **Why:** bit-identity of `§A2-CAT`/`§A2-CAT-NS`/`§A2-MixDom-NS`/branch-site gates; bespoke arms minimized
  risk to the already-bit-identical MixDom arm.
- **Phase-2 (biggest single cleanup, ~250–500 lines):** DRY into one seam; already flagged in
  `doc/plans/rust-port-onhistoryproposed-consumers.md:211` + opt-plan item 8.
- **Files:** `rust/src/engine.rs` `cat_realign_fold`, `branch_site_realign_fold`, `mixdom_realign_fold`/
  `reconcile_ordering`, `align_branch_move{,_mixdom,_cat}`.

## 3. Cross-family prior sum folded in CLI-registration order, threaded through ~30 accept-arms

- **Clean design:** each move folds ONLY its own family's prior delta (seeded from 0) — the other families'
  priors are constant across the move and cancel mathematically.
- **What we did:** every param arm assembles the FULL flat `sumPrior` in CLI registration order
  (`engine_prior(bl=None) + owner + mixdom + bl + [mode2]`) via `param_prior_const` +
  `full_prior_from_param` + `mode2_log_prior_onto`; the two MTM helpers take a folded `param_prior` arg.
- **Why:** f64 `+` is non-associative — the per-family isolated delta diverges ~1e-14 from TS's flat
  accumulation whenever ≥2 prior families coexist (indel-alone=0, mode2-alone=0, combined≠0). Protects
  `§29`/`§I1` cross-family parity.
- **Phase-2:** adopt one canonical fold order on BOTH tiers + re-baseline (opt-plan item 9).
- **Files:** `rust/src/engine.rs` `full_prior_from_param`, `mode2_log_prior_onto`, `param_prior_const`,
  `log_prior_full`, the `run_move` param arms, `time_valid_slide_move`/`fbd_sa_toggle_move`. Commits
  `bf2c2952`/`d95c8f3d`/`523472b0`.

## 4. R6 adaptive move-weights: pass RAW `m_i` + per-move `C_class` separately, reweight raw, apply `·C` last

- **Clean design:** carry the EFFECTIVE weight `C·m` and reweight those (positive-homogeneity-equivalent).
- **What we did:** `adapt_json` carries RAW `m_i` + per-move `C` as separate maps (NOT effective/C — that
  division is itself lossy); `reweight_boundary` reweights RAW to the RAW class total, then emits
  `raw[i]·c_class[i]` with the `·C` applied AFTER the floor+reserve (matching `mcmc-runner.ts:4862`).
- **Why:** the effective-weight path agrees in exact arithmetic but is a different f64 op sequence ⇒ ULP ⇒
  eventual selection-threshold desync (landmine L6). Protects `§I1-runner-R6` (classWeightTopology=3).
- **Files:** `rust/src/engine.rs` `AdaptState.c_class`/`raw`, `parse_adapt`, `reweight_boundary`. Commit `37968c81`.

## 5. `score_edge` MIXED probspace/log assembly — log↔exp round-trips, each sub-term in its TS primitive's space

- **Clean design:** a single numeric space (all-probspace won 1.9–8.8× elsewhere) for the carried-CLV / align peel.
- **What we did:** `score_edge` assembles `column_log_prob_probspace` + `updown_column_probspace_into` +
  `pull_up_log`/`pull_up_log_via_prob` + `column_log_profile_into`, each left in whatever space its TS
  primitive uses (~36 transcendentals/cell of log↔exp round-trips), so each piece is byte-identical to TS.
- **Why:** feeds the attach SELECTION — any reorder moves the D3 parity delta off 0 and can flip a selection.
- **Phase-2:** single-space behind `ExecMode::throughput` (opt-plan item 21).
- **Files:** `rust/src/engine.rs` `score_edge`, `pull_up_log_via_prob`, `mixture_logexp_blockdiag`.

## 6. Degree-2 invariant-block carried-CLV peel: engine DISABLES its fast peel on degenerate hosts to match TS's exact-fallback

- **Clean design:** repair the degree-2/invariant-block peel to be exact, keep the amortized fast peel there.
- **What we did:** ported `history_is_attach_degenerate` + the exact full-peel fallback, so the engine takes
  the SLOWER exact path on degenerate × multi-class hosts purely because TS's `scoreAll` falls back there.
- **Why:** on such a host the fast peel differs ~1e-14 from exact; matching the fallback keeps D3 at 0.00e+0.
  The peel-repair-so-the-fallback-isn't-needed is the deferred perf item (opt-plan item 20).
- **Files:** `rust/src/engine.rs` `history_is_attach_degenerate` + fallback (~8954), CLV combine (~15140). Commit `cf332cf3`.

## 7–10. Minor / mechanism-level (lower cleanup value)

- **7. MT19937 byte-compatible RNG + fresh 624-word per-move fork** — purely to match TS's rng stream
  byte-for-byte; a native engine wants a cleaner RNG without per-move forking. `rust/src/rng.rs` + the ~8
  per-move `MersenneTwister::new`/fork sites in `engine.rs`. Opt-plan item 26 (flag-day, changes-numerics).
- **8. cmixture `getClassWeight` recomputed as `Σ_i w·π^(c)_i` (mult-first, i-order)** instead of raw
  `weights[c]` — ~1 ULP off otherwise; kept to match TS `BlockyRateMatrix.getClassWeight`. `engine.rs` `class_w` (~14803).
- **9. R4 `lengthCapRejections` via thread-local counter** (`engine.rs` ~11015) — out-of-band so the return
  value / trajectory is unchanged. The out-of-band-channel pattern for trajectory-neutrality.
- **10. `log_pi = ln(w·π)` product-then-ln** (`felsenstein_probspace.rs` ~472/499) — ULP-sensitive build
  order kept to match TS `BlockyRateMatrix`; `ln(w)+ln(π)` would reorder (+Γ DNA-4 canary). Opt-plan item 19.
- **11. `run_mcmc_minimal{,_gamma}` native-CLI scaffold — near-duplicate `EngineState::new` arg lists**
  (`engine.rs` ~22714/~22750). The native CLI currently drives the engine through hand-written
  `run_mcmc_minimal*` wrappers that enumerate `EngineState::new`'s ~50 defaults; the `_gamma` sibling
  re-lists them to insert `sample_initial_gamma_alpha` + a +Γ `SubModel`. NOT a bit-identity compromise —
  pure scaffold duplication that grows one wrapper per sampleInitial-drawing feature (+I, GTR, indel-init,
  tree-priors). **Clean design:** N7's full `buildAnalysisConfig` port = ONE config struct → ONE
  `engine_run_mcmc(cfg)` entry that assembles the SubModel/plugins/priors + the sampleInitial phase from a
  declarative config, retiring every `run_mcmc_minimal*`. The `engine_move_chain` → `+ engine_move_chain_inner(s,n)`
  split (so a caller can insert the sampleInitial draw between `new` and the loop) is CLEAN and stays. Not a
  perf item — a consolidation, folded into N7.
