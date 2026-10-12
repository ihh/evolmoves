# `onHistoryProposed` reconcile-hook port — INC-2/3/4 implementation plan

> **CORRECTION (2026-10-12):** §3 below mis-scoped INC-4. The standalone `ancestralSequencesTerm`
> (`ts/ancestral-sampling.ts`) has **no `realignDecoupledFactors`**, so its `onHistoryProposed` does NOT
> fire on align moves — `buildAlignProposal` only fires hooks when `repair` is set (requires a
> `realignDecoupledFactors` term). It fires **ONLY on reattachMtm** (the plain-hook sites
> `mcmc-runner.ts:3600` K=1 / `:3473` batched, inside `reattachMTMProposal`). So INC-4's real scope is the
> engine's `reattach_mtm_move` `// + hook(=0)` placeholder, NOT the align arms. The term is CLI-unreachable
> (synthetic gate only; `--summed-out-msa` installs the DEFER-c `withAncestralSeqs`, which DOES fire via the
> repair path on align moves — a separate, unported port). The §3 `cat_realign_fold`/`sample_ancestral_sequences`
> reuse analysis is otherwise correct. INC-2/INC-3 (CLI-reachable) are unaffected by this correction.
>
> **CORRECTION-2 (2026-10-12, during INC-4 implementation):** The directed site — `reattach_mtm_move`'s
> `// + hook(=0)` placeholder — is the K>1 **REFUSAL** site, not the firing site. TS `reattachMTMProposal`
> THROWS when a hook term is present and `K>1` (`mcmc-runner.ts:2810` — the MTM+hook composition is NOT
> DB-validated); the hook fires ONLY at **K=1**. The production reattachMtm uses `K=pendantTries` (default
> **4**), so with a hook term the DEFAULT reattachMtm is a refusal in both tiers. **SHIPPED (this commit):**
> (a) `reattach_mtm_move` now PANICS at `k_tries>1` + hook (mirroring the TS throw, pre-rng) and fires the
> hook at `k_tries==1`; (b) gate `§A2-Ancestral-OnHP` drives reattachMtm with `pendantTries:1` →
> **0.00e+0** (DNA-4/protein-6/-8), plus an OFF-reduction byte-identity anchor and a K>1 refusal test
> (both tiers refuse). **REMAINING INC-4 (DEFERRED-BY-NAME):** TS fires the SAME plain hook on the OTHER
> K=1 reattach-family moves — all `reattachMTMProposal(K:1, …, ctx.terms)` in `core-moves.ts`
> (182 SPRA / 196 pruneGraft / 218 slideNode / 228 slideNodeAlign / 309+324+337 NNI/NNIA) — which are
> SEPARATE engine fns (`prune_graft_align_move`, `prune_graft_move`, `slide_node_move`, `nni_move_impl`).
> Each needs the same `ancestral_hook` param + redraw-on-`h'` + adopt-on-accept insert, and a gate.
> (BMTR's batched hook, `:3473`, is also unported.)

Synthesis of the four scoping surveys (inc2-indel-ordering, inc3-branch-site-omega, inc4-ancestral, seam-and-sequencing). INC-1 (CAT moving-align, alignBranch) is SHIPPED (commit `979f616e`, 0.00e+0). This plan sequences the remaining three consumers and flags what stays deferred.

---

## 0. Recommended sequencing (TL;DR)

The #109 multi-branch CAT fix (`doc/findings/rust-port-cat-moving-align-multibranch-2026-10-11.md`) is on the critical path for **all** multi-branch reconcile work. Do the independent single-branch / zero-HR wins first, then localize #109, which unblocks the widest set at once.

| # | Item | Blocked on #109? | Why this order |
|---|------|------------------|----------------|
| **1** | **INC-4 standalone ancestral** (logHR≡0 plain hook) | **No** | Lowest risk; reuses already-ported `sample_ancestral_sequences`; no density, no fold algebra; cannot flip an accept. Ships the plain-hook + reattach-K=1 seam plumbing that later work reuses. |
| **2** | **INC-3 alignBranch** (branch-site single-branch born-repair) | **No** | Rides the proven CAT single-branch seam; bespoke `branch_site_realign_fold` sibling of `cat_realign_fold`. |
| **3** | **INC-2 generic-seam refactor** (lift MixDom single-branch into a shared `reconcile_ordering` helper) | **No** | Pure byte-neutral refactor; MixDom alignBranch stays exact. |
| **4** | **#109 native-cargo repro → fix to 0.00e+0** (localize the multi-branch root cause) | — | Gates everything below; its localization question *is* the question that decides whether INC-2 multi-branch is affected. |
| **5** | Unblocked together by (4): **CAT alignNode/subtree (INC-1b)**, **INC-3 alignNode**, **INC-2 alignNode/subtree** | yes | All bottom out on the same multi-branch realign machinery + coord-key / internal-arrangement question. |

**Stays deferred (DEFER-by-name):** the summed-out `withAncestralSeqs` port (DEFER-c — needs Service-A Forward + `logAncestralSequencesProb` + `seqLogLik` + the MH op); branch-site alignSubtree (gapped-codon rewind crash, `[[codon-alignment-rewind-bug]]`); MixDom topology/Mode-2 reconcile; DRY unification of the born-repair folds into one generic seam (Phase-2 #32).

---

## 1. The shared seam (anchors — common to all three increments)

- **Generic hook walk** — `ts/priors.ts:1203-1225` `applyHistoryProposedHooks`: iterate terms in **registration order**, `logHR += dHR`, copy-on-write merge each `extraPatch`. `realignedRegion` (`ts/priors.ts:712-732`) is a born-repair gate — **ignored by MixDom and ancestral**.
- **The fold** — `ts/mcmc-runner.ts:2097-2130` `buildAlignProposal`: hook → `patchedExtra`/`hookLogHR` (2117); `priorDelta = sumPrior(patched) − sumPrior(old)` on the **patched** extra (2124-2126); `logAccept = logHR + priorDelta + hookLogHR` in **this literal association** (2127); `acceptDraw = Util.log(rng())` **LAST** (2128).
- **Reattach K=1 arm** — `ts/mcmc-runner.ts:3591-3601`: **THROWS** for any `realignDecoupledFactors` term (3591); else fires the plain hook and folds `logA = logZF − logZR + logAttach + hook.logHR`.
- **Engine precedent (the one correct multi-component arm)** — `rust/src/engine.rs:10878-10948` `align_branch_move_mixdom`: kernel draws → reconcile interleaved (`:10910-10936`) → telescoped `(log_h2−log_h1)+(log_rev−log_fwd)+psi_hr+(mixdom_new − *cur_ll)` (`:10936`) → `accept_draw = child.random().dln()` **LAST** (`:10940`).
- **CAT shipped arm (INC-1 template)** — `cat_realign_fold:10964-11007`, `align_branch_move_cat:11014-11048`, `cat_column_changing_repair:12918-13044`, `draw_by_weights:12865-12878` (linear subtractive sampler), `cat_coord_keys:12883` / `column_coords_key:11971-11984` (**includes BOTH leaf and internal `(canonId,seqPos)` entries** — load-bearing for #109).

### The four fold shapes (which reuse `cat_realign_fold`)

| Consumer | Fold shape | Born-seat | Base handling | prior_delta | Reuses `cat_realign_fold`? |
|---|---|---|---|---|---|
| CAT (INC-1, shipped) | born-repair, non-telescoped | CRP predictive (∝n_c / α_z) + **G₀ Dirichlet** per open class | `lBaseNew`/`lBaseOld` computed twice, **cancel in float** (landmine #3) | `cat_log_prior(patched) − old` | **Yes** |
| **Branch-site (INC-3)** | born-repair, non-telescoped | `draw_by_weights(w)` over **FIXED 4-vec**, **no G₀** | same two-eval float cancel | multinomial `Σn_k log w_k` (`branch_site_omega_log_prior`), cancelled by `(revSeat−fwdSeat)` | **No — bespoke structural SIBLING** (`branch_site_realign_fold`) |
| **MixDom / indel-ordering (INC-2)** | **telescoped** ψ-reconcile | none | `mixdom_new − cur_ll` (base ratio never computed) | none (`logProb≡0`; the ℓ̃-excess telescope *is* the correction) | **No — its own fold** (the `align_branch_move_mixdom` inline, generalized) |
| **Ancestral (INC-4 standalone)** | **trivial** `logHR≡0` | none | none | 0 (`logProb≡0`, slot never read by likelihood) | **No — no fold algebra at all** |

---

## 2. #109 risk matrix (who shares the multi-branch bug)

#109 is **not** in the shared repair/fold — `cat_realign_fold` + `cat_column_changing_repair` are exact for alignBranch. The finding localizes it to the **multi-branch realign proposal**: on alignSubtree the engine under-corrects (`lCatNew ≈ lBaseNew`, near-base z′) where TS produces a real correction (`lCatNew−lBaseNew = −2.23`). Two unresolved candidates: **(a)** the engine's multi-branch `h_prime` (full pairwise incl. internals) differs from TS, or **(b)** the born/persisting coord-key split differs. `column_coords_key` includes internal-node entries (`engine.rs:11974`), so a leaf-MSA-identical-but-internally-different `h_prime` is invisible to base moves (leaf-substitution-invariant) yet visible to CAT coord keys — the leading mechanism.

| Consumer path | Shares #109? | Reasoning |
|---|---|---|
| INC-4 ancestral (any move) | **No** | `logHR≡0` cannot flip the base move's accept; uses neither the coord-key split nor a ψ reconcile. Only observable is the adopted slot + accept_draw position; both require only that `h_prime` matches TS (true for every shipped base move). |
| INC-3 **alignBranch** | **No** | Single-branch — rides the exact seam CAT alignBranch proved. |
| INC-3 **alignNode** | **Yes** | Uses the **identical** coord-key born/persisting split as CAT (`branch-site-omega-repair.ts:110-118`). Directly shares candidate (a)/(b). |
| INC-2 **alignBranch** | shipped | `align_branch_move_mixdom`, exact. |
| INC-2 **alignNode/subtree** | **Yes (own flavour)** | Does **not** use the coord-key split (uses per-branch `sameBranchAlignment` over all proposed branches), so protected from candidate (b) — but if #109 is candidate (a) (engine internal-arrangement of `h_prime`), MixDom's carry/resample decisions on **internal** branches diverge, so it shares it. Plus its own Set-iteration-order hazard + a multi-branch telescope float-association question. Not safe before #109 is localized. |

---

## 3. INC-4 — standalone ancestral hook (logHR≡0)

### ⚠ Scope correction (both inc4 + seam surveys): INC-4 is two distinct consumers; port only the literal-0 one

- **Port now = the standalone `ancestralSequencesTerm`** — `ts/ancestral-sampling.ts:150-189`, hook at `:177-186`: a single `drawAncestralSeqs(proposedHistory, s, rng)` + `extraPatch` + **`logHR: 0`** (literal, unconditional). `logProb:()=>0` (`:171`), no `likelihoodFactorOverrides`, no `realignDecoupledFactors`. The slot is a pure Gibbs by-product the likelihood never reads.
- **Defer (DEFER-c) = `withAncestralSeqs`** — `ts/ancestral-target.ts:133-229`, hook at `:207-227`: the `psiHR = logQold − logQnew` + ℓ̃-excess fold. This is what the original plan's INC-4 text + identity-golden gate actually describe; it needs `logAncestralSequencesProb` (`ts/ancestral.ts:138-154`, **unported**), Service-A alignment-auxiliary Forward (`tkf92AlignmentAuxTotal`/`logUniformMatchesAuxForAlignment`, **unported**), `seqLogLik` (`ts/summed-out-examples.ts`, **unported**), and an **MH-upgraded `resampleAncestral` op** (`ancestral-target.ts:171-192`) distinct from the ported Gibbs op-108.

**The identity-golden logHR≡0 is a *telescoping* of the `withAncestralSeqs` hook (seqLogLik = tkf92-identity), NOT the standalone term's literal 0.** Do not fold the identity golden into INC-4; it belongs to DEFER-c.

### Portability decision to flag for the lead
The standalone term has **no non-test caller** (`grep` confirms it is CLI-unreachable; `--summed-out-msa` installs `withAncestralSeqs` only, `ts/run-analysis.ts:486-572`). So INC-4 ships **no new CLI-reachable capability** and its gate is necessarily **synthetic**. Per `[[faithful-port-no-narrowed-scope]]` (validate live defaults) this is a genuine tension. **Recommendation:** do INC-4 as the **plain-hook + mid-slot-draw + reattach-K=1 seam plumbing** (shared infra the DEFER-c summed-out port will need anyway), gated synthetically, but record explicitly that the real CLI ancestral path is DEFER-c. If the lead rules synthetic gates out of scope, INC-4 collapses into the INC-0 shared-seam wire-test (C=0) and the genuine ancestral work is entirely DEFER-c.

### What to port
`drawAncestralSeqs` (`ts/ancestral-sampling.ts:127-131`) = `sampleAncestralSequences(history, sub, canonicalRoot(tree), rng)` — **already ported** as `sample_ancestral_sequences` (`rust/src/engine.rs:7102`, §A7/#104). No new density primitive (`log_ancestral_sequences_prob` is **not** needed — contra the original plan §3).

### Fold / rng shape
No fold algebra. In the shared mid-move slot of each align arm (after kernel realign draws, **before** `accept_draw` — the MixDom slot position `engine.rs:10910→10940`), call `sample_ancestral_sequences(&h_prime, q, pi, obs_table, child)` using **current-model** `q`/`pi` (matches op-108, `engine.rs:21176`) and `canonical_root(&h_prime.tree)` (= TS `canonicalRoot` = max node); fold contribution `+0.0`; adopt into `ancestral_resident` on accept only.

### Engine arms + resident slots
- Resident `ancestral_resident` + readout `final_ancestral` **already exist** (`engine.rs:16700-16703`, emit `:21456-21460`); op-108 already fills it. The arm only needs to *fire the reconcile draw* and adopt on accept.
- Wire the plain-hook draw into **every arm where TS fires `applyHistoryProposedHooks`**: all align arms **and reattach K=1** (`mcmc-runner.ts:3591-3601` — the engine's `reattach_mtm_move` currently hardcodes `// + hook(=0)` at `engine.rs:15724/15898`, so this is net-new plumbing there). Confirm whether the K>1 MTM path fires the plain hook in TS and match exactly.
- Add a config flag to **activate** the hook (today `w_resample_ancestral` only drives op-108; the hook needs its own enable so OFF ⇒ byte-identical).

### Gate (bit-identical 0.00e+0 + non-vacuous)
Construct `ancestralSequencesTerm` directly on both sides (synthetic — no CLI surface). (1) OFF ⇒ byte-identical to a no-hook chain. (2) ON: treeScale+branchSlide+alignBranch(+alignNode+alignSubtree)+resampleAncestral(108) → compare per-move `logHR` hex, `final_ancestral`, final MSA, final branch lengths, all 0.00e+0. **Non-vacuous requirement:** the slot draw must actually produce varied residues on accepted moves (not a deterministic fixture), and multi-branch moves must accept so the draw runs over varied topologies; reduction anchor = a deterministic-draw fixture where residues match exactly. Because logHR≡0 cannot flip an accept, "non-vacuous" here = the ancestral slot is demonstrably exercised + the accept_draw position shift is real.

### Portable NOW? **Yes, for all align moves + reattach K=1** — independent of #109.

### Bit-identity risks
- **accept_draw position** — the draw consumes variable forked-child rng *before* `accept_draw`; harmless to the decision but the adopted slot + accept_draw value require the draw's rng-count to match TS exactly (copy the MixDom slot position).
- Whole-tree draw order already §A7-validated (`draw_cat_log_ancestral` order, `drawCatLog ≠ draw_categorical_log` — the §A7 boundary-pick landmine, `[[rust-port-ancestral]]`).
- `q`/`pi` must be **current-model**; `canonical_root(&h_prime.tree)` = TS max-node.
- detm routing on the Felsenstein peel in the draw already satisfied.

---

## 4. INC-3 — branch-site-ω moving-alignment repair (alignBranch now; alignNode blocked)

### What to port
`branchSiteColumnChangingRepair` — `ts/substmodels/branch-site-omega-repair.ts:102-155` (the `onHistoryProposed` hook), the **finite-mixture sibling of CAT-repair**, simpler in three ways: born-seat over a **fixed length-4 `w` only** (`drawByWeights(w)`, `:126`), **no `null`/open candidate, no α_z, no G₀ Dirichlet** draw; classes fixed 0..3 (**no relabel/growable-K** — eliminates CAT relabel landmine #6); serialization is plain `String(zPrime.get(key) ?? 0)` (`:147-151`). Wiring `ts/substmodels/branch-site-omega.ts:535-541` (active iff `opts.base` present). Supporting: `baseSubLogL` (`:54-61`, decoupled base GY94), `branchSiteSubLogL` (`:65-77`, assigned-class masked).

### Fold / born-seat / rng shape — bespoke `branch_site_realign_fold` (structural SIBLING of `cat_realign_fold`, cannot reuse)
`cat_realign_fold` (`engine.rs:10964-11007`) is the line-for-line template, but its assembly is hard-wired to CAT pieces (`repair_ratio + (rev_draws − fwd_draws)`, `cat_log_prior`, `SubFactor::Cat`). Substitute:
- **hookLogHR** (`branch-site-omega-repair.ts:144`): `(l_bs_new − l_base_new) − (l_bs_old − l_base_old) + (rev_seat − fwd_seat)` — **no repair_ratio, no G₀ fwd/rev term**. `(rev_seat − fwd_seat)` is the sole Hastings correction and cancels the runner's multinomial `Σn_k log w_k` priorDelta.
- **base, float-cancelled not telescoped** (CAT landmine #3): compute `l_base_new = log_sub_history(h', q, pi, table)` as the **same bits as the kernel's `new_ll_base`** (`SubFactor::Folded`); `(…+base)+(…−base)` cancels to 0.00e+0 only because both are evaluated (copy `engine.rs:10980-10982`). Do **not** telescope symbolically.
- **l_bs_** = `branch_site_omega_log_sub_h(..., Some(&z_prime|&rs.z_map), ...)` (already ported + bit-validated, `engine.rs:12159`).
- **prior_delta** = `full_prior_from_param(e_prior + branch_site_omega_log_prior(patched, h'), …) − full_prior_from_param(e_prior + branch_site_omega_log_prior(rs, h), …)` (`branch_site_omega_log_prior:12240`; the #83 CLI-flat-sum fold the reassign/weight/ω arms already use at `:19435/:19448/:19467`).
- **rng**: one `draw_by_weights` (reuse the CAT linear sampler `engine.rs:12865`) per born coord-key, on the forked `child`, AFTER the realign draws and strictly BEFORE `accept_draw`. `fwd_seat += log w[k]`.
- on accept: `cur_ll = engine_likelihood(h', SubFactor::BranchSiteOmega(&patched), indel, table, None)`; `rs.z_map = rep.new_z_map`.

### Engine arms + resident slots
- New `branch_site_column_changing_repair(history, rs, h_prime, child, table) -> BranchSiteRepairOut` (models `cat_column_changing_repair`; `CatRepairOut`-analog drops `repair_ratio/fwd_draws/rev_draws/new_profiles`, adds `rev_seat/fwd_seat/new_z_map`); reuse `cat_coord_keys:12883` verbatim for the born/persisting coord-key diff.
- New `branch_site_realign_fold` + `align_branch_move_branchsite` (models `align_branch_move_cat`); dispatch by adding `if let Some(rs) = branch_site_omega.as_mut() { return align_branch_move_branchsite(...) }` in the alignBranch arm right after the CAT divert (`engine.rs:18848-18851`).
- Relax the branch-site init guard (`engine.rs:17539-17550`) from "all align off" to "alignBranch allowed; alignNode/alignSubtree/topology/Mode-2-dated still 0" — mirror the CAT guard `:17667-17671`.
- Resident slots **already present**: `BranchSiteOmegaResident.{z_map,weights,omega0,omega2}` (`engine.rs:1550-1572`); readout `final_branch_site_omega` already serializes `(z_map sorted, weights, [ω0,ω2])` (`:21493-21497`). The arm only mutates `rs.z_map` on accept.

### Gate (bit-identical 0.00e+0 + non-vacuous) — the live gate is itself blocked by the TS codon crash
`--branch-site-omega-moving` keeps **alignBranch AND alignNode** live (`ts/run-analysis.ts:394-396`; alignSubtree is NOT kept — gapped-codon rewind crash). Branch-site is inherently codon, and plain codon `alignBranch` **crashes TS `runMCMC`** on any born-column realign (`xOdds[ix]` OOB in `rewindIterDeg`, `ts/mcmc.ts:750`; `_stat_db_branch_site_omega_moving.test.ts:6-16`). The engine's reimplementation won't crash, but the parity **reference (runMCMC) will** whenever the realign creates a born column.
1. **Non-vacuous value-gate (runs NOW):** engine `branch_site_column_changing_repair` vs TS `branchSiteColumnChangingRepair` on the SAME synthetic H₂↔H₃ codon toggle (the `branch-site-omega-repair.test.ts` / `_stat_db_branch_site_omega_moving` fixture — born AND destroyed columns) ⇒ `logHR` + z-patch 0.00e+0. This §A5c-style bisection proves the born-seat numerics independent of the crashing kernel, and is the non-vacuous proof of record.
2. **Byte-neutral live gate:** an ungapped codon alignBranch fixture where the realign changes no columns ⇒ hook ≡ 0 ⇒ chain byte-identical to fixed-alignment branch-site. Proves seam position + byte-neutrality.
3. **Non-vacuous *live* alignBranch gate: DEFER-by-name** until the codon-alignment-rewind bug (`[[codon-alignment-rewind-bug]]`) is fixed (runMCMC can't produce the reference for born columns).

### Portable NOW? **alignBranch YES; alignNode BLOCKED on #109** (shares the identical coord-key born/persisting split with CAT).

### Bit-identity risks
- **Base q/pi = GY94(ω=1)** — the wasm caller MUST pass TS's `buildGY94RateMatrix(1,κ,freqs,normalize)` as the engine input q/pi (branch_site is its own owner, no derived q; `engine.rs:17763-17768` `(None,None)` arm); the decoupled realign, kernel `log_sub_history`, and `l_base_new/old` all use it.
- Float-cancel the base, don't telescope (landmine #3).
- `sub.mix` must be trivial (guard `:17550` asserts it).
- Coord-key born/destroyed split + `born.sort()` (JS lexicographic byte order) — reuse `cat_coord_keys` (byte-validated).
- **hookLogHR sign** `+(rev_seat − fwd_seat)` must cancel the runner's `+(fwd_seat − rev_seat)` priorDelta (on the patched extra) — a flip double-counts the multinomial prior; the synthetic value-gate (gate 1) catches it.
- detm/libm routing on `draw_by_weights`/`log_sub_history`/`branch_site_omega_log_prior`/`log_dirichlet_density`/`log_gamma` already satisfied.

---

## 5. INC-2 — indel-ordering (MixDom `withIndelOrdering`) generalize

### Status — ✅ SHIPPED (commit `fa9ae3e7`, EXACTLY 0.00e+0)
Both halves done: (a) `reconcile_ordering` helper (general multi-branch; alignBranch collapses to it bit-for-bit), (b) alignNode + alignSubtree wired via the shared `mixdom_realign_fold` + `md_arm` diverts, deferral lifted. #109 was localized+closed as the `canonicalizeTree` ledger-reproducibility fix (TS, not an engine bug), so the multi-branch blocker was removed. The Set-order TS edit (sort `reconcileOrdering`'s two loops) landed. Gate §A2-MixDom-NS (treeScale+branchSlide+alignNode+alignSubtree+resampleOrdering, DNA-4/protein-6/-8): maxHRΔ=**0.00e+0**, final MSA+ψ+BL bit-identical, non-vacuous (alignNode/alignSubtree accepts). §A0-MixDom-B/1 tightened `<1e-9`→`toBe(0)`.

> **★ Plan deviation (canary rule):** the fold table below (and the §1 seam row) spec the **TELESCOPED** form `mixdom_new − cur_ll`. Empirically that is bit-exact ONLY for single-branch alignBranch — for the MULTI-branch alignNode/alignSubtree reconcile it left a **~5e-15–1.4e-14 logHR canary** (the decoupled base `logSub+logIndel` and `withIndelOrdering`'s `−baseOwnedLL` don't cancel at the ULP once `psiHR` has ≥2 fresh-draw terms). The shipped `mixdom_realign_fold` is therefore **NON-telescoped**: it reproduces TS `buildAlignProposal`'s exact float sites (`kernel = rewind_hr + (((log_rev−log_fwd)+base_new)−base_old)`, `hook = psiHR + ((mixdom_new−base_new)−(mixdom_old−base_old))`, `logAccept = kernel + hook`), with `base_new/base_old = engine_likelihood(Folded base)` ONE eval serving both the kernel target and the hook's baseOwnedLL (MixDom owns both factors). **DEFERRED-BY-NAME:** MixDom × bl-prior ~1-ULP realign priorDelta (fixed-topology, no prior threaded into the fold — shared with the alignBranch arm).

### Original plan (historical — the multi-branch blocker is now resolved)
**alignBranch SHIPPED** (`align_branch_move_mixdom`, exact 0.00e+0, §A0-MixDom-B/1). INC-2 = (a) a **byte-neutral refactor** that lifts the single-branch reconcile into a reusable helper (portable NOW), and (b) the **multi-branch generalization** to alignNode/alignSubtree (blocked on #109).

### What to port
`reconcileOrdering` — `ts/indel-ordering.ts:150-187` (already written as a FULL multi-branch reconcile, NOT alignBranch-specific): forward loop over `proposedHistory.tree` (`:170`) — `carried` iff `oldHistory.tree.has(bk)` AND `sameBranchAlignment` (`:122-131`, same seqLen on both endpoints + identical `getPairs()`) ⇒ copy old ψ; else `SamplePaths(rng,{bk},newRoot,...)` + `logHR -= logQnew`; reverse loop over `oldHistory.tree` (`:182`) — non-carried old branches add rng-free `logSampledPathsProb` (`+logQold`). Hook assembly `withIndelOrdering.onHistoryProposed` (`:336-349`): `psiHR + (losNew − losOld)`, `los* = orderedLogLik − baseOwnedLL` (`:325-329`, subtracts base TKF92 logSub+logIndel of both owned factors). `logProb≡0` ⇒ `priorDelta` degenerates to 0; the cancellation is a **likelihood telescope**, not a prior cancel. `realignedRegion` is **ignored** (region-agnostic).

### Fold / rng shape — its own telescoped fold (NOT `cat_realign_fold`)
The generalized `align_node_move_mixdom`/`align_subtree_move_mixdom` = the **already-bit-validated base kernel proposal machinery** (`align_node_move:11058`, `align_subtree_move:11353`) with the target swapped: produce `h_mx` + `log_proposal_ratio` + `log_fwd`/`log_rev` exactly as the base arm, but DO NOT add `new_ll`; fire the shared helper, then `log_hr = log_proposal_ratio + (log_rev − log_fwd) + psi_hr + (mixdom_forward_logz_ordered(&h_mx,..,&new_psi) − *cur_ll)`; keep the forward-underflow guard; `accept_draw` LAST; on accept `md.psi = new_psi`. For alignSubtree, the **§X3 env-coord Hastings must stay folded into `log_proposal_ratio` before the target** (`engine.rs:11454-11467`; full-envelope ⇒ `local_envelope=false` ⇒ inert, byte-identical). **No base logSub/logIndel is ever computed** — it telescopes exactly in float (the §A0-MixDom-B/1 alignBranch 0.00e+0 proves the decoupled base and `baseOwnedLL` are bit-identical in BuildMSA column order). This cancellation is **independent of branch count** — it does not degrade on multi-branch the way CAT's born-repair does.

### Engine arms + resident slots — bespoke arms sharing a `reconcile_ordering` helper
Extract `reconcile_ordering(old_psi, old_h, h_prime, child, λ,μ,r) -> (new_psi, psi_hr)` (loop version of the inline `engine.rs:10915-10930`), reusing `canonical_sorted_branches:8707`, `orient_psi_path:8717`, `anc`, `directed_topology`, `canonical_root`, `mixdom_forward_logz_ordered:7585` (whole-tree, no column diff). `align_branch_move_mixdom` then collapses to call it (1-element sort = no-op ⇒ byte-identical). Add bespoke `align_node_move_mixdom` + `align_subtree_move_mixdom` sharing the helper (matches the existing bespoke-arm pattern; generic cross-plugin DRY stays Phase-2 #32). Dispatch: add the MixDom arm before the base calls at `engine.rs:18870` (alignNode) and `:18846` (alignSubtree), mirroring `:18854-18856`. Lift the deferral assert `engine.rs:17683-17686` for the **alignment weights only**; KEEP the MixDom topology/Mode-2 deferral above it (`:17674-17677`, `:17689`). Resident `md.psi` already exists.

### The Set-iteration-order hazard (INC-2's distinctive multi-branch blocker — a TS edit)
TS `reconcileOrdering` iterates the raw `proposedHistory.tree` / `oldHistory.tree` Sets in **insertion order** (`:170`, `:182`), NOT sorted. `SamplePaths` consumes a **variable** rng count per non-carried branch, so with ≥2 non-carried branches (alignNode=3, alignSubtree=N) the rng→branch assignment AND the non-associative reverse float-sum both depend on iteration order — the engine's `FxHashSet` will not match. This is the `[[checkpoint-resume-safety-class]]` / `[[canonical-enumeration-ledger-reproducibility]]` pattern.

**Recommended resolution (flag explicitly before applying, per `[[dont-silently-reduce-announced-scope]]`):** canonicalize both loops in TS `indel-ordering.ts` to sorted-BranchKey order, then the engine's `reconcile_ordering` uses `canonical_sorted_branches` to match. It is a legitimate resume-safety fix to production code (not a LaTeX edit); **DB-neutral** (per-branch ψ draws independent given homology ⇒ sorting only re-labels which rng feeds which branch; reverse-sum re-order shifts only the last ULP); **byte-identical for alignBranch** (singleton sort is a no-op ⇒ §A0-MixDom-B/1 and `indel-ordering.test.ts:76` need no re-baseline — verify the unit fixtures are single-non-carried; re-baseline any multi-branch fixture as decision-preserving). No committed multi-branch MixDom golden exists, so nothing else re-baselines. The alternative (replicate JS Set insertion order in the engine) is fragile and build-history-dependent — strongly disfavored.

### Does INC-2 multi-branch share #109? — partial, determined by the #109 root cause
- The MixDom reconcile uses **none** of the coord-key born-repair machinery ⇒ **protected from candidate (b)**. The base alignNode/alignSubtree kernels are already bit-validated against runMCMC (0.00e+0), which removes the general form of candidate (a).
- **BUT** `sameBranchAlignment` runs over **all** proposed branches including **internals** ⇒ if #109 is specifically an engine internal-arrangement difference in `h_prime` (the leading candidate (a), invisible to leaf-substitution-invariant base moves), MixDom's carry/resample decisions on internal branches diverge. So INC-2 multi-branch is **not** declared safe before #109 is localized — localizing #109 is exactly the question ("does the engine's multi-branch `h_prime` match TS incl. internal pairwise?") that decides whether INC-2 is affected.

### Gate (bit-identical 0.00e+0 + non-vacuous)
Extend §A0-MixDom-B/1 (`engine-logsub-parity.test.ts:14048`, currently `treeScale+branchSlide+alignBranch`) with `alignNode:1, alignSubtree:1`, across 4/6/8-taxon × DNA/protein. **Non-vacuous requirement:** alignNode/alignSubtree must accept with ≥2 non-carried branches per move (real ψ resamples, `psi_hr ≠ 0`) — not a fixture where every branch carries.

### Portable NOW?
- **INC-2 generic-seam refactor (lift single-branch into `reconcile_ordering`): YES** (byte-neutral; MixDom alignBranch stays exact).
- **INC-2 multi-branch (alignNode/subtree): NO** — needs the canonical-sort TS edit AND the #109 localization. Do the canonical-sort fix + attempt the gate immediately after #109 is localized.

### Bit-identity risks
- **ψ orientation** — resampled branches per `new_dir` (`anc(lo,hi,&new_dir)`), reverse density per `old_dir` (the inline `engine.rs:10920-10928`); the helper must do it per branch (the Inc-16 phi_ln-transpose landmine). Carried branches are safe because MixDom is fixed-topology ⇒ `old_root == new_root`.
- **`carried` predicate** must match TS `sameBranchAlignment` (seqLen on BOTH endpoints + identical pairs), not the alignBranch shortcut `old == &new_pairs` (alignNode changes seqLen(m)).
- **Fold association** — keep `log_proposal_ratio + (log_rev − log_fwd) + psi_hr + (mixdom_new − cur_ll)` in exactly that grouping; for alignSubtree fold §X3 env Hastings into `log_proposal_ratio` first.
- Multi-branch telescope float-association (#106 canary) + the Set-order hazard above.
- detm routing on `sample_paths`/`log_sampled_paths_prob`/`mixdom_forward_logz_ordered` already satisfied.

---

## 6. The #109 critical-path item

After the three independent wins (INC-4, INC-3-alignBranch, INC-2-refactor), the next priority is a **native-cargo repro of #109 driven to 0.00e+0** with a stronger multi-branch gate that FORCES real born-seat corrections (not ~0-hook rejects). Its localization — candidate (a) engine multi-branch `h_prime` (full pairwise incl. internals) vs TS, or (b) the coord-key born/persisting split — unblocks **CAT alignNode/subtree (INC-1b), INC-3 alignNode, and INC-2 alignNode/subtree together**, since they all bottom out on the same multi-branch realign machinery + the internal-arrangement/coord-key question. Confirm `column_coords_key` internal-node sensitivity (`engine.rs:11974`) as the first probe.

---

## 7. Stays deferred (DEFER-by-name)

- **DEFER-c — `withAncestralSeqs` summed-out port** (the genuine CLI `--summed-out-msa` ancestral path, `ts/ancestral-target.ts:133-229`): needs `logAncestralSequencesProb` (`ts/ancestral.ts:138-154`), the Service-A alignment-auxiliary Forward (`ts/alignment-auxiliary.ts`), `seqLogLik` (`ts/summed-out-examples.ts`), and the MH-upgraded `resampleAncestral` op — all unported. The identity-golden / `tkf92-identity` gate lives here.
- **INC-3 alignSubtree** — gapped-codon rewind crash (`[[codon-alignment-rewind-bug]]`); CLI does not keep it for `--branch-site-omega-moving`.
- **INC-3 alignBranch non-vacuous *live* gate** — blocked until the codon-alignment-rewind bug is fixed (runMCMC can't produce the born-column reference).
- **MixDom topology / Mode-2 reconcile** — keep the deferral above the alignment-weight assert (`engine.rs:17674-17677`, `:17689`).
- **DRY unification** of the three born-repair folds (`cat_realign_fold` + `branch_site_realign_fold` + the MixDom telescoped fold) into one generic `reconcile_history_proposed` seam — Phase-2 #32 (the port's deliberate bespoke-arm choice).

---

### Primary anchors
- Shared seam: `ts/priors.ts:1203-1225`, `ts/mcmc-runner.ts:2097-2130` / `:3591-3601`; `rust/src/engine.rs:10878-10948` (`align_branch_move_mixdom`), `:10964-11048` (CAT template), `:12865` (`draw_by_weights`), `:12883`/`:11971-11984` (coord keys).
- INC-4: `ts/ancestral-sampling.ts:150-189` (standalone, port) vs `ts/ancestral-target.ts:133-229` (DEFER-c); `engine.rs:7102` (`sample_ancestral_sequences`, ported), `:21168-21178` (op-108), `:16700-16703`/`:21456-21460` (`final_ancestral`).
- INC-3: `ts/substmodels/branch-site-omega-repair.ts:102-155`, `branch-site-omega.ts:535-541`, `run-analysis.ts:394-396`, `_stat_db_branch_site_omega_moving.test.ts:6-27`; `engine.rs:12159`/`:12240` (branch-site LL/prior, ported), `:17539-17550` (relax guard), `:18848-18851` (dispatch), `:17763-17768` (base q/pi), `:21493-21497` (readout).
- INC-2: `ts/indel-ordering.ts:150-187`/`:122-131`/`:325-349`; `engine.rs:11058`/`:11353` (base kernels), `:8707`/`:8717`/`:7585` (helpers), `:17683-17686` (deferral to lift), `:18846`/`:18870` (dispatch), `engine-logsub-parity.test.ts:14048` (gate).
- #109: `doc/findings/rust-port-cat-moving-align-multibranch-2026-10-11.md`; `engine.rs:11974` (internal-node coord-key sensitivity).