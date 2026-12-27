# Rust-port Phase 3→4: feature-parity closeout → retire TS

> # ⛔ SUPERSEDED — DO NOT FOLLOW THIS AS A PLAN
>
> **Superseded 2026-11-22 by `doc/plans/rust-endgame.md`**, which is the authoritative map from HEAD to
> the all-Rust version. That plan carries forward this one's tranches, its R1–R9 enumeration and its risk
> register (its §7 maps every label here to a successor) and **corrects** the counts, statuses and
> mechanisms that had drifted.
>
> **This file is RETAINED for its measurement trail and its per-finding dispositions** — the Tranche-0
> audit table, the T2/T4 batch records, the per-item evidence — which several live findings and CLAUDE.md
> landmarks still cite. ⛔ **It is NOT a to-do list, its `Status: ACTIVE` header is void, and its ordering
> no longer governs.** Read a status here only through `rust-endgame.md` §7.
>
> ⛔⛔ **IN PARTICULAR: the IN-BODY "Next, in order" LISTS ARE VOID — they are the most dangerous text in
> this file**, because they read as an actionable queue rather than as a status claim. ✔ There is exactly
> **ONE** below this banner — `grep -n 'Next, in order'` on this file finds it, inside R1e (*"batch 2 =
> `calibrate-weights` + `import-sidecars` + `build-manifest`;
> batch 3 = `options-spec` + the H3 stderr-layer increment; batch 4 = H5, then `import-manifest`"*),
> reachable because task #195 ("R1e batch 1") is marked completed, so "R1e batch 2" looks like the obvious
> next action. ⛔ **It is not.** That ordering is SUPERSEDED: `rust-endgame.md` §6 puts the stderr/exit-code
> layer (this file's "H3", there **W1-1 + W1-2**) **FIRST, as the programme's first increment**, precisely
> because ✔ **51 of 73 `native-cli-*` suites assert a non-zero exit and not one of those assertions is
> expressible today** — the largest blocked population in the programme, which this file sized at
> "~27 tests over 11 suites" and filed in batch 3. ⇒ **the batch order here is inverted relative to the
> governing plan. Take the first increment from `rust-endgame.md` §6, never from a "Next, in order" line
> here.**
>
> ⚠ **KNOWN-DRIFTED CLAIMS in this file** — named so a reader who lands here anyway is warned. All
> corrections are `rust-endgame.md`'s, with its own commands/`file:line` citations; they are recorded here
> as pointers, not re-measured in this banner:
> - **`engine-logsub-parity` 1012/1012** (opening line, and repeated throughout) — really **1019**.
> - **"~45 native-cli byte-identity gates"** (opening line) — really **73** suites on disk, of which a
>   measured **59** are TS-dependent and **14** TS-free (`rust-endgame.md` §1.2 carries the command).
> - **"Phase-2 perf is mined out … GPU dead"** (opening line) — **contradicted**: `doc/plans/rust-port-optimization-phase.md`
>   is still an active plan with a standing backlog, and `rust-endgame.md`'s **W11** pulls open items
>   (O4b, O5, constant-factor hygiene) out of it onto the critical path.
> - **R1's "the 48 TS-oracle `native-cli-*` suites"** — the by-name enumeration is **incomplete by four**
>   (⇒ 52 named: `tranche0-guards`, `zero-move-weight`, `invariable-zero-generator`, `mixdom-exch-parity`
>   were never folded in), against the measured 59 TS-dependent of 73.
> - **R5's "the 21 Rust-oracle suites — rehome, do not freeze"** — **EIGHT mis-filed, not four**:
>   `options-spec`, `build-manifest`, `loadmodel`, `ordered-edges` have an in-process TS **library** oracle
>   (so they belong in the FREEZE), and `parity`, `move-weights`, `trajectory-hash`,
>   `invariable-zero-generator` are TS-dependent too. `build-manifest`/`options-spec` are **filed in BOTH**
>   R5 and R1e. The R1a/R5 split is wrong in both directions (four suites move each way).
> - **T2.3, T2.6 and T2.7 sit in the open-item bullet list but are SHIPPED** per the records elsewhere
>   (T2.3 = task #146 / the CO-5b final-target + data-informed-CAT batch; T2.6 = Batch B3, where the
>   `--sample-raser` × `batchReattach` and × dated-topology refusals were LIFTED; **T2.7's own text says
>   `✅ SHIPPED`** while the bullet remains in the open list).
> - **The MutSel × reattachMtm SELF-CONTRADICTION:** `:74-76` records the "known divergence" note as
>   **RETIRED** (byte-identical at default weights, seeds 7/11/42, non-vacuous — CLAUDE.md Batch C ④),
>   while T2.9 at `:532` still carries it as a **"★ OPEN FINDING (surfaced, decision pending)"** with a
>   detgemm-hole hypothesis. The retirement is the current record; the OPEN FINDING text is stale.
>
> ⚠ **Not archived yet, deliberately.** `doc/plans/README.md`'s lifecycle rule would move a superseded
> plan to `doc/archive/`, but that move **IS** `rust-endgame.md`'s increment **W10-4c** (Phase E: `git mv`
> + repoint every in-repo reference, with `grep -rn 'rust-port-ts-retirement' doc/ CLAUDE.md` resolving
> only to the archive path as its acceptance criterion). Moving it early would execute a plan increment
> and split it from the reference-repointing it is paired with, while this file is still cited as the
> plan-of-record by three live findings and several CLAUDE.md landmarks. ⇒ it stays here until W10-4c.

**Status: VOID — see the SUPERSEDED banner above. (Was: ACTIVE, opened 2026-10-25.)** The engine + native CLI are bit-identical to TS across the whole
move/model space (engine-logsub-parity 1012/1012 @ 0.00e+0; ~45 native-cli byte-identity gates). Phase-2 perf
is mined out (O2d 2.18× + O2e 1.39× bit-neutral; O2c/O2f `--fast` SIMD; allocs neutral; GPU dead). What's left
before TS can be retired (Phase 4) is **feature parity + test-tier independence** — the gaps a user would LOSE
if TS went away. Grounded in the 2026-10-25 code-verified loose-end map (86 items; this is the yes-blocker
subset, deduped + ordered). Labels on the pending-task list are stale — this is the authoritative list.

## Ordering principle
Correctness/safety FIRST (a silent mis-score is worse than a missing feature — faithful-port rule), then
high-value/low-effort CLI wiring (engine already has it), then engine capability gaps, then the large
orchestration (resume/replica/families/chains), then the test-tier independence that Phase 4 rests on, then
Phase 4 itself. Each increment: port → gate (Audit 0.00e+0 parity + the relevant native-cli byte-identity
or a faithful refusal) → commit.

## Batch B — declarative engine abstractions + the faithfulness repairs they exposed (SHIPPED 2026-10-26)
Four byte-neutral restructurings (engine-logsub-parity 1012/1012 @ **exactly 0.00e+0**; every native-cli
byte-identity gate green under `--reproducible`) plus the fixes the restructuring made visible.
- **Cluster B** `rust/src/engine/move_classes.rs` — `OWNER_CAPS` (14 rows) + `check_owner_caps` replaces
  ~48 hand-rolled `EngineState::new` asserts (6+4 copies of the align/topology conjunctions, 12 verbatim
  `m2_dated_topo` copies, 13 `is_trivial()` copies, the 13-conjunct sliceBranch chain, the `[bool;13]`
  census). Migration test pins each row against the predicate it replaced; messages verbatim. The table
  surfaces two ASYMMETRIES, transcribed as-is (each flip needs its own gate): only RASER constrains
  `batchReattach`; only `summed-out` is absent from the sliceBranch refusal set.  (The RASER
  `batchReattach` half of that first asymmetry was LIFTED in Batch B3 below.)
- **Cluster A** `SubOwnerRef` + `owner_log_prior` (`engine/target.rs`) — one factor dispatch (16
  `sub_factor_core` sites collapsed; `MoveCtx::sub_factor()` replaces the hardcoded `Folded` literals at the
  8 topology + 3 align owner-dispatch sites) and one owner-prior tag dispatch (the two 13-arm "KEEP IN SYNC"
  chains). The prior-fold ASSOCIATION is untouched (task #83). **5 `Folded` literals correctly stay Folded**
  — `recompute_cur_ll_folded` plus `align/moves.rs` 396/479/569/724 (the DECOUPLED BASE inside the
  mixdom/summed-out/CAT/branch-site realign folds, which run with that owner RESIDENT). `MoveCtx.sub_owner`
  zeroes `cat`/`branch_site_omega` (also a borrowck constraint — `SubOwnerRef` has ONE lifetime) and `tkfdp`.
- **NEW named gap (tkfdp):** `tkfdp` declares no move restrictions at all, so `--sample-tkfdp --tkfdp-realign`
  reaches `align_branch_move` with the TkfDp factor resident while the realign's `new_ll` is scored on the
  base `Folded` fold and `cur_ll` is the TkfDp factor — an inconsistent logHR. Preserved exactly (the batch
  is byte-neutral), NOT fixed. Either give tkfdp a capability row or route the align target through the
  owner dispatch — with a gate either way.
- **Clusters I + E, the flag surface:** see the T2.9-b / T2.9-c entries below and `native-cli-owner-caps.test.ts`
  / `native-cli-flag-surface.test.ts`. Highlights: two raw engine PANICS (exit 101) became correct behaviour,
  the fictitious "codon-model slideNode defect" is retracted, MutSel × slideNode + slideNodeAlign are wired,
  and the ten undefined TS `mcmc` flags now get `-q/--quiet` + boolean `--gpu` implemented and eight named
  refusals.
- **Blocked on a TS-side bug (new):** `--time-tree` × MixDom / summed-out-MSA. The engine supports it (the
  Cluster-E blanket asserts are gone) but TS throws `withIndelOrdering(mixdom): the 'indel.ordering' slot is
  unset` / `withAncestralSeqs(...): the 'ancestral.sequences' slot is unset` — the Mode-2
  auto-seeded-plugin clash fix (`ts/mcmc-runner.ts:3951-3977`) re-seeds a term whose DECLARED `stateSchema`
  slots are missing but does NOT cover the WRAPPER-owned slot. The native CLI refuses the composition by
  name; `native-cli-owner-caps.test.ts` pins the TS throw too, so the gate fails the moment TS is fixed.
  **Fixing the TS seeding is a Tranche-0-grade item** (it is a hard crash on a documented composition).

## Batch C — the 7 ACTIVE audit bugs, each killed as a CLASS (SHIPPED 2026-10-26)
A 4-detector audit returned 80 findings (7 active, 37 latent).  **Every active one was a hand-maintained
list or a per-call-site human choice that had drifted**, so each fix replaces the mechanism.  Full detail in
`CLAUDE.md` "Rust-port Batch C"; the items that change the PLAN:
- **① C-mixture plain-model refusal — the real-generator fix is now a NAMED, BLOCKED increment.**
  `model.rs model_spec`'s C-mixture placeholder zero `q` was reachable and silently mis-scoring (plain
  `-m lg-c10.json` ⇒ a different tree from TS, exit 0; `--gtr` ⇒ a Rust panic; `marginal-likelihood` ⇒
  `-inf ± NaN`, exit 0).  It is now refused by name at all three leak sites via one shared
  `require_profile_mixture_owner` (allow-list `--sample-cmixture` | `--sample-tkfdp`).
  **★ B3 Phase 2 UNBLOCKED the seam** (`SubSpace::profile`), but this plain-model path still needs its own
  increment (install a cmixture resident with NO owner, using the LOADED raw `class_q_raw`, and SUPPRESS the
  owner prior) — deferred by name.  Original note:
  **Building the real generator is blocked on the SAME seam as the `--sample-cmixture` known divergence:**
  the engine's `(alphabet,q,pi)` triple holds ONE A×A matrix, `MixtureCfg` is strictly a RATE mixture (one
  shared π — `build_smide_emission_tables` reads it), and per-class `(Q_c,π_c)` lives only behind
  `PeelSpec::profile_mixture` / `PeelBlock::OwnQ`, which the align/topology PROPOSAL cannot reach.
  So the profile-mixture proposal-emission port now unblocks THREE things at once: the
  `--sample-cmixture` default-weight parity case, the native `fixed_topology`/`fixed_alignment` narrowing
  for cmixture, and this plain-model path.  When it lands, the measured wire recipe is: raw per-class
  `class_q` (the `build_gtr_q` round-trip is **3.7e-7** off for lg-c10, not a ULP), raw file `weight`s (NOT
  `getClassWeight(c)`), per-class `rootprob`, and a way to SUPPRESS the cmixture owner PRIOR (TS's plain
  path registers no term, and the prior does not cancel through a K-trial `logSumExp` — the Class-E pattern).
- **④ RETIRED a stale "known divergence" note:** MutSel × reattachMtm at DEFAULT weights is native==TS
  byte-identical (seeds 7/11/42, non-vacuous).  The `OWNER_CAPS` `mutsel` row message and
  `native-cli-mutsel-topology.test.ts`'s header both claimed an open K=4-MTM divergence; they are stale.
- **⑤+⑦ `OWNER_CAPS` gained TWO latent-state carry bits** (`carried_across_replica_blocks`,
  `captured_in_snapshot`) feeding `pub fn replica_uncarried_owner` / `resume_uncarried_owner`.  **A new
  owner must now declare both** — that is the one new obligation for anyone adding a substitution owner.
  Carrying `--sample-raser-persite` / `--sample-tkfdp` / `--summed-out-msa` state across a block/resume
  boundary (so the refusals can be lifted) is DEFERRED-BY-NAME; `MoveChainOut` already produces the values
  (`final_site_nu`, `final_tkfdp_*`, `final_ancestral`), only the `Snapshot`/`RungCarry`/`resume_*` plumbing
  is missing.  NB `run_fp` (the run-identity fingerprint) also omits those three flags.
- **⑨ `recompute_cur_ll_folded`/`_owner` collapsed to one `recompute_cur_ll`** — if a future increment adds
  a resume restore for a new owner, there is no longer a folded-vs-owner call-site choice to get wrong.
- **★ A pre-existing cross-test race on the process-global `ExecMode` was found and fixed** (the
  `EXEC_MODE_TEST_LOCK` comment-discipline had drifted; `ExecModeGuard` makes it RAII).  Relevant to the
  INC-O3 numerics-reordering work, which will add more mode-sensitive tests.

## Batch B3 — the PROPOSAL-SPACE seam: ObsTable carries its `aug`; the base-A-vs-m·A crossing is a type error (SHIPPED 2026-10-27)
Two byte-neutral restructurings that finish what Cluster D started, plus the refusal its measurement
unblocked.  Detail in `CLAUDE.md` "★ B3 — the PROPOSAL-SPACE seam".
- **Step 1 — ONE canonical `C`.** `MixtureCfg::peel_blocks()` (== `PeelSpec::blocks.len()`) is now the sole
  provenance of the block count; the config-time STRUCTURE-flag expression in `run.rs` is DELETED.  The
  gaps-as-missing table is DERIVED at `peel_blocks()` (`ObsTable::rederive_blocks`, hooked on
  `recompute_cur_ll`).  `ObsTable` gains a PRIVATE `aug` + `src: ObsSource` (`Legacy`/`Iupac`/`Compound`/
  `Supplied`), settable only by a deriving ctor, so `build_felsenstein_params_spec` asserts plain EQUALITY
  — closing the "table wider than the spec" direction that used to reach the kernel.
- **Step 2 — `SubSpace` + `TargetSpace`/`ProposalSpace`/`PeelSpaces`** (Cluster D's `PeelTables` folded in
  and deleted).  `prune_graft_align_forward` loses its `q`/`pi`/`scorer_q`/`scorer_pi`/`mix` params;
  `MoveCtx.tables` → `MoveCtx.spaces`.  Three crossings became compile errors (verified adversarially).
- **★ Corrects Batch B / Cluster D's conclusion and its ASYMMETRY note** ("only RASER constrains
  `batchReattach`").  Both of Cluster D's measured panics were the SAME obs-table crossing at the two call
  sites its newtype did not reach (`candidate_logits_for_host`, `score_dated_edge_exact` — both still took a
  loose `&ObsTable`), NOT a "further, independent" m·A plumbing gap.  **`--sample-raser × batchReattach`
  is LIFTED** (byte-identical to TS over 9 non-vacuous configs; gate `native-cli-raser-bmtr.test.ts`).
  **`--sample-raser × Mode-2 dated topology` stayed refused** on a surviving ONE-ULP
  derived-branch-length residual vs TS — **★ CORRECTED and LIFTED by B3 steps 3-5 below: that residual was
  NOT RASER's.**
- **Lesson for future seam work:** a newtype closes a crossing only at the call sites that TAKE the newtype.
  Audit the sites still taking the raw type before concluding "the table was not the only blocker".
- **Steps 3-5 SHIPPED in the follow-up batch below.**  (Original note: "NOT done, Phase 2 by directive" —
  steps 3-5 of the seam ladder, the `MixtureBlock`→`PeelBlock`
  proposal-builder change (which would make the C-mixture proposal expressible, i.e. unblock Batch C ① and
  the `--sample-cmixture` known divergence — an approved BEHAVIOUR change needing its own batch + backstop),
  the `state.rs` inline-owner-list replacement, and giving `prune_graft{,_align}_forward` a `SubFactor`.


## Batch B3 Phase 2 — steps 3-5: the proposal space can be a PROFILE mixture; C-mixture WIDENED; a live dated bl-derive defect FIXED (SHIPPED 2026-10-27)
Phase 1 bound each generator to its obs-table.  Phase 2 finishes the ladder, and the measurement it forced
corrected the batch's own two headline claims.  Detail in `CLAUDE.md` "★ B3 Phase 2".
- **Step 3 — `SubSpace` gains `ProfileMix` + ONE canonical `peel_spec()`.**  `MixtureCfg` is strictly a RATE
  mixture (one shared π, rate-scaled classes), so a `SubSpace` could not describe a PROFILE mixture's
  per-class `(Q_c, π_c)` at all; per-class π lived only behind `PeelSpec::profile_mixture` /
  `PeelBlock::OwnQ`, unreachable from the proposal.  `SubSpace::peel_spec()` is now the SOLE
  `(q, pi, mix, profile) → PeelSpec` derivation (nine call sites had each re-decided it with their own
  `if mix.is_trivial()` ladder), and **two duplicate per-block generator builders are DELETED** —
  `align/kernels.rs block_log_exp_at` and `carried_clv.rs scaled_rev`, both of which knew only
  `Invariant`/`Scaled` and so were structurally incapable of a per-class generator.  Every proposal-side
  entry point now takes a space.
- **Step 4 — `MoveCtx.scorer_q`/`scorer_pi` DELETED.**  They held the base-vs-current PROPOSAL selection
  under a name that said "the `-m` base", which is exactly how `605c761e`'s bug happened.  One spelling
  now: `spaces.proposal()`.
- **Step 5 — the WEIGHT side had the identical defect**, so `history_weight_target`,
  `prune_graft_forward` and `log_lh_prime` take the `TargetSpace` and peel via a new
  `log_sub_history_space`.  `make_peeled_log_sub` likewise.
- **★ `--sample-cmixture` × align/topology WIDENED** (the approved widening).  TS has no cmixture disable
  block, so TS runs alignSubtree/alignBranch/alignNode/reattachMtm at the DEFAULT 5/3/3/4 while the native
  zeroed all four.  Now byte-identical to the TS CLI across **29 non-vacuous configs** + per-move isolation
  (the three that used to diverge — alignNode, alignSubtree, reattachMtm — included) + C=20 + the
  non-default movers + BMTR.  Gate `native-cli-cmixture-moves.test.ts`;
  `native-cli-default-weights-parity`'s cmixture row re-baselined `known-divergence` → `parity`.
- **★ A LIVE faithfulness defect found and fixed in an ALREADY-SHIPPED config.**
  `time_valid_slide_move`'s accept arm re-derived EVERY branch length from (times, rates); TS re-derives
  none in Mode-2 (only its time-tree term-ops do, which `with_mode2_bl_proposal` already mirrors).  An
  ALIGN move in Mode-2 rewrites the edges it re-splits as `(l_a+l_b)−l_a`, a few ULP off the exact product;
  TS keeps that, the blanket re-derive silently "repaired" it.  Symptom: a TRANSIENT ~1-ULP difference in
  ONE leaf's output branch length that HEALS at the next Mode-2 term-op accept — bisected to the iteration
  (seed 11: dated MTM accepts at 150 ⇒ divergence; upDown accepts at 152 ⇒ gone).  Affects **plain
  `--time-tree` + dated topology**, which is shipped and was gated only at 80 iterations — outside the
  window.  Gate `native-cli-dated-bl-derive.test.ts` (forces dated accepts + topology changes + realign
  traffic, and pins the bisected window edges).
- **★ PLAN CORRECTION — the dated residual was NOT RASER's**, which was the sole stated reason
  `--sample-raser × --time-tree` stayed refused.  It reproduces with NO owner.  With the engine fixed,
  `--sample-raser × --time-tree` is byte-identical over 45+ non-vacuous configs, so the refusal is
  **LIFTED** and the `raser` row now refuses NOTHING (`TopoSet::ALL`).
- **★ A separate PRE-EXISTING defect class, found reviewing the step-5 diff: `--summed-out-msa` × a
  substitution owner.**  `summed-out` installs a substitution OVERRIDE but declares
  `owns_substitution: false` (TS likewise leaves `ownsSubstitution` unset), so the owner
  mutual-exclusion census does not separate it from a real substitution owner.  Measured, all
  pre-existing: `--summed-out-msa --sample-cmixture` native ≠ TS (step 5 MOVED it ⇒ now **refused by
  name**), `--summed-out-msa --gtr` native ≠ TS (unchanged), `--summed-out-msa --gamma 4` PANICS natively
  while TS exits 0 (the open question Cluster H flagged), `-m lg.json --summed-out-msa` crashes TS.
  **→ a named Tranche-0 increment**: decide whether `summed-out` declares `ownsSubstitution` (a TS-side
  modelling call), then either compose correctly or refuse the whole class.  **PARTLY DISCHARGED by Batch H
  (2026-10-29):** the `--summed-out-msa ×` substitution-claimant class is now refused BY NAME (gated in
  `native-cli-combination-matrix`), the historical exit-101 panics on `--gamma`/`--sample-indel`/
  `--sample-raser` are GONE, and the `--gtr` refusal's reason is recorded (the summed-out ancestral density
  reads the FOLDED generator `params.sub`; lifting it needs that density to read the resident generator).  The
  `ownsSubstitution` DECLARATION question is still open.
- **Lesson:** a "known residual" attributed to an owner must be re-measured WITHOUT the owner before it is
  recorded as that owner's blocker.  Both of this batch's lifted refusals were held by a defect that had
  nothing to do with the owner named in the refusal message.

## Batch H — the OWNER-COMPOSITION sweep: 650 native-vs-TS cells at DEFAULT weights (SHIPPED 2026-10-29)
Finding: `doc/findings/owner-composition-sweep-2026-10-28.md`.  Motivating observation, generalised from the
Batch-B3 summed-out discovery above: **an owner's own gate passing says nothing about its compositions.**
Engine numerics UNCHANGED (engine-logsub-parity 1012/1012 @ exactly 0.00e+0).  **No cell was a numerics bug** —
every one was a convention RESTATED by a human instead of DERIVED from one source, i.e. Batch C's finding
reproduced.  Highlights (full list + 10 class patterns in the finding):
- **7 SILENT WRONG ANSWERS** (both tiers exit 0, outputs differ) fixed, the largest being ONE mechanism at 11
  call sites: a move site RE-SPELLING `engine_likelihood`'s indel or trait factor by hand ⇒ a WRONG STATIONARY
  LAW.  Killed by `EngineState::indel_factor()` + `MoveCtx::trait_ref` threading, guarded by SOURCE-TEXT cargo
  tests (`engine/state.rs mod factor_source_guards`).  The other six: gapped-codon ingest (`is_gap_token`
  matched one-char tokens only), IUPAC ingest (base-alphabet residue resolution), the modelless run
  (`-m` defaulted to `jc69`), `--replica --swap-interval < --thinning` (an unported TS normalisation), and
  electric-monk output rendering.
- **4 PANICS** → correct behaviour or a named refusal, each as a mechanism: the composition census HOISTED
  above every model-derived seed; the unbounded `bo_code >= 67` catch-all BOUNDED; the owner × mixture guard
  keyed off the STRUCTURE flags (Batch-C item ⑧, found reachable); the CLI refusals DERIVED from `OWNER_CAPS`
  (`owner_caps_refusal`).
- **3 UNFAITHFUL-PERMISSIVE gaps mirrored** (`--checkpoint × --adapt-weights`, `× --time-tree`, a
  non-conforming `--constraint`) and **5 undefined flags** named — the `mcmc` flag-surface claim in CLAUDE.md
  was stale by six flags.
- **NEW declarative bit `OwnerCaps::composes_with_trait`** → `{mixdom, mixdom-sampled, summed-out} ×
  --trait-ctmc` refused by name (their carried targets are not the additive `logSub+logIndel+logTrait` sum, so
  the trait factor was dropped and then clobbered — measured as a CONSTANT 14.9491-nat offset / ~100 nat).
  ⚠ **SUPERSEDED 2026-12-27 — the composition is PORTED** (port-debt I-21): all three are byte-identical
  to the reference and the bit is `true` for every row.  The magnitudes quoted here were measured twice
  more and were wrong both times before settling at a CONSTANT `-2.77996264317232`; the structural fact
  the bit was doubling for now lives in `OwnerCaps::owns_both_factors`.  Read the I-21 record, not this
  bullet, for the current state.
- **★ A refusal message that ASSERTED a parity fact was false on both conjuncts** (electric-monk +I+Γ); with
  the real cause fixed the composition is byte-identical, so the refusal is **LIFTED**.  Rule now gated: a
  deferral message asserting a measured parity fact needs a test that fails when the fact stops holding.
- **Lesson for the remaining tranches:** `-o` is the WRONG instrument for a scoring defect
  (`--mixfrag --gamma 4` was `-o`-identical for 200 iterations while 51/60 TRACE rows differed).  Compare
  `--trace` at `--thinning 1`, run past every default adaptation interval (`--adapt-weights-interval` is 200),
  and assert non-vacuity off TS's acceptance table.

## Batch H2 — the owner-composition FOLLOW-UP pass (SHIPPED 2026-10-29)
Finding: `doc/findings/owner-composition-sweep-followup-2026-10-29.md`.  Batch H's own cells, RE-MEASURED
against the shipped fix.  Engine numerics unchanged; a 23-config byte-neutrality sweep (`-o` AND `--trace`)
is 0/23 for every restructuring in this batch.  Three more defect shapes, each killed as a mechanism:
- **★ A RESTATED CONSTANT behind an owner-INDEPENDENT silent wrong answer on a flagship flag.**
  `indel_h` read `1/LAMBDA` (the MODELLESS 0.05) while TS reads `1/params.indel.lambda` (the MODEL's λ) ⇒
  h = 20 vs 100 with `-m lg.json`, and `−h·Δλ` does not cancel in the accept delta, so the rateScale axis
  occasionally FLIPPED an accept.  Two of three consumers DERIVED the triple, the third restated it; now one
  `(init_lambda, init_mu, init_r)` producer.  The reported "mixfrag" and "tkfdp" axis-5 findings were both
  this one defect.  ★ NOT the engine, NOT the σ adaptation (the handover said both) — isolating the axis puts
  the first divergence at trace line 9-17.
- **★ A TERM-OP ORDER divergence behind BOTH tkfdp silent wrong answers.**  tkfdp's ops (109-111) were pushed
  into `term_axes` AFTER the Mode-2 (19-34), trait (104-107) and ancestral (108) ops, while TS registers
  `columnCRPCap2` 20th — BEFORE `traitCTMC` (25th) and the Mode-2 terms (26th-29th).  The pool order IS the
  `selectMove` order.  ONE block moved; `--sample-tkfdp --time-tree --yule` and `× --trait-ctmc` are now
  byte-identical and highly non-vacuous.  It never bit before because substitution owners are almost all
  MUTUALLY EXCLUSIVE, so the intra-owner push order is normally unobservable.
- **Three more engine asserts got a DERIVED graceful mirror** (Pattern 6 again).  `owner_caps_refusal` now
  mirrors the WHOLE capability row, not just `check_owner_caps`, pinned by a source-text guard
  (`the_cli_mirror_covers_every_capability_assert`) over `CAPABILITY_MIRRORS`; plus two NEW declarative bits,
  `composes_with_extended_leaf_obs` and `allows_local_envelope`.  `--mixdom --sample-indel`, IUPAC input × the
  m·A owners, and `--sample-cat --local-envelope` were all exit **101**.
- **Two hand-maintained lists that had drifted BOTH ways.**  (a) `fixed_topology`/`fixed_alignment` were bound
  ~1300 lines BELOW the `mode2_json` dated-weight write, so the forcing never reached the Mode-2 movers while
  TS ZEROES them and runs — six owners now byte-identical, with a no-owner non-vacuity control.  (b) The
  13-term electric-monk OR-list omitted `--sample-raser-persite` (⇒ panic) and refused `--sample-cat` /
  `--partition` (⇒ measured byte-identical); both replaced by declarative bits.
- **`--samples` silently dropped the `#=GF param.unsimulable` marker** (zero `unsimulable` hits in
  `rust/src/`).  TS `posterior-predictive` REFUSES a trace carrying it, so the native file lost that guard.
  Now DERIVED from the embedded `plugin_descriptors.json` (`factorComposition` ⇒ the 20 factor plugins, in
  registry order).  `-o` can NEVER see this one.
- **`--partition-model unlinked-gtr` on a SPARSE base Q was a silent no-op** (exit 0, a plausible 448-byte
  file, ONE distinct trace triple in 20 iterations) where TS dies loudly.  Refused by name; two controls prove
  the premise is SPARSITY and are gated.
- **Four Pattern-8 message corrections**, each a refusal asserting a false or stale fact: the
  `--summed-out-msa` `--invariable` reason (pre-Pattern-5) and `--sample-indel` reason (λ/μ/r ARE live in
  `summed_out_ell`), the `--final-target` "TS throws" claim (false for exactly `--sample-cmixture`), and the
  `--samples` "v1 supports FIXED-parameter runs" premise (met by `--mixdom`).
- **★ AN AUDIT-TIER FRAGILITY, newly named.**  `MoveCtx::target_likelihood` must be `#[inline(always)]`: with
  a plain `#[inline]` hint, 2 of 23 configs shift (`--branch-omega`'s trace logL by ~2 NATS from iteration 3).
  Bisected to the CALL FRAME, not the arguments.  So Audit bit-identity depends on an LLVM inlining decision
  under `engine_likelihood` — a refactor can shift Audit bytes without touching a formula.  Guarded;
  root-causing the specific non-reassociation-safe operation is a NAMED follow-up.
- **★ A plan-correction worth carrying forward (it cost a passing gate):** broadening a guard's PREDICATE is
  a behaviour change for EVERY row and must be re-measured row by row.  Merging "gaps-as-missing wildcard"
  and "extended leaf index" into one bit narrowed `--sample-tkfdp`, whose gate fixture uses `*` placeholder
  rows.  Split into two measured bits.
- **The declarations Batch H's §4 was missing** are now in the follow-up finding's §5 (12 items), including
  the three undeclared `--summed-out-msa` narrowings (`--gamma`, `--invariable`, `--sample-indel`) — for all
  three, TS is the SUPERSET and the refusal is a real port gap, re-measured with the guards lifted.

## Tranche 0 — correctness / anti-silent-mis-score — ✅ 18 of 20 SHIPPED (2026-11-01), 2 DEFERRED-BY-NAME

> **★ AUDITED + FIXED + GATED 2026-11-01.** `doc/findings/tranche-0-guard-audit-2026-11-01.md` is the
> authoritative record: **277 `die()` guards examined** (this plan's "~137" estimate was low by 2×) across
> three shards, **20 DANGEROUS**, now **18 resolved / 2 deferred-by-name** — see that doc's disposition table
> and its PLAN CORRECTIONS block. The fix landed as four commits, each measured native-vs-TS at DEFAULT move
> weights, 400 iterations, on BOTH `--trace --thinning 1` AND `-o`, gated by
> `ts/__tests__/native-cli-tranche0-guards.test.ts` (53 tests) + 3 cargo tests in `commands/mcmc.rs`.
> The audit cost ~2M tokens, so do NOT re-run it. The `wip/tranche-0-partial-ungated` branch is superseded
> (and its "it compiles" claim was false — 42 errors).
>
> **What shipped, grouped by MECHANISM** (each fix replaces the conflation, not the instance):
> 1. **Flag PRESENCE vs flag VALUE.** `has_gamma = gamma >= 2` / `mss_on = … >= 1` made a degenerate-but-
>    parseable value VANISH. `gamma`/`sample_mutsel_sites` are `Option<usize>`; presence feeds the census,
>    the VALUE is guarded separately. **`--gamma 1` is IMPLEMENTED** (byte-identical native==TS; it was 400 of
>    401 trace rows differing) — see PLAN CORRECTION 1 in the finding for why refusing it would have been wrong.
>    `--gamma 0` / `--sample-mutsel-sites 0` refuse with the reference's own messages. Same split in
>    `marginal-likelihood`, which carried a second copy of the literal.
> 2. **A validator with ZERO callers is a dead guard.** `MixFragMixture::validate()` is now called at the
>    `--mixfrag`/`--sample-mixfrag` file read, with its four messages rewritten to TS's text (digit-identical).
> 3. **One bool standing in for two different reference move sets.** `ELECTRIC_MONK_DISABLED_MOVES` is
>    deliberately NARROWER than `FIXED_ALIGNMENT_DISABLED_MOVES` (it keeps `timeValidSlide`); the two forcings
>    are now separate bindings.
> 4. **A cross-class scalar applied at 3 of ~87 term-op wires.** The four `C_class` scalars are bound before
>    the first owner wire and applied per an explicit class map censused off the TS operator declarations.
> 5. **A missing arity check, made structural** (inside `resolve`, so a taxon set cannot reach
>    `monophyly_clades`/`calibration_specs` without one).
> 6. **A hand-maintained ALLOW-LIST where a DENY list was needed.** The `--checkpoint`/`--resume` run-identity
>    fingerprint is DERIVED from `serde_json::to_value(&cmd)` minus a 19-key DENY list (TS's own 17 + the three
>    native-only output sinks), so a new flag is covered by default. It had named 121 of 382 fields.
> 7. **The Mode-2 unset-slot TS-throw class, third instance** — trait × `--time-tree` refused by name with the
>    TS throw pinned; plus the MASCO × trait-CTMC collision ported in TS's own guard order.
> 8. **The #43 alignment-blind column-cache shape, at its 2nd and 3rd instances** — fixed in TS
>    (`rate4site.ts` live, `codon-site-omega.ts` + `raser-persite.ts` pre-emptively), a DB-neutral readout.
> 9. **Two DECLARED narrowings** replacing silent drops: `--adapt-weights` × an untracked move (predicate
>    derived from the same `tracked` table) and `--replica` × five dropped readout flags.
> 10. **The reference's length-cap carried likelihood** — a finite `--max-branch-length` is refused by name
>    (TS keeps the ACCEPTED proposal's `currentLL` after a cap reversion; the native is the correct tier), with
>    the discriminating equality PINNED so the refusal fails when TS is repaired.
>
> **⛔ GATE BLINDNESS REPAIRED, not just worked around.** Every one of the 20 was invisible to a passing gate,
> in four distinct modes, each now a cell: a COUNT FLAG only ever exercised at a typical value (13 suites pass
> `--gamma`; not one ever passed K=0 or K=1); a FILE-VALUED flag only ever exercised at its bundled default;
> a CLASS-WEIGHT lever pinned to its neutral value BY CONSTRUCTION in a two-hop gate; and a missing
> CROSS-PRODUCT cell. Plus one outright repair: `native-cli-tuning-flags.test.ts` carried a
> `max-branch-length` PARITY cell whose own comment admitted "the cap may not bind in 60 iters (non-vacuity
> not asserted)" — a parity claim whose feature never fires asserts nothing; it is now a refusal cell.

- **T0.1 trait × bl-prior/Mode-2/2nd-family (#101) — HALF SHIPPED, half DEFERRED-BY-NAME.**
  The UNFAITHFUL-PERMISSIVE half is CLOSED: trait × `--time-tree` (native exit 0 with a 401-row trace where
  TS crashes) is now refused by name with the TS throw pinned. The remaining half is a MACHINE-PRECISION
  CANARY (`maxHRΔ = 3.553e-15`; `-o` and all 1200 trace rows byte-identical on both tiers at the CLI), with
  the root cause PROVEN by the probe — a two-part patch drove all 12 engine cells to exactly 0.00e+0 and
  reverting either part reintroduced the residual:
  (a) `engine/target.rs apply_score_accept` (the treeScale/branchSlide accept path, 2 call sites at
      `state.rs:2744/2766`) receives `trait_ref` and uses it ONLY for `engine_likelihood` — it never adds
      `trait_prior` after the `log_bl_prior` term, although the comment directly above it states that exact
      failure mode for `owner_prior` (adversarial-review Finding 1, fixed for `owner_prior`, never extended);
  (b) the 6 trait term-op arms (codes 104/105/106/107 at `state.rs:5128/5130/5152/5154/5175/5177`) and
      `log_prior_full` (`state.rs:1506`) fold trait BEFORE bl, i.e. `(E+T)+bl`, while TS's `sumPrior` is a
      FLAT LEFT-FOLD in CLI registration order — `exponentialBranchLength` at `run-analysis.ts:1220` BEFORE
      `traitCTMC` at `:1240` ⇒ `(E+bl)+T`. Load-bearing only once a THIRD nonzero family is present.
  SAME CLASS, suspected not measured: the +I/+Γ arms (codes 12/13), `param_prior_const` (`state.rs:2193`,
  which seeds every Mode-2 dated accept arm), and the four K=1 topology movers at `topology/moves.rs:67-68 /
  1052-53 / 1147-48 / 1220-21`, all of which add `owner_prior_const` but not trait.
  TURN-KEY SCOPE — **REVISED 2026-11-05 by a read-only FoldOrder phase that re-derived the fold order and
  enumerated every site from the code. It CORRECTED this entry twice; the corrections are the reason the
  batch was not simply re-run.** (a) and (b) above are CONFIRMED verbatim against current code (line drift
  only: the `apply_score_accept` call sites are `state.rs:2751/2773`, the trait arms `:5135/5137/5159/5161/
  5182/5184`, `log_prior_full` adds trait at `:1513` then bl at `:1514`). Three independent confirmations
  that `(E+bl)+T` is the right target: TS's flat left-fold, the §A5 describe header
  (`engine-logsub-parity.test.ts:20797-20800`, which names this exact deferral), and — **prior art this
  entry failed to cite** — `realign_prior_delta` (`align/moves.rs:156-164`), which ALREADY implements
  `engine_prior(…bl…) + trait_c` with the #83/Class-E rationale in its doc comment and is gated at 0.00e+0.
  **That is the pattern to copy.**
  ⛔ **CORRECTION 1 — the "drift-proof shape" DOES NOT DO WHAT THIS ENTRY CLAIMED.** Threading `trait_c`
  through `full_prior_from_param` makes the omission a compile error at its OWN call sites, but it does
  **NOT** "sweep in the suspected sites above": there are **77 inline `engine_prior(…bl…)` folds** — 73 in
  `state.rs` (from `:4168`) and 4 in `topology/moves.rs` (`:727/740/803/815`) — seeded by
  `param_prior_const` (`state.rs:2200-2213`), which never call `full_prior_from_param`. A genuinely
  drift-proof mechanism must add the trait argument to **BOTH** `full_prior_from_param` **AND** the
  `param_prior_const` / `mode2_log_prior_onto` seed path, or route those 77 folds through one helper.
  ⛔ **CORRECTION 2 — the call-site count is 94, not 88** (90 `state.rs`, all inside `run_move` across 44
  arms, + 4 `align/moves.rs`); `dispatch.rs:1002` is the DEFINITION, not a call. The old count discounted
  the 6 trait arms, which **must** be edited — see the hazard below.
  ⛔ **DOUBLE-COUNT HAZARD:** the 6 trait arms already fold trait into `pp_no_bl`, so they must **DROP** it
  there when they gain `trait_c`, or trait is added twice.
  ⛔ **DO NOT TOUCH (each verified, with the reason).**  ⚠⚠ **ONE ENTRY OF THIS LIST IS STALE AS OF
  2026-12-27 and is corrected in place rather than deleted, because the gap between what it promised and
  what the code does is the thing worth reading.**  It said `mixdom_realign_fold` and
  `summed_out_realign_fold` *"pass literal `None` trait … `OwnerCaps::composes_with_trait = false`
  REFUSES `--trait-ctmc` for both owners"*.  ✔ That premise was FALSIFIED by porting the composition
  (port-debt I-21): both folds now pass `trait_ref` into their KERNEL half (and deliberately NOT into the
  hook's `baseOwnedLL` — see the I-21 record for the reference lines that settle the split), and
  `composes_with_trait` is `true` for every row.  ⛔ The folds still hardcode `priorDelta = 0.0`, which is
  the part this note is about and which is UNCHANGED.  The two sites remain allow-listed in
  `TRAIT_NONE_ALLOWED_FNS` / `RESIDENT_FOLDED_ALLOWED_FNS`; `apply_score_accept_mixdom` / `_summed_out` (`target.rs:532/569`) are the
  SIBLING branches selected immediately before the `apply_score_accept` call being fixed and take no
  `trait_ref` — a "uniform" family-wide edit would wrongly catch them; `recompute_cur_ll` is a LIKELIHOOD
  recompute, not a prior site. ★ But the PRIOR sites inside `cat_realign_fold` (`:675/679`) and
  `branch_site_realign_fold` (`:832/835`) **SHOULD** get `trait_c`, and must get the **SAME** `trait_c` on
  both sides: it cancels in exact arithmetic but not in `(a+c)−(b+c)` float, so dropping it "because it
  cancels" is precisely the Class-E error this item exists to fix. Their non-telescoped two-base-eval
  structure is load-bearing and must not be restructured.
  ⚠ **GATE-AUTHORING REQUIREMENT (this would have silently defeated the gate):** the §A5e harness must push
  `priorTerms` in CLI order `[indelRatesPrior, exponentialBranchLengthPrior, traitCTMC]`, because `sumPrior`
  folds in ARRAY order — a wrong harness order reproduces the bug INSIDE the gate and makes it pass against
  a wrong engine. The gate is confirmed absent and genuinely new coverage: §A5/A5b/A5c/A5d all run base
  TKF92 with no bl-prior and no indel sampling, so the six co-active cells (trait × bl-prior, trait ×
  bl-prior × `--sample-indel`, each on DNA-4/protein-6/8 at N=120) are new.
  ⚠ `topology/moves.rs:67-68 / 1052-53 / 1147-48 / 1220-21` place `owner_prior_const` AFTER bl where
  `log_prior_full`/`apply_score_accept` place it BEFORE — a pre-existing inconsistency, inert while owner
  and bl are never both nonzero there, byte-neutral for the trait substitution, and **not to be "tidied"**
  (that is an ungated reorder).
  NOT TAKEN in the 2026-11-01 or 2026-11-05 batches: a 1-ULP canary with no CLI-observable effect did not
  justify a 94-site engine change plus a 77-site seed-path change validated by a harness authored in the
  same pass. An ungated partial attempt is quarantined on `wip/t01-trait-fold-ungated` (`c8fd216b`) —
  **DO NOT MERGE**; it predates Correction 1, so its mechanism is incomplete.
- **T0.2 Dirichlet boundary (#102) — DEFERRED-BY-NAME, and the DB question is SETTLED BY PROOF (not by a
  statistical gate).** ★ The probe's decisive finding INVERTS the issue title: **no silent detailed-balance
  break exists anywhere.** The 15 guarded TS sites and all 13 Rust arms reject on a predicate over the
  UNORDERED pair {x, x'} — the guard fires iff `Δ = logDir(x|κx') − logDir(x'|κx)` is non-finite, the reverse
  ratio is exactly `−Δ`, and non-finiteness is invariant under negation — hence a SYMMETRIC support
  restriction, DB-preserving by the same lemma Extension I's `candidateFilter` uses. The ONE unguarded site
  (TS `trait.exchMove`/`freqMove`, `ts/phylogeo/trait-ctmc.ts:198`) produces `+∞` or `NaN`, and since
  `logDirichletDensity` returns `-∞` for ANY α at an exact zero the accept becomes `NaN`, which the runner
  turns into a HARD THROW — a reachable ABORT, not a wrong answer. Rust guards that site; TS does not, so
  what remains is a FAITHFULNESS divergence (TS aborts where Rust cleanly rejects) plus a shape cleanup:
  R1 one shared `dirichletProposalLogHR(xCur, xNew, αCur, αNew)` helper (byte-neutral at 15 of 16 TS sites
  and all 13 Rust arms; deliberately NOT byte-neutral at the trait site, which is the point), and R2 the
  project's existing SYMMETRIC-CLAMP precedent — `α_i = max(κ·x_i, 1e-300)`, the same constant
  `subSimplexBlockAlpha` already uses — applied at the two sites with no floor (CAT, partition), which also
  removes TS's `sampleGamma: shape must be positive` abort (a second tier divergence: Rust's
  `sample_dirichlet([100,0,0])` returns `[1,0,0]` and does not panic). Leave the trait site's existing 1e-12
  floor alone so its gated trajectories are untouched. Also FLAGGED by the probe, unfixed: the conjugate
  `siteOmega/siteNu/mutselSites.weightGibbs` draws are `kind:'gibbs'` with `logHR: 0`, so they accept
  DETERMINISTICALLY and a zero draw would enter the state unchecked — unreachable at the default δ=1
  (P ≈ exp(−744)) but LIVE below δ ≈ 0.02, which is CLI-exposed (`--site-omega-conc`,
  `--raser-persite-conc`, `--mutsel-sites-conc`, `--partition-conc`).

## Tranche 1 — high-value, low-effort CLI wiring (engine already has it)
- **T1.1 `--weight-timevalid-slide[-mtm]` — ✅ SHIPPED (c81b1ee2, 2026-10-25).** Wired into the Mode2Wire
  (class-weighted by C_topology) + clean exit-1 guards (no --time-tree / --strict-clock); native-cli byte-identity
  gate 7/7 (single/MTM/both/class-weight-2/serial + 2 refusals). A real injection-branch-skip bug was caught
  by the gate (base returned directly for plain --time-tree) and fixed. Original scope below for reference:
  the engine HAS the Mode-2 dated topology movers (codes 54/55) but
  the native mcmc CLI never wires the flags ⇒ a native `--time-tree` run is needlessly FIXED-topology. Wire +
  gate. (High value: dated topology search; low effort: engine-ready.) TURN-KEY SCOPE (verified 2026-10-25):
  (1) `args.rs` — add 2 clap args `--weight-timevalid-slide`/`--weight-timevalid-slide-mtm` (f64, default 0.0,
  like `weight_slide_node` @170-174); (2) `commands/mcmc.rs` — inject the two into the `mode2_json` build
  (the block @828-1192; set them UNCONDITIONALLY when `time_tree`, not only in the constraints override
  @1184-1192) — need the Mode2Wire serde key for `w_time_valid_slide`/`_mtm` (struct @timetree/state.rs:1282);
  the engine already has the UCLN-requires guard (state.rs:1408) + the moves (§29 Inc-16, gated 0.00e+0), so
  they fire once the weights reach mode2_json; (3) gate = a new `native-cli-*.test.ts` spawning native vs the
  TS CLI with `--time-tree`+UCLN+`--weight-timevalid-slide 1 --reproducible`, byte-identical `-o` Stockholm
  (rebuild the native binary `cargo build --release --features cli`; NO wasm needed — native-vs-TS at Audit).
  Also wire the SAME two flags to the `marginal-likelihood` subcommand (options-spec @532-533 lists them there).
- **T1.2 `--samples` (NEXT) — NOT a thin alias (empirically verified 2026-10-25).** `--sample-histories`
  (raw `history_to_stockholm`, no suppression, no GF) ≠ TS `--samples`, which per record applies
  `suppressDegree2Nodes(h)` then `historyToStockholm` with `#=GF logL <ll>` + per-draw `#=GF param.<slot>`
  (issue #46 — so posterior-predictive can simulate from each draw's params). Concretely the native/TS diff
  was the `*2 **********` degree-2 row (TS suppresses), the missing `#=GF logL`, 72 vs 80 lines.
  v1 SCOPE (tractable now — all pieces exist: `suppress_degree2_nodes` surgery.rs:198, `history_to_stockholm(…,gf)`
  history.rs:203, `log_likelihood_thinned` per sample, the JS-compatible f64 formatter proven by -o parity):
  wire `--samples <file>`; per thinned post-burn-in sample write `suppress_degree2_nodes` + `history_to_stockholm`
  with `gf=[("logL", js_fmt(ll))]`; and REFUSE (clean exit 1, not silently-wrong) under any sampled-param model
  (`--gtr`/`--sample-indel`/+Γ/+I/the §A plugins/GY94/MutSel/CAT/...), because the native run output carries NO
  per-draw sampled params (only `final_*`) so the `param.<slot>` GFs can't be emitted. GATE: native-cli byte-
  identity `native mcmc --samples` vs `tsx mcmc --samples` for base TKF92 + a fixed `-m` model + --time-tree;
  + the sampled-param refusal. **v2 (follow-on):** record per-draw sampled params in the native trace so the
  `#=GF param.<slot>` GFs match TS for sampled-param runs (lifts the v1 refusal).
- **T1.3 small flags.** NOT trivial wiring — scoping (2026-10-25) found each is a genuine small-to-medium port
  with a real dependency. Status:
  - **`--auto-burn-in` — ✅ SHIPPED (2026-10-25).** Post-hoc Geweke burn-in detection over the thinned logL
    trace, slicing the pre-cut records from `--samples`/`--trace`/`--rate4site` (chain unchanged ⇒ post-run
    slice). `auto_burn_in`+`geweke`+`lugsail_batch_means_variance` were ALREADY ported (trace_diag.rs, R-series);
    this made `auto_burn_in` pub, added the `--auto-burn-in` clap flag + `ab_cut` wiring (+ forced `record_trace`
    on). Gate `native-cli-auto-burn-in.test.ts` 2/2: cut==0 (stationary, seed 42) AND cut>0 (seed 11 → 53/120,
    non-vacuous: cut recs < full recs) × --samples+--trace byte-identical, post-cut iter preserved.
  - **`--strict-input` — DEFERRED (correctness, not wiring):** the native MAIN co-sampling ingest
    (`parse_tree_and_msa`) uses base `index_of_residue` and DROPS unknown-char rows; the electric-monk fixed
    path uses `decode_residue(Lenient)` (unknown→wildcard). Strict must reject-on-unknown CONSISTENTLY across
    both paths AND the native-vs-TS unknown-char LENIENT semantics must be reconciled first (TS tolerantInput
    wildcards unknowns; native main drops rows) — a Tranche-0-adjacent correctness item, not a flag.
  - **`--subst-model` front-door — DEFERRED (meaty mapper):** maps ~18 names; FIXED matrices
    (jc69/k80/hky85/f81/lg/wag/jtt/dayhoff/mtrev/hivb/gy94) + SAMPLED families (gtr/cat/cat-gtr/cmixture/mutsel/
    m0/raser/fubar, each ENABLES a plugin + auto-picks the base matrix). v1 could cover the FIXED set (modelless
    extension); the SAMPLED families are bigger.
  - **`--indel-kappa-max` — ✅ SHIPPED (2026-10-25).** The `U(0,k)` prior bound on κ=λ/μ for `--sample-indel`
    (TS `kappaRange=[0,k]`: support κ<k, prior `−log(k)`; the κ-slide proposal is kappaRange-INDEPENDENT ⇒ a
    prior-only change). Bundled `(h, kappa_max)` as `Option<(f64,f64)>` through `log_indel_rates_prior`→
    `engine_prior`/`apply_score_accept`/MoveCtx (the existing `indel_h` flows through — only type-decls + the
    3 `self.indel.map` sources changed, not the ~11 pass-through call sites); `IndelMoveCfg.kappa_max`;
    NativeRunConfig field consumed `≤0⇒1.0` (byte-neutral for serde/Default/`..Default`/wasm-JSON paths, mirroring
    `indel_prior_h>0.0`); wasm IndelMoveCfg literals `kappa_max:1.0` (NO new wasm param). The native REFUSES an
    inconsistent config where κ_init≥k (initial out of support) — TS NaN-crashes there (a pre-existing
    core-moves.ts branchSlide robustness gap); the native is the more-robust tier. Gates: cargo
    `log_indel_rates_prior_matches_closed_form` (support + `−log(k)` normalizer + kappaMax=1.0 reduction) +
    `native-cli-indel-kappa-max.test.ts` 5/5 (valid 0.92/0.95 byte-identical to TS, default 1.0 == plain
    --sample-indel [no regression], refuse κ_init≥0.9 + out-of-range 1.5) + engine-parity indel slice 3/3 at
    0.00e+0 (wasm byte-neutral). The upper bound is vacuous on gap-free fixtures (κ doesn't push up); its effect
    is proven by the refuse case + the unit test.
  - **`--manifest` (inline emit) — DEFERRED (entangled):** `build_run_manifest` is ported + used by `import`,
    but the native mcmc path has NO opts→`BuilderConfig` mapping (BuilderConfig is only built from BEAST XML in
    import); plus the 3 provenance fields (evolmovesVersion/gitSha/timestamp) need CLI-boundary readers + a
    normalized gate.
  - Still open: `--leaf-annotations`, `--max-seconds` (wall-clock ⇒ NOT byte-gateable), `--indel-kappa-max`,
    `--trait-kind`, `--diagnostics-json`.

## Tranche 2 — engine capability gaps (medium)
- **T2.1 `--calibrate-correction` — ✅ SHIPPED (2026-10-25).** Heled-Drummond calibrated-tree-prior
  correction. The ENGINE capability was already ported (#59: `coalescent_{root,monophyletic_clade}_age_marginal_log_density`
  + the `spec.hd_correction`-gated dispatch); the native CLI just refused it (a stale single-chain refusal
  copied from the TS *parallel*-path deferral) and hardcoded `hd_correction:false`. Fix: lift the refusal +
  wire `hd_correction = calibrate_correction` + `is_root = taxa.len()==n_leaves` (TS run-analysis.ts:1457 —
  root marginal if all leaves, else the exact monophyly-conditioned clade marginal) + the coalescent-only
  guard (TS coalescentActive, run-analysis.ts:1458 — refuse under yule/bd/fbd/.../masco). Gate
  `native-cli-calibrate-correction.test.ts` 4/4: ROOT + internal-CLADE calibrations byte-identical to TS,
  non-vacuous (HD≠naive), naive baseline byte-identical, `--yule` refused. The engine internal marginal is
  float-identical to TS (verified line-by-line: same λ formula / Ck order / `(-(λ-λmin))*age` / `.dln/.dexp`).
  ✅ **Follow-on RESOLVED (2026-10-25):** the pre-existing Mode-2 dated+calibrated native-vs-TS ULP residual
  (naive chain diverged at seed=11/600) was a rejected Mode-2 slide RE-DERIVING `history.branch_length` (1 ULP
  off the preceding align move's cache) instead of restoring it verbatim like TS — fixed in state.rs (save +
  restore on reject). Gate native-cli-mode2-dated-parity.test.ts 5/5 + seeds 1-20×{300,600} 40/40 byte-identical
  + §29 engine-parity 147/147 at 0.00e+0. [[rust-port-mode2-dated-native-vs-ts-residual]]
- **T2.2 `--final-target` — ✅ SHIPPED DENSE single-class (2026-10-25).** Propose with `-m`, ACCEPT/weight
  against a swapped substitution model (TS `makeSubstitutionSwapTarget`: only the swap's `.sub` is used; the
  indel pair-HMM + length terms stay `-m`'s).  The engine already carried the `q` (TARGET) vs `scorer_q`
  (PROPOSAL) seam, so the port is: a new `EngineState.final_target: bool` + `MoveCtx.final_target`; after
  `EngineState::new`, `run_mcmc_native` sets `q`/`pi` = the swap and `final_target = true` + recomputes
  `cur_ll` (mirroring the GTR-resume override); `run_move`'s `prop_q` selection forces the PROPOSAL onto
  `scorer_q` (= `-m`) under `final_target` (the factor-override branch, since TS converts `finalTarget` → a
  factorOverride ⇒ proposal `params.sub` = base); and both `use_fast_logsub` sites gate OFF
  (`&& !ctx.final_target`) so the reattach WEIGHT uses the EXACT peel against the swap (TS `useFastLogSub =
  !config.finalTarget && …`).  Native swap-load (`commands/mcmc.rs`) refuses, faithful to TS: `--summed-out-msa`
  (TS run-analysis refuses), any substitution-owner/sampler plugin (TS `validateLikelihoodOverrideOwnership`
  throws on a 2nd factor claim), and `--gtr`/`--gamma`/`--invariable` (by-name defer — the resident generator
  + rate mixture are shared by proposal + target); the swap model's alphabet must match `-m`'s.  Gate
  `native-cli-final-target.test.ts` 8/8: native == TS byte-identical (swap, and swap × `--sample-indel`),
  non-vacuous vs BOTH a pure-A and a pure-B run (on a divergent 6-taxon fixture that exercises the
  proposal-generator distinction), identity-swap no-op, + the 4 refusals.  Build + the det-math seam-guard
  clippy clean; the engine-logsub-parity backstop stays at the pre-change count (`final_target` defaults
  `false` everywhere ⇒ the wasm/audit path is byte-identical).  **C-mixture swap target deferred-by-name**
  (the directive scope was dense single-class; a `BlockyRateMatrix` swap `.sub` needs the mixture peel on the
  target-only path).
- **T2.3 `--weight-cat-profile-informed` (#146)** data-informed CAT profile move + the engine final-target seam.
- **T2.4 `--bmtr-defer-pendant`** Rao-Blackwellised deferred-pendant BMTR.
- **T2.5 `--forward-memory-budget <finite>`** linear-strip realign traceback (RNG-order port).
- **T2.6 RASER-global × topology** (compound-Q m·A through the regraft realign weight — Class-E gap).
- **T2.7 electric-monk × rate mixture — ✅ SHIPPED +Γ and +I (2026-10-25); +I+Γ deferred-by-name.** The
  gaps-as-missing obs-table is now C·A-expanded (`iupac::obs_expansion_table_csr_mixture`, C = the mixture
  `block_count` from the structure flags) so a missing-data leaf lights every base state in every rate class
  (the `light_up` table branch uses `flat` verbatim — no broadcast — so under a mixture the table MUST be
  pre-expanded).  `--electric-monk --gamma` and `--electric-monk --invariable` are byte-identical to `tsx
  mcmc` (DNA+protein, modulo the pre-existing EM output gap-char `*`-vs-`-`, a separate #40 output gap).
  Gate `native-cli-electric-monk-mixture.test.ts` 6/6 (+Γ/+I byte-identical gap-normalized, non-vacuous vs
  plain; +I+Γ + owner refusals).  **+I+Γ DEFERRED:** +Γ and +I each compose byte-identically, but the
  combined (K+1)-block (invariant + K gamma) missing-leaf peel has a residual native-vs-TS knife-edge
  accept-flip (iters 1-3 byte-identical, a ULP flips an accept ~iter 4) — refused by-name, a canary to chase.
  Per-column/profile-mixture OWNERS stay refused (own C·A structure).  Tree-less EM input: separate.
- **T2.8 `--rate4site` under a rate mixture — SHIPPED.**  `--rate4site` now composes with `--gamma` / `--invariable`
  / `--gamma`+`--invariable` (+Γ / +I / +I+Γ), byte-identical to `tsx mcmc`.  The engine records each thinned
  post-burn-in draw's `(gamma_alpha, p_inv)` (`MoveChainOut.sampled_sub_mix`, index-parallel to
  `sampled_histories`, under the same `record_sampled` gate ⇒ chain byte-neutral); `engine_rate4site_report`
  takes `per_sample_alpha: Option<&[f64]>` and, under `--gamma`, uses the MODEL K + each draw's SAMPLED α
  (== TS `resolveGrid` reading `rates.gammaAlpha`/`rates.gammaK` off the extra ⇒ `--rate4site-classes/-alpha`
  IGNORED); +I-only / no mixture keeps the fixed `--rate4site-*` grid on base Q, IGNORING p_inv (TS never reads
  `rates.invariantFraction`).  `params` is the BASE single-class model (the fold is per-sample in
  `tkf92ParamsFromState`), so `base.sub.getRepresentativeDense()` == the engine's base `q`.  Gate
  `native-cli-rate4site.test.ts` 8/8: +Γ (16 sites) / +I (38) / +I+Γ (55) all 3 TSVs native==TS byte-for-byte
  + non-vacuous; `--gamma` IGNORES `--rate4site-*` (== plain `--gamma`, == TS); §A4 parity 0.00e+0.  A
  per-COLUMN / compound / domain mixture OWNER (CAT / site-ω / RASER-ν / C-mixture / TKF-DP / MixDom /
  partition / branch-(site)-ω) stays REFUSED by-name (blocky-params representative Q + a column-keyed latent
  the native trace does not record).
- **T2.9 MutSel × Mode-1 K=1 topology — SHIPPED (2026-10-26).** `--sample-mutsel` × {pruneGraft, nni, nniAlign,
  SPRA} now dispatch bit-identical native-vs-TS (the state.rs guard lifted; they call prune_graft_forward /
  prune_graft_align_forward with `use_fast_logsub` already gated on `mutsel.is_none()` + T2.6's `owner_prior_const`
  == the MutSel scalar prior folded into each K=1 mover's cur/new prior).  Gate `native-cli-mutsel-topology.test.ts`
  6/6 (4 movers byte-identical + non-vacuous + slideNode/Mode-2-dated refused).  **STILL DEFERRED-BY-NAME:**
  MutSel × Mode-2 dated-topology (the dated-mover Class-E owner-prior fold).
  **★ OPEN FINDING (surfaced, decision pending):** MutSel × **reattachMtm** (the K=4 MTM, the DEFAULT topology
  mover; CO-2-allowed, never CLI-gated) DIVERGES native-vs-TS under `--reproducible` — isolated to the K=4 ∝W
  selection (the K=1 movers + alignBranch are all byte-identical), a likely native-vs-wasm detgemm hole (the #134
  class).  NOT refused yet (would break the default `--sample-mutsel` run); needs root-cause: detgemm fix vs
  refuse-default.  See memory [[mutsel-reattachmtm-native-vs-ts-divergence]].
- **T2.9-b MutSel × slideNode / slideNodeAlign — SHIPPED (2026-10-26); the "codon-model slideNode defect"
  is RETRACTED.** There is no such defect. `slide_node_move` (`rust/src/engine/topology/moves.rs`) is
  alphabet-agnostic — no alphabet literal, no `pi.len()` comparison, no residue indexing, no reachable
  panic, and its obs-table arguments are textually identical to SPRA's and pruneGraft's. A plain codon run
  proves it: `-m ts/__tests__/__data__/ecm-rest.json --sample-gy-omega --weight-slide-node 1` is native==TS
  **BYTE-IDENTICAL** and non-vacuous (24 proposals / 4 accepted / 4 topology changes). The nonzero exit
  that was read as a "defect" was (a) the engine's OWN loud guard panicking, plus (b) the separate
  bare-codon CLI refusal ("a codon model requires a codon substitution factor") — contaminated further by
  the zero-Q codon loader fixed in `0da62b26`. An exit code cannot say WHICH guard fired; that circularity
  is why the claim survived, so the refusal test now pins the stderr MESSAGE instead
  (`native-cli-mutsel-topology.test.ts`).
  The TRUE, narrower fact was a **COVERAGE gap**: slideNode had never been exercised at A=61 in any tier
  (`rust/src/engine/tests.rs` contains zero `slide_node`; every codon case in `engine-logsub-parity` sets
  `slideNode: 0`). Both are now gated — MutSel × slideNode (27/7/7) and × slideNodeAlign (27/8/8) are
  native==TS byte-identical, so the refusal was pure unwired-ness, now lifted.
- **T2.9-c `--sample-site-omega` / `--sample-mutsel-sites` × align/topology — native no longer PANICS
  (2026-10-26).** Both reached the engine with the DEFAULT align/topology weights and raised a raw panic
  (exit 101). `--sample-site-omega` now joins the native `fixed_topology` + `fixed_alignment` forcing lists,
  reproducing TS exactly (`run-analysis.ts` zeroes `FIXED_ALIGNMENT_DISABLED_MOVES` for it and logs a note).
  `--sample-mutsel-sites` is deliberately NOT forced: TS has **no** disable block for it, so it RUNS the
  realign move and then dies at iter 14 on the pre-existing codon-realign `TypeError`
  ([[codon-alignment-rewind-bug]]) — silently zeroing would make the native produce a trajectory TS cannot,
  so it gets a graceful deferred-by-name `die()` instead.
- **T2.9-rest CAT topology (`--weight-cat-topology`)** + TKF-DP co-sampling (`--tkfdp-realign`/`--weight-tkfdp-topology`/
  `--tkfdp-anneal-rungs`) — DEFERRED-BY-NAME (deep; faithful narrowed refusals in place per CO-9).

## Tranche 3 — large orchestration
- **T3.1 native resume model coverage (#141):** 11 families done; port --partition/C-mixture/MixFrag/trait/
  electric-monk/BDMM/MASCO/SEIR + Mode-2×owner; periodic `--snapshot-interval`; TS-exact manifestDigest (cross-tier).
- **T3.2 native `--replica` model coverage:** Mode-2 + per-column-owner + structured + trait + electric-monk +
  MixFrag rungs; cold-chain `--trace`/`--samples`/`--target-ess`; `--adapt-ladder`/coupling axis.
- **T3.3 `--families` / `--shared-tree` (F2.8):** multi-family multi-locus shared-param/shared-tree — entirely
  unported (XL).
- **T3.4 `--auto` / `--chains` / `--asdsf`:** multi-chain ASDSF hands-free convergence — entirely unported.

## ⚐ Adjacent, deliberately NOT a tranche: the decoding / warm-start upgrade

`doc/plans/decoding-warm-start-and-consensus.md` (Ian, 2026-11-09) plans the ProbCons/MUSCLE
decoding work — consistency transform + progressive MEA + bipartition refinement + input dedup, and
a d3f1 → d2f1 bundled-MixDom switch. It is listed here **only** because Ian asked whether it should
wait for TS retirement, and the measured answer is **no, it does not have to**:

- The MSA warm start (the aligner) is **unreachable from `mcmc`** — `--aligner` is declared
  `command: 'init'` only, and `mcmc` REFUSES unaligned input rather than aligning it. So of the 72
  `native-cli-*` suites, none invokes `mcmc` on treeless input, and **no golden cell is warm-start
  dependent** (all 4 supply `#=GF NH`).
- A new NON-DEFAULT `init` aligner therefore moves **zero** gate bytes; the only failure is
  `options-spec-dump-parity.test.ts` until `rust/src/cli/options_spec_data.json` is regenerated — a
  mechanical sync, not a re-baseline.
- It is **greenfield, not a port** (no TS counterpart to match bit-for-bit), so the duplication
  argument that normally forces TS-first does not apply.

What IS coupled to retirement is only the **default flip** (needs the new aligner in both tiers,
plus the three-place default hazard in that plan's §4.6). Nothing in Tranches 1-4 blocks or is
blocked by the decoding work.

## Tranche 4 — test-tier independence (the Phase-4 prerequisite)

- **T4.1 Rust-native stat tier (#47):** an SBC/DB/flux harness owned by Rust, independent of TS as
  oracle. **SCOPED AS AN INSTRUMENT, NOT AS EVIDENCE** — the project rule is binding here: detailed
  balance is settled by PROOF; statistics refute or hint but never prove
  ([[reason-dont-experiment-for-db]]). Four jobs, one of them unique:
  1. Catch post-retirement implementation drift in a move whose proof is already written. After TS is
     gone there is no second implementation to differ from; a frozen golden detects ANY change but
     cannot tell a bug-fix from a bug-introduction. **Goldens see change without meaning; statistics
     see meaning without precision** — they are complements, not alternatives.
  2. ★ **Guard the tiers where exactness is deliberately abandoned — its unique job.** The binary's
     DEFAULT is Throughput (reassociated/SIMD) and the GPU-f32 tier is explicitly non-bit-identical, so
     goldens cannot apply there BY CONSTRUCTION. The only available instrument is statistical: the
     `--sample-histories` flux re-proof (the O0d-3 shape, already shipped) and a GPU-f32 flux re-proof.
     ⚠ With the measured caveat that the re-proof **can be vacuous** — `--fast` and `--reproducible`
     produced identical trajectories on the configs tried ([[o0d3-rust-direct-db-reproof]]), so the
     harness must assert an accept actually flipped before claiming the re-proof ran. **This increment
     measured the same phenomenon from the other side: on all four frozen cells `--fast` vs
     `--reproducible` is `out.sto`-identical (0/4) while the trajectory digest differs (4/4)** — i.e.
     the two tiers differ in `log_hr` bits without flipping an accept, which is exactly why a
     state-only flux re-proof can come out vacuous.
     ⛔ **MEASURED 2026-11-05 — the GPU half of this job is NOT a flag flip, and attempting it with the
     canonical binary yields a GUARANTEED FALSE NULL that looks like a successful run.** `ExecMode::GpuF32`
     IS settable from the native CLI (`main.rs` sets it whenever `--gpu` is not `neither`; the claim in
     `numerics/exec_mode.rs` that it is "unreachable in the native CLI today" was STALE since INC-O6 and
     has been corrected). But SETTING the mode is not OFFLOADING — on a `--features cli` build the sole
     consumer is `#[cfg(feature = "gpu")]` and compiles out, so `--gpu` is accepted with **exit 0 and
     empty stderr** and measured BYTE-IDENTICAL to plain Throughput. Four independent further gates
     (`engine/likelihood.rs:1334-1344`): `msa.len() >= GPU_FELS_MIN_COLS` = **500**, whose setter
     `set_gpu_fels_min_cols` has **zero callers and no CLI flag** so the crossover cannot be lowered (all
     four golden cells are 10 columns, two orders of magnitude below); single-class `block_size == a`
     (so any rate/profile mixture is excluded BY CONSTRUCTION — the gamma4 cell can never offload);
     identity obs table only (so IUPAC / `--electric-monk` is excluded); and a live `wgpu_host()`. Also
     `gpu_smide()` has **no call site anywhere** — only `gpu_felsenstein()` is wired — so `--gpu both` is
     today indistinguishable from `--gpu felsenstein` and a `both`-vs-`felsenstein` comparison is
     meaningless. A gpu build DOES compile (`cargo check --release --features cli,gpu` exits 0, wgpu
     cached, hardware present: 2× RTX 2080 Ti via Vulkan). **So a GPU half requires (a) a `cli,gpu`
     rebuild, (b) a purpose-built ≥500-column single-class non-IUPAC fixture — no existing golden or
     `__data__` fixture qualifies — and (c) accepting that only the Felsenstein peel offloads.** If the
     increment cannot absorb (a)+(b), it must say job 2 has no GPU half rather than report a GPU null.
     ★ The silent-no-op `--gpu` is itself a faithfulness defect by this project's standing rule (no
     silent fallbacks): it should warn loudly or refuse by name on a non-`gpu` build. NOT changed here —
     it is a behaviour change to a shipped flag and needs its own gated increment.
  3. Smoke-alarm the compositions nobody wrote a proof for — the owner × move × tree-prior
     cross-product vastly exceeds the set with closed-form DB arguments, and flux/SBC is the only
     instrument that scales there.
  4. Supply the non-vacuity evidence the goldens consume (counters, acceptance rates, exploration).
     **PARTLY DISCHARGED by T4.2 increment 1:** `evolmoves mcmc --move-stats <file>` makes the
     per-move-type counters a machine-readable NATIVE output, so non-vacuity is re-measured rather than
     remembered. Before it, every gate read non-vacuity off the TS acceptance table — a reference that
     disappears with TS, and two existing gate headers call that out as a blindness source.
  **MUST NOT be claimed from it:** that a green flux/SBC run ESTABLISHES detailed balance,
  reversibility or correctness (it establishes only that this run did not refute them); or that
  golden-green + stat-green together equal a proof. The proof is the LaTeX argument, and the
  residual-elimination history (Classes A–F, every ~1e-14 turning out to be a real structural omission)
  is the standing reminder that a passing statistical gate coexisted with each of those bugs.

- **T4.2 Rust standalone corpus (#148) — GOLDEN FIXTURES. Increment 1 SHIPPED 2026-10-30.**

### T4.2 increment 1 — SHIPPED: the harness + the first four `mcmc` cells
`rust/src/cli/golden.rs` (the harness), `rust/src/cli/build_info.rs` + `rust/build.rs` (provenance),
`rust/src/numerics/sha256.rs` (dependency-free content hashing), `evolmoves golden {verify,mint,regen}`
+ `evolmoves build-info` + `evolmoves mcmc --move-stats`, `scripts/golden/mint.ts` (the TS-certified
mint), `rust/tests/golden/` (INDEX.json + 4 cells + copied inputs), `rust/tests/golden_mcmc.rs`
(12 integration tests + 12 lib unit tests, incl. the mint gate). Detail in `CLAUDE.md`
"T4.2 golden fixtures".

What a frozen cell is: a declarative QUESTION in `INDEX.json` (token-form argv + content-addressed
inputs) plus an ANSWER cell carrying four artifact layers, per-iteration hex-f64 scalars, re-measured
non-vacuity requirements, and a provenance block. Four distinct verdicts — **OK / FIXTURE STALE
(the question changed) / ENGINE CHANGED (the answer changed) / INDEX DESYNC / GOLDEN UNTRUSTED** — with
distinct CLI exit codes 0/2/1/3/4, so a stale fixture can never be tallied as a regression.

**Measured facts the next increment should NOT re-derive:**
- **Layer sensitivity to a real behaviour change** (drop `--reproducible` ⇒ Throughput kernels), over
  the four cells: trajectory-digest **4/4**, `trace.tsv` 2/4, `out.sto` **0/4**. So the artifact every
  existing `native-cli-*` gate compares is BLIND to an execution-mode change on every cell of this
  tranche; the trajectory digest is load-bearing, not a cheap extra. Pinned by
  `golden_fails_as_engine_changed_when_the_execution_mode_changes`, which fails if the control ever
  goes vacuous AND if `out.sto` ever starts discriminating.
- **Cost:** 0.05–0.18 s per cell; the whole tranche verifies in 0.43 s (12 integration tests). Goldens belong
  in the fast cargo tier; only genuinely expensive cells (`--sample-tkfdp` is ~1 s/iteration at C=10 on
  this fixture and 15–60 s/iteration on the heavier ones) need an `#[ignore]`d tranche.
- **Trace columns are fully deterministic on BOTH tiers.** `tree_distance` / `alignment_distance` /
  `wall_clock_ms` are emitted as literal `0` by the native writer, and the TS CLI's trace is
  byte-identical to it on all four cells — so all eight columns are frozen and `ts_comparable`. (The
  design predicted `wall_clock_ms` would be a timing read and make the tier flaky. It is not.) The
  per-column policy is recorded as DATA anyway, so a future genuinely non-comparable column says so in
  the fixture rather than in a prose comment the way `native-cli-tkfdp` does.
- **Scope of TS dependence, measured, two axes** (`grep -lE "'tsx'" ts/__tests__/native-cli-*.test.ts`):
  of 69 `native-cli-*` suites, **48 have TS as their ORACLE** (spawn `npx tsx ts/cli/evolmoves.ts` and
  compare bytes) and **21 are Rust-oracle only** (two-hop native-vs-`engine_run_mcmc_native`, or
  zero-hop native-straight-vs-native-resume). ⇒ The 48 must be FROZEN or have their question
  re-expressed; the 21 must be **REHOMED to cargo, never frozen** — freezing a Rust-vs-Rust comparison
  adds nothing, it is already TS-free in substance and only the HOST is TS.
- `engine-logsub-parity.test.ts` is **212 describes / 260 `it`s** (not 1,012 — 1,012 is the ASSERTION
  count the backstop reports). Section tag census: P2 ×122, §29 ×25, §N7 ×21 (+13 `§N7-Mode2-*`),
  §27 ×4, §A0 ×3, §18.1 ×3, §X5a ×2, §X2 ×2, §BMTR ×2, §87 ×2, and one each of §X1/§X3/§X4a/§X4b/§X5b/
  §88/§89A/§89B/§89C/§90A/§90D/C2a/§I1-runner-R6.

### T4.ABS (T4.2 increment 2) — SHIPPED 2026-11-20: the `kernel` family, an ABSOLUTE oracle

**Why a second family rather than more `mcmc` cells.** Every CLI-level correctness gate here is
DIFFERENTIAL, and TypeScript reaches the engine over wasm, so a KERNEL defect is SHARED by both legs
and the comparison is blind to it BY CONSTRUCTION. Three such defects shipped under a green suite
(#189's `exp(Q·t)` entries at `8.4e13` and `logL = +4817` at exit 0; #191's A=61 eigensolve; the `+I`
zero-generator's `−1.11e-16` log diagonal). ⛔ **And an `mcmc` golden cannot see them either** — it
freezes whatever the engine said, so a wrong-but-stable engine mints a wrong-but-stable golden, which
is this tranche's own stated limitation ("a golden has zero statistical power about correctness"). The
missing instrument is an **ABSOLUTE** reference: a value computed by an implementation that shares no
code with the engine, to precision far beyond f64.

**What shipped.** `rust/src/cli/golden_probes.rs` (the family: probes, bounds, invariants, load/verify/
mint), `scripts/golden/reference/kernel_oracles.py` (the mpmath generator — GENERATION-TIME ONLY),
`evolmoves golden mint-kernel`, exit codes **5** (ENGINE INACCURATE) and **6** (KNOWN DEFECT RESOLVED),
`rust/tests/golden_kernel.rs` (16 integration tests) + 7 lib unit tests, **24 frozen cells**
(1.2 MB). ADDITIVE: the four `mcmc` cells are byte-untouched, `cargo test --features cli` went
**266 → 289** (+23 = 16 + 7, nothing moved), and both wasm artifacts are **BYTE-IDENTICAL after a full
`npm run build:wasm`** (sha256 `694eb02bd212de42…` before and after).

**Five probes, each a defect this repo shipped:** `reversible-expm` · `reversible-log-expm` ·
`rate-matrix` · `gamma-rates` · `tkf91-joint-log`. Generators are tagged pure data (`model-file` /
`gtr` / `cat-poisson` / `zero`), so the #189 profile (`π_min = 3.3e-61`) is expressible verbatim.

**Tolerance discipline (the thing to get right).** `Bound` is a two-variant closed enum:
`Exact { why }` — **no number at all**, bit equality, used wherever the truth is representable — or
`Derived { formula }`, a TAG into `bound_allowed`, so the fixture carries only the oracle-supplied
INPUTS and every coefficient lives in Rust source next to the test, with the argument in words in
`derivation.bound_argument`. `kernel_fixtures_contain_no_chosen_tolerance` makes that a CHECKED
property, including a per-formula allow-list of readable inputs so an unread numeric input (a tolerance
by the back door) is refused. Every verify prints `worst <frac> of bound` **on a pass too**.

**MEASURED, worst `|engine − truth| / derived bound` at mint (2026-11-20):**

| cell family | result |
|---|---|
| `expm-gtr-dna4` t ∈ {1e-9, 1e-5, 0.3, 1.0} | 0.250 / 0.250 / 0.145 / 0.140 |
| `expm-lg08` t ∈ {1e-9, 1e-5, 0.3, 1.0} | 0.100 / 0.050 / 0.245 / 0.184 |
| `expm-cat189` (the #189 profile) t ∈ {0.3, 1.0} | 0.097 / 0.033 — the shipped `PI_COND_FLOOR` Padé arm, confirmed from OUTSIDE the test suite that installed it |
| `rate-matrix` lg08 / ecm61 / cat189 | 0.040 / 0.014 / 0.047 |
| `gamma-rates` k=4, α ∈ {0.1, 0.5, 1, 2} · k=1 | 0.358 / 0.401 / 0.207 / 0.383 · EXACT |
| **`expm-ecm61` t=0.3** | **425× over bound** — #191, `|Δ| = 1.198e-11` at `P[15][36]` |
| **`expm`/`log-expm` zero-generator** | **EXACT-bound mismatch** at `P[9][9]`, `P[10][10]`, `P[16][16]` |
| ~~**`tkf91-joint-log` t ∈ {0.35, 1.0}**~~ | ~~96× / 30× over bound~~ → **RESOLVED 2026-11-20** (#193): now **0.003 / 0.005** of bound, `|Δ| = 1.8e-15 / 8.9e-16` |
| ~~**`gamma-rates` k=4, α=0.05**~~ | ~~1.686× / 1.305× over bound~~ → **RESOLVED 2026-11-20** (#194): now **0.002** of bound, `|Δ| = 4.4e-16` |

Worst GREEN cell **0.401** of bound, closest declared defect **1.686×** ⇒ a **4.2× gap**, pinned by
`the_bound_separates_good_implementations_from_the_declared_defects`. So the bound both separates and
has headroom — it is not knife-edge and it is not a fence. ⚠ The α = 0.05 cell is the CLOSEST CALL in
the family and it narrowed that gap from 74.6× to 4.2×; recorded rather than smoothed over, because
4.2× is the honest margin and the next increment should know it.

**The red-on-arrival decision, resolved by SYNTHESISING the two scoping documents, which conflicted.**
Scope A recommended landing the failing fixtures with a new `KnownDefect` verdict; scope B said a
known-failing reference "belongs on the R9 refuse-by-name list or as an `#[ignore]`d documented-defect
cell, never as a silently red fixture, because red-by-design is how a fixture gets regenerated away".
Both concerns are real, so the mechanism satisfies both: a declaration is **SCOPED** (named entry
labels, or an explicit `whole_value: true` — an empty scope is refused as an omission), **printed and
COUNTED on every run** (never silently green, exit 0 so never red forever), **never excuses an
undeclared entry** (anything outside the scope over the bound is a hard `ENGINE INACCURATE`), and
**fails loudly the day the defect is fixed** (`KNOWN DEFECT RESOLVED`, exit 6). ⛔ Option (d),
weakening the bound until ECM passes, is REJECTED BY NAME in the fixture itself: `1.2e-11` is not a
bound anyone derived, it is the number the defect happens to produce.

**TWO NEW candidate defects, first MEASURED by this tier** (both shared by TS and Rust, so every
differential gate is blind to them — the thesis of the tier, demonstrated rather than argued).
★ **BOTH ARE NOW FIXED AND THEIR DECLARATIONS CLEARED (2026-11-20, tasks #193/#194 CLOSED)** — see
`doc/findings/tkf91-gamma-reformulation-2026-11-20.md`. `golden verify` went `KNOWN DEFECT=6 OK=27`
→ **`KNOWN DEFECT=3 OK=30`, exit 0**, and the red-on-arrival mechanism completed its cycle: the first
run after the fix exited **6 (KNOWN DEFECT RESOLVED)** and named the three cells whose declaration had
become the lie. The three surviving declarations are the out-of-scope ones (#191 `expm-ecm61` 425.246,
and the two zero-generator cells at inf), unchanged at their `at_mint` values — so the fix did not
leak. The re-baseline was measured as **zero accept flips**: `out.sto` and `move-stats.tsv` UNCHANGED
on all four `mcmc` cells, every structural trace column exactly `0.0`, only the reported
`log_likelihood` moving by ≤ 2.81e-11; and native == TS CLI stayed byte-identical after a full
`npm run build:wasm`. The descriptions below are retained as the diagnosis trail.
⚠ One statement in item 2 is **WRONG and is corrected by the fix work: there is NO `--gamma-alpha`
flag on either tier.** α is always sampled (`Exp(1)` at `sampleInitial`, then slid), which makes the
small-α regime MORE reachable than "settable", not less: `P(α < 0.05) ≈ 4.9%` from the prior alone.

1. **`tkf91-joint-log` `log γ`.** `compute_tkf_indel_logs` takes `log γ = ln(γ)` with
   `γ = 1 − μβ/(λ(1−α))`, so the cancellation is fully exposed — unlike `log_beta`, which IS computed
   from the well-conditioned `log λ + log e1 − log denom_mix`. At the PRODUCTION defaults
   (λ = 0.01, μ = 0.011) the breach is **96× at t = 0.35 and 30× at t = 1.0**. Remedy, per the standing
   anti-clamp instruction: write γ in an `expm1` form with **no branch**, retiring both the magic
   `(5μ+2λ)/6` Taylor constant and the `(μ−λ)t < 1e-6` cliff. ⚠ The claim is about the QUANTITY; the
   downstream effect on `logL` is a separate measurement and is deliberately NOT asserted.
2. **`yang_gamma_rates` at small α — ★ AND IT CORRECTS THE FRAMING THE SURVEY CARRIED.** The survey's
   headline was a RELATIVE error of ~7000× at α = 0.05 (engine `3.37259332353645776e-13` vs truth
   `4.812394300520985766624634e-17`, reproduced here to every digit). Against the bisection's OWN
   declared absolute tolerance the breach is only **1.686×**. So the right statement is neither "7000×
   wrong" nor "fine": the engine very nearly delivers what `inv_reg_lower_inc_gamma` promises, and the
   PROMISE is what is weak at small α. **A relative metric would have reported a four-order emergency;
   the derived absolute bound reports 1.7×** — which is exactly why this family's metric is absolute.
   Remedy: a RELATIVE stop condition, uniformly accurate through the small-α limit, no threshold.
   α is sampled by `alphaSlide` and settable with `--gamma-alpha`, so the configuration is REACHABLE.

**Provenance — the `gate_at_mint` rule CANNOT be copied, and saying so is the point.** A
high-precision cell CREATES evidence no gate had; naming a gate as its authority would be a Pattern-8
lie. The rule's PURPOSE (*the cell must not be the sole author of its own authority*) is preserved by a
mandatory `Derivation`: a committed generator whose **sha256 is recomputed IN RUST at mint AND at
load**; `method` + `dps`; `dps_hi` + a REQUIRED-EMPTY `dps_hi_disagreements` list; a MANDATORY
`cross_checks[]` of algorithmically different high-precision routes, each with a required-empty
disagreement list and at least one at the full 25 digits; `bound_argument` in words; and `invariants`
asserted on the FROZEN value with **neither the engine nor the oracle** (★ the `stochastic` check alone
would have caught #189's `8.4e13` entry). `minted.motivated_by` survives with a DIFFERENT meaning —
context, not authority. ⛔ **The honest limit, in the module docs:** for an `mcmc` cell the mint-time
re-check is a FULL re-verification; here it is a set of NECESSARY CONDITIONS, because Rust cannot
re-derive a 60-digit reference. That is a real weakening and it is exactly why the second
algorithmically different route is MANDATORY rather than nice-to-have.

**Measured facts the next increment should NOT re-derive:**
- **mpmath `eigsy` is NOT the right mandatory cross-check for a model-file generator, and the reason is
  informative.** Its deviation from the primary route is **flat at 8.2e-18 across dps 60/100/140** — no
  precision closes it — because it answers the FORCE-SYMMETRISED question: `ReversibleExp::new` averages
  `S`'s off-diagonals, and a model file's `subrate` satisfies detailed balance only to f64 accuracy, so
  `max|S_ij − S_ji|` is **6.1e-17 (LG08) / 7.1e-17 (ECM)** and EXACTLY 0 for a `build_gtr_q` generator.
  That measured asymmetry is now a TERM in the `expm-backward-stable` bound (recomputed in Rust, never
  frozen), the eigen route's deviation is what CALIBRATES it, and the mandatory cross-check is
  `expm(method='pade')` — a rational approximant with a LINEAR SOLVE versus a truncated polynomial with
  no division — which agrees at all 25 digits on **every** fixture.
- **The question digest is SEPARATE from `input_digest`, deliberately.** Generalising the existing
  function would have moved the four committed `mcmc` cells' digests, turning them all FIXTURE STALE at
  a moment when re-minting them requires TypeScript — i.e. breaking a green tier to satisfy a shape
  preference. `kernel_question_digest` covers `probe ‖ params ‖ oracle_method ‖ dps ‖ bound`, because
  changing what was computed, or what is being ASSERTED, changes what is being asked. ★ That also makes
  widening a bound non-silent: it reports STALE and forces a re-mint with the new derivation on record.
- **No new crate, and a `[dev-dependencies]` arbitrary-precision crate is DECLINED too** — the lib IS
  the wasm `cdylib`, and `BuildInfo.float_deps` is asserted at exactly 4. The oracle is FROZEN DATA in
  three representations (`values_dec` 25 digits, `values_hex` correctly-rounded bits,
  `round_residual_ulp`), so every comparison is f64 arithmetic; the loader CHECKS that
  `parse(values_dec) == values_hex` and that `|residual| ≤ 0.5` ULP.
- **TS-independence RE-VERIFIED by measurement with the new family present, not inherited:**
  `env -i PATH=<empty dir> ./target/release/deps/golden_kernel-<hash> --test-threads=1` ⇒ **16 passed,
  exit 0**, and `golden_mcmc-<hash>` ⇒ **12 passed, exit 0** (control: not even `sh` resolves under that
  PATH). ⚠ Run the ALREADY-BUILT binaries — `env -i PATH=<empty> cargo test` fails `linker 'cc' not
  found`, exit 101, a toolchain artifact with nothing to do with TypeScript.
- **The scanner was WIDENED in the same change** (else it is a [[hand-maintained-list-drift-class]]
  instance), and the first attempt was WRONG in an instructive way: a BARE `mpmath` needle tripped on a
  verify-path test that legitimately asserts a cell's recorded `derivation.tool` NAMES mpmath — a
  provenance assertion, not a dependency. The needles are therefore QUOTED-COMMAND / QUOTED-PATH shaped
  (`"python`, `.py"`), exactly like the TS ones; the kernel family additionally asserts
  `Command::new` count == **0** (an absolute, not an allow-list, so it cannot drift) and zero
  `include_str!`/`include_bytes!`. ⚠ The scanner tripped on ITSELF twice more (`"Command:"` as a needle
  half, and the generator's `.py` path as a literal) — a source-text guard must not be stated in the
  text it guards, and the generator path is now DERIVED from the cells.
- **Cost:** the whole kernel tier verifies in **0.07 s**; generation is ~10 min one-off, dominated by
  the two A=61 ECM cells. **ECM is frozen at ONE `t` (0.3), not two** — a 61×61 cell is 3721 entries in
  three representations (~330 KB) and a second branch length adds a data point rather than a distinct
  question; `t = 1.0` is reachable by regenerating with `--only ecm61`. Named, not silently taken.

### Remaining — ENUMERATED BY NAME. Nothing here is "and the rest".

**R1 — the 48 TS-ORACLE `native-cli-*` suites.** **FROZEN so far: 5** (R1e batch 1, 2026-11-20 — the
whole parity half of `score-msa`, `consensus-tree`, `consensus-alignment`, `model-finder`, `init`;
their ERROR halves are blocked on **H3** and stay unfrozen, so those five suites are frozen for the
answers they compute and not for the refusals they pin).
⛔ **MEASURED 2026-11-20 — THIS ENUMERATION IS INCOMPLETE BY FOUR, and the section header's claim
("ENUMERATED BY NAME.  Nothing here is 'and the rest'") is therefore false as written.**  There are
**73** `native-cli-*.test.ts` files on disk, but R1's "48 TS-oracle" + R5's "21 Rust-oracle" = **69**.
The four missing are the ones added AFTER the Batch-G audit that produced those counts, and none is
listed in either tranche: **`native-cli-tranche0-guards`** (53 tests; appears in the plan only as a
Tranche-0 batch record), **`native-cli-zero-move-weight`** (9; named NOWHERE in this plan),
**`native-cli-invariable-zero-generator`** (15; named NOWHERE in this plan), and
**`native-cli-mixdom-exch-parity`** (7; appears only in an R9 prose mention).  All four are
native-vs-TS-CLI differential gates ⇒ they belong in **R1**, and each should be assigned a tranche
before anyone treats R1 as a closed list.  ★ This is the [[hand-maintained-list-drift-class]] applied
to the plan's own COMPLETENESS claim: a by-name enumeration goes stale the moment a suite is added
without touching it, and the claim is exactly the kind of sentence nobody re-measures.
Two more are partially anchored
(`native-cli-resume-cross-tier` leg 1 for three cells, `native-cli-default-weights-parity`'s
`--sample-gy-omega` row for one). By tranche:
- *R1a cheap folded/owner `mcmc` cells (freeze directly):* the rest of `default-weights-parity`,
  `cmixture-moves`, `cmixture-class-weight-seed`, `mutsel-topology`, `raser-topology`, `raser-persite`,
  `raser-bmtr`, `cat-profile-informed`, `summed-out`, `electric-monk-mixture`, `indel-kappa-max`,
  `modelless-alphabet`, `model-frontdoor`, `suppress-degree2`, `multifurcation`, `owner-caps`,
  `combination-matrix`, `final-target`, `profile-mixture-siblings`, `faithfulness-nits`,
  `flag-surface` + `latent-state-refusals` (STDERR-MESSAGE pins, not byte artifacts — needs a
  `stderr` artifact layer), and `tkfdp` (⚠ `#[ignore]` tranche: ~1 s/iteration at C=10 here, 15–60 s on
  the heavier fixtures).  **+ RE-TRANCHED IN from R1e (2026-11-20, measured):** `treeless-bionj`
  (★ the CHEAPEST cell left in Tranche 4 — needs NO harness change at all: stable `out.sto` /
  `trace.tsv` / `trajectory-hash` / `move-stats.tsv`, and its trajectory digest IS ExecMode-sensitive
  (`89abb88fb5d232e4 → 03edf7078a02655b`) so it keeps the existing control test honest) and
  `rate4site` (an `mcmc` invocation with 3 extra `{{out}}`-derived sidecars — no new token, just a
  declared extra-layer list; `move-stats` IS available, so the existing `require` works); plus the 4
  remaining `resume-cross-tier` LEG-1 cells (`--sample-indel`, `--sample-cat`, `--mixdom`,
  `--sample-raser`).
- *R1b Mode-2 / dated:* `mode2-dated-parity`, `dated-bl-derive`, `timevalid-slide`, `constraint`,
  `calibrate-correction`.
- *R1c runner / stopping / tuning:* `adapt-weights`, `auto-burn-in`, `auto-imply`, `target-ess`,
  `tuning-flags`, `move-weights`, `weights-file`, `samples`, `trajectory-hash`.
- *R1d multi-chain:* `replica`, `replica-folded` (cold rung only). `--rung-concurrency > 1`,
  `--families`, `--chains`, `--asdsf` are UNPORTED ⇒ **nothing to freeze** (see R7).
- *R1e non-`mcmc` subcommands.* ⚠ **The "easiest tranche, mostly deterministic text" framing was HALF
  right and is corrected here:** the determinism survey came out BETTER than hoped (10 of 11 probed
  artifacts byte-stable, one hard blocker) but the tranche is **four freeze shapes, not one, and 5 of
  these 16 suites do not belong in it at all** — only **9** are genuinely "spawn one subcommand,
  freeze its text", and ~30 of its ~126 tests are stderr refusal pins.
  **✓ FROZEN (batch 1):** `score-msa`, `consensus-tree`, `consensus-alignment`, `model-finder`,
  `init` (parity halves; error halves → H3).
  **Still in R1e:** `calibrate-weights`, `import-sidecars`, `build-manifest` (batch 2, needs
  `{{outdir}}` + the H8 TS shim), `options-spec` (batch 3, with H3), `import-manifest` (batch 4,
  blocked on H5), `validate-composition` (H3), and **`posterior-predictive`, whose PARITY half is
  still unassigned to a batch** — it was probed (deterministic, ExecMode-insensitive) but the survey's
  per-suite table gave it no row, mentioning it only for its 4 error cells.  Name a shape for it in
  batch-2 scoping.
  **RE-TRANCHED OUT (do not look for them here):** `treeless-bionj` + `rate4site` are `mcmc`-family
  cells → **R1a**; `launch` is NATIVE-oracle → **R5**; `resume-cross-tier` is a two-invocation
  question → **R9 refusal** (leg 1 only is expressible, and 3 of its 7 already exist as
  `mcmc/{base-dna,gtr,gamma4}`).

  **R1e BATCH 1 SHIPPED (2026-11-20): the `cli` family — 5 cells, 9 frozen layers, ~0.4 s to verify.**
  `cli/{score-msa, consensus-tree, consensus-alignment, model-finder, init}`, gated by
  `rust/tests/golden_cli.rs` (7 tests) + 3 new `cli::golden` unit tests; cargo **292 → 303**, both wasm
  artifacts BYTE-IDENTICAL after a full rebuild (`694eb02bd212de42…`), and the 28 committed cells
  byte-untouched (`golden verify: KNOWN DEFECT=6 OK=27`, exit 0).  **Write-up:
  `doc/findings/r1e-subcommand-freeze-2026-11-20.md`** (the survey, the provenance rule, the
  determinism hazards, the non-vacuity proofs, the refusals); the per-cell measurements are also
  reproduced in the cells' own `note` / `cross_checks` fields, so they travel with the fixture.
  - **Harness changes landed:** **H1** generic artifact layers (`RunOutput.layers: BTreeMap`;
    `LAYER_ORDER` → per-cell `CellSpec::layers`, with the measured `mcmc` order kept as
    `MCMC_LAYER_ORDER` and PINNED against every `mcmc` cell by a new `golden_mcmc.rs` test).  **H2**
    new sink tokens `{{outprefix}}` + `{{file:<tag>}}`, with the LAYER NAME carrying the tag
    (`outprefix:.clades.tsv`, `file:emit-model.json`) so there is no second list to keep in step with
    `argv`.  **H6** content-based non-vacuity: `NonVacuity.content` = tagged `ContentCheck` data
    dispatched to a registry of 5 pure fns, each refusing a vacuous parameterisation and each proven to
    bite.  **H7** `golden_cli.rs` + a `every_golden_family_has_a_cargo_gate_file` census (the guard that
    would have caught this family's absence).  **H8-tokens** `mint.ts` renders the new tokens and passes
    per-layer reference bytes via the new repeatable `golden mint --ts-layer <layer>=<file>`
    (`--ts-output`/`--ts-trace` are now shorthands for it).
  - **★ HARNESS CHANGES STILL OWED — enumerated so the next increment is a LOOKUP, not a re-derivation.**
    In dependency order, with the concrete content each one needs:
    **H3 (stdout/stderr/exit layer)** — `RunOutput` gains `stdout`/`stderr`/`exit_code` (free from the
    existing `Command::output()`); `run_cell` must STOP requiring `out.status.success()` (today a
    nonzero exit returns `Err` and is reported as `EngineChanged { layer: "spawn" }`, so a refusal cell
    is literally unrunnable); `CellSpec` gains `expect_exit: Option<i32>` (absent ⇒ "must be 0" =
    today's behaviour) which ⛔ **must enter `input_digest` ONLY WHEN `Some`**; `stderr.txt` should
    check BEFORE `stdout.txt` (a refusal's whole content IS its stderr).  Gates ~27 error tests here +
    R1a's `flag-surface` + `latent-state-refusals`.
    **H4 (path normalisation)** — by TOKEN-REVERSE SUBSTITUTION: before freezing or comparing a text
    layer, replace every rendered absolute path (each `{{in:…}}`, the work dir, `{{out}}`/`{{outdir}}`/
    `{{outprefix}}`, `{{file:…}}`) with the token that produced it, DERIVED from the render map so it
    cannot drift; declared per layer (`normalize: ["paths"]`) so a raw-byte layer says so.
    **H5 (`import` provenance at source)** — give `import` the provenance pinning `__build-manifest`
    already gets from its config.  ⛔ NOT a `volatile_fields` redaction list.  It is a CLI-surface
    addition, hence its own batch.
    **H8-shim** — `__build-manifest` and `__parse-options` have NO TS subcommand (their oracle is an
    in-process TS library call: `buildRunManifest` from `ts/evolbrew/manifest-builder`, `parseOptions`
    from `ts/options-spec`), so minting them needs a small TS reference shim that writes the oracle
    bytes to a file for `--ts-layer`.
    **`{{outdir}}`** — an empty per-run DIRECTORY sink (`import -o` is a dir, not a file or a prefix).
  - **Mint gate strengthened, not just generalised:** every frozen layer must now be either
    TS-certified (bytes supplied AND byte-equal) or one of `NATIVE_ONLY_LAYERS`; the former
    `_ => "rust-regen"` fall-through could stamp an UNCERTIFIED provenance onto a mint.  A cell with NO
    non-vacuity instrument at all is also refused (`require` is move-stats-only, and a subcommand has
    none ⇒ a `cli` cell without `require.content` would pass forever).
  - **⛔ H9 — the ExecMode control is NOT inherited, as a CHECKED scope statement.** MEASURED: every
    frozen layer of all five cells is byte-identical with and without `--reproducible`, so the `mcmc`
    family's control would be VACUOUS here.  `the_execmode_control_is_absent_because_this_family_is_execmode_insensitive`
    pins that premise and FAILS the day a `cli` cell becomes ExecMode-sensitive — which is when the
    control becomes available and should be added.
  - **Three MEASURED scope corrections to the survey** (all recorded in the cells): `-o <prefix>`
    SUPPRESSES stdout on `consensus-tree` and `consensus-alignment` (0 bytes), so one invocation cannot
    freeze both — but the stdout-only form is byte-identical to the frozen `.nwk` / `.fasta` layer
    (104 / 56 bytes, cmp-equal), so freezing the `-o` form loses no answer; and `init` is ONE cell
    because `--aligner {viterbi-sl,fsa,profile-nj}` collapse to the same sha256 on the suite's fixture.
  - **Refused BY NAME this batch, each with its reason in this plan's R9 list:** `import × manifest.json`
    (MEASURED non-deterministic — a wall-clock `timestamp` + the absolute out-dir twice; needs H5, i.e.
    making the generator deterministic at SOURCE rather than redacting the output of the thing under
    test); `resume-cross-tier` as resume cells (a two-invocation question `run_cell` cannot express) and
    its `--summed-out-msa` family (pins a KNOWN TS defect by design); `launch` (NATIVE oracle ⇒ R5, not
    R1e); `validate-composition` + the error halves of 7 suites (~27 tests, blocked on **H3**, the
    stderr/exit-code layer, to be designed ONCE together with R1a's `flag-surface` +
    `latent-state-refusals`); `init --aligner {fsa,profile-nj}` as separate cells.
  - **Next, in order:** batch 2 = `calibrate-weights` + `import-sidecars` + `build-manifest` (needs
    `{{outdir}}` and a small TS reference shim — `__build-manifest` and `__parse-options` have NO TS
    subcommand, their oracle is an in-process library call); batch 3 = `options-spec` + the H3
    stderr-layer increment; batch 4 = H5, then `import-manifest`.  **★ Outside R1e, at zero harness
    cost:** `treeless-bionj` and `rate4site` are `mcmc`-family cells (mis-filed in R1e) — `treeless-bionj`
    needs NO harness change and its trajectory digest IS ExecMode-sensitive, so it keeps the existing
    control honest.
  - **Full gate record (all three tiers run to completion, 2026-11-20):** cargo
    `--release --features cli` **303 passed / 0 failed** (baseline 292, +11); tier-1 fast jest
    **364 passed / 2 skipped of 366 suites, 3200 passed / 7 skipped of 3207 tests**, 0 failures, 273 s
    (⚠ the `smide-forward-shim` RSS-delta flake did NOT fire); `npx jest native-cli- --runInBand`
    **73 suites / 741 tests**, 0 failures; both det-math clippy gates exit 0; `npm run typecheck`
    exit 0; `golden verify` **KNOWN DEFECT=6 OK=27** exit 0 with its output byte-identical to the
    pre-batch baseline but for the count line.  The ~93-min `engine-logsub-parity` backstop was
    **NOT NEEDED and not run** — `git status --porcelain | grep -E
    'rust/src/(engine|numerics|kernels|models)/'` is EMPTY (the only `rust/src` edits are
    `cli/golden.rs` and two `bin/evolmoves/` files), and both wasm artifacts are byte-identical at
    sha256 `694eb02bd212de42…`, so no numeric path the backstop exercises moved on either tier.

#### ★ R1 DETERMINISM-HAZARD TABLE — reusable for R1a–R1d, so it is not re-surveyed per tranche
The hazard classes are properties of the artifact's OUTPUT SHAPE, not of the subcommand, so this
transfers.  Full write-up + measurements: `doc/findings/r1e-subcommand-freeze-2026-11-20.md` §3.

| hazard | where MEASURED | disposition |
|---|---|---|
| wall-clock timestamp | ⛔ `import`'s `manifest.json` (`"timestamp": "2026-11-20T17:03:02.002Z"`, two runs 60 s apart differ) | the tranche's ONLY hard blocker ⇒ R9 refusal until **H5** (pin the generator's provenance AT SOURCE; a `volatile_fields` redaction list would be a fresh [[hand-maintained-list-drift-class]] redacting the output of the thing under test) |
| absolute path in output | same `manifest.json` (out-dir at lines 8 + 319); `import` stdout even under `-q`; `score-msa`'s ERROR stderr | batch 1 AVOIDED it by selection (no frozen layer names a path — checked).  General fix = **H4** normalise by TOKEN-REVERSE SUBSTITUTION, DERIVED from the render map so it cannot drift.  ⚠ a path-SHAPED literal argv token (`/no/such.fa`) is verbatim-stable and needs nothing |
| version / git-sha | `manifest.json`.  `__build-manifest` has the same 3 fields but PINNED IN ITS INPUT CONFIG — that is the shape H5 should copy | verified ABSENT from all 5 frozen layers |
| map/set iteration order | `options-spec` (`toEqual` is order-independent; a byte freeze pins key order) | deterministic (`serde_json` `preserve_order`) ⇒ a legitimate WIDENING, but it must be **DECLARED** (the `ColumnPolicy.ts_comparable:false` precedent), not slipped in |
| RNG | `init` takes `-s 42` | ANALYSED not assumed: the only RNG is `select_pairs`, and at ≤16 seqs under `auto` it takes `select_pairs_full` which draws nothing ⇒ the seed is INERT here |
| ExecMode (reassoc/SIMD) | every `cli` subcommand is INSENSITIVE on every frozen layer | ⇒ the `mcmc` control would be VACUOUS here; the measured premise is PINNED instead and FAILS if a `cli` cell ever becomes sensitive.  ⚠ **R1a–R1d are `mcmc`-shaped: the control APPLIES and is non-vacuous there** (`treeless-bionj` digest `89abb88f…→03edf707…`, `rate4site` `1b6fa236…→040d160a…`) |
| two-invocation question | `resume-cross-tier` (`--checkpoint` then `--resume`) | `run_cell` spawns ONE process ⇒ not a determinism problem but an EXPRESSIBILITY one ⇒ R9 |
| nonzero exit / stderr-only answer | ~27 tests over 11 suites | `run_cell` requires `status.success()` today ⇒ a refusal cell is unrunnable ⇒ **H3**.  ⛔ `expect_exit` must enter `input_digest` **only when `Some`**, else all four committed `mcmc` cells go FIXTURE STALE exactly when re-minting them needs TypeScript (same trap + fix as the kernel family's `probe`) |
| ★ an EASY fixture making the primary artifact vacuous | `consensus-alignment`'s decoded FASTA has ZERO gaps, so the suite's own `stdout.length > 0` is vacuous | the discriminator was in a SECONDARY artifact (3 of 10 reliabilities at `0.950000`).  **Generalises: on an easy fixture the primary artifact can be the identity answer while a sidecar still proves the algorithm ran** |
| ★ a flag AXIS that collapses on the fixture | `init --aligner {viterbi-sl,fsa,profile-nj}` all give sha `158051ce9e03802f` here (they diverge on a divergent fixture, so the flag IS wired) | freeze ONE cell and RECORD the collapse — freezing three identical answers costs 3 cells, buys nothing, and would make an `--aligner`-ignored regression invisible |

★ **Structural fact worth knowing before touching the layer machinery:** `input_digest` hashes
`argv ‖ exec_mode ‖ inputs` and **NOT** `layers`, so generalising the sink/layer machinery is
**FIXTURE-STALE-NEUTRAL by construction** for already-committed cells (verified by reading the digest
code, then confirmed by the post-batch `golden verify` output being byte-identical).

**R2 — `engine-logsub-parity.test.ts`, the largest and hardest.** NOT a CLI freeze: these are per-case
SCALAR assertions (maxHRΔ, logSub/logIndel/logHR, final params/BL/MSA bit-identity) against TS library
functions. Freeze shape = per-case hex-f64 scalars + final-state digests, verified by a NEW
`rust/tests/golden_engine.rs` driving the engine IN-PROCESS (no CLI). **Must be sub-tranched by
section — a single 212-describe freeze commit is unreviewable.** Sections by name: **P2** (122 — the
core move family: alignBranch/alignNode/alignSubtree, pruneGraft, reattachMtm incl. D3 likelihood-attach
and D5.1–D5.3, nni/nniAlign, +I/+Γ, GTR block-Gibbs, mixture × align/topology, BMTR); **§18.1** GY94;
**§27**; **§29** (25, Mode-2 Inc 2–19); **§N7** (21) + the 13 **§N7-Mode2-{Yule,crBD,FBD,BDSKY,BDSIR,
PhyDyn,SEIR,EpiInf,growth-exp,growth-logistic,BDMM,MASCO,derive}**; **§A0** (MixDom, MixFrag fixed +
sampled, SiteNu); **§A2** (CAT alignBranch/-NS, MixDom-NS, Ancestral-OnHP, branch-site); **§A5**
(trait-CTMC a–d); **§A7**; **§X1–§X5b**; **§87, §88, §89A/B/C, §90A/D**; **C2a**; **§I1-runner-R1–R8**;
**§BMTR**.

**R3 — the 19 TS-library ↔ wasm kernel parity suites**, each verified present: `column-memo`,
`detgemm-fingerprint-parity`, `engine-io-parity`, `expm-pade-parity`, `felsenstein-paired-wasm-parity`,
`felsenstein-updown-rust-parity`, `felsenstein-order-invariance`, `holmes-rubin-wasm-parity`,
`dynfield-history-wasm-parity`, `gtr-pooled`, `smide-local-envelope-parity`,
`smide-probspace-enveloped`, `wasm-felsenstein-dedup-parity`, `engine-history-roundtrip`,
`engine-simulator-parity`, `rust-newick-parity`, `rust-decimal-year-parity`,
`rust-stockholm-annotations-parity`, `gap-prob-rust-parity`. Plus the `_diag_*` probes:
`_diag_wasm_getlogf_parity`, `_diag_wasm_degenerate_parity`, `_diag_evolved_component_ulp`,
`_diag_pswm_isolation`, `_diag_fbd_sa_engine_peel`, and `_diag_reattach_forward_breakdown` — the last is
SELF-gated on an `engine_reattach_forward_probe` wasm export **that has never existed** and should be
**DELETED, not frozen**. (The other seven `_diag_*` files are TS-internal diagnostics with no Rust
counterpart and are out of scope for the freeze.)

**R4 — upgrade the 33 pre-existing UNPROVENANCED cargo fixtures** in `rust/tests/fixtures/` (consumed
by `felsenstein_parity.rs`, `smide_parity.rs`, `tkf92_parity.rs`, `fsa_parity.rs`,
`felsenstein_h_abcdefg_repro.rs`): tolerance `1e-9` → hex-exact, add the provenance / `minted` /
`question` blocks, fold into `INDEX.json`. Also `rust/src/testdata/i5_{sequence,iupac}_fixture.json`
and `rust/tests/data/o3c-prefill/`. These are the cells most at risk of R-A (freezing a wrong value):
they were generated by a TS dump with no recorded gate and no recorded toolchain.

**R5 — harness REHOMING, not freezing (both sides are already Rust).** The 21 Rust-oracle `native-cli-*`
suites listed above — `parity`, `trajectory-hash`, `loadmodel`, `move-weights`, `ordered-edges`, the
10-file resume family (`resume`, `-cat`, `-gtr`, `-gy94`, `-indel`, `-mixdom`, `-mixture`, `-mode2`,
`-percolumn`, `-scalar`), `build-manifest`, `options-spec`, `branch-site-moving`,
`cmixture-class-weight-seed`'s TKF-DP guard, `combination-matrix`'s non-TS assertions. Their ORACLE is
Rust; only the HOST is jest. Port the driver to cargo (`rust/tests/`), do not mint goldens for them.

**R6 — the trajectory-digest layer's cross-tier anchor.** The four frozen cells' digests are
`certified_by: "native-self"` because the TS CLI has no `--trajectory-hash` counterpart; the
native == wasm anchor is `native-cli-trajectory-hash.test.ts`, whose five cases do **not** include these
argv. Extend it (or its successor) to cover the frozen cells, so each digest has a second witness. Until
then the honest statement is in the fixture: that layer is native-only.

**R7 — nothing to freeze (unported ⇒ no answer to certify).** `--rung-concurrency > 1`, `--families`,
`--shared-tree`, `--auto`, `--chains`, `--asdsf`, `--subst-model`, `--nn-log-trajectories` (refused by
name natively); `--sample-dynfield` (OMITTED BY DIRECTIVE, not a gap); the periodic
`--snapshot-interval` write; the TS-exact `manifestDigest`; the CAT-topology (`tkfdpTopology`) move; the
CAT data-informed profile move (#146).

**R8 — the TS-only tiers that are NOT part of this freeze and must not be silently dropped.** The
`_stat_*` / `_ultrastat_*` DB/SBC/flux suites (T4.1's subject, not T4.2's), `cli-*.test.ts`,
`web/src/__tests__/*`, the WebGPU parity harness (`npm run test:webgpu`), and the three env-dependent
suites (`benchmarks`, `ledger-sqlite-store`, `mcp-server`). The web UI stays TS by directive, so its
suites stay.

**R9 — cells that must be REFUSED minting, by name.** Freezing a cell that is known-wrong on one side
is the purest form of the dominant risk, so the mint must never accept: the `--sample-cmixture` ×
align/topology `known-divergence` row if it ever reappears; **`--gtr --invariable --gamma 4`**, the
third 1-ULP native-vs-TS C-mixture-adjacent residual (⚠ **corrected 2026-10-31:** re-measured at HEAD
`59cd4fdc`, seed 42 × 200 iters, **`--gtr --invariable` WITHOUT `--gamma` is now exactly 0 differing rows
and must NOT be refused** — the outside-association fix closed it; only the `--gamma 4` variant is still
divergent, and it is down to **3 rows / one state / 1 ULP** from the recorded 9 rows — independently
re-measured 2026-10-31: `--gtr --invariable` 0 rows, `--gtr --invariable --gamma 4` 3 rows at iterations
94/95/96, Δ 1.4210854715202004e-14, `-o` byte-identical); **plain `--mixdom` is NO LONGER a refusal —
FIXED 2026-10-31**, root-caused to the native d3f1 wire's lossy `exch = (S·π_b)/π_b` round-trip and closed
to **exactly 0** on 9 configurations (`doc/findings/rust-port-mixdom-exch-roundtrip-2026-10-31.md`; gate
`ts/__tests__/native-cli-mixdom-exch-parity.test.ts`), so it is an ordinary parity cell; the realign ×
`mixProfileGibbs` OPEN CANARY was ROOT-CAUSED and closed to exactly 0 on 2026-10-30 (the mixture
Holmes-Rubin outside-pass association), so it is no longer a refusal but an ordinary parity cell; the two
SELF-gated skips
(`ledger-dynamodb-store`, `_diag_reattach_forward_breakdown`); and every composition whose refusal
message asserts a parity fact (those need their own live gate, per the Batch-H rule).

**R9 additions from R1e batch 1 (2026-11-20).** ⚠ Note that these introduce a SECOND refusal reason
alongside "known-wrong on one side": **NON-FREEZABLE** (the answer is right but not reproducible, or
the question is not expressible).  Both must be refused, but only the first is a correctness
statement — do not conflate them when reading this list.
1. **`import` × `manifest.json`, all 13 cells — NON-FREEZABLE.** MEASURED non-deterministic: a
   wall-clock `timestamp` plus the absolute out-dir embedded twice.  Refuse until **H5** makes the
   generator deterministic AT SOURCE.
2. **`resume-cross-tier`, all 7 four-leg families + the 2 codon cells, as RESUME cells —
   NON-EXPRESSIBLE.** A two-invocation `--checkpoint`-then-`--resume` sequence; `run_cell` spawns one
   process.  Leg 1 alone is expressible and 3 of the 7 already exist as `mcmc/{base-dna,gtr,gamma4}`;
   the other 4 (`--sample-indel`, `--sample-cat`, `--mixdom`, `--sample-raser`) belong in R1a.
3. **`resume-cross-tier --summed-out-msa` — KNOWN-WRONG** (the classic reason): it pins a TS DEFECT by
   design — TS writes an unresumable checkpoint, exits 0, then dies `unknown StateSlot kind:
   'AncestralSeqs'`, while the native refuses the write upfront.  Never mintable.
4. **`resume-cross-tier` legs 3 and 4 generally** — they assert a TS BEHAVIOUR, not a native answer.
5. **`launch`, all 3 cells — WRONG TRANCHE, not refused on merit.** Its oracle is NATIVE
   (`native launch == native mcmc`; its own header says "NOT asserted here: native launch == *TS*
   launch"), so there is no TS certification to transcribe and `golden mint` would refuse for the
   right reason.  **R5 rehome.**
6. **`validate-composition` (8) + the error halves of `score-msa` (5), `consensus-tree` (3),
   `posterior-predictive` (4), `model-finder` (1), `consensus-alignment` (1), `init` (1), `import` (1),
   `calibrate-weights` (1), `treeless-bionj` (1), `rate4site` (1) — ~27 tests, BLOCKED ON H3**, not
   refused on merit.  Freeze as ONE stderr/exit-code increment together with R1a's `flag-surface` +
   `latent-state-refusals`, so the layer is designed once.
7. **`init --aligner {fsa, profile-nj}` as SEPARATE cells — VACUOUS.** Measured byte-identical to
   `viterbi-sl` on the suite's fixture (sha `158051ce9e03802f` ×3).  One cell is frozen and the
   collapse is RECORDED in it; see the hazard table's flag-axis row.

### Risks, and the mechanical defences actually in place
**R-A (dominant): freezing a wrong value canonises a bug — permanently and invisibly.** A golden has
zero statistical power about correctness; if the certification was wrong the freeze makes the bug
immortal and PROTECTS it. Six interlocking defences, every one mechanical rather than procedural:
1. **Freeze-only-green.** `minted.gate_at_mint` must name a live differential jest test that was
   passing; `golden mint` refuses without it. The freeze is a TRANSCRIPTION of green evidence.
2. **Mint-time equality, re-checked in Rust.** `scripts/golden/mint.ts` runs both tiers and asserts
   byte equality — and then `evolmoves golden mint` **re-reads the TS bytes and refuses unless they
   equal the native bytes it is about to freeze**. The certification is a checked fact, not a claim the
   TS driver can assert into existence by passing a flag.
3. **Non-empty `cross_checks[]`, enforced at load**, with `ts-only` cells tagged `trust:
   "single-oracle"` in the index so the weakest are a countable list. *Today all four cells are
   single-oracle; the cargo tier prints the count every run.* Cells with a genuinely independent oracle
   should use it — this repo has unusually many: the FBD→crBD→Yule reduction bit-check, FBD `E`/`q` vs
   an independent ODE integration, Padé-13 `expm` vs the analytic 2-state telegraph, the degree-2
   `computeLogSub` vs a hand-assembled d-separation factorisation, BMTR `N=1` reducing to
   `reattachMTM`, GTR-mixture pooled stats reducing to single-class, the K=1/G=1/ω0=1 plugin
   reductions, and the flat-left-fold `log_prior` vs TS `sumPrior`.
4. **Refuse R9's known-divergence and skipped cells.**
5. **Audit only.** `build.exec_mode != "Audit"` is refused at load; `golden` forces the Audit tier.
6. **Append-only `history[]` + `--reason`-mandatory regen**, which flips `minted.oracle` to
   `rust-regen`. Plus a tamper gate: editing frozen bytes out from under the cell's recorded sha256 is
   GOLDEN UNTRUSTED, so a hand-tweaked artifact cannot pass as a mint.

**R-B: the freeze degenerates into "regen until green".** Controls are workflow-shaped because the risk
is: regen is a separate binary subcommand (never a test flag, never an env var — repo rule), requires
`--reason`, records the prior bytes' sha + the prior build block, and flips `oracle` so decayed cells
stay queryable. Text goldens make the diff size itself the alarm. **Honest admission: nothing can
PREVENT a determined regen; what this guarantees is that it leaves a record.** A CI rule flagging a PR
that regenerates more than a threshold of cells without a `GOLDEN-REBASELINE:` commit line is NOT yet
implemented — named here.

**R-C: stale conflated with regressed.** Addressed structurally: staleness is checked from the spec +
the inputs on disk BEFORE the binary is run, so a changed question cannot reach the comparison; the
report NAMES the field (`seed: golden asks "42", harness supplies "7"`) rather than dumping two command
lines; and the verdict variants/exit codes are disjoint.

**R-D: provenance comparison turning the tier red on a toolchain bump.** The provenance block is
DIAGNOSTIC and excluded from pass/fail on purpose — including it would make every rustc bump red, whose
natural response is a mass regen, i.e. exactly R-B. No sensitivity of the Audit-tier floats to any
provenance field has been DEMONSTRATED, and the design argues against it (`detgemm` fixes the IEEE op
order with no `reduce_add`/FMA; `detm` fixes the libm). On a byte mismatch the harness prints both
blocks and names the differing fields as CANDIDATE causes, with that caveat in the message. `libm` is
the one genuinely plausible axis and is recorded with the other three float-relevant deps.

**R-E: the freeze is mistaken for a replacement.** Frozen fixtures are **ADDITIVE until TS is actually
retired**: both a golden and its live differential twin must pass. ⛔ **A frozen value disagreeing with
a green TS gate is INFORMATION — report it, never `golden regen` it away.** Stated in the harness docs,
in `golden_mcmc.rs`, and in the failure message itself.

## Phase 4 — retire TS
- **T4.3 `--descriptor`/options-spec source-of-truth TS→Rust (#165):** reverse the codegen (Rust owns
  options_spec_data.json / plugin_descriptors.json; TS generates FROM Rust).
- **T4.4** make Rust authoritative; the web UI stays TS (per directive); retire the TS kernel/CLI.

## NOT gaps (intentional omissions — do not "fix")
dynfield cap>2 (`--sample-dynfield`, DROPPED by directive); renderBeastLog/MrBayes/historyToNewick (TS-test +
web-only, never CLI writers); `--trace-dashboard` HTML (web/post-run readout). The #71 "I/O layer" label is
stale-done for the CLI (input + the real output writers are ported).
