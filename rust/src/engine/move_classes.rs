//! Cluster B — the DECLARATIVE substitution-owner capability table.
//!
//! Every `--sample-<owner>` plugin that OWNS the substitution factor (and the two that own BOTH factors)
//! restricts which MCMC moves the engine will dispatch: a column-keyed latent `z` forbids re-aligning
//! moves, a topology-keyed foreground set forbids topology moves, an owner that folds its own mixture
//! forbids a composed `+Γ`/`+I` rate mixture, and an indel owner forbids the base indel machinery.
//!
//! Those restrictions used to live as ~48 hand-rolled `assert!`s in `EngineState::new` — twelve near-
//! verbatim copies of the same align/topology weight conjunction, twelve copies of the
//! `let m2_dated_topo = …` derivation, and thirteen copies of `assert!(sub.mix.is_trivial())`.  Copies
//! drift: the asymmetries the copies accumulated (which owner checks `batchReattach`, which checks
//! `sliceBranch`) were invisible.  So the capability set is now PURE DATA — one [`OwnerCaps`] row per
//! owner in [`OWNER_CAPS`] — and the check is a pure function keyed by the row's tag
//! ([`check_owner_caps`]), the engine's `match`-on-tag / `SubFactor` / `TreePriorKind` idiom (NO stored
//! closures — repo HARD RULE).  `rust/src/engine/adapt.rs:adapt_move_class` is the precedent.
//!
//! The table began as a FAITHFUL TRANSCRIPTION of the asserts it replaced.  Making the asymmetries
//! VISIBLE was the point, and batch B2-{d,e} then resolved the three the transcription exposed, each
//! against the TS reference rather than by tidying:
//!   * `TopoSet::NONE.batch_reattach` `true`→`false` — an accumulated omission; TS refuses BMTR for every
//!     one of these owners (`batchReattach ∈ MODE1_TOPOLOGY_MOVES`).  A pure widening.
//!   * `summed-out.allows_slice_branch` `true`→`false` — a measured, CLI-reachable MIS-SCORE (the slice
//!     density and the carried target are different formulae), bisected native-vs-TS.  NOT a TS
//!     move-weight question: TS deliberately keeps sliceBranch live there; the engine cannot score it.
//!   * a `tkfdp` row ADDED — it had none, so nothing refused `--sample-tkfdp` × align/topology and the
//!     base align arm scored the folded factor against a TkfDp-factor target.
//! A `true` still means only "this owner does not constrain that weight", so changing a flag changes
//! which configurations the engine refuses: each flip needs its own gate.
//!
//! Single source of truth: the OWNERSHIP booleans (`owns_substitution` / `owns_indel`) are cross-checked
//! against the embedded TS plugin registry (`crate::cli::plugin_descriptors`) by `owner_caps_match_plugin_registry`
//! below, so a TS-side ownership change cannot silently diverge from this table.  The MOVE-capability
//! flags cannot come from the registry yet: only `electric-monk` declares `disablesMoves` in TS; the
//! seven owners here hand-roll their disables in `ts/run-analysis.ts` (adding `disablesMoves` to those
//! descriptors is a separate TS-side change).

// The derived latent-state-carry predicates at the bottom read the native run CONFIG (upstream of
// `EngineState`), which is where the CLI must refuse — hence this one import in an otherwise data-only module.
use crate::engine::NativeRunConfig;

/// Which re-aligning moves an owner permits.  `false` ⇒ the engine refuses a nonzero weight (loud).
#[derive(Debug, Clone, Copy)]
pub(crate) struct AlignSet {
    pub(crate) branch: bool,
    pub(crate) node: bool,
    pub(crate) subtree: bool,
}

impl AlignSet {
    pub(crate) const NONE: AlignSet = AlignSet { branch: false, node: false, subtree: false };
    pub(crate) const ALL: AlignSet = AlignSet { branch: true, node: true, subtree: true };
}

/// Which topology-changing moves an owner permits.  `false` ⇒ the engine refuses a nonzero weight.
/// `dated` covers the Mode-2 dated movers (`timeValidSlide` / `timeValidSlideMtm`) as one bit — the
/// `let m2_dated_topo = mode2.map_or(false, |m| m.w_time_valid_slide > 0 || m.w_time_valid_slide_mtm > 0)`
/// derivation that was copied verbatim twelve times.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TopoSet {
    pub(crate) prune_graft: bool,
    pub(crate) prune_graft_align: bool,
    pub(crate) slide_node: bool,
    pub(crate) slide_node_align: bool,
    pub(crate) reattach_mtm: bool,
    pub(crate) nni: bool,
    pub(crate) nnia: bool,
    /// batchReattach (BMTR).  The asymmetry this table originally made visible — only the RASER row
    /// checked it, every other column-keyed owner left it `true` — is CLOSED as of B2-e: it was an
    /// accumulated omission in the hand-rolled conjunctions, not a capability (TS refuses BMTR for all of
    /// them, since `batchReattach ∈ MODE1_TOPOLOGY_MOVES`).  See [`TopoSet::NONE`].
    pub(crate) batch_reattach: bool,
    /// Mode-2 dated topology (`timeValidSlide` / `timeValidSlideMtm`).
    pub(crate) dated: bool,
}

impl TopoSet {
    /// Every Mode-1 + dated topology mover refused — INCLUDING `batchReattach`.
    ///
    /// ★ Batch B2-e: `batch_reattach` was `true` here (so a `TopoSet::NONE` owner refused every topology
    /// move EXCEPT BMTR).  That was an ACCUMULATED ACCIDENT, not a capability: the refusals this table
    /// replaced were hand-rolled per-move conjunctions that simply never listed `batchReattach`.  TS
    /// REFUSES it for all of these owners — `batchReattach` is a member of `MODE1_TOPOLOGY_MOVES`
    /// (`ts/mcmc-runner.ts:1759-1762`), and both `FIXED_ALIGNMENT_DISABLED_MOVES` and
    /// `FIXED_TOPOLOGY_DISABLED_MOVES` are DERIVED from that set — so `true` declared a capability the
    /// reference does not have.  Only the `raser` row (its own `TopoSet`) had ever set it `false`, which is
    /// why RASER looked like "the one row that constrains batchReattach"; in fact RASER was the only row
    /// that had it RIGHT.  Flipped to `false`: a pure WIDENING of an existing refusal (no config that
    /// previously produced a number changes — via the native CLI every `NONE` owner already has
    /// `eff_batch_reattach == 0` through `fixed_topology`, so this closes the direct-engine/wasm hole only).
    pub(crate) const NONE: TopoSet = TopoSet {
        prune_graft: false,
        prune_graft_align: false,
        slide_node: false,
        slide_node_align: false,
        reattach_mtm: false,
        nni: false,
        nnia: false,
        batch_reattach: false,
        dated: false,
    };
    /// No topology restriction at all (the `gy94` row: its only guard is the trivial-mixture backstop).
    pub(crate) const ALL: TopoSet = TopoSet {
        prune_graft: true,
        prune_graft_align: true,
        slide_node: true,
        slide_node_align: true,
        reattach_mtm: true,
        nni: true,
        nnia: true,
        batch_reattach: true,
        dated: true,
    };
}

/// The move weights an owner's capability row is checked against — plain data gathered from the
/// `EngineState::new` arguments + the `x5` config + the Mode-2 state, so [`check_owner_caps`] needs no
/// access to the engine.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MoveWeights {
    pub(crate) align_branch: f64,
    pub(crate) align_node: f64,
    pub(crate) align_subtree: f64,
    pub(crate) prune_graft: f64,
    pub(crate) prune_graft_align: f64,
    pub(crate) slide_node: f64,
    pub(crate) slide_node_align: f64,
    pub(crate) reattach_mtm: f64,
    pub(crate) nni: f64,
    pub(crate) nnia: f64,
    pub(crate) batch_reattach: f64,
    /// `true` iff Mode-2 is active AND a dated topology mover carries weight.
    pub(crate) dated_topo: bool,
}

/// One owner's declared capabilities.  `tag` keys the dispatch (see [`owner_active`]); `flag` is the CLI
/// flag that turns the owner on (documentation + the drift guard's registry lookup).
#[derive(Debug, Clone, Copy)]
pub(crate) struct OwnerCaps {
    pub(crate) tag: &'static str,
    /// The CLI flag that activates the owner.  DECLARATIVE documentation (the row is a descriptor, not
    /// a dispatcher) — read by the tests, not by the engine, hence the allow.
    #[allow(dead_code)]
    pub(crate) flag: &'static str,
    /// The TS plugin-registry descriptor name — the key the `plugin_descriptors.json` drift guard uses.
    /// DECLARATIVE (read by the guard test, not the engine), hence the allow.
    #[allow(dead_code)]
    pub(crate) plugin: &'static str,
    pub(crate) allows_align: AlignSet,
    pub(crate) allows_topology: TopoSet,
    /// The owner folds its own mixture ⇒ a composed `+Γ`/`+I` rate mixture would double-count.
    pub(crate) needs_trivial_mix: bool,
    /// The owner also owns the indel factor ⇒ `--electric-monk` / `--mixfrag` / `--sample-indel` refused.
    pub(crate) owns_indel: bool,
    /// ★★ Whether BASE indel-rate sampling (`--sample-indel`, i.e. `indel_prior_h > 0`) composes with
    /// this owner.  **Split out of `owns_indel` on 2026-12-28, and the split is the point.**
    ///
    /// ⛔ `owns_indel` is a STRUCTURAL MIRROR of the TypeScript plugin registry —
    /// `owner_caps_match_plugin_registry` asserts `c.owns_indel == d.owns_indel` against it, and
    /// `cli/manifest_builder.rs` reads it to declare factor ownership — so it CANNOT be flipped to lift a
    /// composition.  It was doing double duty: *"this owner computes the indel factor"* AND *"therefore
    /// refuse `--sample-indel`".  That is the `composes_with_trait` / `owns_both_factors` shape this
    /// estate has already paid for once, where lifting a capability silently re-scoped two censuses.
    ///
    /// ✔ THE VALUE IS DERIVED FROM WHAT THE OWNER'S TARGET CAN SEE, not from what the reference does.
    /// `chain_target` hands `lambda`/`mu`/`r` to `summed_out_target`, so a summed-out chain's target
    /// MOVES when the rates move ⇒ `true`.  `mixdom_target` takes `md.sampled.params` and never reads
    /// the base rates at all (mixdom.rs's own note: they are *"the DECOUPLED base that shapes the realign
    /// PROPOSAL densities"*), so a MixDom indel slide would score `new_ll == cur_ll` and accept on the
    /// prior alone — a silently wrong sampler ⇒ `false`, refused BY NAME.
    /// ⚠ The reference RUNS both (✔ MEASURED 2026-12-28: `--mixdom --sample-indel` on a protein fixture
    /// exits 0 with `indelRSlide 1/1`), so the MixDom half is a REAL gap, not a mirror — it is simply a
    /// different increment, because its rates would have to reach the ordered forward.
    pub(crate) composes_with_indel_rate_sampling: bool,
    /// The owner owns the substitution factor (drives the mutual-exclusion census).
    pub(crate) owns_substitution: bool,
    /// Mode-2 (dated time-tree) at all — not just dated topology.
    pub(crate) allows_mode2: bool,
    /// `sliceBranch` (§X5b): its peel is single-class + FOLDED-generator, so a factor-override owner
    /// diverges.
    ///
    /// ★ Batch B2-e: `summed-out` was `true` here (transcribed as a "named latent gap" on the theory that
    /// the pre-existing conjunction had merely omitted it).  It is a REAL, CLI-REACHABLE MIS-SCORE, now
    /// flipped to `false`.  Measured + bisected: `--summed-out-msa --weight-slice-branch 1` (lg.json,
    /// 4-taxon protein, 20 iters, seed 42) gives native ≠ TS, while the SAME run WITHOUT
    /// `--weight-slice-branch` is byte-identical — so `sliceBranch` is exactly the culprit.  The mechanism
    /// is the §X5b seam this field exists for: `slice_branch_move`'s slice density `g̃` scores
    /// `peel.evaluate(ell) + indel_factor.log_indel(..)` (the single-class FOLDED peel over the resident
    /// `q`), but a summed-out chain's carried target is `summed_out_ell` (the both-factors ancestral
    /// overlay) — so the slice samples from a DIFFERENT density than the chain's target, i.e. the wrong
    /// stationary law, not merely a different trajectory.  NOTE this is NOT about TS's move weights: TS
    /// deliberately KEEPS sliceBranch live for summed-out (`summedOutDisabled =
    /// FIXED_TOPOLOGY_DISABLED_MOVES`, which excludes it — see the "KEEP: ... sliceBranch" comment at
    /// `ts/run-analysis.ts`).  The ENGINE simply cannot score it, so the faithful behaviour is the same
    /// loud deferred-by-name refusal every other override owner gets (cf. `gy94`, whose TS side likewise
    /// has no disable block).
    pub(crate) allows_slice_branch: bool,
    /// Does this owner's LATENT STATE survive an inter-swap `--replica` BLOCK boundary?
    ///
    /// The serial MC³ driver (`rust/src/bin/evolmoves/replica.rs`) rebuilds each rung's run config from
    /// the template every block and carries only the six `RungCarry` families (indel λ/μ/r + slide σ/window,
    /// `sub_mix`, `gtr`, `gy94`, `raser`, `mutsel`).  Anything else — a column→class `z`-map, mixture
    /// weights, a cap-2 partition + Potts `H` + α_Z, an ancestral overlay — is RE-INITIALISED from the
    /// template at every swap interval, silently.  `false` ⇒ the native CLI must refuse `--replica` for this
    /// owner BY NAME (`replica_uncarried_owner`).
    pub(crate) carried_across_replica_blocks: bool,
    /// Is this owner's LATENT STATE captured in, and restored from, a `--checkpoint` `Snapshot`?
    ///
    /// Distinct from [`OwnerCaps::carried_across_replica_blocks`] — the two carries are DIFFERENT
    /// mechanisms with different coverage (the snapshot restores thirteen families via the
    /// `NativeRunConfig::resume_*` fields; the replica `RungCarry` only six), so `cat` / `site_omega` /
    /// `branch_omega` / `branch_site_omega` / `mutsel_sites` / `mixdom` are resumable but NOT
    /// replica-carried.  `false` ⇒ the native CLI must refuse `--checkpoint`/`--resume` for this owner BY
    /// NAME (`resume_uncarried_owner`): without a restore path the owner's latent state resets to its
    /// initial value on resume while the rng stream continues, so the chain is not the one that was saved.
    pub(crate) captured_in_snapshot: bool,
    /// \u{2605}\u{2605} **PORTED 2026-12-27 (port-debt I-21) \u{2014} every row is now `true` and the refusal is RETIRED.**
    /// Whether this owner's carried target can carry the \u{a7}A5 trait factor as an additive term.
    ///
    /// \u{26d4} It used to be `false` for the two BOTH-FACTOR owners, on the measured ground that their
    /// targets had no additive trait term, so the factor was silently dropped from `cur_ll` and then
    /// CLOBBERED by the trait term-ops.  \u{2714} Both halves were confirmed and then FIXED:
    /// `summed_out_target` / `mixdom_target` fold `trait_log_likelihood` at the reference's position, and
    /// the trait arms re-score through [`chain_target`] rather than `engine_likelihood`.  MEASURED
    /// byte-identical cross-tier on 10 cuts.
    ///
    /// \u{26a0} The STRUCTURAL fact this bit used to double as \u{2014} *"this owner's carried target is not an
    /// `engine_likelihood` call"* \u{2014} now lives in [`OwnerCaps::owns_both_factors`], because two censuses
    /// were deriving that meaning from this bit and the lift would have emptied their populations.
    ///
    /// \u{2714} The mechanism is KEPT with an EMPTY membership (pinned by
    /// `declared_trait_composition_matches_the_target_shapes`), so a future owner that genuinely cannot
    /// carry the term must set `false` DELIBERATELY and supply its own measured `trait_msg`.
    pub(crate) composes_with_trait: bool,
    /// \u{2605}\u{2605} **STRUCTURAL, NOT A CAPABILITY: this owner REPLACES both likelihood factors, so its carried
    /// target is NOT an [`engine_likelihood`] call.**  Split out of `composes_with_trait` on 2026-12-27,
    /// which had been carrying BOTH facts \u{2014} *"refuse the trait composition"* AND *"this is a both-factor
    /// owner"* \u{2014} and two separate censuses were deriving the second meaning from the first.
    ///
    /// \u{26d4} The conflation was LATENT until the trait composition was ported (port-debt I-21): flipping
    /// `composes_with_trait` to `true` would have silently EMPTIED the both-factor population that
    /// `every_both_factor_owner_target_either_temperS_or_is_kept_out_of_replica` derives from it \u{2014} a guard
    /// that stops covering anything while staying green is the failure this estate spends its gate budget
    /// on.  (It happened to fail LOUDLY, because the census compares the two lists as SETS in both
    /// directions; a count-based check would have gone quiet.)
    ///
    /// \u{2714} This bit is the PERMANENT fact.  A `true` row owes an arm in [`chain_target`] \u{2014} without one its
    /// term-op accepts would score the base additive sum against an owner-target `cur_ll`, which IS I-21.
    pub(crate) owns_both_factors: bool,
    /// ★ 2026-10-29 — whether this owner's substitution peel can be scored against an EXTENDED
    /// observation table.  `ObsTable::iupac` is built over the BASE alphabet and is widened only by
    /// `rederive_blocks(c)` for a FOLDED RATE MIXTURE, so an owner whose peel runs over an m·A COMPOUND
    /// alphabet meets an extended index against a base-width table and the leaf fill panics.
    ///
    /// ONE bit, TWO PRODUCERS of extended indices — this is the same defect reached two ways, and
    /// treating them separately is how the second one survived:
    ///   * `cfg.gaps_as_missing` — the `--electric-monk` wildcard.
    ///   * `cfg.extended_obs`    — an IUPAC DEGENERATE RESIDUE (N / R / X / B) in the INPUT.
    /// MEASURED on a 4-taxon DNA fixture containing `N` and `R` (20 iters, DEFAULT weights): no owner /
    /// `--gamma 4` / `--invariable` / `--sample-cat` / `--partition` are all native == TS byte-identical
    /// on `-o` AND `--trace`, while `--sample-raser` and `--sample-raser-persite` PANIC (exit 101,
    /// "Felsenstein leaf fill: observed symbol 14 is outside the observation table (covers 0..4)") at the
    /// SAME assert site the gaps-as-missing case hits.  TS exits 1 on those two as well, so refusing is
    /// not a narrowing — it replaces a raw panic with a named refusal.
    /// ★ This CORRECTS the 2026-10-28 finding's §2 row #4, which recorded IUPAC input as fixed "for
    /// EVERY OWNER": it was fixed for no-owner, the folded rate mixture, CAT and partition only.
    ///
    /// This replaces a 13-term hand-maintained OR-list in `commands/mcmc.rs`, which (a) OMITTED
    /// `--sample-raser-persite` — so that composition reached the kernel and PANICKED (exit 101,
    /// "Felsenstein leaf fill: observed symbol … is outside the observation table") where every sibling
    /// got a graceful exit 1 — and (b) refused `--sample-cat` and `--partition`, which MEASURE as
    /// byte-identical native == TS on `-o` AND `--trace`, gapped and gapless (their per-class generator
    /// is a single A×A Q, not a C·A replication).  Same drift class as `owns_indel`.
    ///
    /// ⚠ DELIBERATELY OVER-BROAD, DECLARED: `raser` / `site-nu` are byte-identical native == TS on
    /// GAPLESS input (no gap ⇒ no wildcard is ever emitted ⇒ the base-width table is never mis-indexed)
    /// and only fail when the fixed alignment actually CONTAINS gaps.  The honest predicate is
    /// `(a gap was decoded) && !composes_with_gaps_as_missing`, which needs the gaps-as-missing parse to
    /// report whether it emitted a wildcard (`io/mod.rs:279` hardcodes `uses_extended: true`); that is a
    /// NAMED follow-up, not done here, because flipping `uses_extended` also re-selects `ObsTable::iupac`
    /// vs `legacy()` and would risk the bytes of the passing Electric-Monk gates.
    pub(crate) composes_with_gaps_as_missing: bool,
    /// ★ 2026-10-29 — whether this owner's substitution peel can be scored when a LEAF carries an
    /// EXTENDED observed index (an IUPAC degenerate code `N`/`R`/`X`/`B`, or the `*` internal-node
    /// placeholder — anything `decode_residue` maps past `alphabet.len()`, i.e. `uses_extended`).
    ///
    /// SEPARATE from [`OwnerCaps::composes_with_gaps_as_missing`] ON PURPOSE, and the separation is
    /// EVIDENCE, not taste.  Both producers install the same `ObsTable::iupac`, so one bit looked right —
    /// but merging them NARROWED a passing config: the `native-cli-tkfdp` fixture uses `*` placeholder
    /// rows for its named internal nodes, which sets `uses_extended`, and `--sample-tkfdp` works fine
    /// there while being (correctly) refused under `--electric-monk`.  One bit cannot say both.
    ///
    /// MEASURED under this producer (4-taxon DNA with `N` and `R`, 20 iters, DEFAULT weights, `-o` AND
    /// `--trace`): no owner / `--gamma 4` / `--invariable` / `--sample-cat` / `--partition` are native ==
    /// TS byte-identical, `--sample-tkfdp` works on the `*`-placeholder fixture, and `--sample-raser` /
    /// `--sample-raser-persite` PANIC (exit 101, "Felsenstein leaf fill: observed symbol 14 is outside
    /// the observation table (covers 0..4)") — their peel is over the m·A COMPOUND alphabet while the
    /// table is built over the BASE one.  TS exits 1 on those two as well, so refusing is not a
    /// narrowing: it replaces a raw panic with a named refusal.  Every owner NOT measured to fail keeps
    /// `true`, which is exactly its pre-guard reachability.
    /// ★ This CORRECTS the 2026-10-28 finding's §2 row #4, which recorded IUPAC input as fixed "for
    /// EVERY OWNER".
    pub(crate) composes_with_extended_leaf_obs: bool,
    /// ★ 2026-10-29 — whether this owner's realign arms support `--local-envelope` (the §X3 local
    /// alignment envelope).  `align_subtree_move`'s CAT arm carries a bare
    /// `assert!(!local_envelope, "engine: CAT alignSubtree + --local-envelope is deferred-by-name")` —
    /// a correctly-worded deferral delivered as a PANIC (exit 101) because, like `owns_indel`, it had no
    /// graceful CLI mirror.  Declaring it here gives it one, and makes the question total over owners.
    ///
    /// MEASURED, 25 iters, DEFAULT weights, `-o` AND `--trace`: the panic is ISOLATED TO CAT.  No owner /
    /// `--mixdom` / `--sample-mixdom` / `--summed-out-msa` / `--sample-cmixture` / `--sample-raser` /
    /// `--partition` are ALL native == TS byte-identical under `--local-envelope`, so only this row is
    /// `false`.  TS exits 0 for CAT, so this is a declared NARROWING, not a wrong answer.
    pub(crate) allows_local_envelope: bool,
    /// The align/topology refusal message (verbatim from the assert this row replaced).
    pub(crate) msg: &'static str,
    /// The `sub.mix.is_trivial()` refusal message.
    pub(crate) mix_msg: &'static str,
    /// The indel-ownership refusal message (`owns_indel` rows only).
    pub(crate) indel_msg: &'static str,
    /// The base-indel-rate-sampling refusal message (`composes_with_indel_rate_sampling: false` rows).
    pub(crate) indel_rate_msg: &'static str,
    /// The Mode-2 refusal message (`!allows_mode2` rows only).
    pub(crate) mode2_msg: &'static str,
    /// The trait-CTMC refusal message (`!composes_with_trait` rows only).
    pub(crate) trait_msg: &'static str,
    /// The refusal message for [`OwnerCaps::allows_local_envelope`] (`NO_MSG` when the row allows it).
    pub(crate) local_env_msg: &'static str,
}

const NO_MSG: &str = "";

/// The fifteen substitution/both-factor owners the engine can host, in the ORDER their asserts used to
/// run in `EngineState::new` (`summed-out` can be co-active with a substitution owner, so the order is
/// observable: it decides which message a doubly-invalid config reports).
pub(crate) const OWNER_CAPS: [OwnerCaps; 15] = [
    // RASER per-site ν — FIXED-alignment (column-keyed z) ⇒ align + topology refused.
    OwnerCaps {
        tag: "site-nu",
        flag: "--sample-raser-persite",
        plugin: "raser-persite",
        allows_align: AlignSet::NONE,
        allows_topology: TopoSet::NONE,
        needs_trivial_mix: true,
        owns_indel: false,
        composes_with_indel_rate_sampling: true,
        owns_substitution: true,
        allows_mode2: true,
        allows_slice_branch: false,
        carried_across_replica_blocks: true,
        captured_in_snapshot: true,
        composes_with_trait: true,
        owns_both_factors: false,
        composes_with_gaps_as_missing: false,
        composes_with_extended_leaf_obs: false,
        allows_local_envelope: true,
        msg: "engine: RASER per-site ν is FIXED-alignment (column-keyed z-map) — align/topology moves not wired. Use treeScale/branchSlide + siteNu.reassignGibbs/weightGibbs.",
        mix_msg: "engine: RASER per-site ν owns the substitution factor — sub.mix must be trivial (the m rate classes are the compound rate-class axis, not a folded +Γ)",
        indel_rate_msg: NO_MSG,
        indel_msg: NO_MSG,
        mode2_msg: NO_MSG,
        trait_msg: NO_MSG,
        local_env_msg: NO_MSG,
    },
    // branch-site-ω WITH --branch-site-omega-moving (§A2 INC-3): alignBranch + alignNode live (the
    // born-only Cat(w) re-seat); alignSubtree stays refused (gapped-codon rewind crash) and topology
    // always refused (it re-keys the topology-keyed fg_set).
    OwnerCaps {
        tag: "branch-site-omega-moving",
        flag: "--branch-site-omega-moving",
        plugin: "branch-site-omega",
        allows_align: AlignSet { branch: true, node: true, subtree: false },
        allows_topology: TopoSet::NONE,
        needs_trivial_mix: true,
        owns_indel: false,
        composes_with_indel_rate_sampling: true,
        owns_substitution: true,
        allows_mode2: true,
        allows_slice_branch: false,
        carried_across_replica_blocks: true,
        captured_in_snapshot: true,
        composes_with_trait: true,
        owns_both_factors: false,
        composes_with_gaps_as_missing: false,
        composes_with_extended_leaf_obs: true,
        allows_local_envelope: true,
        msg: "engine: branch-site-ω moving-align supports alignBranch + alignNode only; alignSubtree (gapped-codon rewind) + topology (re-keys the topology-keyed fg_set) are not wired — deferred-by-name (rust-port-branch-site-omega.md).",
        mix_msg: "engine: branch-site-ω owns the substitution factor — sub.mix must be trivial (the mixture is the 4 site-classes, not +Γ)",
        indel_rate_msg: NO_MSG,
        indel_msg: NO_MSG,
        mode2_msg: NO_MSG,
        trait_msg: NO_MSG,
        local_env_msg: NO_MSG,
    },
    // branch-site-ω WITHOUT --branch-site-omega-moving: column-keyed z + topology-keyed fg_set ⇒ both
    // align and topology refused.
    OwnerCaps {
        tag: "branch-site-omega",
        flag: "--branch-site-omega",
        plugin: "branch-site-omega",
        allows_align: AlignSet::NONE,
        allows_topology: TopoSet::NONE,
        needs_trivial_mix: true,
        owns_indel: false,
        composes_with_indel_rate_sampling: true,
        owns_substitution: true,
        allows_mode2: true,
        allows_slice_branch: false,
        carried_across_replica_blocks: true,
        captured_in_snapshot: true,
        composes_with_trait: true,
        owns_both_factors: false,
        composes_with_gaps_as_missing: false,
        composes_with_extended_leaf_obs: true,
        allows_local_envelope: true,
        msg: "engine: branch-site-ω × align/topology moves not wired without --branch-site-omega-moving (column-keyed z + topology-keyed fg_set) — deferred-by-name (rust-port-branch-site-omega.md). Use treeScale/branchSlide + the reassign/weight Gibbs + ω0/ω2 slides.",
        mix_msg: "engine: branch-site-ω owns the substitution factor — sub.mix must be trivial (the mixture is the 4 site-classes, not +Γ)",
        indel_rate_msg: NO_MSG,
        indel_msg: NO_MSG,
        mode2_msg: NO_MSG,
        trait_msg: NO_MSG,
        local_env_msg: NO_MSG,
    },
    // branch-ω (CO-2): κ is BRANCH-keyed, not column-keyed, so TS keeps ALIGNMENT moves on; only the
    // topology-keyed foreground set forces topology off.
    OwnerCaps {
        tag: "branch-omega",
        flag: "--branch-omega",
        plugin: "branch-omega",
        allows_align: AlignSet::ALL,
        allows_topology: TopoSet::NONE,
        needs_trivial_mix: true,
        owns_indel: false,
        composes_with_indel_rate_sampling: true,
        owns_substitution: true,
        allows_mode2: true,
        allows_slice_branch: false,
        carried_across_replica_blocks: true,
        captured_in_snapshot: true,
        composes_with_trait: true,
        owns_both_factors: false,
        composes_with_gaps_as_missing: false,
        composes_with_extended_leaf_obs: true,
        allows_local_envelope: true,
        msg: "engine: branch-ω × topology moves (pruneGraft/reattachMtm/nni/SPRA/slideNode + Mode-2 dated-topology) not wired — they re-key the topology-keyed foreground set — deferred-by-name (rust-port-branch-omega.md). align moves + treeScale/branchSlide + the ω-class slides ARE supported.",
        mix_msg: "engine: branch-ω owns the substitution factor — sub.mix must be trivial (the classes are per-branch ω's, not +Γ)",
        indel_rate_msg: NO_MSG,
        indel_msg: NO_MSG,
        mode2_msg: NO_MSG,
        trait_msg: NO_MSG,
        local_env_msg: NO_MSG,
    },
    // codon-site-ω — FIXED-alignment (column-keyed z) ⇒ align + topology refused.
    OwnerCaps {
        tag: "site-omega",
        flag: "--sample-site-omega",
        plugin: "codon-site-omega",
        allows_align: AlignSet::NONE,
        allows_topology: TopoSet::NONE,
        needs_trivial_mix: true,
        owns_indel: false,
        composes_with_indel_rate_sampling: true,
        owns_substitution: true,
        allows_mode2: true,
        allows_slice_branch: false,
        carried_across_replica_blocks: true,
        captured_in_snapshot: true,
        composes_with_trait: true,
        owns_both_factors: false,
        composes_with_gaps_as_missing: false,
        composes_with_extended_leaf_obs: true,
        allows_local_envelope: true,
        msg: "engine: codon-site-ω is FIXED-alignment — align/topology moves (incl. Mode-2 dated-topology) are not supported. Use treeScale/branchSlide + siteOmega.reassignGibbs/weightGibbs.",
        mix_msg: "engine: codon-site-ω owns the substitution factor — sub.mix must be trivial (the mixture is the per-column ω-grid, not +Γ)",
        indel_rate_msg: NO_MSG,
        indel_msg: NO_MSG,
        mode2_msg: NO_MSG,
        trait_msg: NO_MSG,
        local_env_msg: NO_MSG,
    },
    // RASER (global ν/α) — no column-keyed latent, so align AND the topology movers are wired
    // (CO-2 / T2.6 / B3).
    //
    // ★ B3 step 2 LIFTED `batchReattach`; ★ B3 step 5 LIFTS **Mode-2 dated topology**, the last one.
    //
    // ★ PLAN CORRECTION — the residual that held this refusal was NOT RASER's.  B2-a flipped both flags,
    // hit a panic in each, and recorded them as "FURTHER, INDEPENDENT base-A-vs-m·A confusion".  BOTH
    // panics were in fact the SAME obs-table crossing at the two call sites Cluster D's `PeelTables`
    // newtype did not reach — `candidate_logits_for_host` (BMTR's carried-CLV `g`-surrogate) and
    // `score_dated_edge_exact` (the dated attach scorer) still took a LOOSE `(q, pi, mix, &ObsTable)`
    // four-tuple, called as `(…, scorer_q, scorer_pi, sub.mix, tables.target())`: the BASE-A proposal
    // generator paired with the m·A TARGET table.  The arithmetic confirms it: "len is 20 but the index
    // is 20" is a `block_a = scorer_pi.len() = 20` scorer lit at state 20 by the m·A table, and "len is
    // 140 but the index is 140" is `6·20 + 20` — the last of 7 nodes' 20-wide CLV slices, NOT m·A at 7
    // classes.  B3 step 2 gave both fns a `ProposalSpace` and both panics went away.
    //
    // The dated flag then stayed `false` on a MEASURED one-ULP derived-branch-length difference, recorded
    // as RASER's.  ★ It is not: re-measured, `--sample-raser × --time-tree` is BYTE-IDENTICAL to the TS CLI
    // across 45 non-vacuous configs (DNA-4 / protein-6 / protein-8 × seeds 1/3/5/7/11/17/23/42/99 × dated
    // weights 1/2/4 × m = 2/4/7 × {single-try, MTM, both} × {contemporaneous, --dates} × {uniform,
    // likelihood} attach × 200/300/600 iters; the dated MTM fires 39-246 times with 15-118 accepts).  The
    // one-ULP case reproduces on a PLAIN `--time-tree` chain with NO owner, i.e. it was a live
    // faithfulness defect in an ALREADY-SHIPPED config: `time_valid_slide_move`'s accept arm re-derived
    // EVERY branch length from (times, rates), which TS does not do.  Fixed there (see that arm), and the
    // dated flag is lifted here on the fixed engine.
    OwnerCaps {
        tag: "raser",
        flag: "--sample-raser",
        plugin: "raser",
        allows_align: AlignSet::ALL,
        allows_topology: TopoSet::ALL,
        needs_trivial_mix: true,
        owns_indel: false,
        composes_with_indel_rate_sampling: true,
        owns_substitution: true,
        allows_mode2: true,
        allows_slice_branch: false,
        carried_across_replica_blocks: true,
        captured_in_snapshot: true,
        composes_with_trait: true,
        owns_both_factors: false,
        composes_with_gaps_as_missing: false,
        composes_with_extended_leaf_obs: false,
        allows_local_envelope: true,
        msg: NO_MSG,
        mix_msg: "engine: RASER owns the substitution factor — sub.mix must be trivial (the m rate classes are IN the compound; a +Γ sub-mixture would double-count)",
        indel_rate_msg: NO_MSG,
        indel_msg: NO_MSG,
        mode2_msg: NO_MSG,
        trait_msg: NO_MSG,
        local_env_msg: NO_MSG,
    },
    // MutSel (T2.9) — align + every Mode-1 topology mover (pruneGraft / SPRA / nni / nniAlign /
    // slideNode / slideNodeAlign) + reattachMtm / batchReattach wired; only Mode-2 dated topology is
    // deferred (the dated-mover Class-E owner-prior fold).
    //
    // ★ `slide_node` / `slide_node_align` were flipped `false`→`true` HERE (Cluster I), after RETRACTING
    // the "pre-existing codon-model slideNode defect" that justified the refusal.  No such defect exists:
    // `slide_node_move` is alphabet-agnostic (no alphabet literal / `pi.len()` compare / residue indexing
    // / reachable panic; its obs-table arguments are textually identical to SPRA's and pruneGraft's), and
    // a plain codon run PROVES it — `-m ecm-rest.json --sample-gy-omega --weight-slide-node 1` is
    // native==TS BYTE-IDENTICAL and non-vacuous (24 proposals / 4 accepted / 4 topology changes), as is
    // `--sample-mutsel` × slideNode (27/7/7) and × slideNodeAlign (27/8/8).  The observed nonzero exit was
    // (a) the raw engine panic this row used to raise, plus (b) the bare-codon CLI refusal ("a codon model
    // requires a codon substitution factor") — not slideNode.  The real gap was COVERAGE: slideNode had
    // never been exercised at A=61 in any tier (`rust/src/engine/tests.rs` has zero `slide_node`, and every
    // codon case in engine-logsub-parity sets `slideNode: 0`); `native-cli-mutsel-topology.test.ts` now
    // gates it.
    OwnerCaps {
        tag: "mutsel",
        flag: "--sample-mutsel",
        plugin: "mutsel",
        allows_align: AlignSet::ALL,
        allows_topology: TopoSet {
            prune_graft: true,
            prune_graft_align: true,
            slide_node: true,
            slide_node_align: true,
            reattach_mtm: true,
            nni: true,
            nnia: true,
            batch_reattach: true,
            dated: false,
        },
        needs_trivial_mix: true,
        owns_indel: false,
        composes_with_indel_rate_sampling: true,
        owns_substitution: true,
        allows_mode2: true,
        allows_slice_branch: false,
        carried_across_replica_blocks: true,
        captured_in_snapshot: true,
        composes_with_trait: true,
        owns_both_factors: false,
        composes_with_gaps_as_missing: false,
        composes_with_extended_leaf_obs: true,
        allows_local_envelope: true,
        msg: "engine: MutSel × Mode-2 dated-topology (timeValidSlide / timeValidSlideMtm — the dated-mover Class-E owner-prior fold) is not yet wired — deferred-by-name (T2.9). MutSel × pruneGraft/nni/nniAlign/SPRA/slideNode/slideNodeAlign + align moves + reattachMtm/batchReattach ARE dispatched (reattachMtm has a known native-vs-TS K=4-MTM divergence under investigation).",
        mix_msg: "engine: MutSel owns the substitution factor — sub.mix must be trivial (a folded +Γ/+I mixture; the MutSel likelihood is single-class — TS mutSelPrior's subOverride discards params.sub, so the engine loudly rejects the incoherent config TS silently single-classes)",
        indel_rate_msg: NO_MSG,
        indel_msg: NO_MSG,
        mode2_msg: NO_MSG,
        trait_msg: NO_MSG,
        local_env_msg: NO_MSG,
    },
    // MutSel-sites — FIXED-alignment (column-keyed z) ⇒ align + topology refused.
    OwnerCaps {
        tag: "mutsel-sites",
        flag: "--sample-mutsel-sites",
        plugin: "mutsel-sites",
        allows_align: AlignSet::NONE,
        allows_topology: TopoSet::NONE,
        needs_trivial_mix: true,
        owns_indel: false,
        composes_with_indel_rate_sampling: true,
        owns_substitution: true,
        allows_mode2: true,
        allows_slice_branch: false,
        carried_across_replica_blocks: true,
        captured_in_snapshot: true,
        composes_with_trait: true,
        owns_both_factors: false,
        composes_with_gaps_as_missing: false,
        composes_with_extended_leaf_obs: true,
        allows_local_envelope: true,
        msg: "engine: MutSel-sites is FIXED-alignment (per-column z-map) — align/topology moves (incl. Mode-2 dated-topology) are not supported. Use treeScale/branchSlide + siteMutsel.reassignGibbs/weightGibbs/fitnessSlide.",
        mix_msg: "engine: MutSel-sites owns the substitution factor — sub.mix must be trivial (the mixture is the per-column fitness-profile classes, not +Γ)",
        indel_rate_msg: NO_MSG,
        indel_msg: NO_MSG,
        mode2_msg: NO_MSG,
        trait_msg: NO_MSG,
        local_env_msg: NO_MSG,
    },
    // CAT (§A2 INC-1/1b) — the moving-alignment born-only column repair wires ALL THREE realign moves;
    // the topology movers would re-key the z-map across a tree change ⇒ refused.
    OwnerCaps {
        tag: "cat",
        flag: "--sample-cat",
        plugin: "cat",
        allows_align: AlignSet::ALL,
        allows_topology: TopoSet::NONE,
        needs_trivial_mix: true,
        owns_indel: false,
        composes_with_indel_rate_sampling: true,
        owns_substitution: true,
        allows_mode2: true,
        allows_slice_branch: false,
        carried_across_replica_blocks: true,
        captured_in_snapshot: true,
        composes_with_trait: true,
        owns_both_factors: false,
        composes_with_gaps_as_missing: true,
        composes_with_extended_leaf_obs: true,
        allows_local_envelope: false,
        msg: "engine: CAT TOPOLOGY moves (pruneGraft/reattachMtm/nni/SPRA/slideNode + Mode-2 dated-topology) are not yet wired (deferred-by-name). alignBranch/alignNode/alignSubtree ARE wired via the moving-alignment column repair. Use treeScale/branchSlide/alignBranch/alignNode/alignSubtree + cat.reassignGibbs/alphaZSlice/profileSlide (+ CAT-GTR rhoSlide).",
        mix_msg: "engine: CAT owns the substitution factor — sub.mix must be trivial (the mixture is the per-column DP profile classes, not +Γ)",
        indel_rate_msg: NO_MSG,
        indel_msg: NO_MSG,
        mode2_msg: NO_MSG,
        trait_msg: NO_MSG,
        local_env_msg: "engine: CAT alignSubtree + --local-envelope is deferred-by-name (the §X3 local envelope is not threaded through the CAT born-only column repair). Use the full envelope (drop --local-envelope).",
    },
    // Within-locus partitions — FIXED-alignment (labels are column-keyed, build_msa order).
    OwnerCaps {
        tag: "partition",
        flag: "--partition",
        plugin: "partition-rate",
        allows_align: AlignSet::NONE,
        allows_topology: TopoSet::NONE,
        needs_trivial_mix: true,
        owns_indel: false,
        composes_with_indel_rate_sampling: true,
        owns_substitution: true,
        allows_mode2: true,
        allows_slice_branch: false,
        carried_across_replica_blocks: true,
        captured_in_snapshot: true, // ADAPT CHANNEL: the `adapt` half now travels (Snapshot.adapt)
        composes_with_trait: true,
        owns_both_factors: false,
        composes_with_gaps_as_missing: true,
        composes_with_extended_leaf_obs: true,
        allows_local_envelope: true,
        msg: "engine: partitions are FIXED-alignment (per-column labels) — align/topology moves (incl. Mode-2 dated-topology) are not supported. Use treeScale/branchSlide + partition.rateSlide (+ unlinked-gtr freq/exch slides).",
        mix_msg: "engine: partitions own the substitution factor — sub.mix must be trivial (the per-column dispatch is the model, not a folded +Γ)",
        indel_rate_msg: NO_MSG,
        indel_msg: NO_MSG,
        mode2_msg: NO_MSG,
        trait_msg: NO_MSG,
        local_env_msg: NO_MSG,
    },
    // C-mixture — marginalised profile mixture; its align/topology proposal emission would need the
    // profile-mixture-aware proposal seam (the +Γ RATE-mixture seam does not cover it).
    OwnerCaps {
        tag: "cmixture",
        flag: "--sample-cmixture",
        plugin: "c-mixture",
        // ★ B3 step 5 — WIDENED (measurement pending below).  TS has NO disable block for cmixture
        // (`ts/run-analysis.ts` never touches `moveWeights` for it), so TS runs alignSubtree/alignBranch/
        // alignNode at 5/3/3 and reattachMtm at 4 by DEFAULT; the engine zeroed all four.  The blocker was
        // the proposal-emission seam, now closed (`SubSpace::profile` ⇒ per-class `(Q_c, π^(c))` in the
        // PROPOSAL and in the reattach WEIGHT, not just the accept).
        allows_align: AlignSet::ALL,
        allows_topology: TopoSet {
            prune_graft: true,
            prune_graft_align: true,
            slide_node: true,
            slide_node_align: true,
            reattach_mtm: true,
            nni: true,
            nnia: true,
            batch_reattach: true,
            dated: false,
        },
        needs_trivial_mix: true,
        owns_indel: false,
        composes_with_indel_rate_sampling: true,
        owns_substitution: true,
        allows_mode2: true,
        allows_slice_branch: false,
        carried_across_replica_blocks: true,
        captured_in_snapshot: true, // ADAPT CHANNEL: the `adapt` half now travels (Snapshot.adapt)
        composes_with_trait: true,
        owns_both_factors: false,
        composes_with_gaps_as_missing: true,
        composes_with_extended_leaf_obs: true,
        allows_local_envelope: true,
        msg: "engine: C-mixture × Mode-2 dated-topology (timeValidSlide / timeValidSlideMtm) is not gated — deferred-by-name. C-mixture × align moves + every Mode-1 topology mover (reattachMtm/pruneGraft/nni/nniAlign/SPRA/slideNode/batchReattach) + treeScale/branchSlide + mixWeightGibbs/mixProfileGibbs/mixExchGibbs ARE supported.",
        mix_msg: "engine: C-mixture owns the substitution factor — sub.mix must be trivial (the profile mixture IS the model, not a folded +Γ)",
        indel_rate_msg: NO_MSG,
        indel_msg: NO_MSG,
        mode2_msg: NO_MSG,
        trait_msg: NO_MSG,
        local_env_msg: NO_MSG,
    },
    // MixDom — owns BOTH factors (the withIndelOrdering seam) and ALLOWS all three realign moves
    // (§A2 INC-2 wires the ψ reconcile for each).  FIXED-TOPOLOGY v1.
    OwnerCaps {
        tag: "mixdom",
        flag: "--mixdom",
        plugin: "mixdom",
        allows_align: AlignSet::ALL,
        allows_topology: TopoSet::NONE,
        needs_trivial_mix: true,
        owns_indel: true,
        composes_with_indel_rate_sampling: false,
        owns_substitution: true,
        allows_mode2: true,
        allows_slice_branch: false,
        carried_across_replica_blocks: true,
        captured_in_snapshot: true,
        composes_with_trait: true,
        owns_both_factors: true,
        composes_with_gaps_as_missing: false,
        composes_with_extended_leaf_obs: true,
        allows_local_envelope: true,
        msg: "engine: MixDom is FIXED-TOPOLOGY v1 — topology moves (pruneGraft/reattachMtm/nni/nniAlign + Mode-2 dated-topology) are not wired (a topology change needs the full ψ reconcile over created/destroyed branches). Use treeScale/branchSlide + alignBranch + resampleOrdering.",
        mix_msg: "engine: MixDom owns both likelihood factors and carries its own per-domain mixture — sub.mix must be trivial (no folded +Γ/+I).",
        indel_rate_msg: "engine: MixDom scores its target through the ordered per-domain forward, which never reads the base indel rates \u{3bb}/\u{3bc}/r \u{2014} they are the DECOUPLED base that shapes the realign PROPOSAL densities only. Sampling them would leave new_ll == cur_ll, so every move would accept on the prior alone: a silently wrong sampler rather than a slower one. \u{2714} MEASURED 2026-12-28: the REFERENCE RUNS this composition (protein fixture, exit 0, indelRSlide 1/1), so this is a REAL capability gap and not a mirror \u{2014} it needs the proposed rates threaded into the ordered forward, which is its own increment. Run --sample-indel without --mixdom.",
        indel_msg: "engine: MixDom owns the indel factor — indel_off / mixfrag / base-indel-sampling are incompatible (the per-domain TKF91 indel is in the ordered forward).",
        mode2_msg: NO_MSG,
        trait_msg: NO_MSG,
        local_env_msg: NO_MSG,
    },
    // CO-3 summed-out-MSA (withAncestralSeqs) — owns BOTH factors; align wired via the anc-reconcile
    // fold, topology refused v1.  `allows_slice_branch: false` (B2-e) — the measured mis-score above.
    OwnerCaps {
        tag: "summed-out",
        flag: "--summed-out-msa",
        plugin: "summed-out",
        allows_align: AlignSet::ALL,
        allows_topology: TopoSet::NONE,
        needs_trivial_mix: true,
        owns_indel: true,
        composes_with_indel_rate_sampling: true,
        owns_substitution: false,
        allows_mode2: true,
        allows_slice_branch: false,
        carried_across_replica_blocks: true,
        captured_in_snapshot: false,
        composes_with_trait: true,
        owns_both_factors: true,
        composes_with_gaps_as_missing: false,
        // ⛔ FALSE until 2026-12-16, and the SECOND row to carry this wrong value.  ✔ MEASURED: a
        // protein alignment whose only unusual character is one IUPAC `X` made `--summed-out-msa`
        // PANIC at exit 101 — `engine/summed_out.rs` "index out of bounds: the len is 20 but the
        // index is 25", an extended index reaching a base-alphabet table.  The reference also fails,
        // but at exit 1 blaming "substitution-felsenstein/coupling-excess override returned NaN" —
        // three steps from the cause.  ⇒ NEITHER tier handled it; the native now refuses BY NAME.
        // ⚠ The `cmixture` row carried the identical wrong value and caused this morning's crash on
        // ordinary protein data; only `raser` and `site-nu` had it right.  A declaration that is
        // merely plausible is how a capability bit comes to say the opposite of what the code does.
        composes_with_extended_leaf_obs: false,
        allows_local_envelope: true,
        msg: "engine: CO-3 summed-out-MSA topology is deferred-by-name (the reconcile is align-only). Use treeScale/branchSlide + alignBranch/alignNode/alignSubtree + resampleAncestral.",
        mix_msg: "engine: summed-out-MSA is single-class v1 — sub.mix must be trivial (a mixture ancestral density is deferred-by-name).",
        indel_rate_msg: NO_MSG,
        indel_msg: "engine: summed-out-MSA owns the indel factor — indel_off / mixfrag / base-indel-sampling are incompatible.",
        mode2_msg: NO_MSG,
        trait_msg: NO_MSG,
        local_env_msg: NO_MSG,
    },
    // ★ TKF-DP cap-2 Potts column clustering (B2-d) — a row that DID NOT EXIST.  `tkfdp` was the one
    // substitution owner with no capability row at all, so it declared NO move restrictions and nothing
    // refused `--sample-tkfdp` × align/topology.  That is a SILENT MIS-SCORE, not a missing feature: the
    // align arms (`state.rs`, the `w_align_branch` block) dispatch the summed-out / mixdom / cat /
    // branch-site variants and otherwise fall through to the BASE `align_branch_move`, which scores the
    // folded base substitution factor — while `cur_ll` was built through `sub_owner.sub_factor()` =
    // `SubFactor::TkfDp`.  `new_ll` and `cur_ll` would then come from DIFFERENT targets.
    //
    // Refusal (not a fold) is the faithful resolution.  TS zeroes `FIXED_ALIGNMENT_DISABLED_MOVES` for
    // `--sample-tkfdp` (`ts/run-analysis.ts`), so plain alignBranch is not a move TS runs here either; the
    // ONE alignment move TS keeps live is `--tkfdp-realign`'s PINNED-PAIR realign (a partition-preserving
    // span confined by `proposeRealignAnchors`), which is a DIFFERENT kernel that the engine does not
    // implement and the native CLI already refuses by name (`commands/mcmc.rs`: "--tkfdp-realign ... is not
    // ported").  Folding the plain move "correctly" would therefore manufacture a trajectory the reference
    // cannot produce — the `mutsel-sites` precedent.
    //
    // `needs_trivial_mix: true` converts a HANG into a clear refusal.  Measured: `--sample-tkfdp` alone on
    // lg-c10 at 5 iters exits 0, and adding `--gamma 4` does not terminate inside 90 s on either tier (the
    // TS reference likewise did not finish).  TS declares no `conflictsWith` for tkfdp, so this is the
    // engine's own deferred-by-name scope limit, consistent with every other owner row.
    // `owns_substitution: true` matches the plugin registry (`exclusiveGroup: 'substitution-factor'`); the
    // native CLI already reports the TS-identical exclusivity message, so this is the declarative backstop.
    OwnerCaps {
        tag: "tkfdp",
        flag: "--sample-tkfdp",
        plugin: "tkfdp",
        allows_align: AlignSet::NONE,
        allows_topology: TopoSet::NONE,
        needs_trivial_mix: true,
        owns_indel: false,
        composes_with_indel_rate_sampling: true,
        owns_substitution: true,
        allows_mode2: true,
        allows_slice_branch: false,
        // ⛔⛔ STAYS FALSE — and the reason is now MEASURED rather than inherited (2026-12-21).
        //    I flipped this to `true` after wiring `RungCarry.adapt` (phase 3's channel) and FIVE
        //    cross-tier cuts came back byte-identical.  `sub_tempering_reachability` refused the
        //    build: `--sample-tkfdp` takes the UNTEMPERED `SubFactor::TkfDp`, so a rung at
        //    `temperature_sub != 1` would SILENTLY IGNORE the tempering the reference applies.
        //    ✔ The cuts were blind because they ran `-n 6` against a `--swap-interval` of 10 — the
        //    whole run is SHORTER THAN ONE SWAP BLOCK, so the carry is barely exercised and no hot
        //    history reaches the cold rung.  ⇒ the byte gate was green against a configuration in
        //    which the defect cannot express itself.
        //    ★★ UPDATED 2026-12-25 — THAT BLOCKER IS DISCHARGED.  `SubFactor::TkfDp` now applies
        //    `t_sub`, as do all nine owner arms (`engine/target.rs`), matching the reference's
        //    uniform `temperSubLogL(invT_sub, subOverride(…))` at `ts/mcmc.ts:1148`.  ✔ Byte-neutral
        //    for every currently-reachable config — `temper_logsub` early-returns at `t_sub == 1.0`
        //    and a 13-owner pre/post A/B is byte-identical on `-o` AND the full trace.
        //    ⛔ WHAT REMAINS IS THE GATE, NOT THE CODE, and it is NOT a formality: the only honest
        //    cross-tier cut must run PAST a swap block.  ✔ MEASURED — the five cuts that once looked
        //    green here ran `-n 6` against a `--swap-interval` of 10, i.e. the whole run was SHORTER
        //    THAN ONE BLOCK, so the carry was barely exercised and no hot history reached the cold
        //    rung.  ⚠ And it is expensive: `--rungs 3` cuts take ~1.8 s while `--rungs 4` takes
        //    742 s (the documented hot-rung length runaway).  ⇒ flipping this bit owes a gate at a
        //    real block count, and until that gate exists the bit stays `false` — the refusal is now
        //    a statement about MISSING EVIDENCE, not about missing code.
        carried_across_replica_blocks: true,  // ★ LIFTED 2026-12-26 on a MEASURED cut — see below
        // ★★ THIS BIT WAS `false` ON COST, NOT ON EVIDENCE, AND THE COST FIGURE WAS THE WRONG
        //    CONFIGURATION.  The 2026-12-26 `--replica` row lifted ELEVEN of its twelve members and
        //    kept this one with the reason written out: *"UNMEASURED — kept on COST (the 742 s /
        //    `--rungs 4` class)"*.  ✔ RE-MEASURED at `--rungs 3 --swap-interval 10 -n 40` (FOUR swap
        //    blocks) the reference takes **233 s**, not 742, and the two tiers are BYTE-IDENTICAL on
        //    the per-iteration TRACE *and* `-o`.  ⛔ Strongly NON-VACUOUS, which is the half the
        //    sibling lifts had to be re-run to get: swap acceptance **0↔1 100%, 1↔2 75%** (so hot
        //    history genuinely reaches the cold rung) and the owner's OWN movers accepted —
        //    `cluster.reassignColumns` 4/4 and `cluster.pottsSlide` 4/4, 26 distinct logL in 40
        //    iterations.  ★ It is also the first cross-tier evidence that `SubFactor::TkfDp` tempers
        //    correctly at `temperature_sub != 1`: that arm gained `temper_logsub` on 2026-12-25 and
        //    shipped with NO replica evidence precisely because this owner was fenced.
        
        captured_in_snapshot: true, // ADAPT CHANNEL: the `adapt` half now travels (Snapshot.adapt)
        composes_with_trait: true,
        owns_both_factors: false,
        composes_with_gaps_as_missing: false,
        composes_with_extended_leaf_obs: true,
        allows_local_envelope: true,
        msg: "engine: TKF-DP is FIXED-alignment / FIXED-topology in the engine — align/topology moves (incl. Mode-2 dated-topology) are not wired, and the base align arm would score the FOLDED substitution factor while the carried target is the TkfDp factor. Deferred-by-name: TS keeps only the --tkfdp-realign PINNED-PAIR realign live, which is a distinct kernel (not ported). Use treeScale/branchSlide + tkfdp.reassignGibbs/pottsSlide/alphaZ.",
        mix_msg: "engine: TKF-DP owns the substitution factor — sub.mix must be trivial (the cap-2 site classes ARE the mixture; a folded +Γ/+I does not terminate)",
        indel_rate_msg: NO_MSG,
        indel_msg: NO_MSG,
        mode2_msg: NO_MSG,
        trait_msg: NO_MSG,
        local_env_msg: NO_MSG,
    },
    // GY94 (#90B) — no move restriction at all; its sole guard is the unreachable trivial-mixture
    // BACKSTOP (the CLI refuses `--sample-gy-omega --gamma/--invariable` upfront).
    OwnerCaps {
        tag: "gy94",
        flag: "--sample-gy-omega",
        plugin: "goldman-yang",
        allows_align: AlignSet::ALL,
        allows_topology: TopoSet::ALL,
        needs_trivial_mix: true,
        owns_indel: false,
        composes_with_indel_rate_sampling: true,
        owns_substitution: true,
        allows_mode2: true,
        allows_slice_branch: false,
        carried_across_replica_blocks: true,
        captured_in_snapshot: true,
        composes_with_trait: true,
        owns_both_factors: false,
        composes_with_gaps_as_missing: false,
        composes_with_extended_leaf_obs: true,
        allows_local_envelope: true,
        msg: NO_MSG,
        mix_msg: "engine: GY94 owns the substitution factor — sub.mix must be trivial (the CLI refuses --sample-gy-omega × +Γ/+I; a folded mixture would double-score the GY94 Q)",
        indel_rate_msg: NO_MSG,
        indel_msg: NO_MSG,
        mode2_msg: NO_MSG,
        trait_msg: NO_MSG,
        local_env_msg: NO_MSG,
    },
];

/// Which owners are resident, as plain data (no engine access) — the input to [`owner_active`].
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OwnerPresence {
    pub(crate) site_nu: bool,
    /// `Some(true)` ⇒ `--branch-site-omega-moving`, `Some(false)` ⇒ fixed, `None` ⇒ absent.
    pub(crate) branch_site_omega_moving: Option<bool>,
    pub(crate) branch_omega: bool,
    pub(crate) site_omega: bool,
    pub(crate) raser: bool,
    pub(crate) mutsel: bool,
    pub(crate) mutsel_sites: bool,
    pub(crate) cat: bool,
    pub(crate) partition: bool,
    pub(crate) cmixture: bool,
    pub(crate) tkfdp: bool,
    pub(crate) mixdom: bool,
    pub(crate) summed_out: bool,
    pub(crate) gy94: bool,
}

/// Is the owner named by `tag` resident?  Pure tag dispatch (the `SubFactor` / `TreePriorKind` idiom).
pub(crate) fn owner_active(tag: &str, p: &OwnerPresence) -> bool {
    match tag {
        "site-nu" => p.site_nu,
        "branch-site-omega-moving" => p.branch_site_omega_moving == Some(true),
        "branch-site-omega" => p.branch_site_omega_moving == Some(false),
        "branch-omega" => p.branch_omega,
        "site-omega" => p.site_omega,
        "raser" => p.raser,
        "mutsel" => p.mutsel,
        "mutsel-sites" => p.mutsel_sites,
        "cat" => p.cat,
        "partition" => p.partition,
        "cmixture" => p.cmixture,
        "tkfdp" => p.tkfdp,
        "mixdom" => p.mixdom,
        "summed-out" => p.summed_out,
        "gy94" => p.gy94,
        t => panic!("engine: unknown OwnerCaps tag '{t}'"),
    }
}

/// Check one owner's declared move capabilities against the configured weights.  `Err(msg)` carries the
/// row's refusal message — the SAME text the hand-rolled `assert!` produced, so the refusal tests that
/// pin on stderr are unaffected.  A row that allows everything can never fail.
/// ★★ `pinned_align_branch` — the `--tkfdp-realign` OPT-IN, passed in rather than read off the row.
///
/// ⛔⛔ WHY A PARAMETER AND NOT A ROW EDIT, which is the `owns_indel` lesson applied in advance for the
/// second time: `OWNER_CAPS` is a `const` array, so a row cannot depend on run configuration — flipping
/// `tkfdp.allows_align` to `AlignSet::BRANCH` unconditionally would make a PLAIN `--sample-tkfdp` run accept
/// `alignBranch`, which the reference refuses (`run-analysis.ts:288` disables it unless the flag is on).
/// ★ The condition is MEASURED from the reference, not chosen: `run-analysis.ts:286-287` reads
/// `const keepAlignBranch = !!opts.tkfdpRealign;` and filters the disable list with
/// `!(keepAlignBranch && k === 'alignBranch')` — so the flag keeps **alignBranch alone** live and leaves
/// alignNode / alignSubtree disabled.  Spelling that as one narrowly-scoped parameter keeps the row honest
/// (it still says what a DEFAULT tkfdp chain allows) and makes the exception visible at the call site.
pub(crate) fn check_owner_caps(caps: &OwnerCaps, w: &MoveWeights, pinned_align_branch: bool) -> Result<(), &'static str> {
    // The opt-in lifts the align-BRANCH bar for the tkfdp row only; every other bar, and every other
    // owner, is untouched.
    if pinned_align_branch && caps.tag == "tkfdp" {
        let t = &caps.allows_topology;
        let a = &caps.allows_align;
        let bad = (!a.node && w.align_node != 0.0)
            || (!a.subtree && w.align_subtree != 0.0)
            || (!t.prune_graft && w.prune_graft != 0.0)
            || (!t.prune_graft_align && w.prune_graft_align != 0.0)
            || (!t.slide_node && w.slide_node != 0.0)
            || (!t.slide_node_align && w.slide_node_align != 0.0)
            || (!t.reattach_mtm && w.reattach_mtm != 0.0)
            || (!t.nni && w.nni != 0.0)
            || (!t.nnia && w.nnia != 0.0)
            || (!t.batch_reattach && w.batch_reattach != 0.0)
            || (!t.dated && w.dated_topo);
        return if bad { Err(caps.msg) } else { Ok(()) };
    }
    let a = &caps.allows_align;
    let t = &caps.allows_topology;
    let bad = (!a.branch && w.align_branch != 0.0)
        || (!a.node && w.align_node != 0.0)
        || (!a.subtree && w.align_subtree != 0.0)
        || (!t.prune_graft && w.prune_graft != 0.0)
        || (!t.prune_graft_align && w.prune_graft_align != 0.0)
        || (!t.slide_node && w.slide_node != 0.0)
        || (!t.slide_node_align && w.slide_node_align != 0.0)
        || (!t.reattach_mtm && w.reattach_mtm != 0.0)
        || (!t.nni && w.nni != 0.0)
        || (!t.nnia && w.nnia != 0.0)
        || (!t.batch_reattach && w.batch_reattach != 0.0)
        || (!t.dated && w.dated_topo);
    if bad {
        Err(caps.msg)
    } else {
        Ok(())
    }
}

/// Which owners a `NativeRunConfig` activates — the ONE config→owner mapping, so the carry predicates
/// below cannot drift from the engine's own census (`EngineState::new` builds the same struct from the
/// RESIDENTS; this builds it from the WIRE, upstream of construction, which is where the CLI must refuse).
pub(crate) fn owner_presence_from_config(cfg: &NativeRunConfig) -> OwnerPresence {
    OwnerPresence {
        site_nu: cfg.site_nu.is_some(),
        branch_site_omega_moving: cfg.branch_site_omega.as_ref().map(|w| w.moving),
        branch_omega: cfg.branch_omega.is_some(),
        site_omega: cfg.site_omega.is_some(),
        raser: cfg.raser.is_some(),
        mutsel: cfg.mutsel.is_some(),
        mutsel_sites: cfg.mutsel_sites.is_some(),
        cat: cfg.cat.is_some(),
        partition: cfg.partition.is_some(),
        cmixture: cfg.cmixture.is_some(),
        tkfdp: cfg.tkfdp_json.is_some(),
        mixdom: cfg.mixdom_term.is_some(),
        summed_out: cfg.summed_out_model.is_some(),
        gy94: cfg.gy94.is_some(),
    }
}

/// The CLI flag of the first ACTIVE owner whose latent state is NOT carried across an inter-swap
/// `--replica` block boundary ([`OwnerCaps::carried_across_replica_blocks`]), or `None` if every active
/// owner's state IS carried.
///
/// ★ This replaces a HAND-MAINTAINED list of owner names in the native CLI's `replica_unsupported`
/// predicate.  The list had drifted: it omitted `--sample-raser-persite`, `--sample-tkfdp` and
/// `--summed-out-msa`, whose latent state (the ν-class z-map + weights / the cap-2 partition + Potts H +
/// α_Z / the ancestral overlay) was therefore silently RE-INITIALISED from the template at every swap
/// interval.  Declaring the carry bit on the owner's ROW means a NEW owner has to answer the question and
/// the CLI call site never needs editing again.
pub fn replica_uncarried_owner(cfg: &NativeRunConfig) -> Option<&'static str> {
    uncarried_owner(&owner_presence_from_config(cfg), CarryKind::ReplicaBlock)
}

/// Which of the two latent-state carry mechanisms a query is about (they cover different owner sets).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CarryKind {
    /// `replica.rs RungCarry` — the inter-swap `--replica` block boundary.
    ReplicaBlock,
    /// `snapshot.rs Snapshot` + the `NativeRunConfig::resume_*` fields — `--checkpoint`/`--resume`.
    Snapshot,
}

/// The shared find: the first ACTIVE owner whose row says `kind` does NOT carry its latent state.  A tag
/// dispatch on plain data — no closure over the selected bit (repo HARD RULE).
pub(crate) fn uncarried_owner(p: &OwnerPresence, kind: CarryKind) -> Option<&'static str> {
    OWNER_CAPS
        .iter()
        .find(|c| {
            let carried = match kind {
                CarryKind::ReplicaBlock => c.carried_across_replica_blocks,
                CarryKind::Snapshot => c.captured_in_snapshot,
            };
            !carried && owner_active(c.tag, p)
        })
        .map(|c| c.flag)
}

/// The CLI flag of the first ACTIVE owner whose latent state is NOT captured in / restored from a
/// `--checkpoint` `Snapshot` ([`OwnerCaps::captured_in_snapshot`]), or `None` if every active owner is
/// snapshot-complete.  The replica twin of [`replica_uncarried_owner`]; the two bits are DISTINCT because
/// the two carry mechanisms cover different owner sets.
pub fn resume_uncarried_owner(cfg: &NativeRunConfig) -> Option<&'static str> {
    uncarried_owner(&owner_presence_from_config(cfg), CarryKind::Snapshot)
}

/// The CLI flag of the first ACTIVE owner whose TARGET does not compose with the §A5 trait-CTMC
/// additive likelihood factor ([`OwnerCaps::composes_with_trait`]), or `None` if every active owner
/// composes.  Derived from the SAME table the engine asserts on, so a new owner answers the question on
/// its row and the CLI call site never needs editing — the `replica_uncarried_owner` /
/// `resume_uncarried_owner` discipline (Batch C), applied to the composition the 2026-10-28 sweep found
/// running silently wrong.
pub fn trait_uncomposed_owner(cfg: &NativeRunConfig) -> Option<&'static str> {
    let p = owner_presence_from_config(cfg);
    OWNER_CAPS.iter().find(|c| !c.composes_with_trait && owner_active(c.tag, &p)).map(|c| c.flag)
}

/// The CLI flag of the first ACTIVE owner whose substitution peel cannot be scored against the
/// GAPS-AS-MISSING (`--electric-monk`) wildcard observation table
/// ([`OwnerCaps::composes_with_gaps_as_missing`]), or `None` if every active owner composes.
///
/// Replaces a 13-term hand-maintained OR-list in `commands/mcmc.rs` that had drifted BOTH WAYS — it
/// omitted `--sample-raser-persite` (⇒ exit 101 in the Felsenstein leaf fill) and refused `--sample-cat`
/// / `--partition` (⇒ measured byte-identical, so a narrowing).  Same `trait_uncomposed_owner` /
/// `replica_uncarried_owner` discipline: a new owner answers on its row, this site never needs editing.
pub fn gaps_as_missing_uncomposed_owner(cfg: &NativeRunConfig) -> Option<&'static str> {
    let p = owner_presence_from_config(cfg);
    OWNER_CAPS.iter().find(|c| !c.composes_with_gaps_as_missing && owner_active(c.tag, &p)).map(|c| c.flag)
}

/// The CLI flag of the first ACTIVE owner that cannot be scored when a LEAF carries an EXTENDED observed
/// index ([`OwnerCaps::composes_with_extended_leaf_obs`]) — the IUPAC-degenerate / `*`-placeholder
/// producer, as distinct from `--electric-monk`'s gaps-as-missing wildcard.  Same derived-from-the-row
/// discipline; see the field doc for why the two producers need two bits.
pub fn extended_leaf_obs_uncomposed_owner(cfg: &NativeRunConfig) -> Option<&'static str> {
    let p = owner_presence_from_config(cfg);
    OWNER_CAPS.iter().find(|c| !c.composes_with_extended_leaf_obs && owner_active(c.tag, &p)).map(|c| c.flag)
}

/// The first ACTIVE owner's capability-row refusal message for a `NativeRunConfig`'s EFFECTIVE move
/// weights — the CLI-side MIRROR of the `EngineState::new` asserts, so the native binary can `die()`
/// gracefully (exit 1, the row's own message) instead of letting the engine `panic!` (exit 101).
///
/// ★ Why this exists (2026-10-28 sweep, Pattern 6): `--sample-cmixture --time-tree
/// --weight-timevalid-slide 5` exited **101** carrying a PERFECTLY WORDED deferral — the row's `msg` —
/// because the capability check lived only as an engine `assert!` with no CLI mirror.  Batch B2 had given
/// SOME rows a graceful mirror (the hand-rolled `fixed_topology` / `fixed_alignment` lists) and others
/// none.  DERIVING the refusal from the same table the engine asserts on means a `false` capability bit
/// cannot exist without its graceful mirror, and adding an owner needs no CLI edit — exactly the
/// `replica_uncarried_owner` / `resume_uncarried_owner` discipline.
///
/// The weights are read off the CONFIG (which already carries the EFFECTIVE, post-zeroing values the
/// engine will be constructed with) and the dated-topology bit off `mode2_json`, so this cannot disagree
/// with what `EngineState::new` is about to check.
///
/// ★ 2026-10-29 — THIS NOW MIRRORS EVERY CAPABILITY ASSERT THE TABLE DRIVES except the trait bit (which
/// one.  As first written it mirrored `check_owner_caps` alone, so of the FIVE asserts
/// `EngineState::new` makes per active row — `check_owner_caps`, `needs_trivial_mix`, `owns_indel`,
/// `allows_mode2`, `composes_with_trait` — three had a graceful CLI mirror and `owns_indel` had NONE.
/// MEASURED consequence: `--mixdom --sample-indel` / `--sample-mixdom --sample-indel` exited **101**
/// ("engine: MixDom owns the indel factor — indel_off / mixfrag / base-indel-sampling are
/// incompatible") where TS exits 0 and samples non-vacuously, while the structurally identical
/// `--summed-out-msa --sample-indel` exited 1 gracefully *only* because someone hand-wrote that one
/// pairing into a bespoke list.  "Mirror one more bit" is the drift; mirroring the WHOLE ROW is the
/// mechanism, and `the_cli_mirror_covers_every_capability_assert` pins it by scanning `state.rs`.
///
/// Checked in the engine's assert ORDER so the message a user sees is the one the engine would have
/// panicked with.  `composes_with_trait` stays LAST (the CLI also calls the dedicated
/// `trait_uncomposed_owner` upstream, whose wording is pinned by `native-cli-owner-caps`; keeping it
/// last means that call still fires first and no pinned message changes).
pub fn owner_caps_refusal(cfg: &NativeRunConfig) -> Option<&'static str> {
    let m2 = crate::engine::parse_mode2_json(&cfg.mode2_json);
    let w = MoveWeights {
        align_branch: cfg.w_align_branch,
        align_node: cfg.w_align_node,
        align_subtree: cfg.w_align_subtree,
        prune_graft: cfg.w_prune_graft,
        prune_graft_align: cfg.w_prune_graft_align,
        slide_node: cfg.w_slide_node,
        slide_node_align: cfg.w_slide_node_align,
        reattach_mtm: cfg.w_reattach_mtm,
        nni: cfg.w_nni,
        nnia: cfg.w_nni_align,
        batch_reattach: cfg.w_batch_reattach,
        dated_topo: m2
            .as_ref()
            .map_or(false, |m| m.w_time_valid_slide > 0.0 || m.w_time_valid_slide_mtm > 0.0),
    };
    let p = owner_presence_from_config(cfg);
    // The three NON-weight predicates, derived from the config exactly as `EngineState::new` derives
    // them from its arguments:
    //   needs_trivial_mix  — the STRUCTURE flags, not the numeric value (Pattern 5): `run.rs` builds a
    //                        non-trivial `sub.mix` iff `has_gamma || has_invariable`, and `SubModel::none()`
    //                        otherwise, so this pair IS "a rate mixture was configured".
    //   owns_indel         — `indel_off` / `mixfrag` / the base-indel sampler (`indel_prior_h > 0.0` is
    //                        `run.rs`'s own `indel.is_some()` condition).
    //   allows_mode2       — `mode2_json` non-empty ⇒ a dated chain.
    let mix_structurally_present = cfg.has_gamma || cfg.has_invariable;
    // ⛔⛔ SPLIT 2026-12-28.  This was ONE predicate covering three different things, and the third
    //    was the only reason `--summed-out-msa × --sample-indel` was refused.  `indel_off` and `mixfrag`
    //    REPLACE the indel factor, so an owner that computes it cannot also honour them; base-RATE
    //    sampling merely MOVES λ/μ/r, which a target reading those rates can follow.
    let indel_replaced = cfg.indel_off || cfg.mixfrag.is_some();
    let indel_rates_sampled = cfg.indel_prior_h > 0.0;
    let dated = m2.is_some();
    let trait_present = !cfg.trait_json.is_empty();
    // ★ The `--tkfdp-realign` opt-in, read from the WIRE (this runs upstream of resident construction).
    //   ⚠ A malformed/absent wire reads as `false`, i.e. the DEFAULT refusal — the safe direction: a parse
    //   failure can only make the CLI refuse a composition, never let one through.
    let pinned_align_branch = cfg
        .tkfdp_json
        .as_ref()
        .and_then(|j| serde_json::from_str::<crate::engine::submodels::X5TkfDp>(j).ok())
        .is_some_and(|t| t.pinned_realign);
    OWNER_CAPS.iter().filter(|c| owner_active(c.tag, &p)).find_map(|c| {
        if let Err(msg) = check_owner_caps(c, &w, pinned_align_branch) {
            return Some(msg);
        }
        if c.needs_trivial_mix && mix_structurally_present {
            return Some(c.mix_msg);
        }
        if c.owns_indel && indel_replaced {
            return Some(c.indel_msg);
        }
        if !c.composes_with_indel_rate_sampling && indel_rates_sampled {
            return Some(c.indel_rate_msg);
        }
        if !c.allows_mode2 && dated {
            return Some(c.mode2_msg);
        }
        if !c.allows_local_envelope && cfg.local_envelope {
            return Some(c.local_env_msg);
        }
        // `composes_with_trait` is DELIBERATELY NOT mirrored here — it has its own named mirror,
        // `trait_uncomposed_owner`, which the CLI calls with its own (pinned) wording.  Shadowing it
        // from this function would silently replace that message with the row's `trait_msg`.
        // `CAPABILITY_MIRRORS` records the delegation so the coverage guard still accounts for it.
        let _ = trait_present;
        None
    })
}

/// ★ 2026-10-29 — THE CAPABILITY-BIT → GRACEFUL-CLI-MIRROR MAP.  Every capability bit
/// `EngineState::new` asserts on must have a mirror the native CLI can `die()` on, or the binary exits
/// **101** carrying a correct message instead of exiting 1.  Most are mirrored by
/// [`owner_caps_refusal`]; `composes_with_trait` is mirrored by the dedicated
/// [`trait_uncomposed_owner`] because its CLI wording is pinned separately.  Declaring the mapping
/// (rather than relying on all-in-one-function) is what lets `the_cli_mirror_covers_every_capability_assert`
/// verify COVERAGE without forcing a message change.
#[cfg(test)]
const CAPABILITY_MIRRORS: &[(&str, &str)] = &[
    // The MoveWeights bits are consumed inside `check_owner_caps`, which `owner_caps_refusal` calls.
    ("needs_trivial_mix", "owner_caps_refusal"),
    ("owns_indel", "owner_caps_refusal"),
    ("allows_mode2", "owner_caps_refusal"),
    ("allows_local_envelope", "owner_caps_refusal"),
    ("composes_with_trait", "trait_uncomposed_owner"),
    ("composes_with_indel_rate_sampling", "owner_caps_refusal"),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ 2026-10-29 — THE MIRROR-COVERAGE GUARD.  `EngineState::new` asserts one capability bit per
    /// line inside its `for caps in OWNER_CAPS.iter()` loop; `owner_caps_refusal` is the CLI's graceful
    /// mirror of that loop.  They drifted once already (`owns_indel` was asserted but not mirrored ⇒
    /// `--mixdom --sample-indel` exited 101 where TS exits 0), so the correspondence is pinned by
    /// SOURCE TEXT rather than by discipline: every `caps.<bit>` the engine asserts on must also be
    /// read by the mirror.
    ///
    /// A source-text test on purpose — it is the only form that catches a NEW capability bit asserted
    /// in the engine and forgotten in the CLI mirror, which is exactly how `owns_indel` drifted.
    #[test]
    fn the_cli_mirror_covers_every_capability_assert() {
        const STATE: &str = include_str!("state.rs");
        const SELF: &str = include_str!("move_classes.rs");
        // The engine's per-row assert loop: from the `for caps in OWNER_CAPS.iter()` header to its
        // closing brace at the same indentation.
        let start = STATE.find("for caps in OWNER_CAPS.iter() {").expect("the engine's owner-caps assert loop");
        let body = &STATE[start..];
        let end = body.find("\n        }\n").expect("the assert loop's closing brace");
        let loop_src = &body[..end];
        // Every `caps.<field>` the loop reads, minus the ones that are not capability PREDICATES.
        let mut bits: Vec<&str> = Vec::new();
        for (i, _) in loop_src.match_indices("caps.") {
            let rest = &loop_src[i + "caps.".len()..];
            let name: &str = rest.split(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap_or("");
            // `tag` is the identity key and `*_msg` are the message payloads, not predicates.
            if name.is_empty() || name == "tag" || name.ends_with("_msg") {
                continue;
            }
            if !bits.contains(&name) {
                bits.push(name);
            }
        }
        assert!(
            bits.len() >= 4,
            "the assert-loop scanner found only {bits:?} — restructured loop? the guard would pass vacuously"
        );
        // Each scanned bit must (a) be DECLARED in CAPABILITY_MIRRORS and (b) actually be read by the
        // `pub fn` named there.  (a) catches a new engine assert nobody mirrored; (b) catches a mirror
        // that was declared and then gutted — the `owns_indel` failure mode, which was declared nowhere
        // AND read nowhere.
        let fn_body = |name: &str| -> &'static str {
            let s = SELF.find(&format!("pub fn {name}(")).unwrap_or_else(|| panic!("no `pub fn {name}` to mirror in"));
            let rest = &SELF[s..];
            &rest[..rest.find("\n}\n").expect("the mirror fn's closing brace")]
        };
        let mut bad: Vec<String> = Vec::new();
        for b in &bits {
            match CAPABILITY_MIRRORS.iter().find(|(bit, _)| bit == b) {
                None => bad.push(format!("{b}: asserted by the engine but DECLARED IN NO MIRROR")),
                Some((_, mirror)) => {
                    if !fn_body(mirror).contains(&format!("c.{b}")) {
                        bad.push(format!("{b}: declared as mirrored by `{mirror}`, which does not read it"));
                    }
                }
            }
        }
        assert!(
            bad.is_empty(),
            "EngineState::new asserts on capability bit(s) with no working graceful CLI mirror, so the \
             native binary will exit 101 carrying a correct message instead of exiting 1:\n  {}\n\
             (scanned bits: {bits:?})",
            bad.join("\n  ")
        );
    }

    /// The CARRY guard: the two latent-state-carry bits, pinned per row against the actual plumbing, so a
    /// flip is deliberate rather than accidental.  The authorities are:
    ///  * `carried_across_replica_blocks` ⟷ `rust/src/bin/evolmoves/replica.rs` `RungCarry` — the
    ///    families the inter-swap block loop re-seeds (indel λ/μ/r + slide σ/window, `sub_mix`, `gtr`,
    ///    and everything the generic `extra` payload carries).  Of the owners, only `raser` /
    ///    `mutsel` / `gy94` are in it.
    ///  * `captured_in_snapshot` ⟷ `rust/src/bin/evolmoves/snapshot.rs` `Snapshot` — which covers
    ///    `cat`, `site_omega`, `branch_omega`, `branch_site_omega`, `mutsel_sites`, `site_nu` and
    ///    `mixdom` as well, hence TWO bits rather than one.
    ///
    /// ⚠ **THE TEST FOR `captured_in_snapshot: true` CHANGED, and this comment used to state the
    /// retired one.**  It said *"must have a `resume_<owner>` field feeding it"*.  Eight owners no
    /// longer have such a field: their state travels in the GENERIC slot channel (`Snapshot::extra`),
    /// so the real requirement is that the resident declares its slots (`SampledSlots`) and sits in
    /// `declare_checkpoint_residents!` — which the sibling census
    /// `an_owner_claiming_snapshot_capability_has_a_resident_that_can_carry_it` checks directly.
    /// ⛔ Do NOT add a `resume_<owner>` field for a new owner.  A row with `false` must still be
    /// refused BY NAME by `resume_uncarried_owner` (and likewise for replica).
    #[test]
    fn declared_latent_state_carries_match_the_plumbing() {
        // (tag, carried_across_replica_blocks, captured_in_snapshot)
        let expected: &[(&str, bool, bool)] = &[
            // ★★ NINE rows moved `false → true` on 2026-12-26, on a MEASURED cross-tier comparison
            //    rather than on the shape of the plumbing: native vs reference, matched argv,
            //    `--rungs 3 --swap-interval 10 -n 40` (FOUR swap blocks), byte-identical on the
            //    per-iteration TRACE *and* `-o`, with each owner's OWN movers accepted on the cold
            //    rung.  ⚠ Two needed a BITING CUT before the comparison meant anything — at the
            //    default weights `branch-omega`'s only slide fired ONCE, AFTER the last boundary, so
            //    ω sat at its SEED at every boundary the run crossed and "silently reset to seed"
            //    is a NO-OP under exactly that condition.
            ("site-nu", true, true),                     // RungCarry.extra + `extra`
            ("branch-site-omega-moving", true, true),    // RungCarry.extra + `extra`
            ("branch-site-omega", true, true),           // RungCarry.extra + `extra`
            ("branch-omega", true, true),                // RungCarry.extra + `extra` (biting cut: --weight-branch-omega 8)
            ("site-omega", true, true),                  // RungCarry.extra + `extra`
            ("raser", true, true),                       // RungCarry.extra + `extra`
            ("mutsel", true, true),                      // RungCarry.extra + `extra`
            ("mutsel-sites", true, true),                // RungCarry.extra + `extra`
            ("cat", true, true),                         // RungCarry.extra + `extra`
            ("partition", true, true),                   // RungCarry.{extra,adapt} + `extra` + `Snapshot.adapt`
            ("cmixture", true, true),                    // RungCarry.{extra,adapt} + `extra` + `Snapshot.adapt`
            // ★★ LIFTED 2026-12-26 — and the row's recorded CANDIDATE mechanism was RIGHT, and
            //    INCOMPLETE: it named ONE defect and there were FOUR, each of which had to be fixed
            //    before the next became visible.  The recorded signature (separation at iteration 11,
            //    the first past the first swap block, structural columns IDENTICAL and `logL` off by
            //    0.830894 nats) reproduced EXACTLY, and the four are:
            //      1. the post-restore ordered-forward re-score was gated on the BESPOKE
            //         `resume_mixdom` channel, so a `RungCarry` block fell through to the shared
            //         `recompute_cur_ll()` — base TKF92 on the DECOUPLED q/pi.  That is the 0.830894.
            //      2. the supplied-ψ PRE-INSTALL was gated the same way, so `EngineState::new` burned
            //         a variable number of SamplePaths draws seeding a ψ the restore then replaced —
            //         a re-phased move stream (separation moved to iteration 13, the native REJECTING
            //         a move the reference accepts).
            //      3. the swap criterion's untempered components were the base-TKF92 fold + base
            //         indel, where the reference's overrides make them `orderedLogZ` and **0**.
            //         INVISIBLE to the trace — a differing swap at the LAST boundary moves only `-o`.
            //      4. MixDom's target was scored UNTEMPERED at every accept site: it is not a
            //         `SubFactor` arm, so the 2026-12-25 owner-arm tempering fix did not reach it.
            //         Cold-rung-correct, a DIFFERENT LAW on every hot one.
            //    ✔ MEASURED after all four: SIX cross-tier cuts byte-identical on the per-iteration
            //    TRACE *and* `-o` (`--hot-temp` 1.5/2/4 × seeds 3/7/11 × n 40/80/120, `--mixdom` AND
            //    `--sample-mixdom`), with swaps ACCEPTED at up to 100 %/75 % and all six MixDom param
            //    arms firing and accepting on the reference's own table.
            ("mixdom", true, true),                      // RungCarry.{extra,adapt} + `extra` + `Snapshot.adapt`
            // ★★ THE REPLICA BIT MOVED `false → true` 2026-12-27, AND THE COMPOSITION IS STILL
            //    REFUSED — which is exactly why this bit and the refusal are separate facts.  The
            //    overlay now rides `RungCarry.extra` like every other resident: it is PRE-INSTALLED
            //    before `EngineState::new` (so no block burns a `sample_ancestral_sequences` draw on
            //    a value the restore is about to replace), `cur_ll` is re-scored through
            //    `summed_out_target` after a restore (the shared `recompute_cur_ll()` would score
            //    base TKF92 on the decoupled q/pi — summed-out is not a `SubOwnerRef` tag), the swap
            //    energies take the both-factor arm (`ell`, 0.0 — read off the reference's own
            //    `['substitution-felsenstein', seqOverride] + ['indel-pairhmm', () => 0]` split) and
            //    `ell` is tempered at every accept site.  ✔ MEASURED byte-identical on the TRACE *and*
            //    `-o` at `--hot-temp 1.0` and on THREE of the FIVE tempered cuts (⚠ not "four of
            //    six": one of the six cuts IS the untempered one).
            //    ⛔ What still refuses `--replica` here is a MEASURED REFERENCE DEFECT (GitHub issue
            //    #76): the reference's alignment auxiliary divides a tempered numerator by an
            //    untempered memoised normaliser, reporting `log q(a|x,y) = +103.80` on a hot rung.
            //    The refusal therefore lives in its OWN arm in `commands/mcmc.rs`, ahead of the
            //    generic carry check, so its message states the real blocker instead of a claim about
            //    plumbing that is no longer true.
            // ⚠ The SNAPSHOT bit stays `false`: the reference writes an UNRESUMABLE checkpoint for
            //    this owner (issue #69), so lifting it would make the native a superset with no
            //    cross-tier gate — the 2026-12-26 resume-row disposition.
            ("summed-out", true, false),
            // ★ LIFTED 2026-12-26, and the expectation recorded here was RIGHT — which is exactly why
            //    it had to be measured rather than acted on.  The row stood at `false` with the reason
            //    *"UNMEASURED — kept on COST (the 742 s / `--rungs 4` class)"*; ✔ at `--rungs 3
            //    --swap-interval 10 -n 40` the reference takes **233 s** and the two tiers are
            //    BYTE-IDENTICAL on the TRACE and `-o`, with swaps at 100%/75% and the owner's own
            //    movers accepted 4/4 and 4/4.  ⛔ The cost figure was the wrong CONFIGURATION, not a
            //    wrong order of magnitude: `--rungs 4` is what costs 742 s.
            ("tkfdp", true, true),                       // RungCarry.{extra,adapt} + `extra` + `Snapshot.adapt`
            ("gy94", true, true),                        // RungCarry.extra + `extra`
        ];
        assert_eq!(expected.len(), OWNER_CAPS.len(), "every owner row needs a carry expectation");
        for (i, (tag, replica, snap)) in expected.iter().enumerate() {
            let c = &OWNER_CAPS[i];
            assert_eq!(c.tag, *tag, "OWNER_CAPS order changed");
            assert_eq!(c.carried_across_replica_blocks, *replica, "{tag}: replica-block carry drifted");
            assert_eq!(c.captured_in_snapshot, *snap, "{tag}: snapshot carry drifted");
        }
    }

    /// The TRAIT-COMPOSITION guard.  \u{2605}\u{2605} **RE-BASELINED 2026-12-27 when the composition was PORTED
    /// (port-debt I-21), and STRICTLY STRONGER than the version it replaces.**  It used to assert that
    /// `composes_with_trait` is `false` for exactly `mixdom` + `summed-out` and that both carry a refusal
    /// message \u{2014} and its own doc named the lift as the thing it existed to make deliberate:
    /// *"widening one (by folding `trait_log_likelihood` into that owner's target at TS's float sites) is
    /// a deliberate change with its own gate, not a silent flip"*.  That is exactly what happened, and
    /// the test going red is the designed signal.
    ///
    /// It now pins the MEMBERSHIP AS EMPTY \u{2014} no owner refuses the trait composition \u{2014} which is the
    /// self-emptying shape (`UNSIZED_PORT_ROWS`, `DECLARED_UNGUARDED`): a future `false` row must be a
    /// visible edit HERE as well as in the table, so a new both-factor owner cannot quietly inherit a
    /// refusal nobody re-derived.  \u{26d4} The two facts the old bit conflated are now SEPARATE:
    /// [`OwnerCaps::owns_both_factors`] carries the structural one, and it is what the two both-factor
    /// censuses derive their population from.
    #[test]
    fn declared_trait_composition_matches_the_target_shapes() {
        let refusing: Vec<&str> = OWNER_CAPS.iter().filter(|c| !c.composes_with_trait).map(|c| c.tag).collect();
        assert!(
            refusing.is_empty(),
            "{refusing:?} refuse the trait composition.  \u{2605} If that is DELIBERATE, say so here and give the \
             row a `trait_msg`; the composition itself is ported (I-21), so a new refusal needs its own \
             measurement rather than inheriting the retired one."
        );
        for c in OWNER_CAPS.iter() {
            assert_eq!(
                c.trait_msg.is_empty(),
                c.composes_with_trait,
                "{}: trait message presence must match the bit",
                c.tag
            );
        }
        // \u{2605} The two BOTH-FACTOR owners are still DECLARED as such \u{2014} the structural fact that outlives
        //   the lift, and the one the tempering + `chain_target` censuses derive their populations from.
        let both: Vec<&str> = OWNER_CAPS.iter().filter(|c| c.owns_both_factors).map(|c| c.tag).collect();
        assert_eq!(both, vec!["mixdom", "summed-out"], "the both-factor owner set drifted");
        // \u{26d4} The derived CLI predicate must now name NOBODY, for either owner \u{2014} the refusal is retired,
        //   not merely unreachable from one config.  (`mixdom_term` has no `Default`, so that row is
        //   driven through the presence struct.)
        let mut p = OwnerPresence::default();
        p.mixdom = true;
        assert_eq!(
            OWNER_CAPS.iter().find(|c| !c.composes_with_trait && owner_active(c.tag, &p)).map(|c| c.flag),
            None
        );
        let mut cfg = NativeRunConfig::default();
        cfg.summed_out_model = Some(0);
        assert_eq!(trait_uncomposed_owner(&cfg), None);
        assert!(trait_uncomposed_owner(&NativeRunConfig::default()).is_none());
    }

    /// The CLI MIRROR must fire for exactly the weights the engine asserts on — the property the native
    /// binary's graceful `die()` now rests on (it used to be an engine `panic!` with no mirror).
    #[test]
    fn owner_caps_refusal_mirrors_the_engine_assert() {
        // A `TopoSet::NONE` owner with reattachMtm at a nonzero weight must be named.
        let mut cfg = NativeRunConfig::default();
        cfg.summed_out_model = Some(0);
        cfg.w_reattach_mtm = 4.0;
        assert!(owner_caps_refusal(&cfg).is_some(), "a refused topology weight must be mirrored");
        // The SAME owner with every weight at zero must be accepted.
        let mut ok = NativeRunConfig::default();
        ok.summed_out_model = Some(0);
        assert!(owner_caps_refusal(&ok).is_none());
        // And a chain with NO owner can never be refused by this predicate.
        let mut bare = NativeRunConfig::default();
        bare.w_reattach_mtm = 4.0;
        bare.w_batch_reattach = 6.0;
        assert!(owner_caps_refusal(&bare).is_none());
    }

    /// The two derived predicates must name an owner EXACTLY when its row says the state is not carried —
    /// the property the native CLI's `--replica` / `--checkpoint` refusals now rest on.
    /// \u{2605}\u{2605} THE REPLICA-UNCARRIED MEMBERSHIP IS EMPTY, and that makes a `commands/mcmc.rs` arm DEAD.
    ///
    /// `replica_uncarried_owner` is read by exactly one place \u{2014} the `--replica is refused for {flag}`
    /// chain \u{2014} and with EVERY row now `carried_across_replica_blocks: true` it can only return `None`.
    /// So the sole live member of that refusal is the SPECIAL-CASED `--summed-out-msa` arm ahead of it
    /// (a REFERENCE defect: its alignment auxiliary is not normalised on a tempered rung, GitHub #76).
    ///
    /// \u{26d4} This is the `composes_with_trait` shape: a bit whose membership has emptied while the `die()`
    /// it drives still reads as a general class.  Pinning the emptiness is what makes a future `false`
    /// row a DELIBERATE decision \u{2014} it re-arms a refusal arm that is currently unreachable \u{2014} rather than
    /// something a reader has to derive by scanning fifteen rows.  \u{26a0} The pin does NOT say the arm should
    /// be deleted: a future owner may genuinely be unable to carry its latent state across a swap block,
    /// and the machinery is the cheapest way to say so.
    #[test]
    fn the_replica_uncarried_membership_is_empty() {
        let uncarried: Vec<&'static str> =
            OWNER_CAPS.iter().filter(|c| !c.carried_across_replica_blocks).map(|c| c.flag).collect();
        assert!(
            uncarried.is_empty(),
            "an owner declares `carried_across_replica_blocks: false`, which RE-ARMS the \
             `uncarried_replica_owner` arm of the `--replica is refused for {{flag}}` chain in \
             `bin/evolmoves/commands/mcmc.rs`.  That arm has been unreachable since every owner became \
             replica-carried; re-arming it is a deliberate narrowing and owes a cross-tier cell showing \
             the reference RUNS what the native now refuses.  Owners: {uncarried:?}"
        );
    }

    #[test]
    fn uncarried_owner_predicates_follow_the_rows() {
        // Drive the shared FIND over a presence struct (the wires have no `Default`, and the point here is
        // the predicate, not the wire shapes): every row, both mechanisms, exactly as declared.
        for c in OWNER_CAPS.iter() {
            let mut p = OwnerPresence::default();
            match c.tag {
                "site-nu" => p.site_nu = true,
                "branch-site-omega-moving" => p.branch_site_omega_moving = Some(true),
                "branch-site-omega" => p.branch_site_omega_moving = Some(false),
                "branch-omega" => p.branch_omega = true,
                "site-omega" => p.site_omega = true,
                "raser" => p.raser = true,
                "mutsel" => p.mutsel = true,
                "mutsel-sites" => p.mutsel_sites = true,
                "cat" => p.cat = true,
                "partition" => p.partition = true,
                "cmixture" => p.cmixture = true,
                "mixdom" => p.mixdom = true,
                "summed-out" => p.summed_out = true,
                "tkfdp" => p.tkfdp = true,
                "gy94" => p.gy94 = true,
                t => panic!("unmapped OWNER_CAPS tag '{t}' — add it here"),
            }
            assert!(owner_active(c.tag, &p), "{}: presence mapping failed", c.tag);
            assert_eq!(
                uncarried_owner(&p, CarryKind::ReplicaBlock).is_some(),
                !c.carried_across_replica_blocks,
                "{}: replica predicate disagrees with its row",
                c.tag
            );
            assert_eq!(
                uncarried_owner(&p, CarryKind::Snapshot).is_some(),
                !c.captured_in_snapshot,
                "{}: resume predicate disagrees with its row",
                c.tag
            );
        }
        // A chain with NO owner is carried by both mechanisms.
        let bare = OwnerPresence::default();
        assert!(uncarried_owner(&bare, CarryKind::ReplicaBlock).is_none());
        assert!(uncarried_owner(&bare, CarryKind::Snapshot).is_none());
        // And the CONFIG→presence mapping reaches the three families the hand lists had omitted.
        let mut cfg = NativeRunConfig::default();
        cfg.tkfdp_json = Some(String::new());
        // ★ RE-BASELINED 2026-12-26, and the red was this guard working.  tkfdp used to be the
        //   SNAPSHOT-but-not-REPLICA example here; its replica carry was lifted on a MEASURED cut
        //   (`--rungs 3 --swap-interval 10 -n 40`: byte-identical cross-tier, swaps 100%/75%, both
        //   TKF-DP movers accepted 4/4), so it is now carried by BOTH mechanisms.  ⛔ What the case
        //   still buys, and why it is kept rather than deleted, is the CONFIG→presence mapping: a
        //   `tkfdp_json` config must be SEEN as the tkfdp owner at all, which is the half the hand
        //   lists it replaced used to get wrong.
        assert_eq!(replica_uncarried_owner(&cfg), None);
        assert_eq!(resume_uncarried_owner(&cfg), None);
        // ★ The SNAPSHOT-vs-REPLICA asymmetry is still asserted — it just has a different witness.
        //   `--sample-mixfrag` has no resident at all, so it is absent from BOTH.
        //   ★★ `--summed-out-msa` IS NOW THE ASYMMETRY'S WITNESS, in the direction that makes the
        //   point: its overlay rides `RungCarry.extra` (replica bit `true` ⇒ `None` here), while the
        //   SNAPSHOT bit stays `false` because the reference writes an UNRESUMABLE checkpoint for it
        //   (issue #69).  ⛔ `--replica × --summed-out-msa` is still refused — by its OWN arm in
        //   `commands/mcmc.rs`, on a MEASURED REFERENCE defect (issue #76) — which is exactly why
        //   this predicate must NOT be the thing refusing it: a carry bit reading `false` would make
        //   the user-facing message assert a fact about plumbing that is no longer true.
        let mut cfg = NativeRunConfig::default();
        cfg.summed_out_model = Some(0);
        assert_eq!(replica_uncarried_owner(&cfg), None);
        assert_eq!(resume_uncarried_owner(&cfg), Some("--summed-out-msa"));
        let bare_cfg = NativeRunConfig::default();
        assert!(replica_uncarried_owner(&bare_cfg).is_none());
        assert!(resume_uncarried_owner(&bare_cfg).is_none());
    }

    /// The MIGRATION guard: for every owner row, the declared capability set must refuse EXACTLY the
    /// weights the hand-rolled conjunction refused.  Each expectation below is transcribed from the
    /// `EngineState::new` assert this row replaced (git `46b785e4:rust/src/engine/state.rs` lines
    /// 529-741), so a flipped flag fails here rather than silently widening/narrowing a refusal.
    #[test]
    fn declared_caps_match_the_hand_rolled_predicates() {
        // (tag, align[branch,node,subtree], topo[pg,pga,sn,sna,mtm,nni,nnia,bmtr,dated])
        #[allow(clippy::type_complexity)]
        let expected: &[(&str, [bool; 3], [bool; 9])] = &[
            ("site-nu", [false, false, false], [false, false, false, false, false, false, false, false, false]),
            ("branch-site-omega-moving", [true, true, false], [false, false, false, false, false, false, false, false, false]),
            ("branch-site-omega", [false, false, false], [false, false, false, false, false, false, false, false, false]),
            ("branch-omega", [true, true, true], [false, false, false, false, false, false, false, false, false]),
            ("site-omega", [false, false, false], [false, false, false, false, false, false, false, false, false]),
            // ★ B3 step 2: `bmtr` flipped to `true` (both of B2-a's panics were the SAME obs-table
            // crossing, at the two call sites that still took a loose four-tuple — see the row's comment).
            // ★ B3 step 5: `dated` flipped `false`→`true`, the LAST refusal on this row.  Its blocker was
            // a one-ULP derived-branch-length residual recorded as RASER's; it is NOT — it reproduces on a
            // PLAIN `--time-tree` chain with no owner (`time_valid_slide_move`'s accept arm re-derived
            // every branch length, which TS does not).  Fixed in the engine; `--sample-raser --time-tree`
            // is then byte-identical to the TS CLI over 45+ non-vacuous configs.
            ("raser", [true, true, true], [true, true, true, true, true, true, true, true, true]),
            // mutsel: `slide_node`/`slide_node_align` are `true` by a DELIBERATE Cluster-I flip (the
            // "codon-model slideNode defect" was retracted and both movers gated byte-identical) — the one
            // row whose expectation is NOT the pre-Cluster-B predicate.  Everything else is verbatim.
            ("mutsel", [true, true, true], [true, true, true, true, true, true, true, true, false]),
            ("mutsel-sites", [false, false, false], [false, false, false, false, false, false, false, false, false]),
            ("cat", [true, true, true], [false, false, false, false, false, false, false, false, false]),
            ("partition", [false, false, false], [false, false, false, false, false, false, false, false, false]),
            // ★ B3 step 5: WIDENED from all-false.  TS has NO disable block for cmixture, so TS runs
            // alignSubtree/alignBranch/alignNode at 5/3/3 and reattachMtm at 4 by DEFAULT while the engine
            // zeroed all four — a silently-NARROWED run.  The blocker was the profile-mixture
            // proposal-emission seam (`MixtureCfg` cannot carry per-class `(Q_c, π^(c))`), closed by
            // `SubSpace::profile`.  `dated` stays `false`: Mode-2 × a profile mixture is not gated.
            ("cmixture", [true, true, true], [true, true, true, true, true, true, true, true, false]),
            ("mixdom", [true, true, true], [false, false, false, false, false, false, false, false, false]),
            ("summed-out", [true, true, true], [false, false, false, false, false, false, false, false, false]),
            // B2-d: the row that did not exist.  FIXED alignment + FIXED topology (the base align arm
            // would score the folded factor against a TkfDp-factor target).
            ("tkfdp", [false, false, false], [false, false, false, false, false, false, false, false, false]),
            ("gy94", [true, true, true], [true, true, true, true, true, true, true, true, true]),
        ];
        assert_eq!(expected.len(), OWNER_CAPS.len(), "every owner row needs a migration expectation");
        for (i, (tag, al, to)) in expected.iter().enumerate() {
            let c = &OWNER_CAPS[i];
            assert_eq!(c.tag, *tag, "OWNER_CAPS order must match the assert order it replaced");
            let got_a = [c.allows_align.branch, c.allows_align.node, c.allows_align.subtree];
            assert_eq!(&got_a, al, "{tag}: align capabilities drifted");
            let t = &c.allows_topology;
            let got_t = [
                t.prune_graft,
                t.prune_graft_align,
                t.slide_node,
                t.slide_node_align,
                t.reattach_mtm,
                t.nni,
                t.nnia,
                t.batch_reattach,
                t.dated,
            ];
            assert_eq!(&got_t, to, "{tag}: topology capabilities drifted");
            // Every owner folds its own mixture ⇒ needs a trivial sub.mix (13 copies of that assert).
            assert!(c.needs_trivial_mix, "{tag}: needs_trivial_mix");
            assert!(!c.mix_msg.is_empty(), "{tag}: needs a trivial-mix message");
            // A row with any refusal must carry a message; `gy94` (refuses nothing) may be empty.
            let refuses_any = got_a.iter().any(|b| !b) || got_t.iter().any(|b| !b);
            assert_eq!(refuses_any, !c.msg.is_empty(), "{tag}: message presence must match refusals");
            assert!(c.flag.starts_with("--"), "{tag}: flag must be the CLI spelling");
        }
    }

    /// `check_owner_caps` must fire on each individually-refused weight and pass on each allowed one.
    #[test]
    fn check_owner_caps_is_per_weight_exact() {
        for caps in OWNER_CAPS.iter() {
            assert!(check_owner_caps(caps, &MoveWeights::default(), false).is_ok(), "{}: all-zero weights must pass", caps.tag);
            // Each probe sets exactly one weight; the expectation is the matching capability flag.
            let probes: [(MoveWeights, bool); 12] = [
                (MoveWeights { align_branch: 1.0, ..Default::default() }, caps.allows_align.branch),
                (MoveWeights { align_node: 1.0, ..Default::default() }, caps.allows_align.node),
                (MoveWeights { align_subtree: 1.0, ..Default::default() }, caps.allows_align.subtree),
                (MoveWeights { prune_graft: 1.0, ..Default::default() }, caps.allows_topology.prune_graft),
                (MoveWeights { prune_graft_align: 1.0, ..Default::default() }, caps.allows_topology.prune_graft_align),
                (MoveWeights { slide_node: 1.0, ..Default::default() }, caps.allows_topology.slide_node),
                (MoveWeights { slide_node_align: 1.0, ..Default::default() }, caps.allows_topology.slide_node_align),
                (MoveWeights { reattach_mtm: 1.0, ..Default::default() }, caps.allows_topology.reattach_mtm),
                (MoveWeights { nni: 1.0, ..Default::default() }, caps.allows_topology.nni),
                (MoveWeights { nnia: 1.0, ..Default::default() }, caps.allows_topology.nnia),
                (MoveWeights { batch_reattach: 1.0, ..Default::default() }, caps.allows_topology.batch_reattach),
                (MoveWeights { dated_topo: true, ..Default::default() }, caps.allows_topology.dated),
            ];
            for (w, allowed) in probes.iter() {
                assert_eq!(check_owner_caps(caps, w, false).is_ok(), *allowed, "{}: per-weight check drifted ({w:?})", caps.tag);
            }
        }
    }

    /// `owner_active` must select exactly one row per presence, and the two branch-site-ω rows must be
    /// mutually exclusive (the `moving` flag selects).
    #[test]
    fn owner_active_selects_one_row() {
        let p = OwnerPresence { cat: true, ..Default::default() };
        let hits: Vec<&str> = OWNER_CAPS.iter().filter(|c| owner_active(c.tag, &p)).map(|c| c.tag).collect();
        assert_eq!(hits, vec!["cat"]);
        for moving in [true, false] {
            let p = OwnerPresence { branch_site_omega_moving: Some(moving), ..Default::default() };
            let hits: Vec<&str> = OWNER_CAPS.iter().filter(|c| owner_active(c.tag, &p)).map(|c| c.tag).collect();
            assert_eq!(hits.len(), 1, "exactly one branch-site-ω row active (moving={moving})");
            assert_eq!(hits[0], if moving { "branch-site-omega-moving" } else { "branch-site-omega" });
        }
        let none = OwnerPresence::default();
        assert!(OWNER_CAPS.iter().all(|c| !owner_active(c.tag, &none)), "no row active with no owner resident");
    }

    /// SINGLE-SOURCE drift guard: the OWNERSHIP booleans must agree with the embedded TS plugin registry
    /// (`plugin_descriptors.json`, dumped from `allPlugins()`).  The MOVE-capability flags are NOT in the
    /// registry: only `electric-monk` declares `disablesMoves`; the owners here hand-roll their disables
    /// in `ts/run-analysis.ts`, so those flags stay declared above (hand-maintained, gated by the
    /// migration test).  `summed-out` owns indel only in TS terms (it owns BOTH factors in the engine via
    /// the ancestral target), which is why its `owns_substitution` is `false` here.
    #[test]
    fn owner_caps_match_plugin_registry() {
        let plugins = crate::cli::plugin_descriptors::all_plugins();
        for c in OWNER_CAPS.iter() {
            let d = crate::cli::plugin_descriptors::plugin_by_name(&plugins, c.plugin)
                .unwrap_or_else(|| panic!("{}: plugin '{}' missing from plugin_descriptors.json", c.tag, c.plugin));
            assert_eq!(
                c.owns_indel, d.owns_indel,
                "{}: owns_indel disagrees with the TS registry (regenerate the dump or fix the table)",
                c.tag
            );
            if c.tag != "summed-out" {
                assert_eq!(
                    c.owns_substitution, d.owns_substitution,
                    "{}: owns_substitution disagrees with the TS registry",
                    c.tag
                );
            }
        }
    }

    /// ★ BATCH G — the FIRST cross-check of an `OWNER_CAPS` **move** flag against the TS registry.
    ///
    /// Until now `owner_caps_match_plugin_registry` could only compare the two OWNERSHIP booleans:
    /// the Rust `PluginDescriptor` did not deserialize `disablesMoves`, so every move-capability flag
    /// in this table was hand-maintained with nothing to check it against.  That is precisely the
    /// drift class that produced `summed-out.allows_slice_branch: true` (a measured, CLI-reachable
    /// MIS-SCORE: `sliceBranch` is `kind:'gibbs', logHR: 0`, so it ACCEPTED a wrongly-scored slice with
    /// probability one) and `TopoSet::NONE.batch_reattach: true`.  Cluster H then made TS's
    /// `disablesMoves` DERIVED from one declared bit (`factorComposition`), so it became a reliable
    /// single source worth checking against — which this test now does.
    ///
    /// THE GUARD IS ONE-DIRECTIONAL, and deliberately so:
    ///   * TS disables `sliceBranch` ⇒ the engine MUST refuse it.  The other way round is a silent
    ///     mis-score (the engine would score a slice the reference never takes).  ASSERTED.
    ///   * The engine refuses `sliceBranch` where TS keeps it live ⇒ permitted, but only as a NAMED
    ///     engine-capability limit, because it NARROWS what the reference runs.  Both current
    ///     exceptions are listed below with their reason; an unlisted one fails the test.
    ///
    /// ⚠ SCOPE — the align/topology flags still cannot be cross-checked, and this is not an omission
    /// I can close here: `electric-monk` is the ONLY TS plugin that declares align/topology moves in
    /// `disablesMoves`, and it is not an `OWNER_CAPS` row (it owns the INDEL factor and has no engine
    /// owner residency).  The seven owners that restrict align/topology hand-roll their disables in
    /// `ts/run-analysis.ts` as `FIXED_ALIGNMENT_DISABLED_MOVES` / `FIXED_TOPOLOGY_DISABLED_MOVES`
    /// applied imperatively, NOT as descriptor data — so there is no registry field to compare to.
    /// Closing that needs those seven `disablesMoves` declarations added TS-side first (a TS change
    /// with its own behaviour surface); DEFERRED-BY-NAME.
    #[test]
    fn owner_caps_slice_branch_matches_registry() {
        /// Rows where the ENGINE is stricter than TS: TS keeps `sliceBranch` live, the engine cannot
        /// score it.  Each entry must state why — these NARROW what the reference runs.
        const ENGINE_STRICTER: &[(&str, &str)] = &[
            ("c-mixture", "folded-exclusive, so Cluster H's derivation does not union sliceBranch onto it; the engine cannot score a slice under a profile mixture (MixtureCfg carries one shared pi, not per-class (Q_c, pi_c))."),
        ];

        let plugins = crate::cli::plugin_descriptors::all_plugins();
        for c in OWNER_CAPS.iter() {
            let d = crate::cli::plugin_descriptors::plugin_by_name(&plugins, c.plugin)
                .unwrap_or_else(|| panic!("{}: plugin '{}' missing from plugin_descriptors.json", c.tag, c.plugin));
            let ts_disables_slice = d
                .disables_moves
                .as_ref()
                .is_some_and(|m| m.iter().any(|x| x == "sliceBranch"));

            if ts_disables_slice {
                assert!(
                    !c.allows_slice_branch,
                    "{}: TS declares disablesMoves ∋ 'sliceBranch' but OWNER_CAPS still allows it — \
                     sliceBranch is kind:'gibbs' with logHR 0, so a wrongly-scored slice is ACCEPTED \
                     with probability one (a wrong stationary law, not a rejected proposal)",
                    c.tag
                );
            } else {
                // The engine is stricter than the reference here — allowed, but it must be NAMED.
                assert!(
                    c.allows_slice_branch || ENGINE_STRICTER.iter().any(|(t, _)| *t == c.plugin),
                    "{}: the engine refuses sliceBranch but TS keeps it live, and the row is not in \
                     ENGINE_STRICTER. Either allow it, or add it there WITH the capability reason — \
                     an unnamed narrowing silently shrinks what the reference runs",
                    c.tag
                );
            }
        }

        // Every declared exception must still BE an exception (so a TS fix retires it rather than
        // leaving a stale entry that masks a future regression).
        for (tag, reason) in ENGINE_STRICTER {
            assert!(reason.len() > 40, "{tag}: ENGINE_STRICTER needs a real reason, not a placeholder");
            let d = crate::cli::plugin_descriptors::plugin_by_name(&plugins, tag)
                .unwrap_or_else(|| panic!("ENGINE_STRICTER names '{tag}', absent from the registry"));
            assert!(
                !d.disables_moves.as_ref().is_some_and(|m| m.iter().any(|x| x == "sliceBranch")),
                "{tag}: TS now DISABLES sliceBranch, so this is no longer an engine-stricter exception \
                 — drop it from ENGINE_STRICTER (the ts_disables_slice branch above now covers it)"
            );
        }
    }

    /// The `factorComposition` bit Cluster H introduced must reach every `OWNER_CAPS` row, so the
    /// derivation above has something to key on.  A row whose plugin declares no composition would
    /// silently fall into the `else` branch of the guard.
    #[test]
    fn every_owner_caps_row_declares_a_factor_composition() {
        let plugins = crate::cli::plugin_descriptors::all_plugins();
        for c in OWNER_CAPS.iter() {
            let d = crate::cli::plugin_descriptors::plugin_by_name(&plugins, c.plugin).unwrap();
            let comp = d.factor_composition.as_deref().unwrap_or("");
            assert!(
                matches!(comp, "folded-composable" | "folded-exclusive" | "override-single-class"),
                "{}: plugin '{}' declares factorComposition '{}' — every factor owner must declare one \
                 (ts/factor-registry.ts drift-guards this); regenerate the dump if TS is ahead",
                c.tag, c.plugin, comp
            );
        }
    }
}

// ============================================================================
// ★★ THE WEIGHT-PATH / RESIDENT-GENERATOR AGREEMENT — the invariant that makes the reattach WEIGHT
// correct for every owner that can reach it, held today by TWO SEPARATE TABLES with nothing
// checking that they agree.
//
// `history_weight_target` and `log_lh_prime` (the reattach / SPR / NNI weight) take a `TargetSpace`,
// i.e. a `(q, pi, mix[, ProfileMix])` tuple — NOT a `SubFactor`.  So for an owner whose likelihood
// is NOT expressible as that tuple (a per-column or per-branch factor override), the weight would
// score the SPACE's generator rather than the owner's factor.
//
// ✔ MEASURED 2026-12-02 — that is NOT reachable, for a structural reason:
//   · Of the 15 `OWNER_CAPS` rows, ELEVEN carry `TopoSet::NONE`, so no topology mover exists for
//     them and the weight path is unreachable.
//   · The FOUR that permit a topology move — `raser`, `mutsel`, `cmixture`, `gy94` — are exactly the
//     owners whose generator IS the resident `(q, pi)` or the threaded `ProfileMix`:
//     `state.rs`'s `q_res`/`pi_res` chain builds from `raser.compound()`, `mutsel.build_q(...)`,
//     `build_gtr_q(...)` and `build_gy94_rate_matrix(...)`, and `cmix_profile` threads the C-mixture's
//     per-class `(Q_c, π^(c), w_c)` into BOTH spaces (B3 Phase 2, which existed for this reason).
//
// ⛔ BUT THE SAFETY RESTS ON AN AGREEMENT BETWEEN TWO HAND-MAINTAINED TABLES, which is this repo's
// most-repeated defect shape.  Widening an owner's `TopoSet` without adding it to the `q_res` chain
// would make the weight silently score the BASE generator — finite, plausible, and invisible to
// every existing gate.  ⇒ the agreement is now CHECKED.
// ============================================================================
#[cfg(test)]
mod weight_path_generator_agreement {
    use super::*;

    /// Owners whose generator genuinely REACHES the weight's `TargetSpace`, with the mechanism named.
    /// ⛔ An ALLOW-LIST, not a predicate: adding an owner here is a visible edit that has to state
    /// which mechanism carries its generator.
    const GENERATOR_REACHES_THE_WEIGHT: &[(&str, &str)] = &[
        ("raser", "state.rs q_res = rs.compound() — the m·A compound generator IS the resident (q, pi)"),
        ("mutsel", "state.rs q_res = ms.build_q(fitness, kappa) — rebuilt into the resident pair on accept"),
        ("gy94", "state.rs q_res = build_gy94_rate_matrix(omega, kappa, ...) — rebuilt on accept"),
        (
            "cmixture",
            "FOLDED owner: state.rs threads cmix_profile (per-class Q_c, pi^(c), w_c) into BOTH the \
             target and proposal SubSpace via SubSpace::profile (B3 Phase 2)",
        ),
    ];

    /// **Every owner that permits a topology move has its generator reachable from the weight's
    /// space — and every owner on the allow-list really does permit one.**
    ///
    /// ⚠ Checked in BOTH directions.  A missing entry is the live hazard (a widened `TopoSet` with no
    /// generator); a STALE entry means an owner was narrowed to `TopoSet::NONE` and the justification
    /// outlived it, which is how an allow-list stops meaning anything.
    #[test]
    fn every_topology_permitting_owner_has_its_generator_in_the_weights_space() {
        let permits = |t: &TopoSet| {
            t.prune_graft || t.prune_graft_align || t.slide_node || t.slide_node_align
                || t.reattach_mtm || t.nni || t.nnia || t.batch_reattach
        };
        let live: Vec<&str> = OWNER_CAPS.iter().filter(|c| permits(&c.allows_topology)).map(|c| c.tag).collect();

        for tag in &live {
            assert!(
                GENERATOR_REACHES_THE_WEIGHT.iter().any(|(t, _)| t == tag),
                "owner `{tag}` permits a topology move but is NOT declared as reaching the weight's \
                 TargetSpace — the reattach weight would score the BASE generator, not this owner's \
                 factor.  Either add it to `state.rs`'s q_res/profile chain and declare it here, or \
                 narrow its TopoSet."
            );
        }
        for (tag, why) in GENERATOR_REACHES_THE_WEIGHT {
            assert!(live.contains(tag), "`{tag}` is declared but no longer permits a topology move — STALE");
            assert!(why.len() > 40, "the declaration for `{tag}` has no substantive mechanism");
        }

        // ⛔ NON-VACUITY, both ways: the live set must be a PROPER, NON-EMPTY subset — if every owner
        //    permitted topology the check would be about nothing, and if none did it would be empty.
        assert_eq!(live.len(), 4, "expected 4 topology-permitting owners, found {}: {live:?}", live.len());
        assert!(live.len() < OWNER_CAPS.len(), "every owner permits topology — the check is vacuous");
    }

    /// **The eleven owners that CANNOT reach the weight path are exactly the ones whose factor is not
    /// a `(q, pi)` pair — recorded so the invariant reads as a reason, not a coincidence.**
    #[test]
    fn the_per_column_and_per_branch_owners_are_all_topology_refused() {
        // Owners whose likelihood is a per-column / per-branch FACTOR OVERRIDE, i.e. not expressible
        // as the resident `(q, pi[, profile])` the weight's space carries.
        let override_owners = [
            "site-nu", "branch-site-omega", "branch-site-omega-moving", "branch-omega", "site-omega",
            "mutsel-sites", "cat", "partition", "tkfdp",
        ];
        for tag in override_owners {
            let row = OWNER_CAPS.iter().find(|c| c.tag == tag).unwrap_or_else(|| panic!("no OWNER_CAPS row `{tag}`"));
            let t = &row.allows_topology;
            assert!(
                !(t.prune_graft || t.prune_graft_align || t.slide_node || t.slide_node_align
                    || t.reattach_mtm || t.nni || t.nnia || t.batch_reattach),
                "`{tag}` is a per-column/per-branch factor override but permits a topology move — its \
                 factor cannot reach the weight's TargetSpace"
            );
            assert!(row.owns_substitution, "`{tag}` was listed as a substitution override but does not own the factor");
        }
    }
}

#[cfg(test)]
mod sub_tempering_reachability {
    use super::*;

    /// **Every substitution OWNER whose `SubFactor` arm does NOT apply `T_sub` must be REFUSED on
    /// both routes that can set it.**
    ///
    /// ⛔ WHY THIS EXISTS.  `SubFactor::log_sub` applies `temper_logsub(..., mix.t_sub)` on the
    /// `Folded` arm ONLY; the nine per-column / per-branch / cluster OWNER arms return an
    /// UNTEMPERED substitution log-likelihood.  The reference does NOT have that gap — `ts/mcmc.ts`
    /// wraps the subOverride result in `temperSubLogL(invT_sub, ...)` — so if an owner could ever
    /// reach a non-1 `T_sub`, the native would silently ignore the tempering and the two tiers
    /// would disagree with no error anywhere.
    ///
    /// ⛔⛔ **THIS PARAGRAPH USED TO SAY THE CASE WAS UNREACHABLE, AND IT NO LONGER IS — BY
    /// DESIGN.**  It read: *"Replica refuses all nine via `carried_across_replica_blocks: false`"*.
    /// That was true while the nine arms were UNTEMPERED; all nine gained `temper_logsub` on
    /// 2026-12-25, and on 2026-12-26 ELEVEN owners were measured byte-identical to the reference
    /// under `--replica --rungs 3` — i.e. AT `temperature_sub != 1`, with swaps genuinely accepted
    /// — and their carry bits were lifted.  ★ So the fence is gone and the arms carry the property
    /// instead, which is the right place for it: that cross-tier byte-identity is exactly the
    /// evidence the tempering fix could not obtain for itself, because the only owner it fenced
    /// (`--sample-tkfdp`) costs 742 s to gate.
    ///
    /// ★ The INVARIANT below is unchanged and is what still binds: there remain exactly two routes
    /// to a non-1 `T_sub` — `--replica` (per-rung `temperature_sub`) and `betaPower` (the
    /// stepping-stone ladder, which writes the same axis since 2026-12-16) — and an owner whose arm
    /// does NOT apply `T_sub` must never be replica-carried.  Today every owner arm temperS, so the
    /// implication is satisfied on its LEFT side rather than by a refusal; a NEW owner arm written
    /// without `temper_logsub` and given a carry bit is what this cell now catches.
    ///
    /// ⚠ The deferral comment on `SubFactor::log_sub` used to call this "an exotic combination",
    /// which understates it and invites someone to lift a refusal without noticing.  It was not
    /// exotic — it was FENCED, here; the fence is now a CHECK that the arm temperS.
    #[test]
    fn every_sub_owner_arm_either_temperS_or_is_kept_out_of_replica() {
        // ⛔⛔ THE PREDICATE IS DERIVED FROM `target.rs`, NOT DECLARED.  This cell used to carry a
        //    hand-written `UNTEMPERED_ARMS` list and assert only that each arm's NAME still existed
        //    plus that its owner was not replica-carried.  ✔ MEASURED 2026-12-25: when all nine arms
        //    were given `temper_logsub`, the list became a NINE-ROW LIE and this test stayed GREEN —
        //    `src.contains(arm)` is true either way, so the one fact the row claimed (that the arm is
        //    UNTEMPERED) was the one fact nothing checked.  Its own staleness message promised to
        //    catch exactly that ("it now temper_logsub's (drop the row)") and could not.
        //    ⇒ the tempering status is now READ off the source, so the list cannot drift from it.
        //
        // The invariant this protects is unchanged and outlives the current arm set: an owner whose
        // arm does NOT apply `T_sub` must never be replica-carried, or a rung at
        // `temperature_sub != 1` silently ignores the tempering the reference applies
        // (`ts/mcmc.ts:1148` tempers an OVERRIDE's result exactly as it tempers Felsenstein's).
        const OWNER_ARMS: &[(&str, &[&str])] = &[
            ("SubFactor::SiteOmega",        &["--sample-site-omega"]),
            ("SubFactor::BranchOmega",      &["--branch-omega"]),
            ("SubFactor::BranchSiteOmega",  &["--branch-site-omega", "--branch-site-omega-moving"]),
            ("SubFactor::MutSelSites",      &["--sample-mutsel-sites"]),
            ("SubFactor::Cat",              &["--sample-cat"]),
            ("SubFactor::Partition",        &["--partition"]),
            ("SubFactor::CMixture",         &["--sample-cmixture"]),
            ("SubFactor::TkfDp",            &["--sample-tkfdp"]),
            ("SubFactor::SiteNu",           &["--sample-raser-persite"]),
        ];
        let src = include_str!("target.rs");
        /// Does this arm's `log_sub` match apply `temper_logsub`?  Read from the arm's own line, so
        /// a neighbouring arm's tempering cannot vouch for it — the window hazard this estate has
        /// already paid for twice (a 22-line sort window, a 1600-character census window).
        fn arm_tempers(src: &str, arm: &str) -> bool {
            src.lines()
                .filter(|l| l.trim_start().starts_with(arm) && l.contains("=>"))
                .any(|l| l.contains("temper_logsub("))
        }
        let mut tempered = 0usize;
        for (arm, flags) in OWNER_ARMS {
            assert!(src.contains(arm), "{arm} is gone from target.rs — this census is STALE; the arm \
                was renamed or removed, so update the row rather than deleting the check");
            let t = arm_tempers(src, arm);
            if t { tempered += 1; }
            for flag in *flags {
                let caps = OWNER_CAPS.iter().find(|c| c.flag == *flag)
                    .unwrap_or_else(|| panic!("no OWNER_CAPS row for {flag}"));
                assert!(t || !caps.carried_across_replica_blocks,
                    "{flag} takes {arm}, which does NOT apply temper_logsub, yet is replica-carried: \
                     a rung at temperature_sub != 1 would silently ignore it, where the reference \
                     (ts/mcmc.ts temperSubLogL on the subOverride) does not.  Either temper that arm \
                     or keep the owner out of replica.");
            }
        }
        // ⛔ NON-VACUITY (a): the detector must actually FIND tempering somewhere, or `arm_tempers`
        //    returning false everywhere would make the implication above vacuously satisfiable by
        //    keeping every owner out of replica — which is what it looked like before this change.
        assert!(tempered > 0,
            "arm_tempers() found NO tempered owner arm — the detector is broken (it has been wrong \
             before: matching the arm NAME alone cannot see whether the arm tempers)");
        // ⛔ NON-VACUITY (b): the three FOLDED-arm owners replica has always carried must still take
        //    that arm, which IS tempered.  Without this the cell would pass on a build where replica
        //    carried nothing at all, asserting a fence around an empty set.  ⚠ Replica now carries
        //    TWELVE owners, not three — the other nine take OWNER arms and are covered by the
        //    implication above, which since 2026-12-26 is satisfied on its LEFT side (the arm
        //    temperS) rather than by a refusal.
        for flag in ["--sample-raser", "--sample-mutsel", "--sample-gy-omega"] {
            let caps = OWNER_CAPS.iter().find(|c| c.flag == flag).expect("row");
            assert!(caps.carried_across_replica_blocks,
                "{flag} is no longer replica-carried — this cell's non-vacuity premise is stale");
            assert!(!OWNER_ARMS.iter().any(|(_, fs)| fs.contains(&flag)),
                "{flag} is replica-carried but now takes an OWNER arm — check that arm temperS");
        }
        assert!(src.contains("SubFactor::Folded { q, pi, mix } => temper_logsub("),
            "the Folded arm no longer temperS — the three replica-carried owners rely on it");
    }

    /// ⛔⛔ **THE SIBLING POPULATION THE CELL ABOVE STRUCTURALLY CANNOT SEE — and the gap it leaves
    /// SHIPPED.**  That census enumerates `SubFactor` ARMS, so it covers exactly the owners whose
    /// carried target IS an `engine_likelihood` call.  The two BOTH-FACTOR owners are not arms at
    /// all: `mixdom`'s target is `mixdom_forward_logz_ordered` and `summed-out`'s is
    /// `summed_out_ell` — each now wrapped by a `*_target` helper that applies the tempering, and it
    /// is the WRAPPER this census reads.  ✔ MEASURED 2026-12-26: when `--replica × --mixdom` was lifted, its target
    /// was scored UNTEMPERED at every accept site — cold-rung-correct, a DIFFERENT LAW on every hot
    /// rung — and the arm census was GREEN throughout, because MixDom has no arm for it to read.
    ///
    /// ★ The POPULATION is DERIVED from [`OwnerCaps::owns_both_factors`] — the STRUCTURAL bit meaning
    /// exactly *"this owner's carried target is not an `engine_likelihood` call"*.  ⛔ It used to be
    /// derived from `composes_with_trait == false`, which carried that meaning only by COINCIDENCE: the
    /// day the trait composition was ported (I-21) that bit went all-true and this population would have
    /// emptied.  A third both-factor owner joins this census automatically
    /// rather than by somebody remembering, and the mapping table is compared to it as a SET in
    /// BOTH directions.
    ///
    /// ★ The tempering status is read from the target function's OWN brace-matched body, never a
    /// line window — the hazard this estate has paid for twice (a 22-line sort window, a
    /// 1600-character census window, each of which let a NEIGHBOUR vouch for the site under test).
    /// \u{2605}\u{2605} **Every [`OwnerCaps::owns_both_factors`] owner must have an ARM in `chain_target`.**
    ///
    /// \u{26d4} This is the guard for the SHAPE of port-debt **I-21**, not for its instance.  `chain_target`
    /// dispatches the carried target on the resident owner; an owner with NO arm falls through to
    /// `engine_likelihood` \u{2014} the additive `logSub + logIndel + logTrait` sum, which for a both-factor
    /// owner is a DIFFERENT QUANTITY from its target.  A term-op arm would then write that base value
    /// into `cur_ll`, CLOBBERING the owner target, which is exactly what the trait arms did: two
    /// unrelated owners sat `-2.77996264317232` and `-2.77996264317233` from their references, the same
    /// constant to 1e-14.
    ///
    /// \u{26a0} It reads `chain_target`'s OWN BRACE-MATCHED body, never a line window \u{2014} the hazard this
    /// estate has paid for three times (a 22-line sort window, a 1600-character census window, a
    /// neighbouring arm vouching for the site under test).
    #[test]
    fn every_both_factor_owner_has_an_arm_in_chain_target() {
        let src = include_str!("target.rs");
        let sig = "pub(crate) fn chain_target(";
        let at = src.find(sig).unwrap_or_else(|| panic!("{sig} is gone \u{2014} this census is STALE"));
        let open = src[at..].find('{').expect("a fn signature with no body") + at;
        let (mut depth, bytes) = (0i32, src.as_bytes());
        let mut end = open;
        for i in open..src.len() {
            match bytes[i] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = i;
                        break;
                    }
                }
                _ => {}
            }
        }
        assert!(end > open, "chain_target's body never closed");
        let body = &src[open..=end];
        // The target each both-factor owner's arm must name.  Shares TARGETS' mapping shape; kept as its
        // own list so a future owner whose target is NOT tempered still owes an arm here.
        const ARMS: &[(&str, &str)] = &[
            ("mixdom", "mixdom_target"),
            ("summed-out", "summed_out_target"),
        ];
        let derived: Vec<&str> = OWNER_CAPS.iter().filter(|c| c.owns_both_factors).map(|c| c.tag).collect();
        let declared: Vec<&str> = ARMS.iter().map(|&(t, _)| t).collect();
        assert_eq!(
            derived, declared,
            "the both-factor owner set moved: add/remove the ARMS row AND the matching arm in \
             `chain_target` \u{2014} an owner with no arm silently falls through to `engine_likelihood`, \
             which is port-debt I-21"
        );
        for &(tag, target) in ARMS {
            assert!(
                body.contains(target),
                "{tag} declares owns_both_factors but `chain_target` never calls `{target}` \u{2014} its \
                 carried target would fall through to `engine_likelihood` (the additive base sum), and \
                 the first accepted term-op outside its two factors would CLOBBER `cur_ll` with it"
            );
        }
        // NON-VACUITY: the fall-through arm must still exist, or the census above is satisfied by a
        // function that dispatches EVERY owner and has no base case left to protect.
        assert!(
            body.contains("engine_likelihood("),
            "chain_target no longer has an `engine_likelihood` fall-through \u{2014} re-derive this census"
        );
    }

    #[test]
    fn every_both_factor_owner_target_either_temperS_or_is_kept_out_of_replica() {
        // (tag, the source file that defines the target, the target fn's signature prefix)
        const TARGETS: &[(&str, &str, &str)] = &[
            ("mixdom", include_str!("mixdom.rs"), "pub(crate) fn mixdom_target("),
            ("summed-out", include_str!("summed_out.rs"), "pub(crate) fn summed_out_target("),
        ];
        /// The function body from its signature's opening `{` to the matching `}`.
        fn body<'a>(src: &'a str, sig: &str) -> &'a str {
            let at = src.find(sig).unwrap_or_else(|| panic!("{sig} is gone — this census is STALE"));
            let open = src[at..].find('{').expect("a fn signature with no body") + at;
            let (mut depth, bytes) = (0i32, src.as_bytes());
            for i in open..bytes.len() {
                match bytes[i] {
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 { return &src[open..=i]; }
                    }
                    _ => {}
                }
            }
            panic!("unbalanced braces after {sig}");
        }
        // The declared mapping must BE the derived population, both directions.
        // \u{2605} Derived from the STRUCTURAL bit, not from `composes_with_trait` \u{2014} see `owns_both_factors`'s
        //   doc for the conflation this split closes (the trait composition's port would otherwise have
        //   emptied this population).
        let derived: Vec<&str> = OWNER_CAPS.iter().filter(|c| c.owns_both_factors).map(|c| c.tag).collect();
        let declared: Vec<&str> = TARGETS.iter().map(|&(t, _, _)| t).collect();
        assert_eq!(derived, declared,
            "the both-factor owner set moved: a row's `composes_with_trait` flipped, or a new such \
             owner was added without a target to check.  Add/remove its TARGETS row — do NOT delete \
             the check.");
        let mut tempered = 0usize;
        for &(tag, src, sig) in TARGETS {
            let caps = OWNER_CAPS.iter().find(|c| c.tag == tag).expect("row");
            let t = body(src, sig).contains("temper_logsub(");
            if t { tempered += 1; }
            assert!(t || !caps.carried_across_replica_blocks,
                "{tag}'s carried target ({sig}) does NOT apply temper_logsub, yet the owner is \
                 replica-carried: a rung at temperature_sub != 1 would silently ignore the tempering \
                 the reference applies (ts/mcmc.ts:1148 tempers an OVERRIDE's result exactly as it \
                 tempers Felsenstein's).  Either temper that target or keep the owner out of replica.");
        }
        // ⛔ NON-VACUITY: the detector must FIND tempering somewhere, or the implication above is
        //    satisfiable by every both-factor owner simply being refused — which is what it looked
        //    like before `--replica × --mixdom` was lifted, and is exactly how the gap shipped.
        assert!(tempered > 0,
            "body()/temper_logsub found NO tempered both-factor target — the detector is broken");
        // ⛔ And the one owner that IS carried must be the one that temperS, pinned by name so a
        //    future lift of the OTHER row cannot satisfy this cell by accident.
        let md = OWNER_CAPS.iter().find(|c| c.tag == "mixdom").expect("row");
        assert!(md.carried_across_replica_blocks, "mixdom is no longer replica-carried — re-read the \
            carry census row before weakening this cell");
    }
}
