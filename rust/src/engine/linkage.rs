//! F2.8 hierarchical linkage — the LINKAGE SPECIFICATION (`\secref{linkage}`), Rust side.
//!
//! Port of `ts/linkage.ts`.  Decides, per sampled-state SLOT, whether it is SHARED across
//! families (`Global`) or private to each family (`PerFamily`).
//!
//! ★ **Scope is a RUNTIME CONFIG keyed by SLOT NAME, not a plugin declaration**, and the TS
//! header is emphatic that this is deliberate: *"the SAME plugin must be shareable or not
//! depending on the analysis … Making linkage a runtime spec means an arbitrary partition of
//! parameters between shared/per-family is a configuration choice, never a code change."*
//!
//! ⇒ this module needs NO term abstraction.  `LogTargetTerm` / `StateSlot` / `CollectionOperator`
//! have ZERO occurrences under `rust/src/` and none is introduced here: the slot-name vocabulary
//! Rust already emits in `run.rs` (`gtr.exch{i}`, `codon.omega`, `raser.nu`, `tkfdp.alphaZ`,
//! `tree.ne`, …) is the whole key space.
//!
//! ⛔ What this module deliberately does NOT contain is the TS `splitTermsByLinkage` partition and
//! its MIXED-scope refusal.  Those key on a TERM owning its slots; Rust's equivalent unit is the
//! move arm, so they belong with the `writes` declaration (increment 2 of
//! `doc/proposals/rust-slot-scope-for-families.md`).  Splitting them here would mean inventing a
//! term-like unit for the sake of a one-to-one port -- the thing the proposal refuses.

use rustc_hash::FxHashMap;

/// Whether a sampled-state slot is shared across families or private to one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SlotScope {
    /// Shared across the whole collection; its prior is counted ONCE (`\eqref{linkage-target}`).
    Global,
    /// Private to each family -- the default, so single-family behaviour is unchanged and a
    /// parameter must be explicitly opted IN to sharing.
    PerFamily,
}

/// The linkage spec: per-slot scope plus a fallback.  PURE DATA (no closures), mirroring the TS
/// `LinkageSpec` field for field.
#[derive(Clone, Debug)]
pub struct LinkageSpec {
    /// Per-slot scope, keyed by slot name.  WINS over any declared scope.
    pub scope_by_slot: FxHashMap<String, SlotScope>,
    /// Fallback for a slot present in neither `scope_by_slot` nor a declared scope.
    pub default_scope: SlotScope,
}

impl Default for LinkageSpec {
    /// ⚠ `PerFamily`, matching the TS default: absent both a spec entry and a declared scope, a
    /// slot is PRIVATE.  A different default would silently share parameters nobody opted in.
    fn default() -> Self {
        Self { scope_by_slot: FxHashMap::default(), default_scope: SlotScope::PerFamily }
    }
}

/// ★ The effective scope of `slot`: the spec's explicit entry if set, else the DECLARED scope,
/// else the spec default.  **The ONE place scope is decided**, so the two consumers -- WHERE a
/// slot lives (shared vs per-family) and WHETHER its prior is counted once -- cannot diverge.
/// Port of `ts/linkage.ts:resolveScope`.
pub fn resolve_scope(slot: &str, declared: Option<SlotScope>, spec: &LinkageSpec) -> SlotScope {
    if let Some(explicit) = spec.scope_by_slot.get(slot) {
        return *explicit;
    }
    declared.unwrap_or(spec.default_scope)
}

/// Nothing shared -- every slot per-family.  Equivalent to F independent chains.
pub fn link_unlinked() -> LinkageSpec {
    LinkageSpec::default()
}

/// The given slots shared (global), everything else per-family.
pub fn link_shared<I, S>(global_slots: I) -> LinkageSpec
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut scope_by_slot = FxHashMap::default();
    for s in global_slots {
        scope_by_slot.insert(s.into(), SlotScope::Global);
    }
    LinkageSpec { scope_by_slot, default_scope: SlotScope::PerFamily }
}

// ============================================================================
// ★★ W6.B increment 1 -- port of `ts/__tests__/linkage.test.ts`.
//
// ✔ The TypeScript original was RUN FIRST and is green (7/7), so these are transcriptions of a
// passing reference.  FIVE of its seven cases exercise scope resolution and are ported here; the
// remaining two drive `splitTermsByLinkage`, which keys on a TERM and so lands with `writes`.
// ============================================================================
#[cfg(test)]
mod linkage_tests {
    use super::*;

    /// The reference's own precedence case: spec slot > declared > spec default > PerFamily.
    #[test]
    fn precedence_is_spec_slot_then_declared_then_default() {
        let mut spec = link_shared(["gtr.exch"]);
        spec.default_scope = SlotScope::Global;

        // 1. an explicit spec entry WINS, even over a contradicting declared scope.
        assert_eq!(resolve_scope("gtr.exch", Some(SlotScope::PerFamily), &spec), SlotScope::Global);
        // 2. no spec entry => the DECLARED scope.
        assert_eq!(resolve_scope("codon.omega", Some(SlotScope::PerFamily), &spec), SlotScope::PerFamily);
        // 3. neither => the spec DEFAULT.
        assert_eq!(resolve_scope("raser.nu", None, &spec), SlotScope::Global);
        // 4. and with the ordinary default, an unmentioned slot is PRIVATE.
        assert_eq!(resolve_scope("raser.nu", None, &link_unlinked()), SlotScope::PerFamily);
    }

    #[test]
    fn link_shared_marks_exactly_its_slots_and_link_unlinked_shares_nothing() {
        let spec = link_shared(["gtr.exch", "gtr.freq"]);
        assert_eq!(resolve_scope("gtr.exch", None, &spec), SlotScope::Global);
        assert_eq!(resolve_scope("gtr.freq", None, &spec), SlotScope::Global);
        // ⛔ NON-VACUITY: a slot NOT named must stay private, or `link_shared` would be a
        // global default wearing a per-slot name.
        assert_eq!(resolve_scope("codon.omega", None, &spec), SlotScope::PerFamily);

        let none = link_unlinked();
        for s in ["gtr.exch", "gtr.freq", "codon.omega", "tkfdp.alphaZ"] {
            assert_eq!(resolve_scope(s, None, &none), SlotScope::PerFamily, "{s} leaked to Global");
        }
    }

    /// ★ The reference's "config, not code" case: sharing a DIFFERENT parameter set is a different
    /// `link_shared` argument, never a code change.  This is the property the whole design rests on.
    #[test]
    fn a_different_sharing_choice_is_a_different_spec_not_different_code() {
        let shared_subst = link_shared(["gtr.exch", "gtr.freq"]);
        let shared_indel = link_shared(["indel.lambda", "indel.mu"]);

        assert_eq!(resolve_scope("gtr.exch", None, &shared_subst), SlotScope::Global);
        assert_eq!(resolve_scope("gtr.exch", None, &shared_indel), SlotScope::PerFamily);
        assert_eq!(resolve_scope("indel.lambda", None, &shared_indel), SlotScope::Global);
        assert_eq!(resolve_scope("indel.lambda", None, &shared_subst), SlotScope::PerFamily);
    }

    #[test]
    fn a_declared_scope_is_honoured_without_a_spec_and_overridden_with_one() {
        let empty = link_unlinked();
        assert_eq!(resolve_scope("gtr.exch", Some(SlotScope::Global), &empty), SlotScope::Global);
        // the spec OVERRIDES the declaration, in both directions
        let forced_private = LinkageSpec {
            scope_by_slot: [("gtr.exch".to_string(), SlotScope::PerFamily)].into_iter().collect(),
            default_scope: SlotScope::PerFamily,
        };
        assert_eq!(resolve_scope("gtr.exch", Some(SlotScope::Global), &forced_private), SlotScope::PerFamily);
    }

    /// ⛔ The DEFAULT must be `PerFamily`, not merely "some default": a `Global` default would
    /// silently share every parameter nobody mentioned, which is a wrong stationary law for every
    /// single-family run that ever reaches this code.
    #[test]
    fn the_default_spec_shares_nothing() {
        assert_eq!(LinkageSpec::default().default_scope, SlotScope::PerFamily);
        assert!(LinkageSpec::default().scope_by_slot.is_empty());
        assert_eq!(resolve_scope("anything.at.all", None, &LinkageSpec::default()), SlotScope::PerFamily);
    }
}
