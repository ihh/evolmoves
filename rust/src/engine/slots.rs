//! The SAMPLED-STATE SLOT vocabulary — the Rust counterpart of `ts/priors.ts`'s
//! `ChainState.extra: Map<string, StateSlot>`.
//!
//! ⛔ WHY THIS EXISTS, stated plainly because the port's shape argues against it.
//! TypeScript keeps every sampled parameter in ONE name-keyed map, so its kernel
//! (`ts/mcmc-runner.ts`, `ts/mcmc.ts`, `ts/priors.ts`) names no plugin at all — ✔ MEASURED,
//! 0 occurrences of `raser-persite` in any of the three.  The port instead gave each plugin
//! its own fields on `EngineState` (96 fields), its own `NativeRunConfig` fields (64), its own
//! `run_move` arms (104 of them), and its own hand-written mirror types.  ✔ MEASURED: one
//! plugin, `site_nu`, appears in 92 places across 7 files.
//!
//! That is the ROOT CAUSE of this estate's dominant bug class, not a tidiness complaint.  Every
//! cross-cutting fact — ownership, resume, trace, linkage, the prior fold position — has to be
//! RE-STATED per plugin by hand in N places, and then a census is written to catch the drift the
//! restatement creates.  The recorded tally is 7 of 7 active audit bugs; this week added the
//! `*Fixed*` tree-prior variants (12 omissions), the trace writer (6 of 15 residents), the resume
//! mirrors (2 of 12) and the checkpoint fingerprint (121 of 382 fields).
//!
//! ★ THE SHARPEST CASE IS THE PRIOR FOLD ORDER, which is bit-critical.  In TypeScript it is the
//! order terms are PUSHED into `priorTerms` — one list, one place.  Here it is hardcoded in
//! `target.rs::full_prior_from_param`'s body, whose own doc then says callers must fold the
//! substitution-owner term and the MixDom prior AFTER it and the dated terms LAST — so a
//! plugin's fold POSITION is distributed over that body, its ✔ 172 call sites, and a second
//! function.  That is why the §A5 trait term was folded in the wrong place and needed three
//! separate fixes to reach 0.00e+0.
//!
//! ⛔ THE VALUE SPACE IS NOT INVENTED — it is `ts/priors.ts`'s registered codec set, exactly:
//! `RealArray`, `IntegerArray`, `StringMap`, `RealMap`.  TS registers NO scalar codec, so a
//! scalar slot is a LENGTH-1 `RealArray` there and is one here too.  Keeping the two value
//! spaces identical is what makes a cross-tier slot census possible at all; adding a `Real`
//! variant "for convenience" would quietly end that.
//!
//! ⚠ SCOPE OF THIS INCREMENT: additive and READ-ONLY.  Nothing in the chain reads a slot yet, so
//! this moves no float and cannot change a trajectory.  What it establishes is the ONE place each
//! resident declares which of its fields are SAMPLED STATE (as opposed to fixed configuration) —
//! the judgement that `*ResumeState`, the scalar-trace writer and a future linkage spec each make
//! separately today, and therefore each make differently.

use rustc_hash::FxHashMap;

/// One sampled-state value.  ⛔ The variant set IS `ts/priors.ts`'s `SLOT_CODECS` registration
/// list; do not extend it without extending that registry too, or the two tiers' state spaces
/// stop being comparable.
#[derive(Clone, Debug, PartialEq)]
pub enum SlotValue {
    /// `registerSlotCodec('RealArray', …)`.  ★ A SCALAR slot is this, with one element — TS has
    /// no scalar codec, so `indel.lambda` is `[0.01]` on both tiers.
    RealArray(Vec<f64>),
    /// `registerSlotCodec('IntegerArray', …)`.
    IntegerArray(Vec<i64>),
    /// `registerSlotCodec('StringMap', …)` — the coord-key → class-id latents (CAT, site-ω, …).
    /// ⚠ Carried as a SORTED `Vec` of pairs, not a hash map: the ledger-reproducibility rule is
    /// that a non-canonical iteration order feeding a float sum or an rng draw is a defect
    /// ([[canonical-enumeration-ledger-reproducibility]]), and a serialised slot is exactly that.
    StringMap(Vec<(String, String)>),
    /// `registerSlotCodec('RealMap', …)`.  Sorted, for the same reason.
    RealMap(Vec<(String, f64)>),
}

impl SlotValue {
    /// The scalar convenience constructor.  ⚠ Deliberately NOT a `Real` variant — see the module doc.
    pub fn scalar(x: f64) -> Self {
        SlotValue::RealArray(vec![x])
    }
    /// The TS codec `kind` tag this value serialises under.  A cross-tier census compares THESE.
    pub fn kind(&self) -> &'static str {
        match self {
            SlotValue::RealArray(_) => "RealArray",
            SlotValue::IntegerArray(_) => "IntegerArray",
            SlotValue::StringMap(_) => "StringMap",
            SlotValue::RealMap(_) => "RealMap",
        }
    }
}

/// An ORDERED name→value list.  ⛔ Ordered, not a hash map: the order is the scalar-trace column
/// order and (once the fold is migrated) the prior fold order, both of which are observable.
/// `ts/priors.ts` makes the same choice for the same reason, and says so: *"`extra` is a `Map`
/// (not an object) so iteration order is insertion order — useful for deterministic serialization."*
pub type SlotList = Vec<(String, SlotValue)>;

/// What a resident declares about ITSELF: which of its fields are sampled state.
///
/// ⛔ The one judgement this trait exists to make ONCE: a resident's fields split into SAMPLED
/// STATE (drifts as the chain runs; must resume, must trace, may be shared across families) and
/// FIXED CONFIGURATION (priors, proposal widths, move weights, alphabet data; comes from the
/// command line every run).  ✔ MEASURED on `CatResident`: 4 of its 22 fields are sampled, and its
/// `CatResumeState` mirror captures exactly those 4 — so the split is real and already known,
/// just re-derived separately by each consumer.
pub trait SampledSlots {
    /// The slot NAMES this resident owns, in canonical order.  ⚠ These are the TypeScript slot
    /// names (`codon.omega`, `raser.gammaAlpha`), NOT the Rust field names — the point is to
    /// speak the reference's vocabulary, since that is what a linkage spec, a checkpoint and a
    /// cross-tier census all key on.
    fn slot_names(&self) -> Vec<String>;
    /// Current values, in the SAME order as `slot_names`.
    fn sampled_slots(&self) -> SlotList;
}

/// Collect a resident's slots into an accumulating map, erroring loudly on a duplicate name.
/// ⛔ A silent overwrite is how two plugins would quietly share a slot name and corrupt each
/// other's state; this estate's rule is that a collision is a named refusal, never a last-writer-wins.
pub fn extend_slots(into: &mut SlotList, seen: &mut FxHashMap<String, ()>, from: SlotList) {
    for (name, v) in from {
        if seen.insert(name.clone(), ()).is_some() {
            panic!("duplicate sampled-state slot name '{name}': two residents claim the same slot");
        }
        into.push((name, v));
    }
}

// ============================================================================
// ★ THE CENSUS: the declared slot vocabulary and the scalar-trace writer must agree.
//
// ⛔ WHY A SOURCE-TEXT GUARD rather than a value comparison: the trace writer
// (`engine/run.rs`, the `push("name", value, &mut row)` sequence) is INLINE inside the runner's
// recording block and cannot be called from a test.  This estate's existing answer to that shape
// is the `factor_source_guards` idiom — read the production source as text and assert over what
// it literally contains — so that is what this is.
//
// ⛔ WHAT IT IS FOR: today there are two independent hand-written statements of "which of this
// resident's fields are sampled" (the writer, and the `*ResumeState` mirrors), and a third is
// wanted for linkage.  ✔ MEASURED, the writer covers 6 of 15 residents and the mirrors 2 of 12,
// i.e. they have ALREADY drifted apart.  This gate holds the NEW declaration against the writer
// for every prefix that has been migrated, so the two cannot diverge while both exist; when the
// writer is finally derived FROM the trait, the gate converts to a derived-vs-derived check and
// the hand list is gone.
#[cfg(test)]
mod slot_census {
    use super::*;
    use crate::engine::{Gy94Model, RaserModel};

    /// Every TRACE COLUMN name the scalar-trace writer literally pushes, harvested from the source.
    ///
    /// ⛔ A TRACE COLUMN IS NOT A SLOT.  ✔ MEASURED 2026-12-15, there are THREE vocabularies for the
    /// same parameters and they do not agree:
    ///   * the TS SLOT names — `gtr.exchangeabilities`, `cluster.alphaZ` (`ts/.../gtr-blockgibbs.ts`,
    ///     `ts/cluster/column-crp.ts`).  AUTHORITATIVE: what resume, a linkage spec and any
    ///     cross-tier comparison key on.
    ///   * the Rust TRACE COLUMNS — `gtr.exch{i}`, `tkfdp.alphaZ`.  A RENDERING: a `RealArray` slot is
    ///     flattened to indexed columns, sometimes under an ABBREVIATED prefix, and TKF-DP's columns
    ///     rename `cluster.*` to `tkfdp.*` outright.
    ///   * the `*Wire` / `*ResumeState` field names — a third.
    ///
    /// They COINCIDE only for a scalar slot whose prefix was not abbreviated — which is exactly the two
    /// residents piloted here, so the first version of this census asserted set equality and would have
    /// gone red on the very next resident (GTR or TKF-DP) for a reason that is not a defect.  The
    /// assertion below states the relation that is actually true.
    fn writer_slot_names() -> Vec<String> {
        let src = include_str!("run.rs");
        let mut out = Vec::new();
        for line in src.lines() {
            let t = line.trim_start();
            // ⛔ Skip comments: prose naming a slot must not satisfy a gate about code.  This
            // estate has twice had a source-text guard trip on its own explanatory comment.
            if t.starts_with("//") || t.starts_with("///") || t.starts_with('*') {
                continue;
            }
            for frag in t.split("push(").skip(1) {
                // `push("codon.omega", …)` and `push(&format!("gtr.exch{i}"), …)` both appear.
                if let Some(rest) = frag.split_once('"') {
                    if let Some((name, _)) = rest.1.split_once('"') {
                        if name.contains('.') {
                            out.push(name.to_string());
                        }
                    }
                }
            }
        }
        out
    }

    fn gy94() -> Gy94Model {
        Gy94Model {
            omega: 0.3, kappa: 2.0, codon_freqs: vec![1.0 / 61.0; 61], normalize: true,
            w_omega: 1.0, w_kappa: 1.0, sample_kappa: true, sigma: 0.3,
            omega_shape: 1.0, omega_rate: 1.0, kappa_shape: 1.0, kappa_rate: 1.0,
        }
    }
    fn raser() -> RaserModel {
        RaserModel {
            base_q: vec![0.0; 16], base_pi: vec![0.25; 4], m: 2, nu: 0.5, alpha: 1.0,
            sample_alpha: true, sigma: 0.3, w_nu: 1.0, w_alpha: 1.0,
            nu_shape: 1.0, nu_rate: 1.0, alpha_shape: 2.0, alpha_rate: 1.0,
        }
    }

    /// ⛔ The load-bearing direction: for every prefix whose resident has been MIGRATED, the
    /// declared names and the writer's names must be EQUAL as sets, BOTH WAYS.  A one-directional
    /// subset check would miss the defect that actually occurs here — the writer emitting a slot
    /// the declaration forgot, which is precisely how `--gtr`'s parameters went untraced until a
    /// later increment noticed (`run.rs`'s own comment records it).
    /// ⛔ The relation that is TRUE: for a resident whose slots are all SCALAR and whose trace prefix is
    /// not abbreviated, each declared slot renders to exactly one identically-named column.  Residents
    /// that violate either condition (GTR flattens arrays; TKF-DP renames the prefix) must declare their
    /// rendering explicitly when they are migrated — they are NOT exceptions to be excluded from the gate.
    #[test]
    fn each_declared_scalar_slot_renders_to_one_identically_named_trace_column() {
        let emitted = writer_slot_names();
        // ⛔ NON-VACUITY: a harvester that silently matched nothing would pass every set
        // comparison below with two empty sets — this file's own worst failure mode.
        assert!(
            emitted.len() >= 15,
            "harvested only {} slot names from run.rs — the extractor is broken, not the code",
            emitted.len()
        );

        for (prefix, declared) in [("codon.", gy94().slot_names()), ("raser.", raser().slot_names())] {
            let mut from_writer: Vec<String> =
                emitted.iter().filter(|n| n.starts_with(prefix)).cloned().collect();
            from_writer.sort();
            from_writer.dedup();
            let mut from_decl = declared.clone();
            from_decl.sort();

            assert!(
                !from_writer.is_empty(),
                "prefix '{prefix}' matched nothing in the writer — the gate would be vacuous"
            );
            assert_eq!(
                from_decl, from_writer,
                "prefix '{prefix}': the resident DECLARES slots {from_decl:?} but the scalar-trace writer \
                 emits columns {from_writer:?}.  For an all-scalar, unabbreviated resident these must be \
                 EQUAL.  If this fired because the resident's slots are arrays, or its trace prefix is an \
                 abbreviation or a rename, the fix is to DECLARE that rendering — not to drop the prefix \
                 from this gate."
            );
        }
    }

    /// Values line up with names positionally, and a scalar is a LENGTH-1 `RealArray` — the TS
    /// codec set has no scalar kind, and matching it is what keeps a cross-tier census possible.
    #[test]
    fn slot_values_are_positional_and_scalars_are_length_one_real_arrays() {
        for (names, slots) in [
            (gy94().slot_names(), gy94().sampled_slots()),
            (raser().slot_names(), raser().sampled_slots()),
        ] {
            assert_eq!(names.len(), slots.len());
            for (i, (n, v)) in slots.iter().enumerate() {
                assert_eq!(*n, names[i], "slot {i} name/value order disagree");
                assert_eq!(v.kind(), "RealArray", "scalar slot '{n}' must use the RealArray codec");
                match v {
                    SlotValue::RealArray(a) => assert_eq!(a.len(), 1, "scalar slot '{n}' must hold ONE element"),
                    _ => unreachable!(),
                }
            }
        }
        // The declared values are the residents' live fields, not constants.
        let g = gy94();
        assert_eq!(g.sampled_slots()[0].1, SlotValue::scalar(g.omega));
    }

    /// ★ The declared names are the TYPESCRIPT SLOT NAMES, pinned verbatim — not the Rust field names
    /// and not the trace columns.  ✔ Verified against the reference: `ts/substmodels/goldman-yang.ts`
    /// defines `OMEGA_SLOT = 'codon.omega'` / `KAPPA_SLOT = 'codon.kappa'`, and `ts/substmodels/raser.ts`
    /// `NU_SLOT = 'raser.nu'` / `GAMMA_ALPHA_SLOT = 'raser.gammaAlpha'`, all four `kind: 'RealArray'`,
    /// which is why a scalar is encoded here as a length-1 `RealArray` rather than a `Real` variant.
    /// ⚠ A tidier Rust-side name would silently break every cross-tier comparison that keys on these.
    #[test]
    fn the_declared_names_are_the_typescript_slot_names() {
        assert_eq!(gy94().slot_names(), vec!["codon.omega", "codon.kappa"]);
        assert_eq!(raser().slot_names(), vec!["raser.nu", "raser.gammaAlpha"]);
    }

    /// A duplicate slot name is a NAMED refusal, never a silent overwrite.
    #[test]
    #[should_panic(expected = "duplicate sampled-state slot name")]
    fn two_residents_claiming_one_slot_name_is_refused() {
        let mut acc: SlotList = Vec::new();
        let mut seen = FxHashMap::default();
        extend_slots(&mut acc, &mut seen, gy94().sampled_slots());
        extend_slots(&mut acc, &mut seen, gy94().sampled_slots());
    }
}
