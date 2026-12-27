//! ⛔ THE RESIDENT-SHAPE CENSUS — the pattern that keeps adaptation state out of sampler state.
//!
//! `doc/tex/main.tex` draws a line this code must mirror.  An **auxiliary** variable (a state path
//! φ, a forward/matched-reverse trajectory, `u_f ~ U(0,1)`) is drawn INSIDE one proposal, enters
//! the Hastings ratio, and is MARGINALIZED OUT — detailed balance holds on the augmented space.
//! An **adaptation** parameter (σ_κ, σ_s, σ_r, the block K/S) persists ACROSS iterations, enters no
//! Hastings ratio, and is in NO target: the chain is not π-reversible while it adapts, and the
//! correctness argument is *"diminishing adaptation"* (`main.tex:3923, 3936, 4030, 4047, 6478`).
//!
//! ⇒ they are different objects with different correctness arguments, so they live in different
//! structs.  Every resident is `sampled` / `adapt` / `prior` / `cfg`:
//!
//! | group | what the spec calls it |
//! |---|---|
//! | `sampled` | the chain's POSITION — what π is over, INCLUDING owned auxiliaries (ψ, ancestral seqs) |
//! | `adapt`   | kernel tuning, outside π, correct by diminishing adaptation |
//! | `prior`   | this term's own prior hyperparameters |
//! | `cfg`     | fixed configuration, including move WEIGHTS (a weight is in no density) |
//!
//! ⚠ WHY THIS IS A CHECK AND NOT A CONVENTION.  A convention is what the eleven residents already
//! had: each consumer re-derived "which of my fields are sampled" separately, and therefore
//! differently.  A census makes a NEW resident that inlines its fields a RED TEST rather than a
//! thing someone notices later — the [[hand-maintained-list-drift-class]] closed structurally.

/// A resident whose group shape is NOT the plain four.  ⛔ Every entry needs a REASON, and the
/// census refuses a placeholder one: an undocumented exception is how the pattern erodes.
const SHAPE_EXCEPTIONS: &[(&str, &str)] = &[
    ("SiteOmegaResident",
     "has NO `adapt` group: its two moves are both GIBBS (reassign, weight), and a Gibbs draw has \
      no step size to tune — there is nothing to adapt, so an empty group would assert otherwise."),
    ("SiteNuResident",
     "has NO `adapt` group, for the same reason as `SiteOmegaResident`: both of its moves are \
      Gibbs draws from the exact conditional, which carry no tunable proposal width."),
    ("SummedOutResident",
     "has NO `adapt` and NO `prior` group.  Its sampled state is the ancestral sequence assignment, \
      an OWNED AUXILIARY drawn by an exact Gibbs/independence sampler, so there is no step size; \
      and its density is supplied by the composed sequence model, so it holds no prior \
      hyperparameters of its own."),
    ("CatResident",
     "has NO `adapt` group because nothing in CAT adapts: measured, profile_kappa / rho_kappa / \
      slice_width are never assigned at runtime, so they are fixed proposal configuration.  An \
      EMPTY `adapt` struct would assert the opposite — that CAT has adaptation state and it \
      happens to be empty — so the group is absent rather than vacuous."),
    ("TkfDpResident",
     "carries `cmix: CMixtureResident` ALONGSIDE its four groups.  That is a NESTED RESIDENT, not \
      a fifth field class: it has its own sampled/adapt/prior/cfg, and flattening it into this \
      resident's groups would merge two terms' state spaces.  Residents compose; the four-way \
      split applies WITHIN each one."),
];


/// ⛔⛔ WHAT A CHECKPOINT CARRIES, and why the split is what makes it statable.
///
/// ✔ MEASURED 2026-12-17: `GtrResumeState` is EXACTLY `GtrSampled` ∪ `GtrAdapt` (10 fields, both
/// directions) and `CatResumeState` is EXACTLY `CatSampled` ∪ `CatAdapt` (4).  ⇒ the rule is
///
/// > a checkpoint carries `sampled` + `adapt`; `prior` and `cfg` come from the command line.
///
/// ★ And that rule is the §3 distinction applied, not a separate convention: restoring a step size
/// RESUMES THE KERNEL, which is legitimate (`adapt` is kernel tuning, outside π); restoring a prior
/// hyperparameter would let a checkpoint silently OVERRIDE the user's flags, which is the run-identity
/// fingerprint's job to REFUSE, not the snapshot's job to re-supply.
///
/// ⚠ Before the split this rule could not be written down: "which fields does the checkpoint carry"
/// was a hand-written 10-field list per resident, with nothing relating it to anything.
const CHECKPOINT_GROUPS: &[&str] = &["sampled", "adapt"];


/// ⛔⛔ **`captured_in_snapshot` is a hand-written BOOL, and nothing tied it to a real restore
/// path.**  That is the dangerous direction: a row claiming `true` with no mechanism behind it is a
/// SILENT RESET on resume — a resumed chain that continues from a state it did not have — whereas a
/// row claiming `false` with a mechanism available is only a needless narrowing, refused by name.
///
/// ★ This map is what lets the claim be CHECKED: it says which `EngineState` resident holds each
/// owner's latent state, so the bool can be compared against
/// `declare_checkpoint_residents!`.  An UNMAPPED owner is a hard failure rather than a skip —
/// defaulting either way would make the census quietly cover less than it claims.
///
/// ⚠ Two rows are not a kebab→snake rename and are the reason this is a table rather than a
/// transformation: `mixdom` lives in the field `mixdom_term`, and `branch-site-omega-moving` shares
/// `branch_site_omega` with its fixed-alignment sibling.
#[cfg(test)]
const OWNER_RESIDENT_FIELD: &[(&str, &str)] = &[
    ("site-nu", "site_nu"),
    ("branch-site-omega-moving", "branch_site_omega"),
    ("branch-site-omega", "branch_site_omega"),
    ("branch-omega", "branch_omega"),
    ("site-omega", "site_omega"),
    ("raser", "raser"),
    ("mutsel", "mutsel"),
    ("mutsel-sites", "mutsel_sites"),
    ("cat", "cat"),
    ("partition", "partition"),
    ("cmixture", "cmixture"),
    ("mixdom", "mixdom_term"),
    ("summed-out", "summed_out"),
    ("tkfdp", "tkfdp"),
    ("gy94", "gy94"),
];

/// ⛔ The owners whose resident IS in the checkpoint declaration and which STILL refuse resume.
///
/// ✔ MEASURED 2026-12-17: all five lack a `resume_*` field and a restore block, so the refusal is
/// CORRECT today — the mechanism exists but is not yet wired to them.  This list is the transitional
/// record, and the census fails it as STALE the day a row's bool flips, so the list EMPTIES itself
/// rather than being something somebody has to remember to prune.
#[cfg(test)]
const SNAPSHOT_REFUSED: &[(&str, &str)] = &[
    // \u{2605}\u{2605} REASON REPLACED 2026-12-27 \u{2014} BOTH halves of the old one are now FALSE, and a refusal
    //    asserting a false fact is worse than none.  The overlay HAS a restore block (the generic
    //    `restore_sampled_slots` \u{2014} this resident's `SampledSlots` impl \u{2014} plus a post-restore
    //    `cur_ll` re-score through `summed_out_target` in `run.rs`), and the construction-time draw
    //    IS skipped on a restore (`EngineState::new` takes a pre-decoded `resume_anc` and consumes
    //    NO rng when one is supplied, which is what the reference does: `runMCMC` skips a term's
    //    `sampleInitial` for a slot already in `resumeExtra`, and `withAncestralSeqs` declares
    //    `ancestral.sequences` in its `stateSchema`).  Those two fixes are what lifted the REPLICA
    //    carry bit the same day.
    ("summed-out", "\u{2714} MEASURED 2026-12-26: the REFERENCE cannot resume this owner either \u{2014} it ACCEPTS \
                    `--checkpoint`, exits 0 and WRITES a snapshot, then DIES on `--resume` with \
                    `unknown StateSlot kind: AncestralSeqs` (GitHub issue #69).  \u{21d2} lifting the native \
                    refusal would make this binary a SUPERSET with no cross-tier gate, and the native \
                    is already the better tier: it refuses BEFORE writing anything, where the \
                    reference leaves an unresumable file and a user who believes they have a \
                    resumable run.  \u{26a0} NOT a transport gap any more \u{2014} the overlay now round-trips \
                    through the generic slot channel and the construction draw is skipped on a \
                    restore (both landed 2026-12-27 and lifted the REPLICA carry bit)"),
];

/// ⛔ Residents NOT YET SPLIT.  This list is the remaining work, made COUNTABLE: an entry must say
/// why it is still flat, and the census fails as STALE once it is split — so the list cannot outlive
/// the work, and a new flat resident cannot quietly join it without a reason.
const NOT_YET_SPLIT: &[(&str, &str)] = &[
    ("Mode2State",
     "is not a resident that needs splitting — it is TWELVE TERMS FLATTENED INTO ONE STRUCT.  196 \
      fields decomposing cleanly by TREE PRIOR (seir 27, bdmm 25, bdsir 15, masco 13, phydyn 12, \
      epiinf 11, bdsky 11, growth 9, bd 7, fbd 4, yule 3), and `ts/timetree/tree-prior-registry.ts` \
      already has them as twelve separate `LogTargetTerm`s selected by `selectTreePrior`.  The right \
      treatment is ONE TERM PER TREE PRIOR, not a four-way field split of one struct, so it is \
      sized as its own increment rather than absorbed into this one."),
];

/// ⛔ `EngineState` fields that are NOT term residents — they hold no sampler state, so the
/// four-way split does not apply.  Each needs a reason: "it is not a resident" is the kind of claim
/// that is easy to assert and easy to get wrong, and getting it wrong hides a term's state.
const NOT_A_RESIDENT: &[(&str, &str)] = &[
    ("AdaptState",
     "is the MOVE-WEIGHT adaptation state, not a term: it holds the runner's per-move-class weight \
      tuning, which is kernel machinery for the whole chain rather than any one term's parameters.  \
      It is adaptation ALL THE WAY DOWN, so there is no sampler state to separate from it."),
    ("MixFragResident",
     "has no `prior` group, and that is DECLARED rather than silently omitted: MixFrag's one prior \
      hyperparameter is the symmetric Dirichlet concentration α₀ of the weight prior, which the \
      reference carries on the SAMPLING TERM's options (`weightConc`) rather than as a separate prior \
      object.  It therefore lives in `cfg.sample.weight_conc` — the same place the selection weights \
      and initial step sizes live — and inventing a one-field `prior` group to hold a copy would put \
      the same number in two places.  ★ The entry that stood here named `MixFragSampleCfg` and said \
      MixFrag's state was 'spread across FOUR `EngineState` fields', which was TRUE and was exactly \
      the defect: with no resident there was nothing for `declare_checkpoint_residents!` to name, so \
      `capture_sampled_slots()` carried NOTHING for MixFrag and a `--sample-mixfrag` resume silently \
      restarted the mixture.  That is closed; this entry records what remains."),
    ("IndelMoveCfg",
     "is the indel SAMPLER's configuration (slide widths, prior mean, enable flag).  The indel \
      parameters it governs — lambda, mu, r — are not here: they live directly on `EngineState`, so \
      this type holds no sampler state of its own and the split has nothing to separate."),
];

/// Field-name shapes that are adaptation markers.  ⛔ A field matching one of these inside a
/// `*Sampled` struct is the exact confusion this module exists to prevent — the counters would be
/// restored on resume as if they were the chain's position.
/// ⚠ Deliberately NOT a general list: `kappa` is SAMPLED state for MutSel (the ts/tv ratio) and
/// ADAPTATION for CAT (a proposal concentration), so the name alone cannot decide it.  These are
/// the unambiguous ones.
const ADAPT_MARKERS: &[&str] = &["_win", "_n_adapt", "_nadapt", "_last_tput", "_k_dir", "_kdir"];

/// Adaptation markers found inside a `*Sampled` struct in `src`.  ⛔ PURE over the text, so the
/// check can be exercised against synthetic source: a perturbation of the REAL residents breaks
/// compilation, and a source-scanning test that never runs cannot be shown to bite.
pub(crate) fn sampled_structs_with_adapt_markers(file: &str, src: &str) -> (usize, Vec<String>) {
    let mut bad = Vec::new();
    let mut checked = 0usize;
    let mut rest = src;
    while let Some(i) = rest.find("Sampled {\n") {
        let ty = rest[..i].rsplit("pub struct ").next().unwrap_or("").trim();
        let body_start = i + "Sampled {\n".len();
        let body_end = rest[body_start..].find("\n}").map(|j| j + body_start).unwrap_or(rest.len());
        if !ty.is_empty() && !ty.contains('\n') && !ty.contains(' ') {
            checked += 1;
            for line in rest[body_start..body_end].lines() {
                let t = line.trim_start();
                if t.starts_with("//") { continue; }
                if let Some(f) = t.strip_prefix("pub ").or_else(|| t.strip_prefix("pub(crate) ")).and_then(|r| r.split(':').next()) {
                    let f = f.trim();
                    if ADAPT_MARKERS.iter().any(|m| f.contains(m)) {
                        bad.push(format!("{file}: `{ty}Sampled.{f}` is adaptation-shaped"));
                    }
                }
            }
        }
        rest = &rest[body_end.min(rest.len())..];
    }
    (checked, bad)
}

/// Shape violations for one resident's struct BODY.  ⛔ PURE, for the same reason.
pub(crate) fn resident_shape_violations(ty: &str, file: &str, body: &str, excepted: bool) -> Vec<String> {
    let mut out = Vec::new();
    // ⚠ BOTH visibilities — `TraitModel`'s groups are `pub(crate)`, and matching only `pub `
    // reported a correctly-split resident as having NO `sampled` group.  THIRD instance of this
    // blind spot in one file; the other two were `sources()` and `struct_body`.
    let groups: Vec<&str> = ["sampled", "adapt", "prior", "cfg"]
        .iter()
        .copied()
        .filter(|g| body.contains(&format!("pub {g}: ")) || body.contains(&format!("pub(crate) {g}: ")))
        .collect();
    if !groups.contains(&"sampled") {
        out.push(format!("{ty} ({file}) has no `sampled` group"));
        return out;
    }
    if groups.len() < 4 && !excepted {
        out.push(format!("{ty} ({file}) declares only {groups:?} — a missing group must be a \
                          DECLARED exception with a reason, not a silent omission"));
    }
    for line in body.lines() {
        let t = line.trim_start();
        if t.starts_with("//") { continue; }
        if let Some(f) = t.strip_prefix("pub ").or_else(|| t.strip_prefix("pub(crate) ")).and_then(|r| r.split(':').next()) {
            let f = f.trim();
            if !["sampled", "adapt", "prior", "cfg"].contains(&f) && !excepted {
                out.push(format!("{ty} ({file}) carries a bare field `{f}` beside its groups — \
                                  either it belongs in one of them, or it is a nested resident \
                                  and needs a SHAPE_EXCEPTIONS entry saying so"));
            }
        }
    }
    out
}

/// Does a resume state carry EXACTLY `sampled` ∪ `adapt`?  Returns the two one-sided differences:
/// `(carries_but_should_not, omits_but_should_carry)`.
///
/// ⛔ PURE over the two field lists, for the reason the scanners above are: perturbing a REAL
/// `*ResumeState` struct breaks compilation (its `apply_to`/`from` impls name the fields), so no
/// test runs and a build error reads as a passing census — measured, twice.
pub(crate) fn resume_state_delta(carried: &[String], sampled_plus_adapt: &[String]) -> (Vec<String>, Vec<String>) {
    let mut extra: Vec<String> = carried
        .iter().filter(|f| !sampled_plus_adapt.contains(f)).cloned().collect();
    let mut missing: Vec<String> = sampled_plus_adapt
        .iter().filter(|f| !carried.contains(f)).cloned().collect();
    extra.sort();
    missing.sort();
    (extra, missing)
}

#[cfg(test)]
mod resident_shape_census {
    use std::collections::BTreeSet;
    use super::*;

    /// Every `.rs` under `engine/` that can define a resident.
    /// Every engine source, WALKED from the filesystem rather than listed.
    ///
    /// ⛔⛔ IT WAS A HAND-WRITTEN LIST OF SIX, AND IT HAD ALREADY DRIFTED ONCE.  The note it replaces
    /// says so: `summed_out.rs` and `trait_ctmc.rs` were MISSING, so the shape census was blind to
    /// `SummedOutResident` and `TraitModel` — two residents a previous increment had just split, in
    /// those very files.  That was repaired by adding two entries, which works until the next file.
    ///
    /// ⚠ **The list is COMPLETE TODAY** — ✔ MEASURED: every production resident and every production
    /// `SampledSlots` impl lives in one of the six.  So this walk fixes NOTHING now; it removes the
    /// next instance of a class that has already produced one measured blind spot here, and that is
    /// the honest claim for it.  ✔ **6 of 44** engine files were being read.
    ///
    /// ★ The pattern is `slots.rs::engine_sources`, which has walked since it was written — including
    /// its production-only truncation, because a scraper that reads `#[cfg(test)]` fixtures finds the
    /// synthetic impls those fixtures exist to be wrong about.
    fn sources() -> &'static [(String, String)] {
        crate::engine::source_census::census::engine_sources()
    }

    /// ⛔ THE CONVERSION IS PROVEN NON-NARROWING, which is the only way to replace a hand list safely.
    /// Every file the old six-entry list named must still be reached by the walk; a walk that silently
    /// covered LESS would make every census in this module quietly weaker while staying green.
    ///
    /// ⚠ RESTORED after an over-wide edit deleted it while routing `sources()` onto the shared walk
    /// ([`crate::engine::source_census`]) — caught by the cargo total reading 943 against the 944 that
    /// +3 new tests implied, not by a red suite.  ★ It is NOT subsumed by the shared module's own
    /// superset test: that one pins the lists `tree.rs`, `target.rs` and `state.rs` named, and this
    /// one pins the SIX files this module's own list named.
    #[test]
    fn the_walk_is_a_superset_of_the_hand_written_list_it_replaced() {
        let found: std::collections::BTreeSet<&str> = sources().iter().map(|(f, _)| f.as_str()).collect();
        for f in [
            "submodels/config.rs", "submodels/tkfdp.rs", "mixdom.rs",
            "timetree/state.rs", "summed_out.rs", "trait_ctmc.rs",
        ] {
            assert!(found.contains(f), "the walk lost `{f}`, which the hand-written list named");
        }
        // and it must reach MORE than the six, or the walk is the list with extra steps
        assert!(found.len() > 6, "the walk found {} file(s) — no better than the list", found.len());
        // the production-only truncation must be in force: this file's own synthetic fixtures declare
        // `SampledSlots for Quiet`, and a scan that sees them is reading test source
        let me = sources().iter().find(|(f, _)| f == "residents.rs").map(|(_, s)| s);
        assert!(me.is_some(), "the walk must still reach residents.rs — it is production, not a test-only module");
        if let Some(src) = me {
            assert!(!src.contains("SampledSlots for Quiet"), "the walk is reading #[cfg(test)] source");
        }
    }

    /// ⛔⛔ THE POPULATION IS `EngineState`'s OWN RESIDENT FIELDS, not the set of types that happen
    /// to have a `SampledSlots` impl.  ✔ MEASURED why: deriving it from the impls made the census
    /// BLIND to exactly the types that need it most — a resident with no impl is invisible, so the
    /// nine undeclared ones (`SiteOmegaResident`, `SiteNuResident`, `BranchSiteOmegaResident`,
    /// `MutSelSitesResident`, `SummedOutResident`, `TraitModel`, …) were outside the check while
    /// the eleven already-declared ones were inside it.  A census whose population is "the things
    /// that already declare themselves" cannot see an omission; that is the defect, not the state.
    fn residents() -> Vec<String> {
        let src = include_str!("state.rs");
        let mut v: Vec<String> = Vec::new();
        for line in src.lines() {
            let t = line.trim();
            if t.starts_with("//") { continue; }
            if let Some(i) = t.find(": Option<") {
                if t.starts_with("pub(crate) ") || t.starts_with("pub ") {
                    // ⚠ take the LAST path segment: a PATH-QUALIFIED resident
                    // (`Option<crate::models::mixfrag::MixFragMixture>`) would otherwise scan as
                    // "crate" and be silently dropped — measured, that hid MixFragMixture.
                    let raw: String = t[i + ": Option<".len()..]
                        .chars().take_while(|c| c.is_alphanumeric() || *c == ':' || *c == '_').collect();
                    let ty: String = raw.rsplit("::").next().unwrap_or("").to_string();
                    if ty.chars().next().is_some_and(|c| c.is_uppercase()) { v.push(ty); }
                }
            }
        }
        v.sort();
        v.dedup();
        v
    }

    /// ★ The ONE scraper for `EngineState`'s resident fields — `(field name, last path segment of
    /// the type)` for every `Option<T>` field.  Both censuses read it, so "what counts as a
    /// resident" is answered in one place rather than once per census.
    ///
    /// ⚠ Takes the LAST path segment: a path-qualified resident
    /// (`Option<crate::models::mixfrag::MixFragMixture>`) would otherwise scan as "crate" and be
    /// silently dropped — measured, that hid `MixFragMixture`.
    fn engine_state_resident_fields() -> Vec<(String, String)> {
        let state_src = include_str!("state.rs");
        let mut out = Vec::new();
        for line in state_src.lines() {
            let t = line.trim();
            if t.starts_with("//") { continue; }
            let Some(colon) = t.find(": Option<") else { continue };
            if !(t.starts_with("pub(crate) ") || t.starts_with("pub ")) { continue; }
            let field = t[..colon].rsplit(' ').next().unwrap_or("").to_string();
            let raw: String = t[colon + ": Option<".len()..]
                .chars().take_while(|c| c.is_alphanumeric() || *c == ':' || *c == '_').collect();
            let ty = raw.rsplit("::").next().unwrap_or("").to_string();
            if field.is_empty() || ty.is_empty() { continue; }
            out.push((field, ty));
        }
        out
    }

    /// ⚠ BOTH visibilities.  This matched only `pub struct` until 2026-12-17, so every census
    /// test that reads a struct body was silently blind to a `pub(crate)` resident — which
    /// `TraitModel` is.  Found by the checkpoint census's population FLOOR, not by reading: an
    /// omitted resident simply does not appear, so nothing fails without a count to fail against.
    fn struct_body<'a>(src: &'a str, ty: &str) -> Option<&'a str> {
        for vis in ["pub", "pub(crate)"] {
            let needle = format!("\n{vis} struct {ty} {{\n");
            if let Some(k) = src.find(&needle) {
                let i = k + needle.len();
                let j = src[i..].find("\n}\n")? + i;
                return Some(&src[i..j]);
            }
        }
        None
    }

    fn find_body(ty: &str) -> Option<(&'static str, &'static str)> {
        for (name, src) in sources() {
            if let Some(b) = struct_body(src, ty) {
                return Some((name.as_str(), b));
            }
        }
        None
    }

    /// ⛔ THE LOAD-BEARING ONE: a resident declares its state as GROUPS, so adaptation state cannot
    /// sit beside sampler state in one flat struct.
    #[test]
    fn every_resident_separates_sampler_state_from_adaptation_state() {
        let pop = residents();
        assert!(pop.len() >= 10, "derived only {} resident(s) — the scraper is broken, not the code", pop.len());
        // NON-VACUITY: the loop must actually inspect residents, not skip them all as declared.
        let inspected = pop.iter()
            .filter(|t| !NOT_YET_SPLIT.iter().any(|(n, _)| &n == t))
            .filter(|t| !NOT_A_RESIDENT.iter().any(|(n, _)| &n == t))
            .count();
        assert!(inspected >= 9, "only {inspected} resident(s) inspected — NOT_YET_SPLIT has swallowed the population");
        let mut offenders: Vec<String> = Vec::new();
        for ty in &pop {
            if NOT_YET_SPLIT.iter().any(|(t, _)| t == ty) || NOT_A_RESIDENT.iter().any(|(t, _)| t == ty) {
                continue; // declared above, with its reason; staleness is checked separately
            }
            let Some((file, body)) = find_body(ty) else { continue };
            let excepted = SHAPE_EXCEPTIONS.iter().any(|(t, _)| t == ty);
            offenders.extend(resident_shape_violations(ty, file, body, excepted));
        }
        assert!(offenders.is_empty(), "resident-shape violations:\n  {}", offenders.join("\n  "));
    }

    /// ⛔ An adaptation counter inside `*Sampled` would be restored on resume as the chain's
    /// POSITION.  That is not a tidiness point: `adapt` is outside π (diminishing adaptation),
    /// `sampled` IS π's coordinate, so the two are not interchangeable at the maths level.
    #[test]
    fn no_adaptation_marker_appears_inside_a_sampled_struct() {
        let mut bad: Vec<String> = Vec::new();
        let mut checked = 0usize;
        for (file, src) in sources() {
            let (n, mut v) = sampled_structs_with_adapt_markers(file, src);
            checked += n;
            bad.append(&mut v);
        }
        assert!(checked >= 10, "inspected only {checked} *Sampled struct(s) — the scraper is broken");
        assert!(bad.is_empty(), "adaptation state inside sampler state:\n  {}", bad.join("\n  "));
    }

    /// ⛔ A declared exception must carry a real reason.  The cheaper the escape hatch, the more it
    /// is used — this is the repo's standing bar for a declaration list.

    /// ⛔ THE INSTRUMENT IS TESTED, NOT TRUSTED.  A perturbation of the REAL residents breaks
    /// compilation, so a source-scanning census cannot be shown to bite that way — the test never
    /// runs and a green suite looks like a passing gate.  These drive the same scanners over
    /// SYNTHETIC source, where a violation compiles because it is a string.
    #[test]
    fn the_scanners_detect_the_violations_they_exist_for() {
        // (1) an adaptation counter smuggled into sampler state
        let dirty = "pub struct FooSampled {\n    pub freq_win: (u32, u32),\n    pub exch: Vec<f64>,\n}\n";
        let (n, bad) = sampled_structs_with_adapt_markers("synthetic.rs", dirty);
        assert_eq!(n, 1, "scanner did not find the synthetic *Sampled struct");
        assert_eq!(bad.len(), 1, "an adaptation-shaped field inside *Sampled was NOT flagged");
        assert!(bad[0].contains("freq_win"), "flagged the wrong field: {}", bad[0]);

        // ...and the same struct without it is clean (so the check is not flagging everything)
        let clean = "pub struct FooSampled {\n    pub exch: Vec<f64>,\n    pub freq: Vec<f64>,\n}\n";
        let (n2, ok) = sampled_structs_with_adapt_markers("synthetic.rs", clean);
        assert_eq!((n2, ok.len()), (1, 0), "clean sampler state was flagged: {ok:?}");

        // (2) a resident that kept a bare field beside its groups (the flat shape creeping back)
        let flat = "    pub sampled: FooSampled,\n    pub stray_counter: u32,\n    pub adapt: FooAdapt,\n    pub prior: FooPrior,\n    pub cfg: FooCfg,\n";
        let v = resident_shape_violations("Foo", "synthetic.rs", flat, false);
        assert_eq!(v.len(), 1, "a bare field beside the groups was NOT flagged: {v:?}");
        assert!(v[0].contains("stray_counter"), "flagged the wrong field: {}", v[0]);

        // (3) a resident with no `sampled` group at all
        let unsplit = "    pub exch: Vec<f64>,\n    pub freq_win: (u32, u32),\n";
        let v2 = resident_shape_violations("Bar", "synthetic.rs", unsplit, false);
        assert!(v2.iter().any(|m| m.contains("no `sampled` group")), "an UNSPLIT resident was not flagged: {v2:?}");

        // (4) a missing group with no declared exception
        let partial = "    pub sampled: FooSampled,\n    pub cfg: FooCfg,\n";
        assert!(
            resident_shape_violations("Baz", "synthetic.rs", partial, false).iter().any(|m| m.contains("declares only")),
            "a silently missing group was not flagged"
        );
        // ...and IS allowed once declared — the exception is an escape hatch that must be used
        assert!(
            resident_shape_violations("Baz", "synthetic.rs", partial, true).is_empty(),
            "a DECLARED exception should pass; otherwise the list is decoration"
        );
    }

    /// ⛔ The marker list must not be so narrow it catches nothing, nor so broad it catches
    /// sampler state.  ⚠ `kappa` is SAMPLED for MutSel (ts/tv) and ADAPTATION for CAT (a proposal
    /// concentration), so the name alone cannot decide it and must NOT be a marker.
    #[test]
    fn the_adapt_marker_list_is_neither_vacuous_nor_over_broad() {
        assert!(!ADAPT_MARKERS.is_empty(), "no markers — the check is vacuous");
        for sampled_name in ["exch", "freq", "omega", "kappa", "nu", "alpha", "fitness", "q", "weights"] {
            assert!(
                !ADAPT_MARKERS.iter().any(|m| sampled_name.contains(m)),
                "`{sampled_name}` is real sampler state somewhere in this engine, but matches a marker"
            );
        }
        for adapt_name in ["freq_win", "exch_win", "profile_n_adapt", "freq_last_tput", "freq_k_dir", "freq_kdir"] {
            assert!(
                ADAPT_MARKERS.iter().any(|m| adapt_name.contains(m)),
                "`{adapt_name}` is adaptation state but no marker matches it"
            );
        }
    }



    /// Field names of `pub struct <ty>`, in any of the resident sources.
    fn struct_fields(ty: &str) -> Option<Vec<String>> {
        for (_, src) in sources() {
            if let Some(b) = struct_body(src, ty) {
                return Some(
                    b.lines()
                        .map(|l| l.trim_start())
                        .filter(|l| !l.starts_with("//"))
                        .filter_map(|l| l.strip_prefix("pub ").or_else(|| l.strip_prefix("pub(crate) ")))
                        .filter_map(|r| r.split(':').next())
                        .map(|f| f.trim().to_string())
                        .filter(|f| !f.is_empty())
                        .collect(),
                );
            }
        }
        None
    }

    /// ⛔⛔ THE CHECKPOINT RULE, CHECKED: a `*ResumeState` carries EXACTLY its resident's
    /// `sampled` ∪ `adapt` — no more (a prior/config field would let a checkpoint override the
    /// user's flags) and no less (a missing one silently RESETS that state on resume, which is the
    /// defect class the five `captured_in_snapshot: false` refusals exist to avoid).
    ///
    /// ⚠ Compared BOTH WAYS and over NAMES, so a renamed field fails rather than being absorbed.
    #[test]
    fn a_resume_state_carries_exactly_its_resident_sampled_plus_adapt() {
        // (resume-state type, the resident's group prefix)
        const PAIRS: &[(&str, &str)] = &[("GtrResumeState", "Gtr"), ("CatResumeState", "Cat")];
        assert_eq!(CHECKPOINT_GROUPS, &["sampled", "adapt"], "the rule this test checks has moved");
        let mut checked = 0usize;
        for (rs, base) in PAIRS {
            let Some(got) = struct_fields(rs) else { panic!("resume state {rs} not found — renamed?") };
            let mut want: Vec<String> = Vec::new();
            for g in CHECKPOINT_GROUPS {
                let suffix = if *g == "sampled" { "Sampled" } else { "Adapt" };
                if let Some(f) = struct_fields(&format!("{base}{suffix}")) {
                    want.extend(f);
                }
            }
            assert!(!want.is_empty(), "{base}Sampled/{base}Adapt not found — the scraper is broken");
            let mut a = got.clone();
            let mut b = want.clone();
            a.sort();
            b.sort();
            assert_eq!(
                a, b,
                "{rs} does not carry exactly {base}'s sampled+adapt.\n                   a field it carries that is NOT sampled/adapt would let a checkpoint override a CLI flag;\n                   a sampled/adapt field it omits silently RESETS that state on resume."
            );
            checked += 1;
        }
        assert!(checked >= 2, "only {checked} resume state(s) checked");
    }


    /// ⛔ THE INSTRUMENT, TESTED: the two defects this rule exists for, on SYNTHETIC field lists
    /// (where a violation compiles because it is data).
    #[test]
    fn the_resume_state_rule_detects_both_defects() {
        let want: Vec<String> = ["exch", "freq", "freq_k", "exch_win"].iter().map(|s| s.to_string()).collect();

        // clean
        let (e, m) = resume_state_delta(&want, &want);
        assert!(e.is_empty() && m.is_empty(), "a correct resume state was flagged: {e:?} {m:?}");

        // (a) a PRIOR field smuggled in — a checkpoint that could override a CLI flag
        let mut dirty = want.clone();
        dirty.push("a_pi".to_string());
        let (e, m) = resume_state_delta(&dirty, &want);
        assert_eq!(e, vec!["a_pi".to_string()], "a non-sampled/adapt field was NOT flagged");
        assert!(m.is_empty());

        // (b) an ADAPT field dropped — tuning silently RESETS on resume
        let short: Vec<String> = want.iter().filter(|f| *f != "exch_win").cloned().collect();
        let (e, m) = resume_state_delta(&short, &want);
        assert!(e.is_empty());
        assert_eq!(m, vec!["exch_win".to_string()], "an omitted adapt field was NOT flagged");

        // (c) a RENAME is both at once — it must not be absorbed as a wash
        let renamed: Vec<String> = want.iter().map(|f| if f == "freq_k" { "freqK".to_string() } else { f.clone() }).collect();
        let (e, m) = resume_state_delta(&renamed, &want);
        assert_eq!((e.len(), m.len()), (1, 1), "a renamed field must fail on BOTH sides");
    }



    /// ⛔⛔ A ROW MUST NOT CLAIM SNAPSHOT CAPABILITY THE MECHANISM CANNOT BACK.  Every owner
    /// declaring `captured_in_snapshot: true` must have its resident in
    /// `declare_checkpoint_residents!` — otherwise the CLI accepts `--resume` for it and the state
    /// silently RESETS, which is strictly worse than the refusal the bool exists to raise.
    #[test]
    fn an_owner_claiming_snapshot_capability_has_a_resident_that_can_carry_it() {
        let field_of: std::collections::BTreeMap<&str, &str> =
            OWNER_RESIDENT_FIELD.iter().copied().collect();
        let declared: BTreeSet<&str> =
            crate::engine::state::CHECKPOINT_RESIDENT_FIELDS.iter().copied().collect();
        let mut checked = 0usize;
        for c in crate::engine::move_classes::OWNER_CAPS.iter() {
            let Some(field) = field_of.get(c.tag) else {
                panic!(
                    "owner '{}' has no OWNER_RESIDENT_FIELD entry — the census cannot say whether its                      `captured_in_snapshot: {}` is backed by anything.  Add the row; do not default it.",
                    c.tag, c.captured_in_snapshot
                )
            };
            if c.captured_in_snapshot {
                assert!(
                    declared.contains(field),
                    "owner '{}' declares `captured_in_snapshot: true` but its resident `{field}` is NOT                      in `declare_checkpoint_residents!` — a resume would accept the run and silently                      RESET that state",
                    c.tag
                );
                checked += 1;
            }
        }
        assert!(checked >= 9, "only {checked} owner(s) claim snapshot capability — scraper broken");
    }

    /// ⛔ And the OTHER direction, which is a narrowing rather than a wrong answer: an owner whose
    /// resident the checkpoint declaration covers, yet which still refuses resume, must say WHY —
    /// and the declaration must go STALE the day the refusal is lifted.
    #[test]
    fn every_snapshot_refusal_is_declared_and_the_list_empties_itself() {
        let field_of: std::collections::BTreeMap<&str, &str> =
            OWNER_RESIDENT_FIELD.iter().copied().collect();
        let declared: BTreeSet<&str> =
            crate::engine::state::CHECKPOINT_RESIDENT_FIELDS.iter().copied().collect();
        let refused: std::collections::BTreeMap<&str, &str> = SNAPSHOT_REFUSED.iter().copied().collect();

        for (tag, why) in SNAPSHOT_REFUSED {
            let c = crate::engine::move_classes::OWNER_CAPS
                .iter()
                .find(|c| c.tag == *tag)
                .unwrap_or_else(|| panic!("SNAPSHOT_REFUSED names '{tag}', which is not an owner (STALE)"));
            assert!(
                !c.captured_in_snapshot,
                "SNAPSHOT_REFUSED still names '{tag}', but it now declares                  `captured_in_snapshot: true` — the refusal was lifted, so DELETE the row"
            );
            assert!(
                why.len() > 80,
                "the declaration for '{tag}' is a placeholder, not a reason: {why:?}"
            );
        }

        let mut undeclared = Vec::new();
        for c in crate::engine::move_classes::OWNER_CAPS.iter() {
            if c.captured_in_snapshot { continue; }
            let Some(field) = field_of.get(c.tag) else { continue };
            if declared.contains(field) && !refused.contains_key(c.tag) {
                undeclared.push(c.tag);
            }
        }
        assert!(
            undeclared.is_empty(),
            "owner(s) {undeclared:?} refuse resume although `declare_checkpoint_residents!` covers their              resident — that is a NARROWING, and it must be declared in SNAPSHOT_REFUSED with the              reason it is not yet routed"
        );
    }

    /// ⛔⛔ THE FORGOTTEN-CHECKPOINT CLASS, closed — the sibling of the trace census above,
    /// over a DIFFERENT population, which is the whole reason it is a separate check.
    ///
    /// ✔ MEASURED: of `EngineState`'s resident fields, **16 carry a `sampled` group and only 10 of
    /// those contribute trace entries**.  Six have sampler state and emit NO trace column
    /// (`site_omega`, `branch_site_omega`, `mutsel_sites`, `site_nu`, `trait_model`, `summed_out`),
    /// and `mode2` traces while having no `sampled` group at all.  ⇒ a single declaration could not
    /// serve both, and a resident missing HERE silently RESETS on resume while every trace-census
    /// test stays green.
    #[test]
    fn every_resident_with_sampler_state_is_in_the_checkpoint_declaration() {
        let declared: BTreeSet<&str> = crate::engine::state::CHECKPOINT_RESIDENT_FIELDS
            .iter().copied().collect();
        let mut have_sampled: BTreeSet<String> = BTreeSet::new();
        for (field, ty) in engine_state_resident_fields() {
            let Some(body) = sources().iter().find_map(|(_, src)| struct_body(src, &ty)) else { continue };
            if body.lines().any(|l| {
                let t = l.trim_start();
                t.starts_with("pub sampled:") || t.starts_with("pub(crate) sampled:")
            }) {
                have_sampled.insert(field);
            }
        }
        assert!(
            have_sampled.len() >= 16,
            "only {} resident(s) found with a `sampled` group — the scraper is broken, not the code",
            have_sampled.len()
        );
        let missing: Vec<&String> = have_sampled.iter().filter(|f| !declared.contains(f.as_str())).collect();
        assert!(
            missing.is_empty(),
            "resident(s) {missing:?} carry a `sampled` group but are NOT in `declare_checkpoint_residents!` —              their sampler state (and any adaptation) would silently RESET on resume"
        );
        let stale: Vec<&&str> = declared.iter().filter(|d| !have_sampled.contains(**d)).collect();
        assert!(
            stale.is_empty(),
            "`declare_checkpoint_residents!` names {stale:?}, which no longer carry a `sampled` group"
        );
    }

    /// ⛔⛔ EVERY CHECKPOINT RESIDENT MUST BE ABLE TO SAY WHAT STATE IT HOLDS.
    ///
    /// This is the census that says the GENERIC channel cannot be narrower than the hand-written one
    /// it is meant to replace.  `declare_checkpoint_residents!` is the list of residents whose state
    /// a resume must restore; `SampledSlots` is how a resident ENUMERATES that state.  A resident in
    /// the first list without an impl is one the generic path would carry NOTHING for — and because
    /// the restore would then simply not fire, the resume would succeed and the state would silently
    /// RESET, which is the defect class the whole checkpoint declaration exists to avoid.
    ///
    /// ✔ IT WOULD HAVE FAILED NAMING SIX RESIDENTS before I7a and ONE (`summed_out`) before this
    /// increment, so it is a real measurement rather than a formality written after the fact.
    ///
    /// ⚠ **It checks ENUMERABILITY, not restorability, and the difference is the next increment.**
    /// An impl says what the state IS; nothing here says it can be put back.  That property needs
    /// `restore_slots` and a round-trip assertion over every implementor — named here so a green run
    /// of this test is not read as "the channel works".
    #[test]
    fn every_checkpoint_resident_can_declare_its_state() {
        let declared: BTreeSet<&str> =
            crate::engine::state::CHECKPOINT_RESIDENT_FIELDS.iter().copied().collect();
        let mut checked = 0usize;
        let mut missing: Vec<String> = Vec::new();
        for (field, ty) in engine_state_resident_fields() {
            if !declared.contains(field.as_str()) {
                continue;
            }
            checked += 1;
            if !impls_sampled_slots(&ty) {
                missing.push(format!("{field} ({ty})"));
            }
        }
        assert_eq!(
            checked,
            declared.len(),
            "the scraper resolved {checked} of {} checkpoint resident field(s) to a type — it is             broken, not the code (a field it cannot resolve is a resident this census silently skips)",
            declared.len()
        );
        assert!(
            missing.is_empty(),
            "checkpoint resident(s) {missing:?} do not implement `SampledSlots`.  The generic state             channel would carry NOTHING for them, the restore would not fire, and the resume would             succeed with that state RESET — exactly what `declare_checkpoint_residents!` exists to             prevent.  Add the impl; do not remove them from the checkpoint list."
        );
    }

    /// ⛔ The two declarations describe DIFFERENT populations, and that is CHECKED rather than
    /// trusted — if they ever coincided, one of them is redundant and the reader should be told,
    /// and if the checkpoint list ever became a SUBSET of the trace list a resident with state but
    /// no trace column would have been dropped.
    #[test]
    fn the_checkpoint_population_is_not_the_trace_population() {
        let ck: BTreeSet<&str> = crate::engine::state::CHECKPOINT_RESIDENT_FIELDS.iter().copied().collect();
        let tr: BTreeSet<&str> = crate::engine::state::TRACE_RESIDENT_FIELDS.iter().copied().collect();
        let state_only: Vec<&&str> = ck.difference(&tr).collect();
        let trace_only: Vec<&&str> = tr.difference(&ck).collect();
        assert!(
            !state_only.is_empty(),
            "every checkpoint resident also traces — then one declaration would do; re-read the              measurement in `declare_checkpoint_residents!` before collapsing them"
        );
        assert!(
            !trace_only.is_empty(),
            "every trace resident also checkpoints — `mode2` traces with no `sampled` group, so this              should not hold; if it now does, say so rather than leaving the comment stale"
        );
    }

    /// ⛔⛔ THE FORGOTTEN-RESIDENT CLASS, closed.  A resident that declares trace columns must be in
    /// `declare_trace_residents!` — otherwise it is simply never traced, and ✔ MEASURED, that
    /// failure is INVISIBLE to every other test: deleting an entry from the writer's old
    /// hand-written array left all seven slot-census tests green.
    ///
    /// ⚠ Compared BOTH WAYS.  A missing entry is the silent one; a STALE entry (a field that no
    /// longer exists) is the one that makes the list start lying about its own coverage.
    #[test]
    fn every_trace_contributing_resident_is_in_the_one_declaration() {
        let state_src = include_str!("state.rs");

        // The declared list, read out of the macro invocation itself.
        let i = state_src.find("declare_trace_residents!(").expect("the declaration is gone");
        let j = state_src[i..].find(");").expect("unterminated declaration") + i;
        let declared: Vec<String> = state_src[i + "declare_trace_residents!(".len()..j]
            .split(',')
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .collect();
        assert!(declared.len() >= 10, "declared only {} resident(s) — the scraper is broken", declared.len());

        // The POPULATION: every `EngineState` field that actually CONTRIBUTES a trace column.
        // ⛔ NOT "implements `SampledSlots`" — see `contributes_trace_entries` for the measurement
        // that separated the two, and for why conflating them produced a doubly-false message.
        let traceable: Vec<String> = engine_state_resident_fields()
            .into_iter()
            .filter(|(_, ty)| impls_sampled_slots(ty) && contributes_trace_entries(ty))
            .map(|(f, _)| f)
            .collect();
        assert!(traceable.len() >= 10, "found only {} traceable field(s) — the scraper is broken", traceable.len());

        let missing: Vec<&String> = traceable.iter().filter(|f| !declared.contains(f)).collect();
        assert!(
            missing.is_empty(),
            "resident(s) {missing:?} contribute trace entries but are NOT in \
             `declare_trace_residents!` — they would be silently untraced"
        );
        let stale: Vec<&String> = declared.iter().filter(|f| !traceable.contains(f)).collect();
        assert!(stale.is_empty(), "`declare_trace_residents!` names {stale:?}, which no longer contribute trace entries (STALE)");
    }

    /// Does `ty` have a `SampledSlots` impl anywhere in the engine?
    fn impls_sampled_slots(ty: &str) -> bool {
        let needle = format!("SampledSlots for {ty} ");
        let needle2 = format!("SampledSlots for {ty}\n");
        // ★ The `mixdom.rs` special case is GONE for the same reason as in `trace_entries_body`: it
        // existed only because the hand-written list omitted that file.  A walk needs no exceptions,
        // which is most of the point — every exception was a place the list had to be remembered.
        sources().iter().any(|(_, src)| src.contains(&needle) || src.contains(&needle2))
    }

    /// ⛔⛔ Does `ty` actually CONTRIBUTE a trace column?  This is NOT `impls_sampled_slots`, and the
    /// difference is the whole point.  ✔ MEASURED 2026-12-18: the trace census derived its population
    /// as *"every field whose type implements `SampledSlots`, i.e. every field that HAS trace entries
    /// to contribute"* — and that `i.e.` was FALSE.  The two coincided only because every implementor
    /// so far happened to do both; the resident split had already measured that **16 residents carry a
    /// `sampled` group and only 10 contribute trace entries**, which is why `declare_trace_residents!`
    /// has a sibling `declare_checkpoint_residents!` at all.  ⇒ the moment a `SampledSlots` impl is
    /// added to one of the six non-tracing residents — which the abstraction-parity plan calls for in
    /// six places — the old predicate reported it as *"contributes trace entries but is NOT in
    /// `declare_trace_residents!` … it would be silently untraced"*, a message false in BOTH halves.
    ///
    /// The predicate is therefore the EMPTY-BODY test on the impl's own `trace_entries`, and it is
    /// deliberately STRICT: anything other than the recognised empty form counts as tracing, so an
    /// unparseable body errs toward demanding a declaration rather than silently exempting a resident.
    fn contributes_trace_entries(ty: &str) -> bool {
        let body = match trace_entries_body(ty) {
            Some(b) => b,
            // No impl at all ⇒ nothing to trace.  (Unreachable from the one caller, which filters on
            // `impls_sampled_slots` first; kept total so the fn can be used on its own.)
            None => return false,
        };
        let t = body.trim();
        !(t == "Vec::new()" || t == "vec![]")
    }

    /// The text of `ty`'s `fn trace_entries` body, or `None` if it has no `SampledSlots` impl.
    /// ⚠ Brace-counted rather than regex'd: a body containing `}` inside a string or a nested block
    /// is ordinary here (`format!("cat.p{c}_{a}")` is in one), and a first-`}` scan would truncate it
    /// mid-expression and then read as "not the empty form", which happens to be the SAFE direction
    /// but for the wrong reason.
    fn trace_entries_body(ty: &str) -> Option<String> {
        // ★ The `mixdom.rs` special case that used to be chained here is GONE: it existed only
        // because the hand-written list omitted that file, and the walk reaches it like any other.
        sources().iter().find_map(|(_, src)| trace_entries_body_in(src, ty))
    }

    /// The PURE half, so the scanner can be driven over SYNTHETIC input in which a violation is DATA
    /// rather than something that must compile.  ⛔ This estate has twice shipped a census whose
    /// "failures: 0" meant a BUILD ERROR, because perturbing a real subject to test the instrument
    /// stopped the crate compiling and no test ran at all.
    fn trace_entries_body_in(src: &str, ty: &str) -> Option<String> {
        // ⛔ Production impls only — see `impl_bodies` in `slots.rs` for the measurement.  Not
        // reachable today (the one caller filters on `EngineState`'s real field types, and no test
        // fixture shares a name with one), but a scraper that is right only by coincidence of naming
        // is the kind that fails on the next subject.
        let src = crate::engine::source_census::census::production_src(src);
        let i = src
            .find(&format!("SampledSlots for {ty} "))
            .or_else(|| src.find(&format!("SampledSlots for {ty}\n")))?;
        let rest = &src[i..];
        let after = &rest[rest.find("fn trace_entries")?..];
        let open = after.find('{')?;
        let mut depth = 0usize;
        for (k, c) in after[open..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(after[open + 1..open + k].to_string());
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// ⛔ THE INSTRUMENT'S OWN TEST, over synthetic source.  Without it `contributes_trace_entries`
    /// is an unchecked helper deciding a census population — the shape that let the old `i.e.` stand.
    #[test]
    fn the_trace_contribution_scanner_separates_an_empty_body_from_a_real_one() {
        const SYN: &str = r#"
impl crate::engine::slots::SampledSlots for Quiet {
    fn slot_names(&self) -> Vec<String> { vec!["a.b".to_string()] }
    fn sampled_slots(&self) -> SlotList { vec![] }
    fn trace_entries(&self) -> Vec<(String, f64)> {
        Vec::new()
    }
}
impl crate::engine::slots::SampledSlots for Noisy {
    fn trace_entries(&self) -> Vec<(String, f64)> {
        let mut out = Vec::new();
        for (c, p) in self.sampled.profiles.iter().enumerate() {
            out.extend(p.iter().enumerate().map(|(a, v)| (format!("x.p{c}_{a}"), *v)));
        }
        out
    }
}
"#;
        let quiet = trace_entries_body_in(SYN, "Quiet").expect("Quiet's body");
        let noisy = trace_entries_body_in(SYN, "Noisy").expect("Noisy's body");
        assert_eq!(quiet.trim(), "Vec::new()", "the empty form must be recognised exactly");
        assert!(!noisy.trim().is_empty() && noisy.trim() != "Vec::new()");
        // ⚠ THE BRACE-COUNTING IS THE POINT: `Noisy`'s body contains `}` inside a format string and
        // inside two nested blocks.  A first-`}` scan truncates at `format!("x.p{c}` and would then
        // read as "not the empty form" — the right answer for the wrong reason, which is how a
        // scanner passes its own test and fails on the next subject.
        assert!(noisy.contains("out.extend"), "the body was truncated at a nested or in-string brace");
        assert!(noisy.contains("        out
"), "the body did not reach its final expression");
        // absent impl ⇒ None, so `contributes_trace_entries` can stay total
        assert!(trace_entries_body_in(SYN, "Absent").is_none());
    }

    /// ⛔ The NOT_YET_SPLIT list must not outlive the work: a resident that HAS been split and is
    /// still listed is a stale declaration, which is how a register starts claiming credit.
    #[test]
    fn the_not_yet_split_list_is_neither_stale_nor_a_free_pass() {
        for (ty, why) in NOT_YET_SPLIT {
            assert!(why.len() > 120, "NOT_YET_SPLIT reason for {ty} is a placeholder ({} chars)", why.len());
            assert!(residents().iter().any(|r| r == ty), "NOT_YET_SPLIT names {ty}, not a resident (STALE)");
            let Some((_, body)) = find_body(ty) else { continue };
            assert!(
                !body.contains("pub sampled: "),
                "{ty} is listed NOT_YET_SPLIT but now HAS a `sampled` group — remove the entry"
            );
        }
    }

    #[test]
    fn every_shape_exception_states_a_substantive_reason() {
        for (ty, why) in SHAPE_EXCEPTIONS.iter().chain(NOT_A_RESIDENT.iter()) {
            assert!(
                why.len() > 120,
                "the SHAPE_EXCEPTIONS reason for {ty} is a placeholder ({} chars), not a reason",
                why.len()
            );
            assert!(residents().iter().any(|r| r == ty), "SHAPE_EXCEPTIONS names {ty}, which is not a resident (STALE)");
        }
    }
}
