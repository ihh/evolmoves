//! Resumable native checkpoint (`--checkpoint`/`--resume`) snapshot types.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion).

#[allow(unused_imports)]
use crate::*;

/// §I3 — a resumable native checkpoint (base TKF92, native→native).  Mirrors the fields of TS
/// `MCMCSnapshot` (ts/mcmc-runner.ts) that a non-adapting single-chain resume needs: the absolute iteration,
/// the evolved History (node-pair `HistoryData` JSON, canonical), the id→name table (for the output writer),
/// the exact MT stream position (hex), a run-identity fingerprint (refuse resume on mismatch), + the alphabet/
/// model.
///
/// ⚠ **`num_iterations`, `alphabet` and `model` are WRITTEN BUT NEVER READ** — `grep snap.<field>` over
/// the resume path returns **0** for each, against 1-2 for every other field.  An earlier version of
/// this comment described the last two as being there *"for a self-contained reload"*, which is
/// aspirational, not live: the resume rebuilds both from its OWN argv, and the `fingerprint` is what
/// makes that safe (it covers every chain-defining flag, so an argv disagreeing with the snapshot is
/// refused before these are consulted — and they are not consulted).  `num_iterations` is additionally
/// REDUNDANT as written: the writer sets `iter` and `num_iterations` to the same `total_iter`.  Left in
/// place deliberately — removing a written field is a FORMAT change (see [`SNAPSHOT_VERSION`]) for no
/// gain, and they are useful to a human reading a checkpoint — but described accurately, because a
/// comment claiming a field is load-bearing is how a later reader builds on one that is not.
///
/// ★★ **MOST PER-MODEL STATE NOW TRAVELS IN `extra`, THE GENERIC SLOT CHANNEL** — eight bespoke
/// fields have been retired onto it (`cat`, then `gy94`/`raser`/`mutsel`/`site_omega`/`branch_omega`/
/// `branch_site_omega`/`mutsel_sites`).  ✔ Each was MEASURED to carry only `.sampled.*` — none ever
/// read its resident's `adapt` group — so every retirement was behaviour-neutral, gated by the
/// straight==resume byte-identity suites.
///
/// ⚠ **No format bump was needed for the seven, and that is a property of how the channel was
/// introduced rather than luck:** `capture_sampled_slots()` walks EVERY checkpoint resident, so a
/// format-2 file already carried all of them in `extra`, redundantly with the bespoke fields.  Each
/// retirement is therefore a deletion of REDUNDANCY, not a migration, and a reader of either
/// vintage finds the state it needs.
///
/// **The five that remain, and why.**  `indel` carries the `--sample-indel` run-state (the drifted
/// λ/μ/r + the 3 slides' adaptation σ/window) and `sub_mix` the `--gamma`/`--invariable` folded
/// rate-mixture `[p_inv, gamma_alpha]`: ⛔ NEITHER can move, because no resident OWNS those slots —
/// they live on `EngineState`/`sub.mix`.  `gtr` and `mixdom` carry genuine K/S block-Gibbs
/// ADAPTATION (`freq_k`/`freq_s`/`freq_n_adapt`/`exch_k`/`train_window`), which the slot channel does
/// not reach.  `mode2` carries the `--time-tree` dated DRIFTED state (node ages + clock rates + root +
/// FBD sampled-ancestor set + the SIMPLE tree priors' sampled scalars/vectors) — a bespoke
/// `Mode2ResumeState`, NOT the whole `Mode2State` (whose Inf config fields serde_json renders as
/// unreadable `null`); the config is rebuilt by `EngineState::new` on resume (BDMM/MASCO/SEIR are
/// refused upstream).  ⚠ `Mode2State` is absent from `declare_checkpoint_residents!` (it has no
/// `sampled` group), so moving it is an OPTION — I7d gave it 38 slot declarations — not a blocker.
///
/// The per-op moveState codecs stay I3b-deferred; their real subject is
/// `EngineState::guarded_log_sigma`, which NO bespoke field captures either.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Snapshot {
    /// ★ **W6.D-3 — the FORMAT version, so a format change can say so.**  Refused BY NAME on mismatch
    /// at the top of the resume path, BEFORE the fingerprint comparison — see
    /// [`snapshot_format_error`] for why that order is the whole point of the field.
    ///
    /// `#[serde(default)]` ⇒ **0 for a checkpoint written before this field existed**, which is
    /// deliberate and load-bearing: without it serde fails with its own generic `missing field
    /// \`version\`` and the one event the field exists to describe would be reported by the
    /// serializer rather than by us.  [`normalise_snapshot_version`] then maps 0 → 1, because a
    /// pre-versioning file IS format 1 (adding this field is the only change, and it is additive).
    #[serde(default)]
    pub(crate) version: u32,
    pub(crate) iter: usize,
    pub(crate) num_iterations: usize,
    pub(crate) history: HistoryData,
    pub(crate) node_names: Vec<String>,
    pub(crate) rng_hex: String,
    pub(crate) fingerprint: String,
    pub(crate) alphabet: Vec<String>,
    pub(crate) model: String,
    /// §I3b — `--sample-indel` adaptation state (absent for a non-indel / base chain ⇒ back-compatible).
    #[serde(default)]
    pub(crate) indel: Option<IndelSnapshot>,
    /// §I3b — `--gamma`/`--invariable` folded rate-mixture state `[p_inv, gamma_alpha]` (absent otherwise).
    #[serde(default)]
    pub(crate) sub_mix: Option<[f64; 2]>,
    /// §I3b — `--gtr` run-state (drifted exch/freq + the K/S block-Gibbs adaptation); absent otherwise.
    #[serde(default)]
    pub(crate) gtr: Option<evolmoves::engine::GtrResumeState>,
    /// ★★ **THE GENERIC SLOT CHANNEL** — `{slotName: {kind, value}}`, the reference's own
    /// `serializeExtra` shape, carrying each resident's SAMPLED state by its REFERENCE slot name.
    ///
    /// ⛔ This is what the 13 bespoke per-model fields are being retired onto.  A resident that
    /// declares a slot is carried here with NO edit to this struct, which is the whole point: the
    /// bespoke fields are one Rust type per model, so adding a plugin meant editing the format.
    ///
    /// ⚠ **SAMPLED ONLY — the `adapt` half travels in `adapt` below.**  ✔ MEASURED: 12 of the 16
    /// checkpoint residents also carry an `adapt` group, and the reference carries adaptation
    /// through a SEPARATE channel (`Operator.serializeState()`), so the two halves are two fields
    /// here for the same reason they are two channels there.
    #[serde(default)]
    pub(crate) extra: Option<serde_json::Value>,
    /// ★★ The ADAPTATION channel — every resident's `adapt` group, keyed by `EngineState` field
    /// name (`EngineState::capture_adapt_state`).
    ///
    /// ⛔ **This is the half whose absence made three owners refuse resume outright**, and the
    /// reason is measured rather than cautious: the per-resident adapt groups are NOT burn-in
    /// gated — `potts_sigma`'s adapt site reads *"fired at the hundred-boundary (iter 99 even
    /// burnIn=0)"* — so they genuinely drift in any run of ≥100 iterations, and a resume that
    /// dropped them would restart the kernel's tuning while the chain continued and looked
    /// plausible.  ⚠ Distinct from `EngineState::guarded_log_sigma`, which IS burn-in gated and is
    /// therefore inert at the default; that one is hardening, this one is a capability.
    ///
    /// `#[serde(default)]` ⇒ a snapshot written before this field loads and resumes exactly as it
    /// did, with adaptation reset — i.e. no format bump is owed, because absent means what it has
    /// always meant.
    #[serde(default)]
    pub(crate) adapt: Option<serde_json::Value>,
    /// §I3b — `--mixdom`/`--sample-mixdom` run-state (per-domain params + ψ + K/S adaptation); absent otherwise.
    #[serde(default)]
    pub(crate) mixdom: Option<evolmoves::engine::MixDomResumeState>,
    /// §I3b — `--time-tree` dated-tree state (ages + clock rates + root + tree-prior params + adaptation); absent otherwise.
    #[serde(default)]
    pub(crate) mode2: Option<evolmoves::engine::Mode2ResumeState>,
}

/// §I3b — the resumable `--sample-indel` run-state: the CURRENT (drifted) `[λ, μ, r]` + the per-axis slide
/// adaptation (step σ + the (proposed, accepted) window-since-last-adapt).  Restored so a checkpoint→resume
/// continues BYTE-IDENTICALLY — the drifted rates set `cur_ll`, and the full window feeds the iter-99 σ-adapt.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct IndelSnapshot {
    pub(crate) rates: [f64; 3],
    pub(crate) sigma: [f64; 3],
    pub(crate) window: [(u32, u32); 3],
}

// ─────────────────────────────────────────────── W6.D-3: the snapshot FORMAT version

/// The checkpoint format this build writes and accepts.
///
/// ⛔ **BUMP THIS WHENEVER THE SNAPSHOT'S MEANING CHANGES, not whenever its text does.**  Adding an
/// `Option<…>` field is BACK-compatible (an older file omits it and the resume restores nothing, which
/// is what it did before) and FORWARD-compatible (a newer file's extra key is ignored, since the struct
/// carries no `deny_unknown_fields`), so it needs no bump.  What needs one is a change that makes an
/// old file's bytes mean something DIFFERENT: a renamed or re-interpreted field, a changed unit or
/// basis, a tuple that grows a member, or a new field whose ABSENCE can no longer be treated as "that
/// feature was off".
///
/// ## ⛔ THE LIMIT OF THIS FIELD, measured — serde runs FIRST, and can pre-empt it
/// The version check sits AFTER `serde_json::from_str`, so it only ever sees a file serde could
/// DESERIALIZE.  ✔ MEASURED on a real `--sample-cat` checkpoint:
///
///   * a field DELETED from a nested block (`cat.rho`) ⇒ **exit 0, resumes fine** — serde treats a
///     missing `Option<T>` as `None` by default, so the version check is reached and (correctly) does
///     not fire.
///   * that field given the WRONG TYPE ⇒ `corrupt snapshot (invalid type: string "not-a-list", …)` —
///     serde refuses before the version check runs, and no version field can change that.
///
/// ⇒ **the rule a future format change must follow for this field to be useful: every NEW field must be
/// an `Option<…>` or carry `#[serde(default)]`, and no existing field's TYPE may change.**  Under that
/// rule an old file still deserializes and the version check owns the diagnosis.  Break it and the user
/// is back to *"corrupt snapshot"* — the message this whole mechanism exists to replace.  A TYPE change
/// is simply outside what a version field can diagnose; it needs its own `Deserialize` shim.
///
/// ⚠ **A corollary worth knowing, because it was measured the hard way:** `#[serde(default)]` on this
/// struct's thirteen `Option` fields is REDUNDANT — serde already defaults a missing `Option` to `None`.
/// The one place it is LOAD-BEARING is [`Snapshot::version`], which is a `u32`: without it, an
/// un-versioned file fails serde with `missing field \`version\`` and the field could never report on
/// the files it exists to describe.
///
/// ★ The plan schedules two such changes already — **W9-6** (record the exec mode in the checkpoint, so
/// a resume cannot silently cross the Audit/Throughput boundary) and **W9-7** (keep the snapshot
/// engine-agnostic for cross-ENGINE resume).  Both are format changes in the meaning-changing sense;
/// this constant and [`snapshot_format_error`] are the groundwork they need, which is why it lands
/// BEFORE them rather than with them.
///
/// ## The name, the starting value, and the comparison are all taken from live precedent
/// The repo already carries **three** format-version shapes, and they do not agree, so the choice is
/// recorded rather than left to look obvious:
///
///   * ★ `ts/ledger/epoch.ts:291` — `SerializedCheckpoint { version: 1; … }`, whose own header says
///     *"the checkpoint IS the manifest's resumable tail"*.  That is the DIRECT counterpart of this
///     type, so the field name (`version`) and the starting value (`1`) are its, not invented.
///     ⚠ It is **stamped at `:312` and never validated at runtime** (`grep version` in that file
///     returns exactly those two lines), so a stale ledger checkpoint deserializes silently — the gap
///     this constant closes on the native side, recorded in the plan's W6.B register for the TS one.
///   * `ts/cli/evolmoves.ts:400` — `manifestVersion !== 1`, an EXACT comparison naming the file, the
///     found value and the expected one.  That is the shape [`snapshot_format_error`] follows.
///   * `web/src/registry.ts:33` — `reg.schemaVersion > SUPPORTED_REGISTRY_SCHEMA`, refusing only a
///     NEWER file and silently accepting an older one.  ⛔ **Deliberately NOT followed here.** A
///     registry is a capability LIST, where an older file simply offers fewer plugins; a checkpoint is
///     a demand for BIT-IDENTICAL continuation, so accepting a format you cannot fully interpret is
///     the one outcome that must not happen quietly.  Exact, both directions.
/// ⚠ **1 → 2 (2026-12-18): the CAT run-state moved from the bespoke `cat` field onto the generic
/// `extra` slot channel.**  This is EXACTLY the bump the field was written for — *"a new field
/// whose ABSENCE can no longer be treated as 'that feature was off'"*.  A v1 file carries
/// `"cat": {...}` and NO `extra`; this build ignores the first and finds nothing in the second, so
/// a `--sample-cat` resume would silently RESET the DP partition, the profiles and α and continue
/// from a state it never had.  ⇒ refused BY NAME, before the fingerprint, which is the whole point
/// of the ordering `resume_snapshot_version.rs` pins.
pub(crate) const SNAPSHOT_VERSION: u32 = 2;

/// Map a deserialized [`Snapshot::version`] onto the version it actually IS.
///
/// ★ **`0` is not an error, it is format 1, and that distinction is the whole reason this function
/// exists rather than a bare `!=` comparison.**  `0` is what `#[serde(default)]` yields for a
/// checkpoint written before the field existed, and such a file IS format 1.
///
/// ⛔ **This function answers "what format IS this file?", NOT "can this build read it?"** — and the
/// two were indistinguishable until the format actually moved, which is why an earlier version of
/// this comment conflated them.  It said a pre-versioning file's CONTENT "is exactly today's format,
/// because introducing the field is the only change and it is additive".  That was true while
/// `SNAPSHOT_VERSION` was 1 and is **FALSE now**: I6 replaced the bespoke `cat` field with the
/// generic `extra` channel, so a v1 file's content is a format this build cannot read.  The
/// readability question belongs to [`format_error_against`], which now refuses format 1 — and the
/// grandfathering here is what lets it refuse with *"predates format versioning"* instead of a bare
/// "format 0".
///
/// ⛔ And it must grandfather to the LITERAL `1`, never to `SNAPSHOT_VERSION`.  Defaulting an
/// un-versioned file to "whatever this build writes" would make it silently claim to be format 2 the
/// day W9-6 bumps the constant — the exact silent-acceptance failure the field exists to prevent,
/// reintroduced through its own back-compatibility path.
pub(crate) fn normalise_snapshot_version(raw: u32) -> u32 {
    if raw == 0 { 1 } else { raw }
}

/// `Some(message)` iff this snapshot's format cannot be read by this build.
///
/// ★ **The message's job is to say THE FORMAT CHANGED**, because the three diagnostics that fire today
/// all say something else and each one sends the reader somewhere useless.  MEASURED on the live
/// resume path (`commands/mcmc.rs`), in the order they are reached:
///
///   1. `serde_json::from_str` ⇒ *"corrupt snapshot (…)"* — blames the FILE for being damaged.
///   2. the `fingerprint` comparison ⇒ *"the checkpoint was written for a different
///      model/seed/weights"* — an outright false statement when the run is identical and only the
///      format moved.  (The fingerprint is the canonicalised deny-filtered `Cmd::Mcmc`, so a format
///      change that also moved the clap surface lands here.)
///   3. the MT word count ⇒ *"MTState hex has N words, expected 624"* — blames the RNG.
///
/// ⛔ **So this check must run BEFORE (2), and that ordering is a tested property, not a convention**
/// (`rust/tests/resume_snapshot_version.rs`): a stale checkpoint will generally fail BOTH, and whichever
/// check runs first owns the diagnosis.  A version check placed after the fingerprint comparison is
/// dead code for precisely the population it was written for.
pub(crate) fn snapshot_format_error(raw_version: u32, path: &str) -> Option<String> {
    format_error_against(raw_version, SNAPSHOT_VERSION, path)
}

/// The body of [`snapshot_format_error`], with the BUILD's format as a parameter.
///
/// ★ Split out for ONE reason, and it is a gate reason rather than a style one: while
/// `SNAPSHOT_VERSION` is 1 the "the checkpoint came from an OLDER build" branch is UNREACHABLE from
/// any real input (0 means un-versioned and grandfathers to 1, so no raw value normalises below 1),
/// which would make half of this function's message surface dead until the day someone bumps the
/// constant — i.e. exactly when nobody is reading it.  Parameterising the build version lets the test
/// exercise both directions now.  Production has one caller and passes the constant.
fn format_error_against(raw_version: u32, build_version: u32, path: &str) -> Option<String> {
    let v = normalise_snapshot_version(raw_version);
    if v == build_version {
        return None;
    }
    // Name which FILE, both numbers, the direction, and what to do — a version mismatch is not
    // user error and has no fix other than re-running, so saying so is the useful part.
    let provenance = if raw_version == 0 {
        " (the checkpoint carries no `version` field at all, so it predates format versioning and is \
         format 1)"
    } else {
        ""
    };
    let direction = if v < build_version {
        "written by an OLDER build"
    } else {
        "written by a NEWER build"
    };
    Some(format!(
        "--resume {path}: checkpoint FORMAT version mismatch — the checkpoint is format {v}{provenance} \
         and this build reads format {build_version}, so it was {direction}. The snapshot format \
         changed; this is not a model/seed/weights mismatch and not a corrupt file. Re-run from the \
         start with this build, or resume with the build that wrote it."
    ))
}

#[cfg(test)]
mod version_tests {
    use super::*;

    /// The grandfathering rule, pinned in both directions — then the ACCEPTANCE consequence DERIVED
    /// from the build's own constant rather than frozen against it.
    ///
    /// ⚠ **This test's first version hardcoded `assert_eq!(SNAPSHOT_VERSION, 1)` with the note *"if
    /// this bumps, the assertion below is the point of the row"*, and it fired on the first real bump
    /// (I6: the bespoke `cat` field retired onto the generic `extra` channel).  The tripwire worked —
    /// but the two SIBLING tests in this module, and the integration test
    /// `a_pre_versioning_checkpoint_still_resumes`, were written BUMP-AWARE and passed the same bump
    /// untouched, with their dormant `SNAPSHOT_VERSION > 1` branches going live.  That is the better
    /// shape, so this one is rewritten to match: a test that must be hand-edited at a bump is a test
    /// somebody edits in a hurry, on the day the format is in flux.
    #[test]
    fn an_unversioned_checkpoint_is_format_1_and_acceptance_follows_the_build() {
        // (a) THE MAPPING — permanent, and independent of what this build happens to write.
        //     0 is what `#[serde(default)]` yields for a pre-versioning file, and it IS format 1.
        assert_eq!(normalise_snapshot_version(0), 1);
        assert_eq!(normalise_snapshot_version(1), 1);
        // ⛔ Non-zero versions pass through UNCHANGED — grandfathering must not swallow a real
        //    mismatch.
        assert_eq!(normalise_snapshot_version(2), 2);
        assert_eq!(normalise_snapshot_version(99), 99);

        // (b) THE CONSEQUENCE — a checkpoint is accepted IFF its NORMALISED format is the one this
        //     build reads.  Derived, so it survives every future bump by being re-read rather than
        //     re-written.
        for raw in [0u32, 1, 2, 3, 99] {
            let v = normalise_snapshot_version(raw);
            assert_eq!(
                snapshot_format_error(raw, "ck.json").is_none(),
                v == SNAPSHOT_VERSION,
                "raw {raw} normalises to {v}; this build reads format {SNAPSHOT_VERSION}"
            );
        }

        // ★ And the concrete consequence of the I6 bump, stated rather than left to be inferred from
        //   the loop: a format-1 checkpoint carries `cat` and no `extra`, so this build would find
        //   NOTHING for the CAT resident and a `--sample-cat` resume would succeed with the column
        //   partition, the profiles and α silently RESET.  It is refused instead.
        assert!(SNAPSHOT_VERSION >= 2, "the format only ever moves forward; I6 took it to 2");
        assert!(snapshot_format_error(1, "ck.json").is_some(), "a format-1 checkpoint has no `extra` channel");
        assert!(snapshot_format_error(0, "ck.json").is_some(), "...and neither has a pre-versioning one");
    }

    /// ★★ THE RULE THE PRODUCTION CODE CALLS LOAD-BEARING: grandfather to the **LITERAL 1**, never to
    /// `SNAPSHOT_VERSION`.
    ///
    /// ⛔ **An adversarial review found this was enforced by NOTHING, and the hole is instructive.**
    /// While `SNAPSHOT_VERSION == 1` the two spellings are EXTENSIONALLY EQUAL, so every assertion in
    /// the sibling test above passes under either — including `normalise_snapshot_version(0) == 1`.
    /// The difference only becomes observable the day the constant moves, which is exactly when nobody
    /// is looking at this function: an un-versioned file would then silently claim to be format 2 and
    /// be ACCEPTED, i.e. the silent acceptance the whole field exists to prevent, arriving through its
    /// own back-compatibility path.
    ///
    /// ★ So the rule is pinned by SOURCE TEXT, which is the only form that can see a distinction the
    /// current values make invisible — the same reasoning as this repo's `factor_source_guards`.
    #[test]
    fn the_grandfather_target_is_a_literal_not_the_version_constant() {
        let src = include_str!("snapshot.rs");
        let body = src
            .split("pub(crate) fn normalise_snapshot_version")
            .nth(1)
            .expect("normalise_snapshot_version must exist");
        let body = &body[..body.find("\n}").expect("function body must close")];
        assert!(
            !body.contains("SNAPSHOT_VERSION"),
            "normalise_snapshot_version must grandfather a pre-versioning (0) checkpoint to the \
             LITERAL 1, never to SNAPSHOT_VERSION.  The two are equal only while the constant is 1; \
             using the constant means an un-versioned file silently claims to be whatever this build \
             writes, the day someone bumps it.  Body was:\n{body}"
        );
        assert!(body.contains("if raw == 0 { 1 }"), "the literal form is the one that is correct:\n{body}");
    }

    /// ★ The message must SAY the format changed, and must NOT say any of the three things the
    /// pre-existing diagnostics say — that substitution is the entire deliverable.
    ///
    /// ⚠ **Written BUMP-AWARE, which the first version was not.** It hardcoded `2` as "the future
    /// version" — the one value that stops being in the future the moment W9-6 does the bump this
    /// whole field is groundwork for, at which point `snapshot_format_error(2, …)` correctly returns
    /// `None` and the test panics with a message that is itself false ("a v1 build"). An adversarial
    /// review pointed out that this test's own TAIL was already bump-aware while its head was not.
    /// Everything here is now derived from `SNAPSHOT_VERSION`.
    #[test]
    fn a_mismatched_version_is_refused_by_name_saying_the_format_changed() {
        let future = SNAPSHOT_VERSION + 1;
        let msg = snapshot_format_error(future, "/tmp/ck.json")
            .unwrap_or_else(|| panic!("format {future} must be refused by a format-{SNAPSHOT_VERSION} build"));
        assert!(msg.contains("FORMAT version mismatch"), "{msg}");
        assert!(msg.contains("The snapshot format changed"), "{msg}");
        assert!(msg.contains("/tmp/ck.json"), "the message must name the file: {msg}");
        // ⛔ The two version numbers must be pinned IN THEIR ROLES, not merely both present — a
        //    message with them SWAPPED ("the checkpoint is format 1 and this build reads format 2")
        //    satisfies `contains("format 2") && contains("format 1")` and is exactly backwards, which
        //    would send the reader to the wrong build.  Pin the surrounding phrases.
        assert!(msg.contains(&format!("the checkpoint is format {future}")), "whose version is whose: {msg}");
        assert!(
            msg.contains(&format!("this build reads format {SNAPSHOT_VERSION}")),
            "whose version is whose: {msg}"
        );
        assert!(msg.contains("NEWER build"), "{msg}");
        // ...and the symmetric case: a file from an OLDER format than this build reads.  Unreachable
        // while SNAPSHOT_VERSION is 1 (there is no format 0 — 0 means "un-versioned" and grandfathers
        // to 1), so it is exercised through the function directly rather than left as a dead branch
        // nothing evaluates until the bump.
        let older = snapshot_format_error(1, "/tmp/old.json");
        if SNAPSHOT_VERSION > 1 {
            let m = older.expect("a format-1 file must be refused by a later build");
            assert!(m.contains("OLDER build"), "{m}");
        } else {
            assert!(older.is_none(), "format 1 IS this build's format");
            // Exercise the older-direction branch explicitly, so the string it produces is checked
            // even in the build where no real input can reach it.
            let m = format_error_against(1, 2, "/tmp/old.json")
                .expect("a format-1 file against a format-2 build must be refused");
            assert!(m.contains("OLDER build"), "{m}");
            assert!(m.contains("the checkpoint is format 1"), "{m}");
            assert!(m.contains("this build reads format 2"), "{m}");
        }
        // ⛔ It must not BE either of the two misleading diagnostics it exists to replace.
        //
        // ⚠ The needles are the OTHER messages' distinctive forms, not the bare words — and that is
        //   not fussiness: this message deliberately says *"not a corrupt file"* and *"not a
        //   model/seed/weights mismatch"*, so a bare-word exclusion (`!contains("corrupt")`) FAILS on
        //   the very sentence it is meant to bless.  That was the first version of this assertion, and
        //   it went red on its first full run.
        assert!(
            !msg.contains("corrupt snapshot ("),
            "must not be serde's `corrupt snapshot (…)` message: {msg}"
        );
        assert!(
            !msg.contains("written for a different model/seed/weights"),
            "must not be the fingerprint's message, which is FALSE for a pure format change: {msg}"
        );

        // An un-versioned file is only refused once the constant moves past 1 — but when it is, the
        // message must EXPLAIN the absent field rather than reporting a bare "format 1".
        let legacy = snapshot_format_error(0, "ck.json");
        if SNAPSHOT_VERSION == 1 {
            assert!(legacy.is_none());
        } else {
            let m = legacy.expect("a pre-versioning file must be refused once the format moves on");
            assert!(m.contains("predates format versioning"), "{m}");
            assert!(m.contains("OLDER build"), "{m}");
        }
    }
}
