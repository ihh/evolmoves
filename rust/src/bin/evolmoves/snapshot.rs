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
/// `indel` carries the `--sample-indel` run-state (I3b — the drifted
/// λ/μ/r + the 3 slides' adaptation σ/window); `sub_mix` carries the `--gamma`/`--invariable` folded
/// rate-mixture `[p_inv, gamma_alpha]` (its slides are non-adapting ⇒ no σ/window); `gtr` carries the `--gtr`
/// run-state (drifted exch/freq + the K/S block-Gibbs adaptation); `gy94` carries the `--sample-gy-omega`
/// codon `(ω, κ)` (non-adapting ⇒ just the two scalars); `cat` carries the `--sample-cat` DP run-state
/// (growable profiles + z_map + α [+ ρ]); `raser`/`mutsel` carry the `--sample-raser` `(ν,α)` /
/// `--sample-mutsel` `(fitness,κ)` (folded derived-q owners); `site_omega`/`branch_omega`/`branch_site_omega`/
/// `mutsel_sites` carry the per-column OWNER drifted state (z_map/weights/ω's/profiles, bare tuples mirroring
/// the `final_*` read-outs); `mixdom` carries the `--mixdom`/`--sample-mixdom` run-state (per-domain params +
/// ψ + K/S adaptation); `mode2` carries the `--time-tree` dated DRIFTED state (node ages + clock rates + root +
/// FBD sampled-ancestor set + the SIMPLE tree priors' sampled scalars/vectors) — a bespoke `Mode2ResumeState`,
/// NOT the whole `Mode2State` (whose Inf config fields serde_json renders as unreadable `null`); the config is
/// rebuilt by `EngineState::new` on resume (BDMM/MASCO/SEIR are refused upstream).  The OTHER sampled-param
/// extra-slots + per-op moveState codecs stay I3b-deferred.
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
    /// §I3b — `--sample-gy-omega` codon `(ω, κ)` (non-adapting ⇒ just the two scalars); absent otherwise.
    #[serde(default)]
    pub(crate) gy94: Option<(f64, f64)>,
    /// §I3b — `--sample-cat` DP run-state (growable profiles + z_map + α [+ ρ]); absent otherwise.
    #[serde(default)]
    pub(crate) cat: Option<evolmoves::engine::CatResumeState>,
    /// §I3b — `--sample-raser` drifted `(ν, α)`; absent otherwise.
    #[serde(default)]
    pub(crate) raser: Option<(f64, f64)>,
    /// §I3b — `--sample-mutsel` drifted `(fitness, κ)`; absent otherwise.
    #[serde(default)]
    pub(crate) mutsel: Option<(Vec<f64>, f64)>,
    /// §I3b — per-column OWNER drifted state (bare tuples mirroring the `final_*` read-outs); absent otherwise.
    #[serde(default)]
    pub(crate) site_omega: Option<(Vec<(String, usize)>, Vec<f64>)>,
    #[serde(default)]
    pub(crate) branch_omega: Option<Vec<f64>>,
    #[serde(default)]
    pub(crate) branch_site_omega: Option<(Vec<(String, usize)>, Vec<f64>, [f64; 2])>,
    #[serde(default)]
    pub(crate) mutsel_sites: Option<(Vec<(String, usize)>, Vec<f64>, Vec<f64>)>,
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
/// `Option<…>` field behind `#[serde(default)]` is BACK-compatible (an older file omits it and the
/// resume restores nothing, which is what it did before) and FORWARD-compatible (a newer file's extra
/// key is ignored, since the struct carries no `deny_unknown_fields`), so it needs no bump.  What needs
/// one is a change that makes an old file's bytes mean something DIFFERENT: a renamed or
/// re-interpreted field, a changed unit or basis, a tuple that grows a member, or a new field whose
/// ABSENCE can no longer be treated as "that feature was off".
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
pub(crate) const SNAPSHOT_VERSION: u32 = 1;

/// Map a deserialized [`Snapshot::version`] onto the version it actually IS.
///
/// ★ **`0` is not an error, it is format 1, and that distinction is the whole reason this function
/// exists rather than a bare `!=` comparison.**  `0` is what `#[serde(default)]` yields for a
/// checkpoint written before the field existed — and such a file's CONTENT is exactly today's format,
/// because introducing the field is the only change and it is additive.  Refusing `0` would therefore
/// break every checkpoint already on disk, whose content is unchanged and which resumes correctly
/// today: a capability loss created by a diagnostic, which the programme's no-capability-losses
/// directive forbids.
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
    let v = normalise_snapshot_version(raw_version);
    if v == SNAPSHOT_VERSION {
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
    let direction = if v < SNAPSHOT_VERSION {
        "written by an OLDER build"
    } else {
        "written by a NEWER build"
    };
    Some(format!(
        "--resume {path}: checkpoint FORMAT version mismatch — the checkpoint is format {v}{provenance} \
         and this build reads format {SNAPSHOT_VERSION}, so it was {direction}. The snapshot format \
         changed; this is not a model/seed/weights mismatch and not a corrupt file. Re-run from the \
         start with this build, or resume with the build that wrote it."
    ))
}

#[cfg(test)]
mod version_tests {
    use super::*;

    /// The grandfathering rule, pinned in both directions.
    #[test]
    fn an_unversioned_checkpoint_is_format_1_and_is_accepted() {
        // 0 is what `#[serde(default)]` yields for a pre-versioning file, and it IS format 1.
        assert_eq!(normalise_snapshot_version(0), 1);
        assert_eq!(normalise_snapshot_version(1), 1);
        // ⛔ Non-zero versions pass through UNCHANGED — grandfathering must not swallow a real
        //    mismatch.  (A `raw.max(1)` would also satisfy the two asserts above and be WRONG here.)
        assert_eq!(normalise_snapshot_version(2), 2);
        assert_eq!(normalise_snapshot_version(99), 99);

        // ⇒ at today's SNAPSHOT_VERSION, a pre-versioning checkpoint is ACCEPTED: no regression for
        //    any checkpoint already on disk.
        assert_eq!(SNAPSHOT_VERSION, 1, "if this bumps, the assertion below is the point of the row");
        assert!(snapshot_format_error(0, "ck.json").is_none());
        assert!(snapshot_format_error(1, "ck.json").is_none());
    }

    /// ★ The message must SAY the format changed, and must NOT say any of the three things the
    /// pre-existing diagnostics say — that substitution is the entire deliverable.
    #[test]
    fn a_mismatched_version_is_refused_by_name_saying_the_format_changed() {
        let msg = snapshot_format_error(2, "/tmp/ck.json").expect("v2 must be refused by a v1 build");
        assert!(msg.contains("FORMAT version mismatch"), "{msg}");
        assert!(msg.contains("The snapshot format changed"), "{msg}");
        assert!(msg.contains("/tmp/ck.json"), "the message must name the file: {msg}");
        assert!(msg.contains("format 2"), "the message must name the checkpoint's version: {msg}");
        assert!(msg.contains("format 1"), "the message must name this build's version: {msg}");
        assert!(msg.contains("NEWER build"), "{msg}");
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
