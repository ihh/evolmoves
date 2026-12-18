//! W6.D-3 — the checkpoint FORMAT version, and the ORDER in which it is checked.
//!
//! ## Why the field exists
//! `--resume` validated, in the order reached: serde's struct shape → the run-identity `fingerprint`
//! → the MT word count. ⛔ **None of those can say "the snapshot format changed"**, and each sends
//! the reader somewhere useless — MEASURED on the live path:
//!
//!   * serde ⇒ *"corrupt snapshot (…)"* — blames the FILE for being damaged.
//!   * the fingerprint ⇒ *"the checkpoint was written for a different model/seed/weights"* — an
//!     outright FALSE statement when the run is identical and only the format moved.
//!   * the MT check ⇒ *"MTState hex has N words, expected 624"* — blames the RNG.
//!
//! The plan schedules two format changes already (**W9-6** records the exec mode in the checkpoint;
//! **W9-7** makes the snapshot engine-agnostic for cross-ENGINE resume), so the version has to be in
//! the format BEFORE those land — and before the two-step resume cells (W3.A-8) freeze it.
//!
//! ## ★ Why this file spawns the binary instead of unit-testing a predicate
//! The deliverable is an **ORDER**, and order is a property of the real control flow. A stale
//! checkpoint will generally fail the version check AND the fingerprint comparison, and **whichever
//! runs first owns the diagnosis** — so a version check sitting after the fingerprint is dead code for
//! exactly the population it was written for. A unit test over `snapshot_format_error` (there is one,
//! in `snapshot.rs`) cannot see that: it would pass with the call site in the wrong place, or absent.
//! `the_version_check_runs_before_the_fingerprint_check` doctors **both** fields and asserts the
//! version message wins, through `Command::new(BIN)`.
//!
//! ⚠ TS-free by construction, like the `golden_*.rs` tier: the only process this file spawns is
//! `CARGO_BIN_EXE_evolmoves`. (It is deliberately NOT named `golden_*`, because it freezes no cell and
//! must not be swept up by `golden_mcmc.rs`'s family/scanner gates.)
#![cfg(feature = "cli")]

use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_evolmoves");

/// The format version this build writes, read out of `snapshot.rs`.
///
/// ⛔ **Why read it rather than hardcode `1`:** the integration tier is a separate crate and cannot
/// `use` the `[[bin]]`'s `pub(crate) SNAPSHOT_VERSION`, so the alternative is a hand-maintained
/// duplicate — and the one event that invalidates it is the W9-6 bump this whole field is groundwork
/// FOR.  An adversarial review measured the cost of hardcoding: the doctored-version cases below would
/// quietly become tests of a VALID checkpoint (the resume would succeed and the "must be refused"
/// assertions would fail with a misleading message about "a v1 build").  Reading the constant means a
/// bump moves these tests with it.
fn snapshot_version() -> u32 {
    let src = include_str!("../src/bin/evolmoves/snapshot.rs");
    let tail = src
        .split("pub(crate) const SNAPSHOT_VERSION: u32 = ")
        .nth(1)
        .expect("SNAPSHOT_VERSION must be declared in snapshot.rs");
    tail[..tail.find(';').expect("declaration must end in ;")]
        .trim()
        .parse()
        .expect("SNAPSHOT_VERSION must be a u32 literal")
}

/// A 4-taxon DNA alignment that already lives in the repo as content-addressed golden-cell input, so
/// this test needs no fixture of its own and cannot drift from one.
fn input() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden")
        .join("inputs")
        .join("bd1882e6b0b1e11b")
        .join("dna.sto")
}

fn work(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("evm-snapver-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir work");
    d
}

/// The argv of a short, deterministic chain that WRITES a checkpoint. Kept in one place so the write
/// and the resume cannot disagree about the run identity — which is what the fingerprint hashes, and
/// a hand-retyped second argv is how a resume test accidentally proves only that the fingerprint
/// works.
///
/// ⚠ `--reproducible` is a GLOBAL flag and so precedes the subcommand, matching the argv shape the
/// golden harness builds (`run_cell` prepends it). The flags that differ between a write and a resume
/// (`--output`, `--iterations`, `--checkpoint`, `--resume`) are all on `FINGERPRINT_DENY`, which is
/// what makes 5+resume-5 a legitimate continuation of straight-10 rather than a different run.
fn chain_argv(w: &Path, ck: &Path, resume: Option<&Path>) -> Vec<String> {
    let mut a: Vec<String> = vec!["--reproducible".to_string(), "mcmc".to_string()];
    a.extend(
        [
            "--input",
            input().to_str().unwrap(),
            "--alphabet",
            "dna",
            "--seed",
            "42",
            "--iterations",
            "5",
            "--output",
        ]
        .iter()
        .map(|s| s.to_string()),
    );
    a.push(w.join("out.sto").to_string_lossy().into_owned());
    if let Some(r) = resume {
        a.push("--resume".into());
        a.push(r.to_string_lossy().into_owned());
    } else {
        a.push("--checkpoint".into());
        a.push(ck.to_string_lossy().into_owned());
    }
    a
}

/// Run a short chain, writing its checkpoint to `<w>/ck.json`, and return the checkpoint's JSON.
fn write_checkpoint(w: &Path) -> serde_json::Value {
    let ck = w.join("ck.json");
    let out = Command::new(BIN).args(chain_argv(w, &ck, None)).output().expect("spawn");
    assert!(
        out.status.success(),
        "the checkpoint-writing chain must succeed; exit {:?}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let txt = std::fs::read_to_string(&ck).expect("the run must have written a checkpoint");
    serde_json::from_str(&txt).expect("the checkpoint must be JSON")
}

/// Resume from a checkpoint whose JSON has been mutated, and return `(exit code, stderr)`.
fn resume_with(w: &Path, mutate: impl FnOnce(&mut serde_json::Value)) -> (Option<i32>, String) {
    let mut snap = write_checkpoint(w);
    mutate(&mut snap);
    let doctored = w.join("doctored.json");
    std::fs::write(&doctored, serde_json::to_string_pretty(&snap).unwrap()).expect("write");
    let out = Command::new(BIN)
        .args(chain_argv(w, &doctored, Some(&doctored)))
        .output()
        .expect("spawn");
    (out.status.code(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// ★ (1) The field is PRESENT and WRITTEN — the first of the row's three done conditions.
///
/// Asserted on the actual on-disk bytes, not on the struct: `#[serde(default)]` would let a field be
/// read and never written, and a snapshot that omits it is indistinguishable from a pre-versioning
/// one, so the field could not describe the files this build produces.
#[test]
fn a_written_checkpoint_carries_the_format_version() {
    let w = work("written");
    let snap = write_checkpoint(&w);
    let obj = snap.as_object().expect("the snapshot must be a JSON object");
    let v = obj
        .get("version")
        .unwrap_or_else(|| panic!("the written checkpoint has NO `version` key; keys: {:?}", obj.keys().collect::<Vec<_>>()));
    assert_eq!(
        v.as_u64(),
        Some(u64::from(snapshot_version())),
        "the written checkpoint must carry THIS build's format version"
    );
    // A round-trip through the resume path must still work, i.e. stamping the field did not break
    // the thing it is attached to.
    let (code, stderr) = resume_with(&w, |_| {});
    assert_eq!(code, Some(0), "an UNMUTATED checkpoint must still resume\nstderr: {stderr}");
    let _ = std::fs::remove_dir_all(&w);
}

/// ★ (2) A MISMATCHED version is refused BY NAME, and the message says the FORMAT changed.
#[test]
fn a_future_format_version_is_refused_saying_the_format_changed() {
    let w = work("future");
    let future = snapshot_version() + 1;
    let (code, stderr) = resume_with(&w, |s| {
        s.as_object_mut().unwrap().insert("version".into(), serde_json::json!(future));
    });
    assert_eq!(code, Some(1), "a format mismatch must exit 1\nstderr: {stderr}");
    assert!(stderr.contains("FORMAT version mismatch"), "{stderr}");
    assert!(stderr.contains("The snapshot format changed"), "{stderr}");
    // The two numbers pinned IN THEIR ROLES — a message with them swapped would satisfy a bare
    // `contains("format N")` pair and point the reader at the wrong build.
    assert!(
        stderr.contains(&format!("the checkpoint is format {future}")),
        "whose version is whose: {stderr}"
    );
    assert!(
        stderr.contains(&format!("this build reads format {}", snapshot_version())),
        "whose version is whose: {stderr}"
    );
    assert!(stderr.contains("NEWER build"), "the direction is actionable; say it: {stderr}");
    // ⛔ It must NOT repeat the two claims it exists to replace.
    assert!(!stderr.contains("corrupt snapshot"), "a version mismatch is not a corrupt file: {stderr}");
    assert!(
        !stderr.contains("different model/seed/weights"),
        "the fingerprint's message is FALSE for a pure format change; it must not be what fires: {stderr}"
    );
    let _ = std::fs::remove_dir_all(&w);
}

/// ★★ (3) THE ORDERING, which is the whole point of the row.
///
/// The checkpoint is doctored so that **both** checks would fail: the version is wrong AND the
/// fingerprint is wrong. The VERSION message must be the one the user sees.
///
/// ⛔ Without this, the natural implementation — a version check appended after the existing
/// validations — would be green on `a_future_format_version_is_refused_…` (which doctors only the
/// version) and still useless in practice, because a real format change moves the clap surface and so
/// moves the fingerprint too. That is the defect the row describes, and it is invisible to every
/// single-field test.
#[test]
fn the_version_check_runs_before_the_fingerprint_check() {
    let w = work("order");
    let (code, stderr) = resume_with(&w, |s| {
        let o = s.as_object_mut().unwrap();
        o.insert("version".into(), serde_json::json!(snapshot_version() + 1));
        o.insert("fingerprint".into(), serde_json::json!("deliberately-not-the-run-fingerprint"));
    });
    assert_eq!(code, Some(1), "stderr: {stderr}");
    assert!(
        stderr.contains("FORMAT version mismatch"),
        "with BOTH the version and the fingerprint wrong, the VERSION check must win — otherwise the \
         user is told the run differs when only the format moved:\n{stderr}"
    );
    assert!(
        !stderr.contains("fingerprint mismatch"),
        "the fingerprint check must not have been reached:\n{stderr}"
    );

    // The CONTROL that keeps the assertion above from being vacuous: with ONLY the fingerprint wrong,
    // the fingerprint check must still fire. (Otherwise the test above would pass even if the
    // fingerprint comparison had been deleted.)
    let (code2, stderr2) = resume_with(&w, |s| {
        s.as_object_mut()
            .unwrap()
            .insert("fingerprint".into(), serde_json::json!("deliberately-not-the-run-fingerprint"));
    });
    assert_eq!(code2, Some(1), "stderr: {stderr2}");
    assert!(
        stderr2.contains("fingerprint mismatch"),
        "the fingerprint check must still exist and still fire on its own case:\n{stderr2}"
    );
    assert!(!stderr2.contains("FORMAT version mismatch"), "{stderr2}");
    let _ = std::fs::remove_dir_all(&w);
}

/// ★ NO REGRESSION for a checkpoint already on disk — the trap the row's literal reading would have
/// walked into.
///
/// `#[serde(default)]` makes an absent `version` read as `0`. Refusing `0` **as a parse error** is the
/// obvious implementation and it is wrong whichever format this build reads: the file is format 1, and
/// saying so is what lets the refusal name *"predates format versioning"* rather than blame a corrupt
/// file.
///
/// ★ **THE BUMP HAPPENED (I6, `cat` → the generic `extra` channel), and this test inverted BY ITSELF.**
/// While `SNAPSHOT_VERSION` was 1 the branch below asserted exit 0 — a pre-versioning file's content
/// really was today's format, since adding the field was the only change and it was additive, so
/// refusing it would have been a capability loss manufactured by a diagnostic.  At format 2 that
/// reason has EXPIRED: a v1 file carries `cat` and no `extra`, so its content is one this build cannot
/// read, and the `snapshot_version() != 1` branch now owns the test and requires the refusal wording.
/// ⇒ the bump needed this test RE-READ, not edited — which is the shape the sibling unit test
/// `an_unversioned_checkpoint_is_format_1_and_acceptance_follows_the_build` was rewritten into after
/// IT had to be hand-edited at the same bump.
#[test]
fn a_pre_versioning_checkpoint_still_resumes() {
    let w = work("legacy");
    let (code, stderr) = resume_with(&w, |s| {
        // Exactly what a checkpoint written before W6.D-3 looks like: the key is simply absent.
        s.as_object_mut().unwrap().remove("version");
    });
    // ★ DERIVED, not hardcoded: a pre-versioning file is format 1, so it resumes iff this build still
    //   reads format 1.  On the W9-6 bump this expectation inverts BY ITSELF and the assertion below
    //   checks the "predates format versioning" wording instead — so the bump does not need this test
    //   edited, only re-read.
    if snapshot_version() != 1 {
        assert_eq!(code, Some(1), "once the format moves past 1, an un-versioned file IS a mismatch\nstderr: {stderr}");
        assert!(stderr.contains("predates format versioning"), "{stderr}");
        assert!(stderr.contains("OLDER build"), "{stderr}");
        let _ = std::fs::remove_dir_all(&w);
        return;
    }
    assert_eq!(
        code,
        Some(0),
        "an un-versioned (pre-W6.D-3) checkpoint must STILL RESUME while this build reads format 1 — \
         refusing it would break every checkpoint already on disk, whose content is unchanged.\n\
         ⚠ If SNAPSHOT_VERSION has been bumped past 1, this expectation INVERTS by design: the file is \
         then a genuine mismatch and must be refused with the \"predates format versioning\" wording. \
         Change this test deliberately, do not delete it.\nstderr: {stderr}"
    );
    let _ = std::fs::remove_dir_all(&w);
}

/// A resume must be BYTE-IDENTICAL across the change, which is the property the whole checkpoint
/// feature exists for: a straight 10-iteration run must equal 5 iterations + a 5-iteration resume.
///
/// ⚠ Included here rather than left to the jest resume family because that family is being retired,
/// and because this increment touched the resume path's control flow: a reordered validation that
/// happened to skip a restore would be invisible to the three tests above (all of which assert on a
/// refusal) and to `a_written_checkpoint_carries_the_format_version` (which only checks exit 0).
#[test]
fn the_resume_contract_still_holds_across_the_version_field() {
    let w = work("continuity");
    let straight = w.join("straight.sto");
    let mut a = chain_argv(&w, &w.join("unused.json"), None);
    // Replace the 5-iteration + checkpoint tail with a straight 10-iteration run.
    a.retain(|x| x != "--checkpoint" && !x.ends_with("unused.json"));
    let it = a.iter().position(|x| x == "--iterations").expect("--iterations");
    a[it + 1] = "10".into();
    let o = a.iter().position(|x| x == "--output").expect("--output");
    a[o + 1] = straight.to_string_lossy().into_owned();
    let st = Command::new(BIN).args(&a).output().expect("spawn");
    assert!(st.status.success(), "stderr: {}", String::from_utf8_lossy(&st.stderr));

    // 5 + resume 5.
    let ck = w.join("ck2.json");
    let first = Command::new(BIN).args(chain_argv(&w, &ck, None)).output().expect("spawn");
    assert!(first.status.success(), "stderr: {}", String::from_utf8_lossy(&first.stderr));
    let resumed = w.join("resumed.sto");
    let mut b = chain_argv(&w, &ck, Some(&ck));
    let ob = b.iter().position(|x| x == "--output").expect("--output");
    b[ob + 1] = resumed.to_string_lossy().into_owned();
    let second = Command::new(BIN).args(&b).output().expect("spawn");
    assert!(second.status.success(), "stderr: {}", String::from_utf8_lossy(&second.stderr));

    let sa = std::fs::read(&straight).expect("straight output");
    let sb = std::fs::read(&resumed).expect("resumed output");
    assert_eq!(
        sa,
        sb,
        "straight-10 must be BYTE-IDENTICAL to 5 + resume-5 ({} vs {} bytes)",
        sa.len(),
        sb.len()
    );
    let _ = std::fs::remove_dir_all(&w);
}
