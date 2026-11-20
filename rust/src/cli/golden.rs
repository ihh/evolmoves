//! GOLDEN FIXTURES — frozen, provenanced engine answers that assert WITHOUT TypeScript present.
//!
//! ## The problem
//! Every CLI-level correctness gate in this repo is DIFFERENTIAL: it spawns `npx tsx
//! ts/cli/evolmoves.ts` and compares bytes.  That is the right design while TS is the definitive
//! reference — and it evaporates the moment TS is retired (Phase 4).  A golden fixture is the
//! replacement question: not "does Rust agree with TS?" (unanswerable without TS) but **"is this the
//! engine we certified?"**
//!
//! ## Four verdicts, four exit paths, no overlap
//! The thing that makes a frozen tier useful rather than a nuisance is that it must never conflate
//! "the question changed" with "the answer changed".  `Verdict` has one variant per cause:
//!
//! | Verdict | Cause | Must NOT be reported as |
//! |---|---|---|
//! | [`Verdict::Ok`] | digests match, artifacts match | — |
//! | [`Verdict::FixtureStale`] | the `input_digest` differs ⇒ the harness is asking a DIFFERENT question | a regression (never counted in the regression tally) |
//! | [`Verdict::EngineChanged`] | same question, different answer | stale |
//! | [`Verdict::IndexDesync`] | a cell in the index has no file, or a file is not in the index | green (deleting a cell must FAIL) |
//! | [`Verdict::GoldenUntrusted`] | the cell was never certified, or was minted in a non-Audit mode | a pass |
//!
//! ## What is frozen, and why three redundant layers
//! Measured on the first tranche (4-taxon, `--reproducible` vs the default fast tier — a real,
//! zero-edit behavioural change):
//!
//! | layer | base-dna | gtr | gamma4 | gy94-codon |
//! |---|---|---|---|---|
//! | `trajectory-digest` | **differs** | **differs** | **differs** | **differs** |
//! | `trace.tsv` | same | differs | differs | same |
//! | `out.sto` | same | same | same | same |
//!
//! ★ The redundancy is LOAD-BEARING, not belt-and-braces.  `out.sto` — the artifact every existing
//! `native-cli-*` gate compares — is **blind on 4/4** to an execution-mode change, because reassociated
//! kernels shift `log_hr` by ~1 ULP without flipping an accept on a short chain.  Only the
//! trajectory digest (`engine::trajectory_fnv1a`: per-move `move_type` ‖ `log_hr.to_bits()` ‖
//! `accepted`, then all 624 MT words + `mti`) is sensitive on every cell.  Layers are therefore
//! checked digest → trace → out.sto, and the FIRST to break is what gets reported.
//!
//! Floats are frozen as 16-hex-digit `f64::to_bits()`, never decimal, so a mismatch reports a ULP
//! distance — in this project a ~1e-14 residual is a canary for an unported fast path, not noise, and
//! the difference between "chase it" and "shrug" is whether the report says 1 ULP or 10^6.
//!
//! ## Freezing a WRONG value is the dominant risk
//! A golden has zero statistical power about correctness; if the certification was wrong it makes the
//! bug immortal and *protects* it.  Mechanical defences, all enforced at load or at mint:
//! 1. **Mint-time equality, re-checked in Rust.**  `mint` takes `--ts-output <file>` and refuses
//!    unless those bytes equal the native bytes it is about to freeze.  The certification is a
//!    CHECKED FACT, not a claim in a flag — the TS-side driver cannot assert it into existence.
//! 2. **`minted.gate_at_mint` is mandatory** and must name the live differential jest test that was
//!    green.  The freeze is a transcription of existing evidence, never a new claim.
//! 3. **`minted.cross_checks` must be non-empty**, and the weakest cells (`ts-only`, i.e. no
//!    independent oracle) are tagged `trust: "single-oracle"` in the index so they are a countable
//!    list rather than indistinguishable from the strong ones.
//! 4. **Audit only.**  `build.exec_mode != "Audit"` is refused at load.
//! 5. **Append-only `history[]` + a mandatory `--reason`** on regen, which flips `minted.oracle` to
//!    `"rust-regen"` so decayed cells stay queryable.  Nothing can PREVENT a determined regen; what
//!    this guarantees is that it leaves a record, and that text goldens make the diff size itself the
//!    alarm.
//!
//! ## Mint vs regen — two operations, never conflated
//! * **mint** (while TS still exists): certify against TS, stamp `oracle: "ts-cli"`.
//! * **regen** (after retirement, for an intentional re-baseline): `--reason` mandatory, appends to
//!   `history[]`, stamps `oracle: "rust-regen"`.
//!
//! Frozen fixtures are **ADDITIVE** until TS is actually retired: both the golden and its live
//! differential twin must pass.  A golden that disagrees with a green TS gate is INFORMATION — report
//! it, do not regen it away.

use crate::cli::build_info::BuildInfo;
use crate::numerics::sha256::{sha256_hex, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

// ───────────────────────────────────────────────────────────── the QUESTION (INDEX.json)

/// One frozen cell's QUESTION, declared in `INDEX.json`.  The index is the single enumeration of what
/// is frozen; the per-cell file holds the ANSWER plus its provenance.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct CellSpec {
    /// Stable id, e.g. `"mcmc/base-dna"`.  Also the natural sort key.
    pub id: String,
    /// Grouping for the cargo tranches, e.g. `"mcmc"`.
    pub family: String,
    /// Cell file, relative to the golden ROOT (the directory holding `INDEX.json`).
    pub file: String,
    /// The subcommand argv in TOKEN form.  Path-bearing arguments use tokens so the digest is
    /// location-independent and the same cell verifies from any checkout:
    /// `{{in:<name>}}` → an input copied under `inputs/`, `{{out}}` / `{{trace}}` / `{{hash}}` /
    /// `{{stats}}` → per-run temporary files.  `--reproducible` is supplied by the harness, not here.
    #[serde(default)]
    pub argv: Vec<String>,
    /// Input files this cell is minted against, copied into the golden tree (never referenced across
    /// it — a golden that points at `ts/__tests__/__data__/` silently changes question if that file is
    /// edited, and that directory is the one Phase 4 deletes).
    #[serde(default)]
    pub inputs: Vec<InputRef>,
    /// Which artifact layers this cell freezes, in check order.
    #[serde(default)]
    pub layers: Vec<String>,
    /// Non-vacuity requirements, RE-MEASURED on every verify (see [`NonVacuity`]).
    #[serde(default)]
    pub require: NonVacuity,
    /// ★ PRESENT ⇒ this is a `kernel`-family cell: the question is a KERNEL VALUE at named inputs,
    /// evaluated IN PROCESS and compared to a frozen HIGH-PRECISION reference, instead of a CLI
    /// invocation whose artifact bytes are frozen.  Absent ⇒ the `mcmc` family's `argv` + `inputs`
    /// question, unchanged.
    ///
    /// ⚠ The discriminant is the PRESENCE of this field rather than an `#[serde(tag)]` enum wrapping
    /// `argv`/`inputs`, and that is a deliberate, narrow choice: restructuring the question would move
    /// the four committed `mcmc` cells' `input_digest`s, turning them all FIXTURE STALE at a moment
    /// when re-minting them requires the TypeScript reference — i.e. it would break a green tier to
    /// satisfy a shape preference.  The addition is purely additive, so those four cells are
    /// byte-untouched.  Behaviour is still dispatched by TAG (`ProbeSpec::probe` into
    /// [`crate::cli::golden_probes::probe_impl`]'s registry of pure `fn`s), never by a stored closure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe: Option<crate::cli::golden_probes::ProbeSpec>,
    /// `"independent"` (an independent oracle exists, named in `minted.cross_checks`),
    /// `"single-oracle"` (TS was the only witness — the honest statement of how much of the freeze
    /// rests on one implementation) or `"high-precision"` (a `kernel` cell with an independent
    /// arbitrary-precision oracle AND a second algorithmically different route; DERIVED, never merely
    /// declared — see [`crate::cli::golden_probes::required_trust`]).
    pub trust: String,
    /// Free text: what this cell exists to exercise.
    pub note: String,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct InputRef {
    /// The `{{in:<token>}}` name used in `argv`.
    pub token: String,
    /// Path relative to the golden ROOT, e.g. `inputs/9f2c.../dna.sto`.
    pub file: String,
}

/// Non-vacuity, re-measured rather than remembered.
///
/// ★ Why this is a first-class field and not a nicety: a frozen golden that exercises nothing passes
/// forever.  This repo has been bitten twice — BMTR at `--weight-batch-reattach 1` is proposed once,
/// rejected, and matches TS meaninglessly (only weight 6 / 40 iters exposed the panic); and MutSel ×
/// reattachMtm at default weights was "gated by nothing" because the one sweep omitted the flag and the
/// owner test zeroed the mover by construction.  So the requirements below are asserted against a
/// FRESH `--move-stats` dump on every run, which makes a cell that stops proposing a FAILING cell.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub struct NonVacuity {
    /// Builtin move names (`runner::builtin_move_name`) that must have been PROPOSED at least once.
    #[serde(default)]
    pub proposed: Vec<String>,
    /// Builtin move names that must have been ACCEPTED at least once.  For a topology mover an accept
    /// is the live evidence that the cell exercises the topology path at all.
    #[serde(default)]
    pub accepted: Vec<String>,
    /// If set, the lumped term-operator proposal count must be at least this.  Term-ops are lumped by
    /// `runner::summarize_acceptance`, so an owner's own mover is covered collectively.
    #[serde(default)]
    pub term_operator_proposed_at_least: u32,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct GoldenIndex {
    pub schema: u32,
    pub cells: Vec<CellSpec>,
}

// ───────────────────────────────────────────────────────────── the ANSWER (cells/<family>/<cell>.json)

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct Question {
    /// Token-form argv, verbatim from the spec at mint time.
    pub argv: Vec<String>,
    /// Must be `"Audit"`.
    pub exec_mode: String,
    pub inputs: Vec<InputDigest>,
    /// sha256 over the canonical bundle of the three fields above.  The FAST path; the fields give the
    /// diagnosis.
    pub input_digest: String,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct InputDigest {
    pub token: String,
    pub file: String,
    pub sha256: String,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct Artifact {
    /// `"trajectory-digest"` | `"out.sto"` | `"trace.tsv"` | `"move-stats.tsv"`.
    pub layer: String,
    /// Frozen bytes, relative to the golden ROOT.  `None` for `trajectory-digest`, whose 16 hex chars
    /// live inline in `value`.
    pub file: Option<String>,
    /// Inline value for small artifacts (the trajectory digest).
    pub value: Option<String>,
    pub sha256: String,
    pub bytes: usize,
    /// How THIS layer was certified at mint.  `"ts-cli"` = byte-equal to the TS CLI's own output, so
    /// the frozen bytes are native-produced and TS-certified.  `"native-self"` = the TS CLI has no
    /// counterpart for this artifact (it is a native-only output), so the layer's cross-tier anchor is
    /// elsewhere — `native-cli-trajectory-hash.test.ts` proves native == wasm per-move — and the mint
    /// does NOT claim TS certification for it.
    pub certified_by: String,
    /// Per-column policy for TSV artifacts, as DATA rather than a buried comment.  (`native-cli-tkfdp`
    /// declares two columns non-comparable in a prose comment; the same fact belongs in the fixture.)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub columns: Vec<ColumnPolicy>,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct ColumnPolicy {
    pub index: usize,
    pub name: String,
    /// `"frozen"` (part of the comparison) | `"diagnostic"` (recorded, not compared).
    pub policy: String,
    /// Whether this column was byte-equal to the TS CLI's at mint.  A column that is NOT
    /// `ts_comparable` is still frozen — as the native tier's own canonical value.  Once TS is gone a
    /// summation-order difference is no longer an excuse, so the freeze legitimately widens coverage
    /// past what the differential gate could ever assert.
    pub ts_comparable: bool,
}

/// Per-iteration scalars as 16-hex `f64::to_bits()`.  Redundant with a frozen `trace.tsv` for the
/// cells that freeze one — their job is to make a mismatch REPORT a ULP distance instead of two
/// decimal strings, and to carry the scalar question for cells that freeze no trace.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub struct Scalars {
    /// `log_likelihood` column of the trace, one 16-hex word per recorded row.
    #[serde(default)]
    pub log_likelihood_hex: Vec<String>,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct Minted {
    /// ISO date the cell was minted / last regenerated.
    pub date: String,
    /// `"ts-cli"` (TS-certified) | `"rust-regen"` (re-baselined after retirement — no longer
    /// TS-certified, and queryable as such).
    pub oracle: String,
    /// The repo HEAD the mint ran against.
    pub git_sha: String,
    /// ★ MANDATORY: the live differential jest suite + test that was GREEN at mint.  A cell cannot be
    /// minted without one — the freeze transcribes existing evidence, it does not create it.
    pub gate_at_mint: String,
    /// ★ MANDATORY non-empty.  Independent computations that corroborate this cell's answer, or the
    /// single entry `"ts-only"` for a cell with no independent oracle (⇒ `trust: "single-oracle"`).
    pub cross_checks: Vec<String>,
    /// The acceptance counters observed at mint, as text — the human-readable twin of `require`.
    pub non_vacuity_at_mint: String,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct HistoryEntry {
    pub date: String,
    pub reason: String,
    /// sha256 of the artifact set this entry replaced (`layer=sha` pairs, sorted).
    pub prior_artifacts: String,
    pub prior_build: BuildInfo,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct GoldenCell {
    pub schema: u32,
    pub id: String,
    pub question: Question,
    pub artifacts: Vec<Artifact>,
    #[serde(default)]
    pub scalars: Scalars,
    pub non_vacuity: Vec<MoveStat>,
    pub minted: Minted,
    pub build: BuildInfo,
    #[serde(default)]
    pub history: Vec<HistoryEntry>,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct MoveStat {
    pub name: String,
    pub accepted: u32,
    pub proposed: u32,
}

// ───────────────────────────────────────────────────────────── verdicts

/// The four outcomes.  Distinct variants so a caller cannot accidentally tally a stale fixture as a
/// regression, nor a regression as a stale fixture.
#[derive(Clone, Debug)]
pub enum Verdict {
    Ok,
    /// The harness is asking a DIFFERENT question than the cell was minted against.
    FixtureStale { id: String, fields: Vec<String> },
    /// Same question, different answer.  `layer` is the FIRST layer to break, in check order.
    EngineChanged { id: String, layer: String, detail: String },
    /// Index ↔ filesystem set mismatch.
    IndexDesync { detail: String },
    /// Refused at load: never certified, or minted outside the Audit tier.
    GoldenUntrusted { id: String, reason: String },
    /// ★ `kernel` family only: the answer is WRONG, measured against something that is NOT the engine.
    ///
    /// ⛔ A SEPARATE variant from [`Verdict::EngineChanged`] because the correct responses are
    /// OPPOSITE.  `ENGINE CHANGED` means "the answer moved; the golden cannot tell a fix from a bug" ⇒
    /// investigate, then revert or `regen --reason`.  `ENGINE INACCURATE` means "the answer is wrong
    /// against an independent high-precision reference" ⇒ **never** regen: there is no legitimate
    /// re-baseline of a mathematical truth, and the only correct responses are to fix the engine or to
    /// widen the bound WITH A NEW DERIVATION (itself a question change ⇒ `FIXTURE STALE` next run).
    /// Reusing `EngineChanged` would put a wrong answer one `--reason` away from being blessed — the
    /// dominant risk re-entering through the verdict enum.
    EngineInaccurate {
        id: String,
        probe: String,
        index: usize,
        label: String,
        fraction_of_bound: f64,
        detail: String,
    },
    /// A cell that DECLARES the engine is outside its bound today, naming where the item is tracked.
    /// Printed and COUNTED on every run (never silently green), exit 0 (never red forever).
    KnownDefect { id: String, tracked_as: String, fraction_of_bound: f64, detail: String },
    /// ★ The other half of the bidirectional assertion: a declared known defect that now PASSES.  The
    /// defect was fixed, so the DECLARATION is now the lie — a hard failure until it is removed.  This
    /// is what keeps "red by design" from being the thing that quietly rots.
    KnownDefectResolved { id: String, tracked_as: String, fraction_of_bound: f64 },
}

impl Verdict {
    pub fn is_ok(&self) -> bool {
        matches!(self, Verdict::Ok)
    }
    /// The one-line class name, for tallies.
    pub fn class(&self) -> &'static str {
        match self {
            Verdict::Ok => "OK",
            Verdict::FixtureStale { .. } => "FIXTURE STALE",
            Verdict::EngineChanged { .. } => "ENGINE CHANGED",
            Verdict::IndexDesync { .. } => "INDEX DESYNC",
            Verdict::GoldenUntrusted { .. } => "GOLDEN UNTRUSTED",
            Verdict::EngineInaccurate { .. } => "ENGINE INACCURATE",
            Verdict::KnownDefect { .. } => "KNOWN DEFECT",
            Verdict::KnownDefectResolved { .. } => "KNOWN DEFECT RESOLVED",
        }
    }

    /// A `KNOWN DEFECT` is a DECLARED, tracked, counted failure — it does not fail the tier (it would
    /// be red forever), but it is never reported as a pass either.
    pub fn is_declared_defect(&self) -> bool {
        matches!(self, Verdict::KnownDefect { .. })
    }
}

impl std::fmt::Display for Verdict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Verdict::Ok => write!(f, "OK"),
            Verdict::FixtureStale { id, fields } => write!(
                f,
                "FIXTURE STALE [{id}]: the harness is asking a DIFFERENT question than this golden was \
                 minted against — this is NOT an engine regression.\n  differing: {}\n  Fix the harness \
                 (or mint a new cell); do NOT regenerate this one.",
                fields.join("\n  differing: ")
            ),
            Verdict::EngineChanged { id, layer, detail } => write!(
                f,
                "ENGINE CHANGED [{id}]: same question, different answer.  First layer to break: \
                 {layer}.\n{detail}"
            ),
            Verdict::IndexDesync { detail } => write!(
                f,
                "INDEX DESYNC: INDEX.json and the cell files on disk describe different sets.  \
                 Deleting a frozen cell must FAIL, not silently pass with fewer cells.\n{detail}"
            ),
            Verdict::GoldenUntrusted { id, reason } => write!(
                f,
                "GOLDEN UNTRUSTED [{id}]: refused at load — {reason}.  A value nobody validated cannot \
                 be frozen, and a non-Audit float is not a cross-tier fact."
            ),
            Verdict::EngineInaccurate { id, probe, index, label, fraction_of_bound, detail } => write!(
                f,
                "ENGINE INACCURATE [{id}]: the {probe} kernel is WRONG against an INDEPENDENT \
                 high-precision reference — {fraction_of_bound:.3e}× the derived bound at entry \
                 {index} [{label}].\n{detail}\n  ⛔ DO NOT regenerate this cell.  There is no \
                 legitimate re-baseline of a mathematical truth: fix the engine, or widen the bound \
                 WITH A NEW DERIVATION (which is a question change, and will report FIXTURE STALE)."
            ),
            Verdict::KnownDefect { id, tracked_as, fraction_of_bound, detail } => write!(
                f,
                "KNOWN DEFECT [{id}]: the engine is outside this cell's bound by \
                 {fraction_of_bound:.3e}×, AS DECLARED.\n{detail}\n  tracked as: {tracked_as}\n  \
                 This is a declared, counted failure — not a pass, and not a regression."
            ),
            Verdict::KnownDefectResolved { id, tracked_as, fraction_of_bound } => write!(
                f,
                "KNOWN DEFECT RESOLVED [{id}]: this cell DECLARES a known defect, but the engine is now \
                 INSIDE its bound ({fraction_of_bound:.3} of it).  The defect was fixed, so the \
                 declaration is now the lie — DELETE the `known_defect` block from the cell (and \
                 close out the tracked item).\n  tracked as: {tracked_as}\n  ★ This failure is \
                 deliberate: it is the half of the bidirectional assertion that stops a red-by-design \
                 fixture from rotting into a permanent exception."
            ),
        }
    }
}

// ───────────────────────────────────────────────────────────── the canonical question digest

/// sha256 over the canonical bundle `argv ‖ exec_mode ‖ (token, file, sha256)*`.
///
/// PURE: depends only on the token-form argv (location-independent), the execution mode, and the
/// CONTENT of every input — never on where the checkout lives.
pub fn input_digest(argv: &[String], exec_mode: &str, inputs: &[InputDigest]) -> String {
    let mut h = Sha256::new();
    h.update(b"evolmoves-golden/1\n");
    h.update(b"argv\n");
    for a in argv {
        h.update(a.as_bytes());
        h.update(b"\n");
    }
    h.update(b"exec_mode\n");
    h.update(exec_mode.as_bytes());
    h.update(b"\ninputs\n");
    // Canonical order so a reordering of the spec's `inputs` list is not a question change.
    let mut sorted: Vec<&InputDigest> = inputs.iter().collect();
    sorted.sort_by(|a, b| a.token.cmp(&b.token));
    for i in sorted {
        h.update(i.token.as_bytes());
        h.update(b"\t");
        h.update(i.file.as_bytes());
        h.update(b"\t");
        h.update(i.sha256.as_bytes());
        h.update(b"\n");
    }
    h.hex()
}

// ───────────────────────────────────────────────────────────── loading

pub fn load_index(index_path: &Path) -> Result<(GoldenIndex, PathBuf), String> {
    let txt = std::fs::read_to_string(index_path)
        .map_err(|e| format!("read {}: {e}", index_path.display()))?;
    let idx: GoldenIndex = serde_json::from_str(&txt)
        .map_err(|e| format!("parse {}: {e}", index_path.display()))?;
    let root = index_path
        .parent()
        .ok_or_else(|| format!("{} has no parent directory", index_path.display()))?
        .to_path_buf();
    Ok((idx, root))
}

/// Load a cell AND apply the trust gates.  Returns `GoldenUntrusted` rather than a cell when the
/// fixture is not eligible to be believed.
pub fn load_cell(root: &Path, spec: &CellSpec) -> Result<GoldenCell, Verdict> {
    let p = root.join(&spec.file);
    let txt = std::fs::read_to_string(&p).map_err(|e| Verdict::IndexDesync {
        detail: format!(
            "cell '{}' is listed in INDEX.json but its file {} cannot be read: {e}",
            spec.id,
            p.display()
        ),
    })?;
    let cell: GoldenCell = serde_json::from_str(&txt).map_err(|e| Verdict::GoldenUntrusted {
        id: spec.id.clone(),
        reason: format!("the cell file {} does not parse: {e}", p.display()),
    })?;
    let bad = |reason: String| Verdict::GoldenUntrusted { id: spec.id.clone(), reason };
    if cell.id != spec.id {
        return Err(bad(format!("the file declares id {:?} but the index says {:?}", cell.id, spec.id)));
    }
    if cell.build.exec_mode != "Audit" {
        return Err(bad(format!(
            "build.exec_mode is {:?}, not \"Audit\" — the binary's DEFAULT tier is Throughput, whose \
             reassociated kernels are deliberately not cross-tier bit-identical, so minting requires \
             --reproducible",
            cell.build.exec_mode
        )));
    }
    if cell.question.exec_mode != "Audit" {
        return Err(bad(format!("question.exec_mode is {:?}, not \"Audit\"", cell.question.exec_mode)));
    }
    if cell.minted.gate_at_mint.trim().is_empty() {
        return Err(bad(
            "minted.gate_at_mint is empty — a cell may only freeze a value that a LIVE differential \
             gate was asserting green at mint"
                .into(),
        ));
    }
    if cell.minted.cross_checks.is_empty() {
        return Err(bad(
            "minted.cross_checks is empty — record the independent computations that corroborate this \
             answer, or the single entry \"ts-only\" together with trust: \"single-oracle\""
                .into(),
        ));
    }
    if cell.minted.cross_checks.iter().any(|c| c == "ts-only") && spec.trust != "single-oracle" {
        return Err(bad(format!(
            "cross_checks is [\"ts-only\"] (no independent oracle) but the index declares trust {:?}; \
             such cells must be tagged \"single-oracle\" so the weakest ones stay a countable list",
            spec.trust
        )));
    }
    if cell.artifacts.is_empty() {
        return Err(bad("artifacts is empty — there is nothing frozen".into()));
    }
    // Every layer the index DECLARES must actually be frozen.  Without this, a cell could declare four
    // layers and carry one, and `verify_cell` would skip the other three silently — i.e. a narrowed
    // freeze that still reports OK, which is the same silent-shrinkage failure as a deleted cell.
    for layer in &spec.layers {
        if !cell.artifacts.iter().any(|a| &a.layer == layer) {
            return Err(bad(format!(
                "the index declares layer {layer:?} but the cell freezes no artifact for it (frozen: {})",
                cell.artifacts.iter().map(|a| a.layer.as_str()).collect::<Vec<_>>().join(", ")
            )));
        }
    }
    Ok(cell)
}

/// INDEX ↔ filesystem set equality.  Mirrors the two dump drift-guards: the only defence against
/// silent shrinkage is an asserted set equality, so a DELETED cell must fail.
pub fn check_index_sync(root: &Path, idx: &GoldenIndex) -> Verdict {
    let mut problems: Vec<String> = Vec::new();
    let mut declared: Vec<String> = Vec::new();
    let mut ids: BTreeMap<&str, usize> = BTreeMap::new();
    for spec in &idx.cells {
        *ids.entry(spec.id.as_str()).or_insert(0) += 1;
        declared.push(spec.file.clone());
        if !root.join(&spec.file).is_file() {
            problems.push(format!("  declared but MISSING on disk: {} (cell {})", spec.file, spec.id));
        }
    }
    for (id, n) in ids {
        if n > 1 {
            problems.push(format!("  duplicate cell id in INDEX.json: {id} ({n}×)"));
        }
    }
    // Every frozen ARTIFACT file the surviving cells reference, so an orphan can be told from a
    // legitimate sibling.  (Without this, deleting a cell's `.json` AND its index entry while leaving
    // its `.out.sto` / `.trace.tsv` behind would pass — the same silent-shrinkage hole from the other
    // direction.)
    let mut referenced: Vec<String> = Vec::new();
    for spec in &idx.cells {
        if let Ok(cell) = load_cell(root, spec) {
            for a in &cell.artifacts {
                if let Some(f) = &a.file {
                    referenced.push(f.clone());
                }
            }
        }
    }
    // Any file under `cells/` that is neither a declared cell nor an artifact some cell references.
    let cells_dir = root.join("cells");
    let mut found: Vec<String> = Vec::new();
    collect_files(&cells_dir, &cells_dir, &mut found);
    for f in &found {
        let rel = format!("cells/{f}");
        if declared.iter().any(|d| d == &rel) || referenced.iter().any(|d| d == &rel) {
            continue;
        }
        problems.push(if rel.ends_with(".json") {
            format!(
                "  present on disk but NOT declared in INDEX.json: {rel} (an undeclared golden is \
                 asserted by nothing)"
            )
        } else {
            format!(
                "  ORPHANED frozen artifact: {rel} is referenced by no cell — a cell was deleted while \
                 its bytes were left behind"
            )
        });
    }
    if problems.is_empty() {
        Verdict::Ok
    } else {
        Verdict::IndexDesync { detail: problems.join("\n") }
    }
}

/// Every file under `dir`, as a `/`-separated path relative to `base`, in a deterministic order.
fn collect_files(base: &Path, dir: &Path, out: &mut Vec<String>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = rd.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.path());
    for e in entries {
        let p = e.path();
        if p.is_dir() {
            collect_files(base, &p, out);
        } else if let Ok(rel) = p.strip_prefix(base) {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

// ───────────────────────────────────────────────────────────── running a cell

/// What one run of a cell produced.
pub struct RunOutput {
    pub trajectory_digest: String,
    pub out_sto: Vec<u8>,
    pub trace_tsv: Vec<u8>,
    pub move_stats_tsv: Vec<u8>,
    pub inputs: Vec<InputDigest>,
    pub argv_rendered: Vec<String>,
}

impl RunOutput {
    /// Bytes of a named layer.
    pub fn layer(&self, layer: &str) -> Option<&[u8]> {
        match layer {
            "trajectory-digest" => Some(self.trajectory_digest.as_bytes()),
            "out.sto" => Some(&self.out_sto),
            "trace.tsv" => Some(&self.trace_tsv),
            "move-stats.tsv" => Some(&self.move_stats_tsv),
            _ => None,
        }
    }
    pub fn move_stats(&self) -> Vec<MoveStat> {
        parse_move_stats(&String::from_utf8_lossy(&self.move_stats_tsv))
    }
    /// `log_likelihood` column as 16-hex `f64::to_bits()`.
    pub fn log_likelihood_hex(&self) -> Vec<String> {
        trace_log_likelihood_hex(&String::from_utf8_lossy(&self.trace_tsv))
    }
}

/// Run one cell by SPAWNING the binary (the frozen artifact is the CLI's output, so the CLI is what
/// must be exercised — not an in-process engine call that would bypass every layer of glue).
///
/// `--reproducible` is prepended unconditionally: the Audit tier is the only one whose floats are a
/// cross-tier fact.
pub fn run_cell(bin: &Path, root: &Path, spec: &CellSpec, work: &Path) -> Result<RunOutput, String> {
    let mut inputs: Vec<InputDigest> = Vec::new();
    for ir in &spec.inputs {
        let p = root.join(&ir.file);
        let bytes = std::fs::read(&p).map_err(|e| format!("read input {}: {e}", p.display()))?;
        inputs.push(InputDigest {
            token: ir.token.clone(),
            file: ir.file.clone(),
            sha256: sha256_hex(&bytes),
        });
    }
    let out_p = work.join("out.sto");
    let trace_p = work.join("trace.tsv");
    let hash_p = work.join("trajectory.hash");
    let stats_p = work.join("move-stats.tsv");

    let mut argv: Vec<String> = Vec::with_capacity(spec.argv.len() + 1);
    argv.push("--reproducible".to_string());
    for tok in &spec.argv {
        argv.push(match tok.as_str() {
            "{{out}}" => path_str(&out_p),
            "{{trace}}" => path_str(&trace_p),
            "{{hash}}" => path_str(&hash_p),
            "{{stats}}" => path_str(&stats_p),
            t if t.starts_with("{{in:") && t.ends_with("}}") => {
                let name = &t[5..t.len() - 2];
                let ir = spec
                    .inputs
                    .iter()
                    .find(|i| i.token == name)
                    .ok_or_else(|| format!("cell {}: argv references {{{{in:{name}}}}} but no such input is declared", spec.id))?;
                path_str(&root.join(&ir.file))
            }
            t => t.to_string(),
        });
    }

    let out = std::process::Command::new(bin)
        .args(&argv)
        .output()
        .map_err(|e| format!("spawn {}: {e}", bin.display()))?;
    if !out.status.success() {
        return Err(format!(
            "cell {} exited {:?}\n  argv: {}\n  stderr: {}",
            spec.id,
            out.status.code(),
            argv.join(" "),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let rd = |p: &Path| -> Vec<u8> { std::fs::read(p).unwrap_or_default() };
    Ok(RunOutput {
        trajectory_digest: String::from_utf8_lossy(&rd(&hash_p)).trim().to_string(),
        out_sto: rd(&out_p),
        trace_tsv: rd(&trace_p),
        move_stats_tsv: rd(&stats_p),
        inputs,
        argv_rendered: argv,
    })
}

fn path_str(p: &Path) -> String {
    p.to_string_lossy().to_string()
}

// ───────────────────────────────────────────────────────────── verifying a cell

/// The layer check order: most discriminating first.  Measured — see the module docs: `out.sto` is
/// blind to an ExecMode change on 4/4 cells of the first tranche, the trajectory digest catches all 4.
pub const LAYER_ORDER: [&str; 4] = ["trajectory-digest", "trace.tsv", "out.sto", "move-stats.tsv"];

/// Verify one cell.  STALENESS IS CHECKED BEFORE THE BINARY IS EVEN RUN, so a changed question can
/// never be reported as a regression.
pub fn verify_cell(bin: &Path, root: &Path, spec: &CellSpec, work: &Path) -> Verdict {
    let cell = match load_cell(root, spec) {
        Ok(c) => c,
        Err(v) => return v,
    };

    // ── (1) STALENESS, from the spec + the inputs on disk, before running anything.
    let mut inputs: Vec<InputDigest> = Vec::new();
    for ir in &spec.inputs {
        let p = root.join(&ir.file);
        match std::fs::read(&p) {
            Ok(b) => inputs.push(InputDigest {
                token: ir.token.clone(),
                file: ir.file.clone(),
                sha256: sha256_hex(&b),
            }),
            Err(e) => {
                return Verdict::FixtureStale {
                    id: spec.id.clone(),
                    fields: vec![format!("input {} is unreadable ({e})", p.display())],
                }
            }
        }
    }
    let here = input_digest(&spec.argv, "Audit", &inputs);
    if here != cell.question.input_digest {
        return Verdict::FixtureStale {
            id: spec.id.clone(),
            fields: stale_fields(&cell.question, &spec.argv, "Audit", &inputs),
        };
    }

    // ── (2) run and compare, layer by layer, in LAYER_ORDER.
    let run = match run_cell(bin, root, spec, work) {
        Ok(r) => r,
        Err(e) => {
            return Verdict::EngineChanged {
                id: spec.id.clone(),
                layer: "spawn".into(),
                detail: format!(
                    "  the cell no longer RUNS (it exited nonzero / the binary is missing); the frozen \
                     question is unchanged, so this is a behaviour change, not a stale fixture.\n  {e}"
                ),
            }
        }
    };
    for layer in LAYER_ORDER {
        let Some(a) = cell.artifacts.iter().find(|a| a.layer == layer) else { continue };
        if !spec.layers.iter().any(|l| l == layer) {
            continue;
        }
        let golden: Vec<u8> = match (&a.file, &a.value) {
            (Some(f), _) => match std::fs::read(root.join(f)) {
                Ok(b) => b,
                Err(e) => {
                    return Verdict::IndexDesync {
                        detail: format!("  cell {} layer {layer}: frozen bytes {f} unreadable: {e}", spec.id),
                    }
                }
            },
            (None, Some(v)) => v.as_bytes().to_vec(),
            (None, None) => {
                return Verdict::GoldenUntrusted {
                    id: spec.id.clone(),
                    reason: format!("layer {layer} has neither a `file` nor an inline `value`"),
                }
            }
        };
        if sha256_hex(&golden) != a.sha256 {
            return Verdict::GoldenUntrusted {
                id: spec.id.clone(),
                reason: format!(
                    "layer {layer}: the frozen bytes do not match the sha256 recorded in the cell \
                     ({} on disk vs {} declared) — the fixture has been edited out from under its own \
                     digest",
                    sha256_hex(&golden),
                    a.sha256
                ),
            };
        }
        let Some(current) = run.layer(layer) else { continue };
        if current != golden.as_slice() {
            return Verdict::EngineChanged {
                id: spec.id.clone(),
                layer: layer.into(),
                detail: layer_diff_report(layer, &golden, current, &cell, &run),
            };
        }
    }

    // ── (3) NON-VACUITY, re-measured.  A cell that stopped exercising its subject is a FAILING cell.
    let stats = run.move_stats();
    let get = |name: &str| stats.iter().find(|s| s.name == name).cloned();
    for want in &spec.require.proposed {
        match get(want) {
            Some(s) if s.proposed > 0 => {}
            other => {
                return Verdict::EngineChanged {
                    id: spec.id.clone(),
                    layer: "non-vacuity".into(),
                    detail: format!(
                        "  the move {want:?} was PROPOSED 0 times, but this cell exists to exercise it \
                         (observed: {other:?}).\n  A frozen golden that exercises nothing passes \
                         forever; that is why this is a failure and not a warning.\n  all counters: {}",
                        fmt_stats(&stats)
                    ),
                }
            }
        }
    }
    for want in &spec.require.accepted {
        match get(want) {
            Some(s) if s.accepted > 0 => {}
            other => {
                return Verdict::EngineChanged {
                    id: spec.id.clone(),
                    layer: "non-vacuity".into(),
                    detail: format!(
                        "  the move {want:?} was ACCEPTED 0 times (observed: {other:?}).  A topology/align \
                         mover that never accepts has not exercised the path this cell freezes.\n  all \
                         counters: {}",
                        fmt_stats(&stats)
                    ),
                }
            }
        }
    }
    if spec.require.term_operator_proposed_at_least > 0 {
        let t = get("termOperator").map(|s| s.proposed).unwrap_or(0);
        if t < spec.require.term_operator_proposed_at_least {
            return Verdict::EngineChanged {
                id: spec.id.clone(),
                layer: "non-vacuity".into(),
                detail: format!(
                    "  term-operator proposals = {t}, required ≥ {} — this cell's OWNER move never ran.\n  \
                     all counters: {}",
                    spec.require.term_operator_proposed_at_least,
                    fmt_stats(&stats)
                ),
            };
        }
    }
    Verdict::Ok
}

fn fmt_stats(stats: &[MoveStat]) -> String {
    stats
        .iter()
        .map(|s| format!("{}={}/{}", s.name, s.accepted, s.proposed))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Name the fields that make the question different.  This is what keeps a stale fixture from being
/// mistaken for a regression: the message says WHICH field moved, in both directions.
fn stale_fields(q: &Question, argv: &[String], exec_mode: &str, inputs: &[InputDigest]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if q.exec_mode != exec_mode {
        out.push(format!("exec_mode: golden asks {:?}, harness supplies {:?}", q.exec_mode, exec_mode));
    }
    if q.argv != argv {
        // Pairwise so a one-token change (a seed, an iteration count) is named rather than dumping
        // two whole command lines.
        let n = q.argv.len().max(argv.len());
        let mut named = 0;
        for i in 0..n {
            let a = q.argv.get(i).map(String::as_str).unwrap_or("<absent>");
            let b = argv.get(i).map(String::as_str).unwrap_or("<absent>");
            if a != b {
                // The preceding token is the flag, when there is one.
                let flag = q
                    .argv
                    .get(i.wrapping_sub(1))
                    .filter(|_| i > 0)
                    .map(String::as_str)
                    .unwrap_or("");
                let label = if flag.starts_with('-') { flag.trim_start_matches('-') } else { "argv" };
                out.push(format!("{label}: golden asks {a:?}, harness supplies {b:?} (argv[{i}])"));
                named += 1;
            }
        }
        if named == 0 {
            out.push(format!("argv: golden {:?} vs harness {:?}", q.argv, argv));
        }
    }
    for g in &q.inputs {
        match inputs.iter().find(|i| i.token == g.token) {
            Some(h) if h.sha256 != g.sha256 => out.push(format!(
                "input {:?} ({}): golden sha256 {}…, on disk {}… — the INPUT FILE changed, so this is a \
                 different question",
                g.token,
                g.file,
                &g.sha256[..12],
                &h.sha256[..12]
            )),
            None => out.push(format!("input {:?} is declared by the golden but absent from the spec", g.token)),
            _ => {}
        }
    }
    for h in inputs {
        if !q.inputs.iter().any(|g| g.token == h.token) {
            out.push(format!("input {:?} is supplied by the harness but not by the golden", h.token));
        }
    }
    if out.is_empty() {
        out.push("the canonical bundle digest differs but no field-level difference was found — the \
                  digest function itself has changed (bump the schema and re-mint)"
            .into());
    }
    out
}

/// The byte-mismatch report.  Names the first differing line/byte; for a float column, reports BOTH
/// hex forms and the ULP distance, because ~1e-14 in this project is a canary for an unported fast
/// path and 1 ULP vs 10^6 ULP is the difference between "chase it" and "shrug".  Also prints the
/// golden-vs-current provenance blocks — as CANDIDATE causes only (no sensitivity to any of those
/// fields has been demonstrated; see `cli::build_info`).
fn layer_diff_report(layer: &str, golden: &[u8], current: &[u8], cell: &GoldenCell, run: &RunOutput) -> String {
    let mut s = String::new();
    let g = String::from_utf8_lossy(golden);
    let c = String::from_utf8_lossy(current);
    s.push_str(&format!(
        "  golden: {} bytes sha256 {}\n  current: {} bytes sha256 {}\n",
        golden.len(),
        sha256_hex(golden),
        current.len(),
        sha256_hex(current)
    ));
    if layer == "trajectory-digest" {
        s.push_str(&format!(
            "  golden digest {} vs current {}\n  This layer folds per-move (move_type ‖ log_hr bits ‖ \
             accepted) and the full MT state, so it is sensitive to a change that flips NO accept — \
             which is exactly the case where out.sto stays byte-identical.\n",
            g.trim(),
            c.trim()
        ));
    } else {
        // First differing line, with the ULP distance on the log_likelihood column when that is what moved.
        let gl: Vec<&str> = g.lines().collect();
        let cl: Vec<&str> = c.lines().collect();
        if gl.len() != cl.len() {
            s.push_str(&format!("  line count: golden {} vs current {}\n", gl.len(), cl.len()));
        }
        for i in 0..gl.len().min(cl.len()) {
            if gl[i] != cl[i] {
                s.push_str(&format!("  first differing line {}:\n    golden : {}\n    current: {}\n", i + 1, gl[i], cl[i]));
                if layer == "trace.tsv" && i > 0 {
                    let gh = cell.scalars.log_likelihood_hex.get(i - 1).cloned();
                    let ch = run.log_likelihood_hex().get(i - 1).cloned();
                    if let (Some(gh), Some(ch)) = (gh, ch) {
                        if gh != ch {
                            s.push_str(&format!(
                                "    log_likelihood: golden bits 0x{gh} vs current 0x{ch}  (ULP distance {})\n",
                                ulp_distance_hex(&gh, &ch)
                            ));
                        }
                    }
                }
                break;
            }
        }
    }
    let cur_build = BuildInfo::current();
    let diff = cell.build.differing_fields(&cur_build);
    if diff.is_empty() {
        s.push_str("  toolchain provenance: IDENTICAL to the mint, so the change is in the engine, not the build.\n");
    } else {
        s.push_str(&format!(
            "  ⚠ toolchain provenance differs in: {}.  These are CANDIDATE causes only — the \
             provenance block is deliberately excluded from the comparison and no sensitivity of the \
             Audit-tier floats to any of these fields has been demonstrated (detgemm fixes the IEEE op \
             order; detm fixes the libm).  Investigate the engine first.\n    golden : {}\n    current: {}\n",
            diff.join(", "),
            serde_json::to_string(&cell.build).unwrap_or_default(),
            serde_json::to_string(&cur_build).unwrap_or_default()
        ));
    }
    s
}

/// Signed-magnitude ULP distance between two 16-hex `f64::to_bits()` words, saturating.
pub fn ulp_distance_hex(a_hex: &str, b_hex: &str) -> u64 {
    let p = |h: &str| -> Option<i64> {
        let bits = u64::from_str_radix(h, 16).ok()?;
        // Map to a monotone ordering so the integer difference is the ULP count across zero.
        Some(if bits & (1u64 << 63) != 0 {
            // Negative: reflect.
            -((bits & !(1u64 << 63)) as i64)
        } else {
            bits as i64
        })
    };
    match (p(a_hex), p(b_hex)) {
        (Some(a), Some(b)) => a.abs_diff(b),
        _ => u64::MAX,
    }
}

// ───────────────────────────────────────────────────────────── move-stats + trace parsing

/// Parse a `--move-stats` TSV (rendered by [`crate::runner::render_acceptance_tsv`]) back into the
/// counters the non-vacuity requirements are asserted against.
pub fn parse_move_stats(tsv: &str) -> Vec<MoveStat> {
    tsv.lines()
        .skip(1)
        .filter_map(|l| {
            let mut it = l.split('\t');
            let name = it.next()?.to_string();
            let accepted = it.next()?.parse().ok()?;
            let proposed = it.next()?.parse().ok()?;
            Some(MoveStat { name, accepted, proposed })
        })
        .collect()
}

/// The `log_likelihood` column (index 1) of a trace TSV, as 16-hex `f64::to_bits()`.
///
/// The decimal in the file is parsed ONCE here; freezing the hex removes the luck from the existing
/// `parseFloat(...)` + `expect(maxΔ).toBe(0)` comparison, which is bit-exact only because the decimal
/// round-trips.
pub fn trace_log_likelihood_hex(tsv: &str) -> Vec<String> {
    tsv.lines()
        .skip(1)
        .filter_map(|l| l.split('\t').nth(1))
        .map(|v| format!("{:016x}", v.parse::<f64>().unwrap_or(f64::NAN).to_bits()))
        .collect()
}

// ───────────────────────────────────────────────────────────── writing (mint / regen)

/// How a cell is being written.  The two operations share ONE writer (so the schema has a single
/// implementation and cannot drift between a TS driver and the Rust verifier) but stamp DIFFERENT
/// provenance, which is what keeps them from being conflated.
pub enum WriteMode {
    /// Certify against the TypeScript CLI.  `ts_output` is the TS CLI's own `-o` bytes and
    /// `ts_trace` its `--trace` bytes; the writer REFUSES unless they equal the native bytes it is
    /// about to freeze.  The certification is therefore a checked fact, not a claim.
    Mint {
        ts_output: Vec<u8>,
        ts_trace: Option<Vec<u8>>,
        gate_at_mint: String,
        cross_checks: Vec<String>,
        git_sha: String,
        date: String,
    },
    /// Intentional re-baseline after retirement.  `reason` is mandatory; the prior bytes' digests and
    /// the prior build block are appended to `history[]`, and `oracle` flips to `"rust-regen"`.
    Regen { reason: String, git_sha: String, date: String },
}

/// Build (and write) a cell file + its frozen artifact bytes under `root`.
///
/// Returns the artifact digests written, for the caller to report.
pub fn write_cell(
    root: &Path,
    spec: &CellSpec,
    run: &RunOutput,
    mode: WriteMode,
    prior: Option<&GoldenCell>,
) -> Result<GoldenCell, String> {
    // ── the certification gate: for a mint, the native bytes MUST equal the TS CLI's.
    let (oracle, gate, checks, git_sha, date, mut history) = match &mode {
        WriteMode::Mint { ts_output, ts_trace, gate_at_mint, cross_checks, git_sha, date } => {
            if gate_at_mint.trim().is_empty() {
                return Err("mint refused: --gate is mandatory — a cell may only freeze a value a LIVE \
                            differential gate was asserting green"
                    .into());
            }
            if cross_checks.is_empty() {
                return Err("mint refused: --cross-check is mandatory (use `ts-only` with trust \
                            single-oracle when there is no independent oracle)"
                    .into());
            }
            if ts_output != &run.out_sto {
                return Err(format!(
                    "mint refused for {}: the TS CLI's output is NOT byte-identical to the native \
                     output this mint would freeze (TS {} bytes sha256 {}, native {} bytes sha256 {}).  \
                     A cell that cannot be shown equal to TS cannot be minted — that is the defence \
                     against quietly blessing a native-only answer.",
                    spec.id,
                    ts_output.len(),
                    sha256_hex(ts_output),
                    run.out_sto.len(),
                    sha256_hex(&run.out_sto)
                ));
            }
            if let Some(tt) = ts_trace {
                if tt != &run.trace_tsv {
                    return Err(format!(
                        "mint refused for {}: the TS CLI's TRACE is not byte-identical to the native \
                         trace (TS sha256 {}, native sha256 {}).",
                        spec.id,
                        sha256_hex(tt),
                        sha256_hex(&run.trace_tsv)
                    ));
                }
            }
            (
                "ts-cli".to_string(),
                gate_at_mint.clone(),
                cross_checks.clone(),
                git_sha.clone(),
                date.clone(),
                prior.map(|p| p.history.clone()).unwrap_or_default(),
            )
        }
        WriteMode::Regen { reason, git_sha, date } => {
            if reason.trim().is_empty() {
                return Err("regen refused: --reason is mandatory.  You may re-baseline, but not \
                            silently."
                    .into());
            }
            let p = prior.ok_or_else(|| {
                format!("regen refused for {}: there is no existing cell to re-baseline (use mint)", spec.id)
            })?;
            let mut h = p.history.clone();
            let mut pairs: Vec<String> =
                p.artifacts.iter().map(|a| format!("{}={}", a.layer, a.sha256)).collect();
            pairs.sort();
            h.push(HistoryEntry {
                date: date.clone(),
                reason: reason.clone(),
                prior_artifacts: pairs.join(" "),
                prior_build: p.build.clone(),
            });
            // ★ `oracle` flips, so a decayed cell is QUERYABLE: it is no longer TS-certified.
            ("rust-regen".to_string(), p.minted.gate_at_mint.clone(), p.minted.cross_checks.clone(), git_sha.clone(), date.clone(), h)
        }
    };
    // Bounded, keeping the MOST RECENT entries (git is the unbounded record).  `truncate` would keep
    // the OLDEST, which is the wrong end of an append-only decay log.
    if history.len() > 64 {
        history.drain(..history.len() - 64);
    }

    let cell_path = root.join(&spec.file);
    let dir = cell_path.parent().ok_or_else(|| format!("{} has no parent", cell_path.display()))?;
    std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let stem = cell_path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("{} has no file stem", cell_path.display()))?
        .to_string();

    // ── the frozen artifacts.  `trajectory-digest` is 16 chars ⇒ inline; the rest are sibling files.
    let mut artifacts: Vec<Artifact> = Vec::new();
    for layer in LAYER_ORDER {
        if !spec.layers.iter().any(|l| l == layer) {
            continue;
        }
        let bytes = run.layer(layer).ok_or_else(|| format!("unknown layer {layer}"))?.to_vec();
        if bytes.is_empty() {
            return Err(format!(
                "cell {} declares layer {layer} but the run produced NO bytes for it — the argv is \
                 probably missing the corresponding `{{{{out}}}}`/`{{{{trace}}}}`/`{{{{hash}}}}`/\
                 `{{{{stats}}}}` token",
                spec.id
            ));
        }
        let certified_by = match layer {
            // `-o` and `--trace` are compared to the TS CLI's own output by the mint gate above.
            "out.sto" | "trace.tsv" if matches!(mode, WriteMode::Mint { .. }) => "ts-cli",
            // ★ NATIVE-ONLY artifacts.  The TS CLI has no `--trajectory-hash` or `--move-stats`
            // counterpart, so the mint CANNOT and does not claim TS certification for them.  Their
            // cross-tier anchor is `native-cli-trajectory-hash.test.ts` (native == wasm per move) and,
            // for the counters, the TS acceptance table recorded in `minted.non_vacuity_at_mint`.
            "trajectory-digest" | "move-stats.tsv" => "native-self",
            _ => "rust-regen",
        }
        .to_string();
        let (file, value) = if layer == "trajectory-digest" {
            (None, Some(String::from_utf8_lossy(&bytes).trim().to_string()))
        } else {
            let ext = layer.rsplit('.').next().unwrap_or("txt");
            let base = layer.trim_end_matches(&format!(".{ext}"));
            let name = format!("{stem}.{base}.{ext}");
            std::fs::write(dir.join(&name), &bytes)
                .map_err(|e| format!("write {}: {e}", dir.join(&name).display()))?;
            let rel = cell_path
                .parent()
                .and_then(|p| p.strip_prefix(root).ok())
                .map(|p| format!("{}/{name}", p.to_string_lossy().replace('\\', "/")))
                .unwrap_or(name);
            (Some(rel), None)
        };
        let frozen = value.as_ref().map(|v| v.as_bytes().to_vec()).unwrap_or(bytes.clone());
        artifacts.push(Artifact {
            layer: layer.to_string(),
            file,
            value,
            sha256: sha256_hex(&frozen),
            bytes: frozen.len(),
            certified_by,
            columns: if layer == "trace.tsv" {
                trace_column_policy(&String::from_utf8_lossy(&run.trace_tsv))
            } else {
                Vec::new()
            },
        });
    }

    let stats = run.move_stats();
    let cell = GoldenCell {
        schema: 1,
        id: spec.id.clone(),
        question: Question {
            argv: spec.argv.clone(),
            exec_mode: "Audit".into(),
            inputs: run.inputs.clone(),
            input_digest: input_digest(&spec.argv, "Audit", &run.inputs),
        },
        artifacts,
        scalars: Scalars { log_likelihood_hex: run.log_likelihood_hex() },
        non_vacuity: stats.clone(),
        minted: Minted {
            date,
            oracle,
            git_sha,
            gate_at_mint: gate,
            cross_checks: checks,
            non_vacuity_at_mint: fmt_stats(&stats),
        },
        build: BuildInfo::current(),
        history,
    };
    let js = serde_json::to_string_pretty(&cell).map_err(|e| format!("serialize cell: {e}"))?;
    std::fs::write(&cell_path, format!("{js}\n"))
        .map_err(|e| format!("write {}: {e}", cell_path.display()))?;
    Ok(cell)
}

/// The per-column policy of a native trace TSV, derived from its own header.
///
/// ⛔ MEASURED, not assumed.  The design this implements warned that `wall_clock_ms` would be
/// nondeterministic and make the tier flaky.  It is not: the native writer emits a literal
/// `0\t0\t0` for `tree_distance` / `alignment_distance` / `wall_clock_ms`, and the TS CLI's trace is
/// byte-identical to it on every cell of the first tranche — so all eight columns are frozen AND
/// `ts_comparable`.  The field exists so that the policy is DATA (`native-cli-tkfdp` declares two
/// columns non-comparable in a buried prose comment) and so a future cell with a genuinely
/// non-comparable column can say so in the fixture rather than in a comment.
fn trace_column_policy(tsv: &str) -> Vec<ColumnPolicy> {
    let Some(header) = tsv.lines().next() else { return Vec::new() };
    header
        .split('\t')
        .enumerate()
        .map(|(index, name)| ColumnPolicy {
            index,
            name: name.trim().to_string(),
            policy: "frozen".into(),
            ts_comparable: true,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_digest_is_order_and_location_independent() {
        let argv = vec!["mcmc".to_string(), "--seed".to_string(), "42".to_string()];
        let a = InputDigest { token: "a".into(), file: "inputs/x/a.sto".into(), sha256: "aa".into() };
        let b = InputDigest { token: "b".into(), file: "inputs/y/b.json".into(), sha256: "bb".into() };
        assert_eq!(
            input_digest(&argv, "Audit", &[a.clone(), b.clone()]),
            input_digest(&argv, "Audit", &[b, a]),
            "reordering the inputs list must not change the question"
        );
    }

    #[test]
    fn input_digest_moves_with_every_question_field() {
        let argv = vec!["mcmc".to_string(), "--seed".to_string(), "42".to_string()];
        let i = vec![InputDigest { token: "a".into(), file: "f".into(), sha256: "aa".into() }];
        let base = input_digest(&argv, "Audit", &i);
        let seed7 = vec!["mcmc".to_string(), "--seed".to_string(), "7".to_string()];
        assert_ne!(base, input_digest(&seed7, "Audit", &i), "a seed change must be a question change");
        assert_ne!(base, input_digest(&argv, "Throughput", &i), "exec_mode is part of the question");
        let i2 = vec![InputDigest { token: "a".into(), file: "f".into(), sha256: "zz".into() }];
        assert_ne!(base, input_digest(&argv, "Audit", &i2), "input CONTENT is part of the question");
    }

    /// A one-token seed change must be NAMED as `seed`, not dumped as two command lines — that is what
    /// keeps a stale fixture from reading like a regression.
    #[test]
    fn stale_fields_names_the_seed() {
        let q = Question {
            argv: vec!["mcmc".into(), "--seed".into(), "42".into()],
            exec_mode: "Audit".into(),
            inputs: vec![],
            input_digest: "x".into(),
        };
        let f = stale_fields(&q, &["mcmc".into(), "--seed".into(), "7".into()], "Audit", &[]);
        assert_eq!(f.len(), 1, "{f:?}");
        assert!(f[0].starts_with("seed: golden asks \"42\", harness supplies \"7\""), "{f:?}");
    }

    #[test]
    fn ulp_distance_is_one_for_adjacent_doubles() {
        let x = -114.726_786_491_263_01f64;
        let y = f64::from_bits(x.to_bits() + 1);
        assert_eq!(ulp_distance_hex(&format!("{:016x}", x.to_bits()), &format!("{:016x}", y.to_bits())), 1);
        // Across zero, the reflected ordering keeps the count small rather than ~2^63.
        let a = f64::from_bits(1); // smallest positive subnormal
        let b = -a;
        assert_eq!(ulp_distance_hex(&format!("{:016x}", a.to_bits()), &format!("{:016x}", b.to_bits())), 2);
    }

    #[test]
    fn move_stats_round_trip() {
        let mut s = crate::runner::AcceptanceSummary { iterations: 20, ..Default::default() };
        s.builtin.insert("reattachMtm".into(), [4, 7]);
        s.builtin.insert("alignSubtree".into(), [1, 5]);
        s.term_operator = [0, 1];
        let tsv = crate::runner::render_acceptance_tsv(&s);
        // BTreeMap ⇒ alphabetical, so the rendering is order-deterministic.
        assert!(tsv.starts_with("move\taccepted\tproposed\nalignSubtree\t1\t5\nreattachMtm\t4\t7\n"), "{tsv}");
        let back = parse_move_stats(&tsv);
        assert!(back.contains(&MoveStat { name: "reattachMtm".into(), accepted: 4, proposed: 7 }));
        assert!(back.contains(&MoveStat { name: "termOperator".into(), accepted: 0, proposed: 1 }));
    }

    #[test]
    fn trace_log_likelihood_hex_reads_the_second_column() {
        let tsv = "iteration\tlog_likelihood\tx\n1\t-114.5\t0\n2\t-113.25\t0\n";
        assert_eq!(
            trace_log_likelihood_hex(tsv),
            vec![format!("{:016x}", (-114.5f64).to_bits()), format!("{:016x}", (-113.25f64).to_bits())]
        );
    }

    /// ★ THE MINT GATE — the single most important defence against the dominant risk (freezing a wrong
    /// value).  `write_cell` must REFUSE unless the TS bytes it is handed equal the native bytes it is
    /// about to freeze, so the certification is a checked fact rather than a claim the TS-side driver
    /// can assert into existence by passing a flag.  Gated here as a pure unit test (no spawn) so it
    /// cannot regress unnoticed; the CLI path is the same `write_cell`.
    #[test]
    fn mint_refuses_unless_the_ts_bytes_match_and_the_certification_is_present() {
        let dir = std::env::temp_dir().join(format!("evm-mintgate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("cells/mcmc")).expect("mkdir");

        let spec = CellSpec {
            id: "mcmc/unit".into(),
            family: "mcmc".into(),
            file: "cells/mcmc/unit.json".into(),
            argv: vec!["mcmc".into()],
            inputs: vec![],
            layers: vec!["out.sto".into()],
            require: NonVacuity::default(),
            probe: None,
            trust: "single-oracle".into(),
            note: String::new(),
        };
        let run = RunOutput {
            trajectory_digest: "0123456789abcdef".into(),
            out_sto: b"# STOCKHOLM 1.0\nA ACGT\n//\n".to_vec(),
            trace_tsv: Vec::new(),
            move_stats_tsv: b"move\taccepted\tproposed\n".to_vec(),
            inputs: vec![],
            argv_rendered: vec![],
        };
        let mint = |ts: &[u8], gate: &str, checks: Vec<String>| {
            write_cell(
                &dir,
                &spec,
                &run,
                WriteMode::Mint {
                    ts_output: ts.to_vec(),
                    ts_trace: None,
                    gate_at_mint: gate.into(),
                    cross_checks: checks,
                    git_sha: "sha".into(),
                    date: "2026-10-30".into(),
                },
                None,
            )
        };
        let ok_checks = || vec!["ts-only".to_string()];

        // (a) the TS bytes DIFFER ⇒ refused, and the message says why.
        let e = mint(b"different bytes", "suite :: test", ok_checks()).expect_err("must refuse");
        assert!(e.contains("NOT byte-identical"), "{e}");
        assert!(e.contains("cannot be minted"), "{e}");
        // (b) no gate ⇒ refused.
        let e = mint(&run.out_sto, "   ", ok_checks()).expect_err("must refuse");
        assert!(e.contains("--gate is mandatory"), "{e}");
        // (c) no cross-checks ⇒ refused.
        let e = mint(&run.out_sto, "suite :: test", vec![]).expect_err("must refuse");
        assert!(e.contains("--cross-check is mandatory"), "{e}");
        // (d) a refused mint must have written NOTHING.
        assert!(!dir.join(&spec.file).exists(), "a refused mint must not write the cell");
        // (e) the matching case succeeds and is stamped ts-cli.
        let cell = mint(&run.out_sto, "suite :: test", ok_checks()).expect("must mint");
        assert_eq!(cell.minted.oracle, "ts-cli");
        assert_eq!(cell.question.exec_mode, "Audit");
        assert_eq!(cell.artifacts.len(), 1);
        assert_eq!(cell.artifacts[0].certified_by, "ts-cli");

        // (f) REGEN is a different operation: `--reason` is mandatory and the oracle decays.
        let e = write_cell(
            &dir,
            &spec,
            &run,
            WriteMode::Regen { reason: " ".into(), git_sha: "s".into(), date: "d".into() },
            Some(&cell),
        )
        .expect_err("must refuse");
        assert!(e.contains("--reason is mandatory"), "{e}");
        let re = write_cell(
            &dir,
            &spec,
            &run,
            WriteMode::Regen { reason: "intentional".into(), git_sha: "s".into(), date: "d".into() },
            Some(&cell),
        )
        .expect("regen");
        assert_eq!(re.minted.oracle, "rust-regen", "a re-baselined cell is no longer TS-certified");
        assert_eq!(re.history.len(), 1, "the re-baseline must leave a record");
        assert!(re.history[0].prior_artifacts.contains("out.sto="), "{:?}", re.history[0]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The verdict classes must stay distinct — the whole design rests on a regen not being able to
    /// dress itself up as a stale fixture.
    #[test]
    fn verdict_classes_are_distinct() {
        let all = [
            Verdict::Ok.class(),
            Verdict::FixtureStale { id: "x".into(), fields: vec![] }.class(),
            Verdict::EngineChanged { id: "x".into(), layer: "y".into(), detail: String::new() }.class(),
            Verdict::IndexDesync { detail: String::new() }.class(),
            Verdict::GoldenUntrusted { id: "x".into(), reason: String::new() }.class(),
        ];
        let mut sorted = all.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), all.len(), "verdict classes must be distinct: {all:?}");
    }
}
