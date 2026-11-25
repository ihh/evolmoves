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
//! ## The REFUSAL family, and WHAT IT IS BLIND TO — written down, because nothing else states it
//! A refusal cell freezes `exit-code` (byte-exact) plus `stderr.txt` (RECORDED: stored and sha-guarded,
//! never byte-compared, because a message copy-edit across ~330 `die()` sites is a legitimate change
//! that must not read as `ENGINE CHANGED`).  Its assertion is therefore: *one integer, plus a declared
//! needle set, plus the mandatory absence of `"panicked at"`.*
//!
//! ⛔ **Which means it CANNOT see, and no reader should assume otherwise:**
//! * **SIDE EFFECTS.**  A refused run that nonetheless wrote a partial `-o` file, left a checkpoint
//!   behind, or created its output directory is INDISTINGUISHABLE from a clean refusal here.  A cell
//!   that cares must freeze the sink as a layer, or declare a `layer-absent` content check over it.
//! * **The REST of the message.**  Only the declared needles are asserted; a refusal could grow a
//!   second, wrong sentence and still pass.  That is the deliberate price of `recorded`, and the drift
//!   is COUNTED (`recorded-differs:` in the verify report) rather than hidden.
//! * **WHY the reference refused.**  For a shared refusal the only cross-tier evidence is the exit code
//!   plus `minted.ts_stderr_needles` — needles measured in the reference's own stderr.  Nothing asserts
//!   the two tiers refused for the same reason beyond those strings.
//! * **ANYTHING NUMERIC.**  A refusal fires at config time, so there is no chain, no digest, no trace —
//!   which is also why the `mcmc` family's ExecMode control is SCOPED to chain cells (an ExecMode change
//!   cannot move a config-time guard, by construction) rather than extended to these.
//!
//! ⚠ And the TIER PAIR, stated per T-14: a refusal cell compares **the native binary now** against
//! **the native binary at mint**, with the reference's agreement recorded ONCE at mint and never
//! re-measured.  It is not a differential gate and must not be read as one.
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
    /// location-independent and the same cell verifies from any checkout: `{{in:<name>}}` → an input
    /// copied under `inputs/`; a SINK token → a per-run temporary path.
    ///
    /// ⛔ The sink vocabulary is **NOT enumerated here** — it is [`SINK_TOKENS`] /
    /// [`SINK_TOKEN_PREFIXES`], and [`render_sink_token`] refuses anything absent from them.  An
    /// earlier version of this doc listed the tokens, W1-4 added a seventh, and the list went stale
    /// the same day (a completeness critic caught it, together with its twin in the empty-layer
    /// refusal message).  `--reproducible` is supplied by the harness, not here.
    #[serde(default)]
    pub argv: Vec<String>,
    /// Input files this cell is minted against, copied into the golden tree (never referenced across
    /// it — a golden that points at `ts/__tests__/__data__/` silently changes question if that file is
    /// edited, and that directory is the one Phase 4 deletes).
    #[serde(default)]
    pub inputs: Vec<InputRef>,
    /// Which artifact layers this cell freezes, **in check order** (most discriminating first).
    ///
    /// A layer name is a TAG, resolved to bytes by the pure [`collect_layer`]:
    /// * `"trajectory-digest"` / `"out.sto"` / `"trace.tsv"` / `"move-stats.tsv"` — the `mcmc`
    ///   family's four sinks, written by the `{{hash}}` / `{{out}}` / `{{trace}}` / `{{stats}}` tokens;
    /// * `"stdout.txt"` — the process's own standard output (what a subcommand's answer usually IS);
    /// * `"stderr.txt"` — the process's own standard error (what a REFUSAL's answer IS);
    /// * `"exit-code"` — the process's exit status, as decimal text (`"signal"` when it was killed);
    /// * `"outprefix:<suffix>"` — the file at `<the {{outprefix}} path><suffix>`, e.g.
    ///   `outprefix:.clades.tsv`;
    /// * `"file:<tag>"` — the file at the `{{file:<tag>}}` path, e.g. `file:emit-model.json`;
    /// * `"outdir:<name>"` — the file called `<name>` INSIDE the `{{outdir}}` directory, e.g.
    ///   `outdir:input.sto` (W1-4: `import -o` is a directory, not a file and not a prefix).
    ///
    /// ★ The `outprefix:` / `file:` forms tie the layer name to the ARGV TOKEN that produced the path,
    /// so there is no second list to keep in step with `argv` — a missing token is reported by name
    /// instead of silently freezing nothing.  ⛔ `input_digest` deliberately does NOT cover `layers`
    /// (verified: [`input_digest`] hashes `argv ‖ exec_mode ‖ inputs ‖ expect_exit?`), which is what
    /// makes generalising the layer machinery FIXTURE-STALE-neutral for already-committed cells.
    #[serde(default)]
    pub layers: Vec<String>,
    /// ★ The exit code this cell DECLARES the binary must return.  Absent ⇒ the implicit `0`.
    ///
    /// A non-zero value makes this a **REFUSAL CELL** ([`CellSpec::is_refusal`]), and that is the only
    /// shape in which 51 of the 73 `native-cli-*` suites' assertions are expressible at all: they assert
    /// a clean `die()` carrying a named message, and `run_cell` used to report any non-zero exit as
    /// `EngineChanged { layer: "spawn" }` before a single layer was collected.
    ///
    /// ⛔ **It enters [`input_digest`] ONLY when `Some`.**  The digest hashes a fixed byte stream over
    /// the 33 committed cells; appending an `expect_exit` section unconditionally would move all 33 at
    /// once, turning every cell FIXTURE STALE exactly when re-minting an `mcmc` cell still requires the
    /// TypeScript being retired.  Appending only when `Some` leaves the stream byte-identical.  Side
    /// effect, correct and harmless: changing a cell from absent to an explicit `Some(0)` DOES report
    /// FIXTURE STALE, because its declared question changed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expect_exit: Option<i32>,
    /// Per-layer NORMALISATIONS applied to a TEXT layer before it is frozen or compared, as data.
    ///
    /// ★ One tag today, `"paths"`: **TOKEN-REVERSE SUBSTITUTION** — every rendered absolute path in the
    /// text is replaced by the ARGV TOKEN that produced it, derived from the render map rather than from
    /// a list of strings to redact.  See [`PathNormalizer`] for why that distinction is the whole point.
    ///
    /// ⛔ **DECLARED PER LAYER, so a raw-byte layer SAYS SO.**  A layer that does not appear here is
    /// frozen and compared verbatim, which is what a Stockholm file or a trace wants.  The declaration
    /// is the difference between "this layer is location-independent because it was normalised" and
    /// "this layer happens not to contain a path today".
    ///
    /// ⚠ Not in `input_digest`, for the same reason as `layer_policy`: it states how the answer is
    /// READ, not what was asked.  What stops it being abused is that a normalisation can only ever
    /// REMOVE run-specific noise — and that [`write_cell`] REFUSES a text layer whose rendered paths
    /// survive normalisation, so declaring `paths` cannot launder a path the render map does not know.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub normalize: BTreeMap<String, Vec<String>>,
    /// Per-layer COMPARISON policy, as data: `"frozen"` (the default — byte-compared, a mismatch is a
    /// verdict) or `"recorded"` (stored and sha-guarded, but NOT compared; a difference is a counted
    /// informational line).
    ///
    /// ★ `recorded` exists for exactly one measured reason: a refusal MESSAGE is a frequent legitimate
    /// edit across ~330 `die()` sites, and a byte freeze would report a copy-edit as ENGINE CHANGED —
    /// the wrong word, whose natural response is a regen, i.e. the re-baseline risk re-entering through
    /// the most-edited surface in the binary.  ✔ The repo's own live practice agrees: **195**
    /// `stderr…toContain` needles versus **5** `toBe(`.
    ///
    /// ⛔ [`load_cell`] REFUSES a `recorded` layer that carries no [`ContentCheck`], because such a layer
    /// would assert NOTHING: it is stored, not compared, and nothing else reads it.
    ///
    /// ⚠ Like `layers`, this is deliberately NOT in `input_digest`: it is a statement about what is
    /// asserted, not about what was asked.  What stops a silent WEAKENING (flipping a layer to
    /// `recorded` to make a failure go away) is the family gate, which pins the refusal shape
    /// (`exit-code` frozen, `stderr.txt` recorded) plus the no-content-check refusal above.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub layer_policy: BTreeMap<String, String>,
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

/// Layers whose bytes are frozen INLINE in `Artifact.value` rather than as a sibling file: both are a
/// handful of characters, so a file per cell would be noise.
pub const INLINE_LAYERS: [&str; 2] = ["trajectory-digest", "exit-code"];

/// A REFUSAL cell's mandatory leading layers, in check order.
///
/// `exit-code` FIRST because it is the most discriminating thing a refusal has (a refusal that starts
/// succeeding, or starts PANICKING with exit 101, is the failure that matters), and `stderr.txt` before
/// any `stdout.txt` because a refusal's answer is on stderr.
pub const REFUSAL_LAYER_ORDER: [&str; 2] = ["exit-code", "stderr.txt"];

/// ⛔ The ONLY layers a cell may declare `recorded`, i.e. the only bytes in this tier that are frozen
/// without being compared.
///
/// ★ An ALLOW-LIST, not a free choice, and that is the whole point: `layer_policy` is deliberately
/// outside `input_digest` (it says what is ASSERTED, not what was ASKED), so without this list a
/// `trace.tsv` or an `out.sto` could be flipped to `recorded` with one weak content check and
/// `golden verify` would still exit 0 — a silent un-freezing of a reference-certified answer, which is
/// the re-baseline risk arriving through the policy field instead of through `regen`.
///
/// `stderr.txt` earns its place by measurement, not convenience: a refusal MESSAGE is edited across ~330
/// `die()` sites, the two tiers word theirs differently by design, and the repo's own live practice is
/// **195** `stderr…toContain` needles against **5** `toBe(`.  Adding a layer here needs the same kind of
/// argument, written down.
pub const RECORDABLE_LAYERS: [&str; 1] = ["stderr.txt"];

/// A PSEUDO-LAYER key under which the mint driver supplies the REFERENCE implementation's own stderr.
///
/// ★ Not a frozen layer and never written into the cell: the two tiers word their refusals differently
/// by design, so those bytes cannot be an answer.  They are EVIDENCE — the thing the writer re-reads to
/// check that every declared `ts_stderr_needles` entry is actually present, so the needle is a checked
/// fact inside the writer rather than a claim the driver asserts by passing a flag.  Named with a `__`
/// prefix so it can never collide with a real layer tag.
pub const TS_STDERR_EVIDENCE: &str = "__ts-stderr-evidence";

/// The normalisations a layer may declare.  An unknown tag is a HARD failure, never a silent skip —
/// a fixture declaring a normalisation the harness does not implement would be frozen unnormalised
/// while claiming otherwise.
pub const NORMALIZATIONS: [&str; 1] = ["paths"];

/// The process's own TEXT streams — the layers where a render-time path is ALWAYS a defect if it
/// survives, so they are residual-scanned whether or not they declare a normalisation.
///
/// ⚠ This is NOT an allow-list for `normalize`.  It used to be (`NORMALIZABLE_LAYERS`, exactly these
/// two names), on the stated grounds that *"a sink FILE may legitimately contain a path (`import`'s
/// manifest.json does), and normalising it would rewrite the OUTPUT OF THE THING UNDER TEST — the
/// `volatile_fields` redaction shape §4.5 refuses by name"*.
///
/// ⛔ **PLAN CORRECTION (W1-5, 2026-11-24), and the distinction is the whole argument.** Token-reverse
/// substitution is NOT that shape, on three counts, each checkable:
///
/// 1. **Every substituted string is one the HARNESS SUPPLIED.** Each pair comes from the render map —
///    `(the path this cell's own argv token rendered to) → (that token)` — so the harness can only ever
///    rewrite a value it chose itself. ⚠ Stated precisely, because a looser version of this count was
///    literally false of the very cell it justifies: `apply` is a SUBSTRING replace, and
///    `options.input` is TOOL-COMPUTED (`import` joined its own filename onto the harness's out-dir),
///    so what is rewritten is the harness-supplied PREFIX of a tool-computed value. The part that
///    matters survives and is the part to rely on: the tool's own contribution — WHICH file it named,
///    and that it named it ABSOLUTELY under that directory — is preserved verbatim.
/// 2. **It is LOSSLESS**, where a `volatile_fields` list is definitionally lossy: `{{in:lgc10}}` and
///    `{{in:lg}}` stay distinguishable, while `<path>` would collapse them — so a cell can still tell
///    WHICH file the output named. The invariant that makes it so is that distinct tokens render to
///    distinct paths, longest-first; pinned by `render_sink_token_values_are_pairwise_distinct`, since
///    two tokens rendering EQUAL would quietly make the substitution many-to-one.
/// 3. **The properties worth asserting about a manifest path SURVIVE**, because substitution is an
///    EXACT match on the rendered prefix: a relative path, a wrong-directory path, or a path the tool
///    canonicalised does not match the map, so it does not become a token — it either changes the
///    frozen bytes (⇒ `ENGINE CHANGED`) or trips the residual guard (⇒ the mint is REFUSED rather than
///    laundered). `cli/import-manifest` asserts exactly that, in its own instruments: the needle
///    `{{outdir}}/input.sto` at **at_least 2** can only be satisfied by two ABSOLUTE paths under the
///    out-dir token, so a relative rewrite fails the cell even if every other byte agreed.
///    ⚠ An earlier wording of this count cited a different fact — *"the reference writes its file list
///    RELATIVE while the native writes ABSOLUTE"* — which is TRUE but is about **`stderr.txt`**, a
///    layer this cell does not freeze; an adversarial review caught the mismatch between the claim and
///    its evidence. (That fact belongs where it is used: it is WHY `stderr.txt` is native-only rather
///    than byte-certified.)
///
/// What the old list was really protecting is that [`PathNormalizer::apply`] round-trips through
/// `String::from_utf8_lossy`, which would CORRUPT a non-text layer. That is a property of the BYTES,
/// so it is now checked against the bytes at mint (`a normalised layer must be valid UTF-8`) instead of
/// approximated by a list of two names — one less hand-maintained list (T-6).
pub const PROCESS_TEXT_LAYERS: [&str; 2] = ["stderr.txt", "stdout.txt"];

/// An exit code no cell may DECLARE.
///
/// 101 is the Rust panic code.  A cell asking for it would be freezing a CRASH as though it were an
/// answer — and "a clean deferral, never an engine panic" is the single property every refusal test in
/// this repo asserts by hand.  Refused at declaration rather than left to the panic-needle guard,
/// because the needle guard is about the MESSAGE and this is about the CONTRACT.
pub const PANIC_EXIT_CODE: i32 = 101;

/// The needle every refusal cell must require to be ABSENT from its stderr.
///
/// ★ Mandatory, not conventional.  The failure mode this catches has happened repeatedly in this repo:
/// a configuration that USED to die cleanly starts reaching an engine `assert!` and exits 101 with a
/// panic message — which still "refuses", still exits non-zero, and would satisfy a needle-set check
/// that only looked for the message's presence.  Every live `native-cli-*` refusal test already asserts
/// `not.toContain('panicked at')` for this reason; the harness makes it structural.
pub const PANIC_NEEDLE: &str = "panicked at";

impl CellSpec {
    /// Is this a REFUSAL cell — one that declares a NON-ZERO exit code?
    ///
    /// `Some(0)` is deliberately NOT a refusal: it is an explicit statement that the run must succeed,
    /// which is the implicit default anyway.
    pub fn is_refusal(&self) -> bool {
        matches!(self.expect_exit, Some(c) if c != 0)
    }
    /// The exit code the cell asks for: its declaration, or the implicit `0`.
    pub fn wanted_exit(&self) -> i32 {
        self.expect_exit.unwrap_or(0)
    }
    /// The declared comparison policy for one layer.  Unknown layer names and unknown policy values are
    /// refused by [`check_spec_policy`], so this cannot silently default a typo to `"frozen"`.
    pub fn policy_of(&self, layer: &str) -> &str {
        self.layer_policy.get(layer).map(String::as_str).unwrap_or("frozen")
    }
    /// Is this layer stored-but-not-compared?
    pub fn is_recorded(&self, layer: &str) -> bool {
        self.policy_of(layer) == "recorded"
    }
    /// Does this layer declare the `"paths"` normalisation?
    pub fn normalizes_paths(&self, layer: &str) -> bool {
        self.normalize.get(layer).is_some_and(|v| v.iter().any(|n| n == "paths"))
    }
}

// ───────────────────────────────────────────────────────── W1-3: path normalisation

/// Rendered-path → ARGV-TOKEN substitutions for one run, **DERIVED FROM THE RENDER MAP**.
///
/// ## The problem, measured
/// A CLI echoes its arguments.  The first refusal cell this plan named could not be frozen because its
/// message embeds the `-m` file's ABSOLUTE PATH:
/// `evolmoves: -m '/home/…/ts/__tests__/__data__/lg-c10.json' is a C-mixture profile-mixture model…`.
/// Freezing that produces a fixture that verifies only in the checkout that minted it — and the failure
/// is silent anywhere else, which is worse than a refusal.
///
/// ## Why REVERSE SUBSTITUTION rather than redaction
/// ⛔ The tempting fix is a list of strings to blank out.  §4.5 refuses exactly that shape by name for
/// `import`'s manifest: *"the fix is to make the GENERATOR deterministic at source, not a hand-written
/// `volatile_fields` list redacting the output of the thing under test"*.  A redaction list is a
/// hand-maintained list (T-6) AND it destroys information — `'…/lg-c10.json'` and `'…/lg.json'` both
/// become `'<path>'`, so a cell would stop being able to tell which model file the refusal named.
///
/// ★ So the substitution runs the RENDERER BACKWARDS.  `run_cell` already maps `{{in:lg}}` → an
/// absolute path; this records that pair as it happens and replaces the path with the token again, so
/// the frozen text reads `-m '{{in:lg}}'`.  Location-independent AND strictly more readable than the
/// raw path, because the token says what the file IS.  Nothing is hand-listed: a new sink token is
/// covered the moment [`render_sink_token`] learns it.
///
/// ## The two traps, both real
/// ⚠ **Only PATH-BEARING tokens may be substituted.**  `spec.argv` also holds `"42"`, `"4"`, `"mcmc"`;
/// substituting those would rewrite every unrelated digit in the text.  Pairs are therefore recorded
/// only for a token [`render_sink_token`] resolves or an `{{in:…}}`.
/// ⚠ **LONGEST RENDERED STRING FIRST.**  The work dir is a PREFIX of every sink path and the golden
/// root a prefix of every input path.  The work dir and the root are not TOKENS — they are
/// [`RunOutput::path_roots`], a residual-detection backstop only — but order still matters among the
/// real pairs: `{{outprefix}}` renders to a path that its own siblings extend
/// (`<prefix>.clades.tsv`), so a shorter pair matching first would leave a half-substituted string.
#[derive(Clone, Debug, Default)]
pub struct PathNormalizer {
    /// `(rendered, token)`, longest rendered first.
    pairs: Vec<(String, String)>,
}

impl PathNormalizer {
    /// Record one substitution.  Called from the renderer, with both halves in hand.
    ///
    /// ⚠ Deliberately NOT built by zipping `spec.argv` against `RunOutput::argv_rendered`: that pairing
    /// is off by one, because `run_cell` PREPENDS `--reproducible` to the rendered argv.  Recording the
    /// pair where it is produced makes the offset unrepresentable rather than merely documented;
    /// `path_normalizer_pairs_are_not_a_naive_zip` pins the trap so a future tidy cannot reintroduce it.
    fn record(&mut self, rendered: String, token: &str) {
        // ⛔ An EMPTY rendered string must never become a substitution.  `str::replace("", tok)` inserts
        // the replacement BETWEEN EVERY CHARACTER — MEASURED: `"abc".replace("", "X")` is `"XaXbXcX"` —
        // so one empty pair would turn a whole text layer into noise.  Unreachable today (`path_str` of
        // a real path is never empty), which is exactly why it is worth a guard rather than a comment:
        // an unreachable catastrophic case is the one nobody notices becoming reachable.
        //
        // ⚠ An earlier version wrote `if rendered.is_empty() || !already_present`, which ADMITTED the
        // empty string (and re-admitted it on every call).  An adversarial review caught the inversion.
        if rendered.is_empty() {
            return;
        }
        if !self.pairs.iter().any(|(r, _)| r == &rendered) {
            self.pairs.push((rendered, token.to_string()));
        }
    }

    /// Finalise: longest rendered string first, so a prefix cannot shadow a longer match.
    fn seal(mut self) -> Self {
        self.pairs.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        self
    }

    /// The substitutions, for a report or a test.
    pub fn pairs(&self) -> &[(String, String)] {
        &self.pairs
    }

    /// Replace every rendered path with the token that produced it.
    pub fn apply(&self, bytes: &[u8]) -> Vec<u8> {
        // ⚠ The lossy decode is safe because the WRITER checks it, not because of anything about the
        // call sites.  `write_cell`'s UTF-8 pre-pass refuses to mint or regen a cell whose normalised
        // layer is not valid UTF-8 — the property the dropped two-name allow-list was actually
        // protecting.  ⛔ An earlier version of this comment said "this only ever runs on a layer
        // DECLARED as text, and a non-UTF8 byte in a CLI's own stderr would be a defect in its own
        // right": after W1-5 there is no "declared as text" concept and the layer need not be a stream,
        // so it justified the round-trip by a premise that no longer held.  (On the VERIFY side the
        // current bytes are normalised too; if they are not text they cannot equal the frozen UTF-8
        // bytes, so the mismatch is reported rather than hidden.)
        let mut text = String::from_utf8_lossy(bytes).into_owned();
        for (rendered, token) in &self.pairs {
            if text.contains(rendered.as_str()) {
                text = text.replace(rendered.as_str(), token);
            }
        }
        text.into_bytes()
    }

    /// Any run-specific path STILL present after normalisation.
    ///
    /// ★ This is what makes declaring `"paths"` safe rather than a laundering device: the writer refuses
    /// a mint whose text still carries a path the render map does not know (a temp dir the binary made
    /// itself, say).  Declaring the normalisation cannot hide such a path; it can only remove the ones
    /// the harness itself rendered.
    ///
    /// ⛔ **WHAT IT CANNOT SEE, stated rather than implied.**  It searches for the EXACT rendered strings
    /// plus the declared `extra_roots` (the work dir, the golden root, the system temp dir, the cwd and
    /// `$HOME` — every prefix a run can echo, all DERIVED, none guessed).  It therefore does NOT see:
    /// * a path the BINARY itself transformed — canonicalised through a symlink, made relative, or
    ///   truncated by an ellipsis — since the string no longer matches what was rendered;
    /// * run-specific text that is not a path at all: a pid, a hostname, a username appearing other
    ///   than as a path prefix, a wall-clock timestamp, a locale-dependent rendering.
    ///
    /// ⚠ Those are NOT covered by declaring `normalize`, and a cell whose text carries one is a
    /// location-dependent fixture that this guard will pass.  The remedy for them is the same one §4.5
    /// prescribes for `import`'s manifest and is deliberately NOT a redaction list: make the GENERATOR
    /// deterministic at source.  `import`'s wall-clock `timestamp` is exactly that shape, and it is
    /// **W1-5** — which is why W1-3 does not claim to have made `import --manifest` freezable.
    pub fn residual(&self, bytes: &[u8], extra_roots: &[String]) -> Vec<String> {
        let text = String::from_utf8_lossy(bytes);
        let mut out: Vec<String> = Vec::new();
        for r in self.pairs.iter().map(|(r, _)| r.clone()).chain(extra_roots.iter().cloned()) {
            if r.len() > 1 && !out.contains(&r) && contains_at_path_boundary(&text, &r) {
                out.push(r);
            }
        }
        out
    }
}

/// Does `text` contain `root` as a PATH, rather than as the prefix of some longer word?
///
/// ⛔ **A bare `text.contains(root)` MISDIAGNOSES, and it was measured doing so.**  The root set is
/// derived, not guessed — but one of its members is the golden ROOT as the caller spelled it, and a
/// caller may spell it relatively.  With a golden tree at `gt`, a completeness critic measured a
/// PRISTINE `cli/import-manifest` regen being REFUSED because the two-letter root occurs inside
/// `"gtr": true` and `"gtrBlockSize": 8` — and the refusal then stated, confidently and specifically,
/// that *"the render map does not know the path that survived — it is one the binary made itself"*
/// and prescribed work on a defect that does not exist.  A wrong diagnosis in a refusal is this
/// repo's Pattern 8, and W1-5 raised its reachability sharply: before it only process STREAMS could
/// be normalised; now a JSON manifest full of ordinary English words can be.
///
/// The rule: a match counts only when the next character cannot be part of the same path component —
/// i.e. the root ends the text, or is followed by a separator or by punctuation.  A following
/// alphanumeric (or `-`/`_`/`.`) means the hit is inside a longer word, as `gt` is inside `gtr`.
/// ⚠ Deliberately NOT "require a following `/`": a text that leaks the work dir with nothing after it
/// is still a leak, and that is the realistic shape for a tool echoing its own `-o` argument.
fn contains_at_path_boundary(text: &str, root: &str) -> bool {
    let mut from = 0usize;
    while let Some(i) = text[from..].find(root) {
        let end = from + i + root.len();
        match text[end..].chars().next() {
            None => return true,
            Some(c) if !(c.is_alphanumeric() || c == '-' || c == '_' || c == '.') => return true,
            _ => from = from + i + 1,
        }
    }
    false
}

/// Evaluate EVERY declared content instrument against the bytes this write would FREEZE.
///
/// ⛔ **This is what makes the cells' own `why` fields true, and before W1-5's completeness critic they
/// were not.**  `write_cell` used to run content checks only for a REFUSAL cell and only on
/// `stderr.txt`, so a `golden regen` — the one write path with no reference certification at all —
/// froze whatever the engine said and exited 0.  MEASURED: a regen of `cli/import-manifest` with
/// `--no-provenance` dropped from its argv wrote a live wall-clock `timestamp` and reported success;
/// the next `verify` caught it, but two committed instruments asserted *"this predicate is what
/// refuses a regen"*, which was a Pattern-8 claim inside a provenance field.  The claim is now true.
///
/// ★ Over the bytes that are FROZEN, not the raw ones: a normalised layer's instruments are written
/// against TOKEN form, so evaluating them on the raw bytes would fail every path needle.
///
/// ⚠ T-15 — this broadens a predicate for EVERY row.  It is safe by construction rather than by luck:
/// `verify_cell` already evaluates the same instruments over the same frozen bytes on every run, and
/// the whole tier is green, so any cell that could be written before can still be written.  What
/// changes is WHEN a degenerate answer is caught: at the write, not one command later.
fn check_content_instruments(spec: &CellSpec, run: &RunOutput, what: &str) -> Result<(), String> {
    for c in &spec.require.content {
        let raw = run.layer(&c.layer).unwrap_or(&[]);
        let holder: Vec<u8>;
        let bytes: &[u8] = if spec.normalizes_paths(&c.layer) {
            holder = run.paths.apply(raw);
            &holder
        } else {
            raw
        };
        eval_content_check(c, bytes).map_err(|e| {
            format!(
                "{what} refused for {}: the cell's own non-vacuity requirement does not hold on the \
                 run being frozen: {e}\n  ⛔ A content instrument exists to survive exactly this \
                 moment — a re-baseline that lands on a DEGENERATE answer must fail HERE rather than \
                 be written and caught a command later.",
                spec.id
            )
        })?;
    }
    Ok(())
}

/// The DECLARATION-level checks on a spec: everything that can be decided from `INDEX.json` alone,
/// before any process runs.
///
/// ★ Single-sourced deliberately: it is called from BOTH [`load_cell`] (so a verify refuses) and
/// [`write_cell`] (so a MINT refuses).  Without the second call a mint could write a cell that then
/// fails to load — a fixture nobody can verify, discovered one commit later.
pub fn check_spec_policy(spec: &CellSpec) -> Result<(), String> {
    // (1) Every `layer_policy` key must name a layer the cell actually freezes, and every value must be
    //     one the harness implements.  A stale key is a silent no-op — exactly the hand-maintained-list
    //     drift this repo has paid for repeatedly — and an unknown value would read as a policy that is
    //     in force when it is not.
    for (layer, policy) in &spec.layer_policy {
        if !spec.layers.iter().any(|l| l == layer) {
            return Err(format!(
                "layer_policy names layer {layer:?}, which this cell does not freeze (declared: {}).  A \
                 policy for a layer that is not frozen is asserted by nothing and reads as a policy that \
                 is in force.",
                spec.layers.join(", ")
            ));
        }
        if policy != "frozen" && policy != "recorded" {
            return Err(format!(
                "layer_policy[{layer:?}] is {policy:?}; the implemented policies are \"frozen\" (the \
                 default: byte-compared) and \"recorded\" (stored, NOT compared).  An unrecognised value \
                 is a HARD failure, not a fall-back to \"frozen\"."
            ));
        }
    }
    // (2b) The NORMALISE declarations (W1-3): the same key/value discipline as `layer_policy`, and
    //      ⛔ deliberately NO allow-list of layers.  There WAS one (`NORMALIZABLE_LAYERS`, the two
    //      process text streams) on the grounds that normalising a sink FILE would rewrite the output
    //      of the thing under test; **W1-5 REVERSED that** with three measured counts — see
    //      [`PROCESS_TEXT_LAYERS`] — and `cli/import-manifest` normalises a sink file today.  What the
    //      list was actually protecting is a property of the BYTES (a normalised layer must be valid
    //      UTF-8, since `PathNormalizer::apply` round-trips through a lossy decode), and that is
    //      checked in `write_cell`'s pre-pass, not here.  ⚠ This comment asserted the deleted rule for
    //      a day, inside the function that enforces the policy; a completeness critic caught it.
    for (layer, norms) in &spec.normalize {
        if !spec.layers.iter().any(|l| l == layer) {
            return Err(format!(
                "normalize names layer {layer:?}, which this cell does not freeze (declared: {}).  A \
                 normalisation for an uncollected layer is asserted by nothing and reads as one that is \
                 in force.",
                spec.layers.join(", ")
            ));
        }
        if norms.is_empty() {
            return Err(format!(
                "normalize[{layer:?}] is an EMPTY list — declare a normalisation or drop the key.  An \
                 empty declaration reads as 'this layer is normalised' while nothing happens."
            ));
        }
        for n in norms {
            if !NORMALIZATIONS.contains(&n.as_str()) {
                return Err(format!(
                    "normalize[{layer:?}] declares {n:?}; the implemented normalisations are \
                     {NORMALIZATIONS:?}.  An unrecognised tag is a HARD failure, not a no-op: the layer \
                     would be frozen unnormalised while claiming otherwise."
                ));
            }
        }
    }
    // An exit code no cell may ASK FOR: 101 is the Rust panic code, and a cell declaring it would be
    // freezing a crash as though it were an answer.
    if spec.expect_exit == Some(PANIC_EXIT_CODE) {
        return Err(format!(
            "expect_exit is {PANIC_EXIT_CODE}, the Rust PANIC code.  A cell may not declare a crash as \
             its expected answer — 'a clean deferral, never an engine panic' is the property every \
             refusal test in this repo asserts by hand.  If the binary really panics here, the defect is \
             the missing CLI mirror for an engine assert!, not the fixture."
        ));
    }
    // Every content check must read a layer the cell DECLARES, or it can never run.  `verify_cell`
    // already refuses this at load; checked here too so a MINT cannot write such a cell in the first
    // place (the two call sites are the whole reason this function is shared).
    for c in &spec.require.content {
        if !spec.layers.iter().any(|l| l == &c.layer) {
            return Err(format!(
                "content check {:?} reads layer {:?}, which this cell does not freeze (declared: {}).  A \
                 predicate over a layer that is never collected is asserted by nothing.",
                c.check,
                c.layer,
                spec.layers.join(", ")
            ));
        }
        // ...and the DECLARATION-level half of the predicate's own validity (a vacuous parameterisation,
        // an unimplemented tag) is decidable without any bytes, so it belongs here rather than being
        // discovered at verify time and reported as ENGINE CHANGED — which would be the wrong word for a
        // fixture that was never well-formed.
        validate_content_check(c)?;
    }
    // (2) THE REFUSAL SHAPE, checked BEFORE the generic rules below.
    //     ⚠ ORDER IS LOAD-BEARING, and it was MEASURED the wrong way round first: with the generic
    //     "a `recorded` layer needs a reader" rule first, flipping `exit-code` to `recorded` was
    //     reported as "add a content check" — true, but two hops from the real answer ("the exit code
    //     must stay frozen").  The most SPECIFIC diagnosis has to come first, or the harness talks the
    //     reader into satisfying the generic rule and only then tells them the shape forbids it.  Three mandatory properties, each of which a live `native-cli-*` refusal
    //     test already asserts by hand; the harness makes them structural so a new refusal cell cannot
    //     be weaker than the jest test it transcribes.
    if spec.is_refusal() {
        let want: Vec<&str> = REFUSAL_LAYER_ORDER.to_vec();
        if spec.layers.len() < want.len() || spec.layers[..want.len()] != *want {
            return Err(format!(
                "a refusal cell (expect_exit {:?}) must declare the layers {:?} FIRST, in that order; \
                 this cell declares {:?}.  The exit code is the most discriminating layer a refusal has \
                 (a refusal that starts PANICKING at 101 still exits non-zero), and stderr carries the \
                 message.",
                spec.expect_exit, want, spec.layers
            ));
        }
        if !spec.is_recorded("stderr.txt") {
            return Err(
                "a refusal cell must declare `layer_policy[\"stderr.txt\"] = \"recorded\"`.  A \
                 byte-frozen refusal message reports a legitimate copy-edit as ENGINE CHANGED, whose \
                 natural response is a regen — the re-baseline risk re-entering through the most-edited \
                 surface in the binary."
                    .into(),
            );
        }
        if spec.is_recorded("exit-code") {
            return Err(
                "a refusal cell's `exit-code` layer must stay `frozen` (byte-exact).  It is the one part \
                 of a refusal that is unambiguous and cheap to compare; recording it would leave the \
                 refusal asserted only by substrings."
                    .into(),
            );
        }
        let has_panic_guard = spec.require.content.iter().any(|c| {
            c.check == "layer-absent" && c.layer == "stderr.txt" && c.needle == PANIC_NEEDLE
        });
        if !has_panic_guard {
            return Err(format!(
                "a refusal cell must declare `{{ check: \"layer-absent\", layer: \"stderr.txt\", needle: \
                 {PANIC_NEEDLE:?} }}`.  Without it the cell would be satisfied by an engine PANIC (exit \
                 101 also 'refuses', and the message needle can still appear in a panicking run's \
                 stderr) — the difference between a clean deferral and a crash is the whole point of \
                 every refusal test in this repo."
            ));
        }
        // A refusal that asserts only the absence of a panic asserts almost nothing: it would pass on
        // any die() at all, including one with the wrong reason.  Require at least one POSITIVE needle.
        let positives = spec
            .require
            .content
            .iter()
            .filter(|c| c.check == "layer-min-occurrences" && c.layer == "stderr.txt")
            .count();
        if positives == 0 {
            return Err(
                "a refusal cell must declare at least one POSITIVE stderr needle \
                 (`layer-min-occurrences`) naming the refusal it freezes.  The panic guard alone is \
                 satisfied by ANY clean die(), including one that fires for the wrong reason — and \
                 'an exit code cannot say WHICH guard fired' is this repo's own rule."
                    .into(),
            );
        }
    }
    // (3) ⛔ `recorded` is ALLOW-LISTED by layer.  Without this, any reference-certified ANSWER could be
    //     taken out of byte comparison by one line of `layer_policy` plus a weak content check, and the
    //     tier would still exit 0 — a silent un-freezing, i.e. the re-baseline risk arriving through a
    //     policy field instead of through `regen --reason` where it would leave a record.  There is no
    //     FIXTURE STALE to catch it either: `layer_policy` is deliberately outside `input_digest`,
    //     because it states what is ASSERTED, not what was ASKED.
    //     ⚠ Placed AFTER the refusal shape so that shape's more specific `exit-code` diagnosis stays
    //     reachable and primary; this is the general rule behind it.
    for (layer, policy) in &spec.layer_policy {
        if policy == "recorded" && !RECORDABLE_LAYERS.contains(&layer.as_str()) {
            return Err(format!(
                "layer {layer:?} may not be declared `recorded`.  Only {RECORDABLE_LAYERS:?} may be \
                 frozen-without-comparison, and that one earns it by measurement (a refusal MESSAGE is \
                 edited across ~330 die() sites and the two tiers word theirs differently by design).  \
                 Every other layer is an ANSWER: taking it out of byte comparison is a re-baseline, and a \
                 re-baseline goes through `golden regen --reason` where it leaves a record."
            ));
        }
    }
    // (4) A `recorded` layer with no content check asserts NOTHING: it is not compared, and nothing else
    //     reads it.  Refused rather than discovered later as a layer nobody can tell from decoration.
    for layer in &spec.layers {
        if spec.is_recorded(layer) && !spec.require.content.iter().any(|c| &c.layer == layer) {
            return Err(format!(
                "layer {layer:?} is declared `recorded` (stored, NOT byte-compared) but carries NO \
                 require.content predicate, so it asserts nothing at all.  Declare at least one content \
                 check reading it, or make it `frozen`."
            ));
        }
    }
    // (5) stderr before stdout, when a cell freezes both: a refusal's answer is on stderr, and the layer
    //     order IS the check order, so reporting a stdout difference first would bury the diagnosis.
    let pos = |l: &str| spec.layers.iter().position(|x| x == l);
    if let (Some(e), Some(o)) = (pos("stderr.txt"), pos("stdout.txt")) {
        if e > o {
            return Err(
                "a cell freezing both `stderr.txt` and `stdout.txt` must declare stderr FIRST — the \
                 layer order is the CHECK order, and the diagnosis of a failing run is on stderr"
                    .into(),
            );
        }
    }
    Ok(())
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
    /// CONTENT-based requirements, for cells with no `--move-stats` to read.
    ///
    /// ★ Why this exists: the three fields above are move-stats-only, and a SUBCOMMAND produces no
    /// move-stats at all — so for a `cli`-family cell `require` would be empty and the cell would
    /// "pass forever", which is the exact failure mode this struct exists to prevent.
    ///
    /// ⚠ And the honest statement of what a content check buys when the same layer is also frozen
    /// byte-for-byte: on a plain verify it is IMPLIED by the byte comparison.  Its value is that it
    /// SURVIVES A REGEN.  `golden regen --reason` rewrites the frozen bytes; the declared content
    /// requirements stay, so a re-baseline that lands on a DEGENERATE answer (a perfect score, a
    /// single-clade consensus, a gapless warm start) FAILS instead of being blessed.  It is also the
    /// auditable statement of what the cell is for, readable without diffing the artifact.
    ///
    /// ⛔ **That paragraph was ASPIRATIONAL for a year and is only now true.**  Until W1-5 a regen
    /// evaluated NO content instrument — `write_cell` checked them solely for a REFUSAL cell and
    /// solely on `stderr.txt` — so a degenerate re-baseline was written, exited 0, and was caught by
    /// the NEXT verify rather than refused.  A completeness critic measured it on `cli/import-manifest`
    /// (regen with `--no-provenance` dropped ⇒ a live wall clock frozen, exit 0).
    /// [`check_content_instruments`] now runs for every layer of every write mode, and
    /// `a_regen_onto_a_degenerate_answer_is_refused_at_the_regen` is the gate.
    #[serde(default)]
    pub content: Vec<ContentCheck>,
}

impl NonVacuity {
    /// Does this cell declare ANY instrument at all?  A cell with none passes forever.
    pub fn is_empty(&self) -> bool {
        self.proposed.is_empty()
            && self.accepted.is_empty()
            && self.term_operator_proposed_at_least == 0
            && self.content.is_empty()
    }
}

/// One content-based non-vacuity requirement: PURE DATA (a tag plus readable parameter fields),
/// dispatched to a registry of pure `fn`s by [`eval_content_check`].
///
/// ⛔ Deliberately not a stored predicate closure: a buried parameter is a parameter you cannot read
/// back off the fixture, and this struct is serialised into `INDEX.json` where a reviewer must be able
/// to see exactly what is being required.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub struct ContentCheck {
    /// The predicate tag.  One of the five in [`eval_content_check`]; an UNKNOWN tag is a hard
    /// failure, never a silent pass.
    pub check: String,
    /// The layer whose bytes the predicate reads.  Must be one of the cell's declared `layers`.
    pub layer: String,
    /// `layer-min-occurrences` / `layer-absent`: the substring.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub needle: String,
    /// `layer-*-column-*`: the 0-based TAB-separated column index.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub column: usize,
    /// `layer-min-occurrences` / `layer-min-lines` / the two column predicates: the minimum count.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub at_least: usize,
    /// `layer-numeric-column-rows-below`: the strict upper bound.
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub below: f64,
    /// ★ MANDATORY: the MEASURED value at mint and why it proves the cell exercised its subject.  A
    /// requirement whose rationale is not written down is one nobody can tell from decoration.
    pub why: String,
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}
fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}

/// The DECLARATION half of a content predicate's validity: everything decidable from the `ContentCheck`
/// alone, with no bytes.
///
/// ★ Split out from [`eval_content_check`] deliberately.  A VACUOUS parameterisation (a zero `at_least`,
/// a missing needle) and an UNIMPLEMENTED tag are properties of the FIXTURE, not of the engine's answer,
/// so discovering them at verify time and reporting them as `ENGINE CHANGED` would be the wrong word —
/// and the wrong word's natural response is to look at the engine.  Called from [`check_spec_policy`], so
/// such a cell is refused at MINT and reported as `GOLDEN UNTRUSTED` at load.  [`eval_content_check`]
/// keeps the same guards for direct callers, so neither path can drift from the other.
pub fn validate_content_check(c: &ContentCheck) -> Result<(), String> {
    match c.check.as_str() {
        "layer-min-occurrences" => {
            if c.needle.is_empty() || c.at_least == 0 {
                return Err(format!(
                    "content check {:?} on layer {:?} is VACUOUS as declared (needle {:?}, at_least {}) \
                     — a requirement that cannot fail reads as coverage it does not provide",
                    c.check, c.layer, c.needle, c.at_least
                ));
            }
        }
        "layer-absent" => {
            if c.needle.is_empty() {
                return Err(format!("content check {:?} on layer {:?} has no needle", c.check, c.layer));
            }
        }
        "layer-min-lines" | "layer-numeric-column-rows-below" => {
            if c.at_least == 0 {
                return Err(format!(
                    "content check {:?} on layer {:?} requires at_least ≥ 1",
                    c.check, c.layer
                ));
            }
        }
        "layer-distinct-numeric-column-values-at-least" => {
            if c.at_least < 2 {
                return Err(format!(
                    "content check {:?} on layer {:?} requires at_least ≥ 2 (a single distinct value is \
                     the degenerate case it exists to exclude)",
                    c.check, c.layer
                ));
            }
        }
        other => {
            return Err(format!(
                "unknown content check {other:?} on layer {:?}.  An unrecognised tag is a HARD failure, \
                 not a skip: a fixture declaring a predicate the harness does not implement would \
                 otherwise be asserted by nothing.  Implemented: layer-min-occurrences, layer-absent, \
                 layer-min-lines, layer-distinct-numeric-column-values-at-least, \
                 layer-numeric-column-rows-below",
                c.layer
            ));
        }
    }
    Ok(())
}

/// The content-predicate REGISTRY: five pure functions keyed by `check`.
///
/// Each is single-purpose, and each REFUSES a vacuous parameterisation (a zero `at_least`, a missing
/// needle) rather than passing — a requirement that cannot fail is worse than no requirement, because
/// it reads as coverage.  (Those declaration-level guards are also hoisted into
/// [`validate_content_check`], which the loader and the writer call, so a malformed fixture is refused
/// before any bytes exist rather than reported as a changed answer.)
pub fn eval_content_check(c: &ContentCheck, bytes: &[u8]) -> Result<String, String> {
    let text = String::from_utf8_lossy(bytes);
    // Rows of a TAB-separated layer: every line that HAS the requested column.  The header is not
    // skipped positionally — it is excluded by the numeric parse, so a layer with a leading prose
    // banner (a `model-finder` table) needs no special case.
    let numeric_col = |col: usize| -> Vec<f64> {
        text.lines()
            .filter_map(|l| l.split('\t').nth(col))
            .filter_map(|v| v.trim().parse::<f64>().ok())
            .collect()
    };
    match c.check.as_str() {
        "layer-min-occurrences" => {
            if c.needle.is_empty() || c.at_least == 0 {
                return Err(format!(
                    "content check {:?} on layer {:?} is VACUOUS as declared (needle {:?}, at_least {}) \
                     — a requirement that cannot fail reads as coverage it does not provide",
                    c.check, c.layer, c.needle, c.at_least
                ));
            }
            let n = text.matches(c.needle.as_str()).count();
            if n < c.at_least {
                return Err(format!(
                    "layer {:?} contains {:?} {n}× but ≥{} is required.\n    why: {}",
                    c.layer, c.needle, c.at_least, c.why
                ));
            }
            Ok(format!("{:?}×{n}", c.needle))
        }
        "layer-absent" => {
            if c.needle.is_empty() {
                return Err(format!("content check {:?} on layer {:?} has no needle", c.check, c.layer));
            }
            if text.contains(c.needle.as_str()) {
                return Err(format!(
                    "layer {:?} CONTAINS {:?}, which this cell requires to be absent.\n    why: {}",
                    c.layer, c.needle, c.why
                ));
            }
            Ok(format!("no {:?}", c.needle))
        }
        "layer-min-lines" => {
            if c.at_least == 0 {
                return Err(format!("content check {:?} on layer {:?} requires at_least ≥ 1", c.check, c.layer));
            }
            let n = text.lines().filter(|l| !l.trim().is_empty()).count();
            if n < c.at_least {
                return Err(format!(
                    "layer {:?} has {n} non-empty line(s) but ≥{} are required.\n    why: {}",
                    c.layer, c.at_least, c.why
                ));
            }
            Ok(format!("{n} lines"))
        }
        "layer-distinct-numeric-column-values-at-least" => {
            if c.at_least < 2 {
                return Err(format!(
                    "content check {:?} on layer {:?} requires at_least ≥ 2 (a single distinct value is \
                     the degenerate case it exists to exclude)",
                    c.check, c.layer
                ));
            }
            let mut keys: Vec<u64> = numeric_col(c.column).iter().map(|v| v.to_bits()).collect();
            keys.sort_unstable();
            keys.dedup();
            if keys.len() < c.at_least {
                return Err(format!(
                    "layer {:?} column {} has {} distinct numeric value(s) but ≥{} are required — the \
                     quantity this cell exists to discriminate is CONSTANT.\n    why: {}",
                    c.layer,
                    c.column,
                    keys.len(),
                    c.at_least,
                    c.why
                ));
            }
            Ok(format!("col{} {} distinct", c.column, keys.len()))
        }
        "layer-numeric-column-rows-below" => {
            if c.at_least == 0 {
                return Err(format!("content check {:?} on layer {:?} requires at_least ≥ 1", c.check, c.layer));
            }
            let n = numeric_col(c.column).iter().filter(|v| **v < c.below).count();
            if n < c.at_least {
                return Err(format!(
                    "layer {:?} has {n} row(s) with column {} < {} but ≥{} are required.\n    why: {}",
                    c.layer, c.column, c.below, c.at_least, c.why
                ));
            }
            Ok(format!("col{}<{} ×{n}", c.column, c.below))
        }
        other => Err(format!(
            "unknown content check {other:?} on layer {:?}.  An unrecognised tag is a HARD failure, not \
             a skip: a fixture declaring a predicate the harness does not implement would otherwise be \
             asserted by nothing.  Implemented: layer-min-occurrences, layer-absent, layer-min-lines, \
             layer-distinct-numeric-column-values-at-least, layer-numeric-column-rows-below",
            c.layer
        )),
    }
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
    /// The DECLARED exit code, verbatim from [`CellSpec::expect_exit`] at mint.  Absent ⇒ the implicit
    /// `0`, and absent is what keeps the pre-`expect_exit` cells' `input_digest` byte-unmoved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expect_exit: Option<i32>,
    /// sha256 over the canonical bundle of the fields above.  The FAST path; the fields give the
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
    /// ★ REFUSAL cells only: the needles that were MEASURED PRESENT in the **reference** tier's stderr
    /// at mint, recorded SEPARATELY from the frozen bytes and never claimed as a byte certification.
    ///
    /// Why separate: the two tiers' refusal MESSAGES differ by design (the repo's live practice is
    /// **195** `stderr…toContain` needles against **5** `toBe(`), so "the TS bytes equal the native
    /// bytes" — the rule every other layer is certified by — is IMPOSSIBLE for stderr.  What IS
    /// checkable is that the reference refused for the SAME reason, which is what a needle measured
    /// against the reference's own stderr says.  `scripts/golden/mint.ts` asserts each of these against
    /// the live reference run before the mint is allowed to proceed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ts_stderr_needles: Vec<String>,
    /// ★ Present ⇒ this refusal is a **DECLARED NARROWING**: the reference implementation does NOT
    /// refuse this configuration, so the exit code cannot be certified by equality and the cell freezes
    /// a native-only behaviour.
    ///
    /// ⛔ Not an escape hatch: [`write_cell`] requires the reference's exit code to have been SUPPLIED
    /// and to actually DIFFER before it will record one — a narrowing declared where the two tiers agree
    /// is refused as a false statement about the cell's own oracle.  And the cell FAILS loudly the day
    /// the capability is ported (the exit code moves), which is exactly what should happen: the
    /// no-capability-losses directive means every such cell is temporary by construction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared_narrowing: Option<DeclaredNarrowing>,
}

/// A refusal the REFERENCE implementation does not share: the measured reference exit code plus the
/// written justification.  Pure data, so a reviewer reads the trade-off off the fixture.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct DeclaredNarrowing {
    /// The reference tier's own exit code for the same argv, as text — MEASURED at mint, not asserted.
    pub ts_exit_code: String,
    /// Why the native tier refuses where the reference runs, and what the loss is.
    pub why: String,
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

/// sha256 over the canonical bundle `argv ‖ exec_mode ‖ (token, file, sha256)* [‖ expect_exit]`.
///
/// PURE: depends only on the token-form argv (location-independent), the execution mode, the CONTENT of
/// every input, and the DECLARED exit code — never on where the checkout lives.
///
/// ⛔ **The `expect_exit` section is appended ONLY when `Some`,** so the byte stream for every cell that
/// does not declare one is IDENTICAL to the pre-`expect_exit` stream.  That is what keeps the 33
/// committed cells' digests byte-unmoved: appending unconditionally would turn all of them FIXTURE STALE
/// at once, at the moment re-minting an `mcmc` cell still requires the TypeScript being retired.
/// `input_digest_is_byte_unmoved_when_expect_exit_is_absent` pins the equality, by
/// re-implementing the pre-change byte stream inline rather than by comparing the function to itself.
///
/// ⚠ This asymmetry is RUST-ONLY and deliberate: `scripts/golden/mint.ts` does not compute
/// `input_digest` at all, so there is nothing to "fix symmetrically" on that side.
pub fn input_digest(
    argv: &[String],
    exec_mode: &str,
    inputs: &[InputDigest],
    expect_exit: Option<i32>,
) -> String {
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
    if let Some(code) = expect_exit {
        h.update(b"expect_exit\n");
        h.update(code.to_string().as_bytes());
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
    // The DECLARATION-level checks (layer policies, the refusal shape).  Shared with `write_cell`, so a
    // mint cannot write a cell that then refuses to load.
    if let Err(e) = check_spec_policy(spec) {
        return Err(bad(e));
    }
    // ── The refusal family's PROVENANCE rule, pinned in BOTH directions so neither statement can be
    //    made without the other.  A declared narrowing must carry a native-self `exit-code` (the
    //    reference disagreed, so it cannot have certified it); a refusal WITHOUT one must carry a
    //    reference-certified `exit-code` and at least one reference-measured message needle.
    if spec.is_refusal() {
        let ec = cell.artifacts.iter().find(|a| a.layer == "exit-code");
        let ec_by = ec.map(|a| a.certified_by.as_str()).unwrap_or("");
        match &cell.minted.declared_narrowing {
            Some(n) => {
                // ⚠ The invariant is "NOT reference-certified", asserted directly.  An earlier version
                // demanded exactly `"native-self"`, which MEASURED as a real defect: `write_cell`'s Regen
                // arm decays provenance to `"rust-regen"` by design, so a `golden regen` of a narrowing
                // cell wrote a fixture this very check then refused — a permanent GOLDEN UNTRUSTED with
                // no route back except hand-editing.  `rust-regen` is just as honest here (the layer is
                // still native-produced and still not reference-witnessed), so the rule is stated as the
                // thing that must never be true.  Pinned by
                // `a_regen_of_a_declared_narrowing_cell_still_loads`.
                if ec_by == "ts-cli" {
                    return Err(bad(format!(
                        "minted.declared_narrowing is present (the reference exits {:?} here) but the \
                         `exit-code` layer claims certified_by {ec_by:?}.  A code the reference did not \
                         agree with cannot be reference-certified.",
                        n.ts_exit_code
                    )));
                }
                if !cell.minted.ts_stderr_needles.is_empty() {
                    return Err(bad(
                        "minted.declared_narrowing is present (the reference does NOT refuse) yet \
                         ts_stderr_needles records reference REFUSAL needles.  One of the two statements \
                         is wrong — a run that succeeds has no refusal message."
                            .into(),
                    ));
                }
            }
            None if cell.minted.oracle == "ts-cli" => {
                if ec_by != "ts-cli" {
                    return Err(bad(format!(
                        "this refusal cell declares no narrowing, so its `exit-code` must be certified by \
                         EQUALITY with the reference's own code — but the layer says certified_by \
                         {ec_by:?}.  Either supply the reference's exit code at mint, or declare the \
                         narrowing."
                    )));
                }
                if cell.minted.ts_stderr_needles.is_empty() {
                    return Err(bad(
                        "this refusal cell declares no narrowing, so the reference refused too — record \
                         the needle(s) MEASURED in the reference's own stderr in \
                         minted.ts_stderr_needles.  Without them the only cross-tier evidence is an exit \
                         code, and 'an exit code cannot say WHICH guard fired'."
                            .into(),
                    ));
                }
            }
            None => {}
        }
    } else if cell.minted.declared_narrowing.is_some() {
        return Err(bad(
            "minted.declared_narrowing is present on a cell that is not a refusal (expect_exit is \
             absent or 0).  A narrowing is a statement about a refusal the reference does not share; on \
             a parity cell it asserts nothing."
                .into(),
        ));
    }
    // ── The stderr EVIDENCE rule, ★ deliberately NOT gated on `is_refusal()`.  `stderr.txt` is
    //    NATIVE-ONLY, so a needle set is the only cross-tier evidence it can have — true of EVERY cell
    //    that freezes it.  A DECLARED NARROWING is the one exemption (the reference does not refuse, so
    //    there is no shared message to point at), and a `rust-regen` cell has already decayed past
    //    reference provenance.
    if spec.layers.iter().any(|l| l == "stderr.txt")
        && cell.minted.declared_narrowing.is_none()
        && cell.minted.oracle == "ts-cli"
        && cell.minted.ts_stderr_needles.is_empty()
    {
        return Err(bad(
            "this cell freezes a `stderr.txt` layer but records no minted.ts_stderr_needles.  That \
             layer is NATIVE-ONLY — never byte-certified against the reference — so without needles \
             MEASURED in the reference's own stderr it carries no cross-tier evidence whatsoever.  \
             Re-mint with `--ts-stderr-needle <text>` for each sentence both tiers emit"
                .into(),
        ));
    }
    Ok(cell)
}

/// Re-read the REFERENCE's own stderr and check every declared needle against it.
///
/// ★ Extracted because the rule has TWO callers, and the second one was missing: a needle is the ONLY
/// cross-tier evidence `stderr.txt` can have (the layer is in [`NATIVE_ONLY_LAYERS`], never
/// byte-certified), and that is true of EVERY cell freezing it — not only of a refusal.  The
/// requirement sat behind `spec.is_refusal()` until a completeness critic found the first NON-refusal
/// cell to freeze stderr (`cli/import-sidecars`) shipping with `certified_by: "native-self"` and ZERO
/// needles, while the reference's own stderr carried the same WARNs word for word: the evidence
/// existed and no mechanism asked for it.
///
/// ⛔ The needles are a CHECKED FACT inside the writer, never a claim the driver can assert into
/// existence by passing a flag — the premise every other layer gets from the byte-equality gate.
fn recheck_ts_stderr_needles(
    spec: &CellSpec,
    needles: &[String],
    ts_layers: &BTreeMap<String, Vec<u8>>,
) -> Result<(), String> {
    let Some(ref_err) = ts_layers.get(TS_STDERR_EVIDENCE) else {
        return Err(format!(
            "mint refused for {}: {} reference needle(s) were declared, but the reference's own stderr \
             was not supplied, so the writer cannot CHECK any of them.  Pass `--ts-layer \
             {TS_STDERR_EVIDENCE}=<file>` (the driver's `--ts-stderr`).  An unchecked needle is exactly \
             the kind of claim this tier refuses to take from its driver.",
            spec.id,
            needles.len()
        ));
    };
    let ref_text = String::from_utf8_lossy(ref_err);
    for n in needles {
        if !ref_text.contains(n.as_str()) {
            return Err(format!(
                "mint refused for {}: the declared reference needle {n:?} is NOT present in the \
                 reference's own stderr ({} bytes supplied).  There would then be no evidence that the \
                 two tiers said the same thing — only that both returned the same integer.",
                spec.id,
                ref_err.len()
            ));
        }
    }
    Ok(())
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
        // ⛔ A `kernel` cell is NOT this loader's to load, and the skip is BY DESIGN rather than
        // defensive.  Its file is a `KernelCell` (`probe`/`params`/`oracle`/`derivation`), not a
        // `GoldenCell` (`argv`/`artifacts`), so `load_cell` can never parse one — and it freezes its
        // values INLINE, so it references no sibling artifact file and has nothing to orphan.
        //
        // ⚠ MEASURED THE HARD WAY: tightening the `Err` arm below WITHOUT this dispatch turned all 24
        // kernel cells into "declared but does NOT LOAD" and the whole tier INDEX DESYNC.  The former
        // blanket `if let Ok(cell)` skip was load-bearing for exactly this reason and nothing recorded
        // that — the T-15 shape (broadening a guard's predicate is a behaviour change for EVERY row).
        // Dispatched on `probe.is_some()`, the SAME discriminant `verify`/`mint`/`regen` use, so this
        // cannot drift from a family-name list.
        if spec.probe.is_some() {
            continue;
        }
        match load_cell(root, spec) {
            Ok(cell) => {
                for a in &cell.artifacts {
                    if let Some(f) = &a.file {
                        referenced.push(f.clone());
                    }
                }
            }
            // ⛔ Do NOT swallow this.  An un-loadable cell contributes NO references, so its perfectly
            // healthy sibling artifact files then read as ORPHANS — a false INDEX DESYNC layered on top
            // of the real problem, which sends the reader hunting a deleted cell that was never deleted.
            // (This became materially more reachable once `check_spec_policy` started refusing a
            // WEAKENED refusal cell at load: the weakening is the defect, the orphan report is noise.)
            // Reported by name instead, with the real reason.
            Err(v) => problems.push(format!(
                "  cell '{}' is declared but does NOT LOAD, so its frozen artifact files cannot be \
                 accounted for (any that follow are reported as orphans only because of this):\n    {v}",
                spec.id
            )),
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

/// What one run of a cell produced: the bytes of every layer it could collect, keyed by LAYER NAME.
///
/// ★ A generic map rather than the four fixed sinks the `mcmc` family needed, because every
/// `cli`-family cell freezes something that is NOT one of those four — a subcommand's stdout, an
/// `-o <prefix>` sidecar, an `--emit-*` file.
pub struct RunOutput {
    pub layers: BTreeMap<String, Vec<u8>>,
    pub inputs: Vec<InputDigest>,
    pub argv_rendered: Vec<String>,
    /// The process's own standard output, whether or not the cell freezes it as a layer.
    pub stdout: Vec<u8>,
    /// The process's own standard error.  ★ Free from the `Command::output()` the harness already
    /// calls, which used to read `out.stderr` only to interpolate it into an error string and discard
    /// it — so the diagnosis of every refusal was computed and then thrown away.
    pub stderr: Vec<u8>,
    /// The exit status, or `None` when the process was killed by a signal.
    pub exit_code: Option<i32>,
    /// Rendered-path → token substitutions for THIS run, derived as the argv was rendered (W1-3).
    pub paths: PathNormalizer,
    /// Directory prefixes used as a residual-path BACKSTOP: a message may print a directory WITHOUT any
    /// token having produced that exact string (`wrote 3 files to <dir>`), so the pairs alone cannot see
    /// it.  Populated by [`run_cell`] with the work dir, the golden root, and the SYSTEM TEMP DIR.
    ///
    /// ⚠ **`std::env::temp_dir()` is load-bearing and was briefly LOST.**  The pre-W1-3 guard scanned
    /// the golden root AND the system temp dir; rewriting it in terms of the render map silently dropped
    /// the second — and the work dir lives UNDER the temp dir, so a SIBLING temp path (one the binary
    /// made itself with its own `mkdtemp`) stopped being caught.  That is a narrowing of the guard being
    /// replaced, i.e. this repo's T-15 shape, inside the mechanism meant to prevent exactly this class.
    /// An adversarial review caught it; `the_residual_backstop_still_catches_a_self_made_temp_path` pins
    /// it so it cannot be lost again.
    pub path_roots: Vec<String>,
}

impl RunOutput {
    /// Bytes of a named layer.
    pub fn layer(&self, layer: &str) -> Option<&[u8]> {
        self.layers.get(layer).map(|v| v.as_slice())
    }
    /// The exit status as the `exit-code` layer spells it: decimal text, or `"signal"`.
    ///
    /// ★ `"signal"` rather than a number precisely so it can never be silently EQUAL to a declared
    /// code: a cell asking for exit 1 must not be satisfied by a process killed by SIGHUP.
    pub fn exit_code_text(&self) -> String {
        match self.exit_code {
            Some(c) => c.to_string(),
            None => "signal".to_string(),
        }
    }
    /// The last few stderr lines, for a failure report.  Bounded, because a refused run's stderr can be
    /// a whole acceptance table.
    pub fn stderr_tail(&self, lines: usize) -> String {
        let s = String::from_utf8_lossy(&self.stderr);
        let all: Vec<&str> = s.lines().collect();
        let from = all.len().saturating_sub(lines);
        all[from..].join("\n")
    }
    /// The `-o` output, for the mint's TS-equality gate.  Empty when the cell has no `{{out}}` sink.
    pub fn out_sto(&self) -> &[u8] {
        self.layer("out.sto").unwrap_or(&[])
    }
    pub fn trace_tsv(&self) -> &[u8] {
        self.layer("trace.tsv").unwrap_or(&[])
    }
    pub fn move_stats(&self) -> Vec<MoveStat> {
        parse_move_stats(&String::from_utf8_lossy(self.layer("move-stats.tsv").unwrap_or(&[])))
    }
    /// `log_likelihood` column as 16-hex `f64::to_bits()`.
    pub fn log_likelihood_hex(&self) -> Vec<String> {
        trace_log_likelihood_hex(&String::from_utf8_lossy(self.trace_tsv()))
    }
}

/// Every EXACT-MATCH sink token the harness renders, as DATA.
///
/// ⛔ **This exists because two PROSE enumerations of the same vocabulary drifted the moment W1-4 added
/// a seventh token** — the `CellSpec::argv` doc (what a cell author reads to learn which tokens exist)
/// and the empty-layer refusal message (what they are told when a sink is missing) both still listed
/// six, and a completeness critic found both.  *"Unchanged"* is precisely how a hand-maintained list
/// goes stale ([[hand-maintained-list-drift-class]], T-6), so neither is a list any more: the message
/// is BUILT from this constant and the doc POINTS at it.
///
/// It is also load-bearing rather than documentation: [`render_sink_token`] refuses anything not
/// declared here, so an arm added without a declaration renders `None` and the author is told by name
/// which token their cell's layer is missing.
pub const SINK_TOKENS: &[&str] =
    &["{{out}}", "{{trace}}", "{{hash}}", "{{stats}}", "{{outprefix}}", "{{outdir}}"];

/// The PREFIX-form sink families.  They carry a payload (`{{file:emit-model}}`), so they cannot be
/// literals in [`SINK_TOKENS`] — but they are part of the same vocabulary and the same two readers.
pub const SINK_TOKEN_PREFIXES: &[&str] = &["{{file:"];

/// A human-readable enumeration of the vocabulary, DERIVED.  Used in the refusal a cell gets when it
/// declares a layer whose sink token it forgot to pass.
pub fn sink_token_list() -> String {
    let mut v: Vec<String> = SINK_TOKENS.iter().map(|t| format!("`{t}`")).collect();
    v.extend(SINK_TOKEN_PREFIXES.iter().map(|p| format!("`{p}<tag>}}}}`")));
    v.join(" / ")
}

/// The per-run path a sink TOKEN renders to, or `None` when the token is not a sink.
///
/// Single-sourced so the renderer (here), the collector ([`collect_layer`]) and the TS minting driver
/// cannot disagree about where a sink lands.
pub fn render_sink_token(tok: &str, work: &Path) -> Option<PathBuf> {
    // ⛔ The DECLARED vocabulary gates the dispatch, so the constant cannot become documentation that
    // lags the code: an arm reachable only through a token nobody declared is inert, and the author
    // meets `sink_token_list()` in the refusal instead of a silently empty layer.
    if !SINK_TOKENS.contains(&tok) && !SINK_TOKEN_PREFIXES.iter().any(|p| tok.starts_with(p)) {
        return None;
    }
    match tok {
        "{{out}}" => Some(work.join("out.sto")),
        "{{trace}}" => Some(work.join("trace.tsv")),
        "{{hash}}" => Some(work.join("trajectory.hash")),
        "{{stats}}" => Some(work.join("move-stats.tsv")),
        // A PREFIX, not a file: three subcommands take `-o <prefix>` and write `<prefix>.<ext>`.
        "{{outprefix}}" => Some(work.join("prefix")),
        // ★ W1-4: a DIRECTORY, not a file and not a prefix.  `import -o <dir>` creates the directory and
        // writes up to four files INTO it (`input.sto`, `dates.tsv`, `trait.tsv`, `manifest.json`), so
        // neither `{{out}}` (one file) nor `{{outprefix}}` (a stem siblings extend) can express it.
        // ⚠ Rendered as a path that does NOT exist yet: `import` calls `create_dir_all` itself, and
        // pre-creating it would hide a subcommand that stopped doing so.
        "{{outdir}}" => Some(work.join("outdir")),
        t if t.starts_with("{{file:") && t.ends_with("}}") => {
            Some(work.join(format!("file-{}", &t[7..t.len() - 2])))
        }
        _ => None,
    }
}

/// Resolve a LAYER tag to the bytes the run produced for it.  Pure dispatch on the tag; the
/// `outprefix:` / `file:` forms derive their path from the ARGV TOKEN that created it, so a cell
/// cannot declare a layer whose sink it forgot to pass without being told which token is missing.
fn collect_layer(
    layer: &str,
    spec: &CellSpec,
    work: &Path,
    stdout: &[u8],
    stderr: &[u8],
    exit_text: &str,
) -> Result<Vec<u8>, String> {
    let rd = |p: PathBuf| -> Vec<u8> { std::fs::read(p).unwrap_or_default() };
    let needs = |tok: &str| -> Result<PathBuf, String> {
        if !spec.argv.iter().any(|a| a == tok) {
            return Err(format!(
                "cell {} declares layer {layer:?}, whose bytes come from the {tok} sink, but its argv \
                 never passes that token",
                spec.id
            ));
        }
        render_sink_token(tok, work)
            .ok_or_else(|| format!("cell {}: {tok} is not a sink token", spec.id))
    };
    match layer {
        // The digest is 16 hex chars in a file; it is frozen INLINE, trimmed.
        "trajectory-digest" => Ok(String::from_utf8_lossy(&rd(needs("{{hash}}")?)).trim().as_bytes().to_vec()),
        "out.sto" => Ok(rd(needs("{{out}}")?)),
        "trace.tsv" => Ok(rd(needs("{{trace}}")?)),
        "move-stats.tsv" => Ok(rd(needs("{{stats}}")?)),
        "stdout.txt" => Ok(stdout.to_vec()),
        "stderr.txt" => Ok(stderr.to_vec()),
        // Not a sink: the status the process itself returned.  Decimal text so the frozen artifact is
        // human-readable in the cell file and a mismatch reports two numbers.
        "exit-code" => Ok(exit_text.as_bytes().to_vec()),
        _ => {
            if let Some(suffix) = layer.strip_prefix("outprefix:") {
                let p = needs("{{outprefix}}")?;
                let mut s = p.into_os_string();
                s.push(suffix);
                return Ok(rd(PathBuf::from(s)));
            }
            if let Some(tag) = layer.strip_prefix("file:") {
                return Ok(rd(needs(&format!("{{{{file:{tag}}}}}"))?));
            }
            // ★ W1-4: one named file INSIDE the `{{outdir}}` directory.  Like `outprefix:` and `file:`,
            // the layer name derives its path from the ARGV TOKEN that produced it, so a cell cannot
            // declare a layer whose sink it forgot to pass without being told which token is missing —
            // and there is no second list to keep in step with `argv`.
            if let Some(name) = layer.strip_prefix("outdir:") {
                return Ok(rd(needs("{{outdir}}")?.join(name)));
            }
            Err(format!("cell {}: unknown layer tag {layer:?}", spec.id))
        }
    }
}

/// The frozen artifact's file name under `cells/<family>/`, derived from the layer tag.
///
/// ⚠ The four `mcmc` layer names must keep producing their EXISTING names (`<stem>.out.sto`,
/// `<stem>.trace.tsv`, `<stem>.move-stats.tsv`) or the four committed cells' `artifacts[].file`
/// entries would stop resolving.
pub fn layer_file_name(stem: &str, layer: &str) -> String {
    if let Some(suffix) = layer.strip_prefix("outprefix:") {
        // `outprefix:.clades.tsv` → `<stem>.clades.tsv`.
        return format!("{stem}{}", if suffix.starts_with('.') { suffix.to_string() } else { format!(".{suffix}") });
    }
    if let Some(tag) = layer.strip_prefix("file:") {
        return format!("{stem}.{tag}");
    }
    if let Some(name) = layer.strip_prefix("outdir:") {
        // `outdir:input.sto` → `<stem>.input.sto`.
        return format!("{stem}.{name}");
    }
    let ext = layer.rsplit('.').next().unwrap_or("txt");
    let base = layer.trim_end_matches(&format!(".{ext}"));
    format!("{stem}.{base}.{ext}")
}

/// Render a cell's token argv AND the `(rendered, token)` map in ONE pass — the only place either is
/// derived.
///
/// ★ Extracted because a SECOND consumer appeared and the alternative was a replica.  `golden_cli.rs`'s
/// ExecMode-premise test deliberately bypasses [`run_cell`] (it must NOT pass `--reproducible`), yet it
/// compares against FROZEN bytes which are normalised for a normalised layer — so without the same map
/// it would report every such cell as ExecMode-SENSITIVE, a false positive produced by normalisation
/// rather than by the execution mode.  A replica would have drifted, as the residual-root replica
/// already did once.
///
/// ⚠ **THREE consumers, not two** — an earlier version of this comment claimed two and an adversarial
/// review found the third: `golden_mcmc.rs::run_without_reproducible` had its own hand-written render
/// loop for the same reason (no `--reproducible`).  It now calls this function too.  ⛔ The remaining
/// replica is DELIBERATE and cross-tier: `scripts/golden/mint.ts`'s `renderWithPaths`, which cannot
/// share Rust code and whose drift cannot bless anything (the Rust writer re-checks the bytes and
/// refuses by name).
///
/// ⚠ The returned argv does NOT include the leading `--reproducible`: that is [`run_cell`]'s to add,
/// and it is the source of the off-by-one that makes zipping `spec.argv` against
/// [`RunOutput::argv_rendered`] wrong.
pub fn render_argv_with_paths(
    spec: &CellSpec,
    root: &Path,
    work: &Path,
) -> Result<(Vec<String>, PathNormalizer), String> {
    let mut argv: Vec<String> = Vec::with_capacity(spec.argv.len());
    // Only PATH-BEARING tokens are recorded: `spec.argv` also holds `"42"` and `"mcmc"`, and
    // substituting those would rewrite every unrelated digit in a text layer.
    let mut paths = PathNormalizer::default();
    for tok in &spec.argv {
        if let Some(p) = render_sink_token(tok, work) {
            let rendered = path_str(&p);
            paths.record(rendered.clone(), tok);
            argv.push(rendered);
            continue;
        }
        argv.push(match tok.as_str() {
            t if t.starts_with("{{in:") && t.ends_with("}}") => {
                let name = &t[5..t.len() - 2];
                let ir = spec
                    .inputs
                    .iter()
                    .find(|i| i.token == name)
                    .ok_or_else(|| format!("cell {}: argv references {{{{in:{name}}}}} but no such input is declared", spec.id))?;
                let rendered = path_str(&root.join(&ir.file));
                paths.record(rendered.clone(), t);
                rendered
            }
            t => t.to_string(),
        });
    }
    Ok((argv, paths.seal()))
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

    let (rendered_argv, paths) = render_argv_with_paths(spec, root, work)?;
    let mut argv: Vec<String> = Vec::with_capacity(rendered_argv.len() + 1);
    argv.push("--reproducible".to_string());
    argv.extend(rendered_argv);

    let out = std::process::Command::new(bin)
        .args(&argv)
        .output()
        .map_err(|e| format!("spawn {}: {e}", bin.display()))?;
    // ⛔ A NON-ZERO EXIT IS NOT AN ERROR HERE.  It used to be — `if !out.status.success() { return
    // Err(..) }` — which made a refusal cell unrunnable: the verdict was `EngineChanged { layer:
    // "spawn" }` before a single layer was collected, so the 51 of 73 `native-cli-*` suites that assert
    // a named refusal had no expressible shape at all.  The exit code is now DATA (a layer and a
    // declaration), and `verify_cell` compares it against `CellSpec::expect_exit`.
    //
    // ⚠ A genuine spawn failure (a missing binary) is still an `Err` above, and must stay one: that is
    // a broken harness, not an answer.
    let exit_text = match out.status.code() {
        Some(c) => c.to_string(),
        None => "signal".to_string(),
    };
    let mut layers: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for layer in &spec.layers {
        layers.insert(
            layer.clone(),
            collect_layer(layer, spec, work, &out.stdout, &out.stderr, &exit_text)?,
        );
    }
    // `move-stats.tsv` drives the non-vacuity counters even when the cell does not FREEZE it, so
    // collect it whenever the sink is present.  (Without this a cell that passes `--move-stats` but
    // freezes only `out.sto` would report "proposed 0 times" instead of the real counters.)
    if spec.argv.iter().any(|a| a == "{{stats}}") {
        layers
            .entry("move-stats.tsv".into())
            .or_insert_with(|| std::fs::read(work.join("move-stats.tsv")).unwrap_or_default());
    }
    Ok(RunOutput {
        layers,
        inputs,
        argv_rendered: argv,
        stdout: out.stdout,
        stderr: out.stderr,
        exit_code: out.status.code(),
        paths,
        // Every PREFIX a run can echo, each DERIVED rather than guessed: the work dir, the golden root,
        // the system temp dir (a needle the pre-W1-3 guard had and the first rewrite dropped), the cwd
        // (what a relative `--index` renders against) and `$HOME` (a model file referenced from outside
        // the golden tree).  ⚠ `residual()`'s docs state what this still cannot see — it is a backstop
        // against the realistic cases, not a proof of location-independence.
        path_roots: {
            let mut r = vec![path_str(work), path_str(root), path_str(&std::env::temp_dir())];
            if let Ok(cwd) = std::env::current_dir() {
                r.push(path_str(&cwd));
            }
            match std::env::var_os("HOME") {
                Some(home) => r.push(home.to_string_lossy().to_string()),
                // ⛔ NOT a silent skip (T-17).  With `HOME` unset the residual backstop is WEAKER by one
                // root, so a home-relative path could survive into frozen bytes — and the quiet
                // `if let Some(..)` said nothing about it.  A completeness critic caught it.  A note
                // rather than a refusal: a run in an environment without `HOME` is legitimate, and the
                // other four roots still apply.
                None => eprintln!(
                    "golden: note — $HOME is unset, so the path-residual backstop is checking \
                     {} root(s) instead of {}.  A path under a home directory could survive \
                     un-normalised into frozen bytes; the other roots (work dir, golden root, \
                     system temp dir, cwd) are unaffected.",
                    r.len(),
                    r.len() + 1
                ),
            }
            // Longest first, so the report names the most specific prefix that matched.
            r.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
            r.dedup();
            r
        },
    })
}

fn path_str(p: &Path) -> String {
    p.to_string_lossy().to_string()
}

// ───────────────────────────────────────────────────────────── verifying a cell

/// The `mcmc` family's layer check order: most discriminating first.  Measured — see the module docs:
/// `out.sto` is blind to an ExecMode change on 4/4 cells of the first tranche, the trajectory digest
/// catches all 4.
///
/// ⚠ This is now the DOCUMENTED order for that family rather than the harness's only order: the check
/// order is per-cell DATA (`CellSpec::layers`), because a `cli`-family cell freezes layers that are not
/// in this list at all.  `golden_mcmc.rs` pins every `mcmc` cell's `layers` against this constant, so
/// the measured ordering rationale cannot drift away from the cells it was measured on.
pub const MCMC_LAYER_ORDER: [&str; 4] = ["trajectory-digest", "trace.tsv", "out.sto", "move-stats.tsv"];

/// Layers the reference implementation cannot BYTE-CERTIFY, so a mint must not claim it witnessed them.
///
/// ⚠ Two DISTINCT reasons sit on this one list, and the distinction matters when reading a cell:
/// * `trajectory-digest`, `move-stats.tsv` — the TS CLI has **no counterpart at all** (no
///   `--trajectory-hash`, no `--move-stats`).  Their cross-tier anchors are elsewhere:
///   `native-cli-trajectory-hash.test.ts` (native == wasm per move) for the digest, and the TS
///   acceptance table recorded as text in `minted.non_vacuity_at_mint` for the counters.
/// * `stderr.txt` — the TS CLI **does** produce stderr, but the two tiers' messages differ BY DESIGN,
///   so "the reference bytes equal the native bytes" is impossible rather than merely unmeasured.  Its
///   cross-tier evidence is `minted.ts_stderr_needles`: needles MEASURED in the reference's own stderr,
///   recorded separately and counted, never presented as a byte certification.
///
/// ⛔ `exit-code` is deliberately NOT on this list: an exit code is a single integer both tiers emit, so
/// it IS certifiable by equality — and when the two disagree, that is a DECLARED NARROWING
/// ([`DeclaredNarrowing`]) rather than a layer nobody can certify.
pub const NATIVE_ONLY_LAYERS: [&str; 3] = ["trajectory-digest", "move-stats.tsv", "stderr.txt"];

/// Verify one cell.  STALENESS IS CHECKED BEFORE THE BINARY IS EVEN RUN, so a changed question can
/// never be reported as a regression.
///
/// The second half of the pair is a REPORT: text that is printed on a PASS as well, so a property that
/// is true-but-drifting (a `recorded` layer whose bytes moved, the count of reference-measured needles a
/// refusal rests on) is visible every run instead of only when something turns red.  Same shape as
/// [`crate::cli::golden_probes::verify_kernel_cell`], so the two families' drivers are uniform.
pub fn verify_cell(bin: &Path, root: &Path, spec: &CellSpec, work: &Path) -> (Verdict, String) {
    let mut report = String::new();
    let cell = match load_cell(root, spec) {
        Ok(c) => c,
        Err(v) => return (v, report),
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
                return (
                    Verdict::FixtureStale {
                        id: spec.id.clone(),
                        fields: vec![format!("input {} is unreadable ({e})", p.display())],
                    },
                    report,
                )
            }
        }
    }
    let here = input_digest(&spec.argv, "Audit", &inputs, spec.expect_exit);
    if here != cell.question.input_digest {
        return (
            Verdict::FixtureStale {
                id: spec.id.clone(),
                fields: stale_fields(&cell.question, &spec.argv, "Audit", &inputs, spec.expect_exit),
            },
            report,
        );
    }

    // ── (2) run.  A non-zero exit is an ANSWER now, not a harness error; only a failure to spawn is.
    let run = match run_cell(bin, root, spec, work) {
        Ok(r) => r,
        Err(e) => {
            return (
                Verdict::EngineChanged {
                    id: spec.id.clone(),
                    layer: "spawn".into(),
                    detail: format!(
                        "  the cell no longer RUNS AT ALL (the binary is missing, or a declared layer's \
                         sink token is absent from the argv); the frozen question is unchanged, so this \
                         is a behaviour change, not a stale fixture.\n  {e}"
                    ),
                },
                report,
            )
        }
    };

    // ── (2a) THE EXIT CODE, before any layer.  Checked here rather than left to the `exit-code` layer
    //         comparison because the MESSAGE matters: "the cell asked for exit 1 and got 101" names the
    //         failure, where a byte diff of `"1"` against `"101"` buries it — and a cell that declares
    //         no exit code at all (every one of the 33 committed cells) has no such layer to compare.
    let want = spec.wanted_exit();
    if run.exit_code != Some(want) {
        return (
            Verdict::EngineChanged {
                id: spec.id.clone(),
                layer: "exit-code".into(),
                detail: format!(
                    "  this cell asks for exit {want}{}; the binary returned {}.\n  ★ For a REFUSAL cell \
                     the usual cause is that the guard stopped firing (now exit 0 — the capability was \
                     ported, so re-mint this as a parity cell) or started PANICKING (exit 101 — a clean \
                     deferral became a crash).\n  stderr (last 12 lines):\n{}",
                    if spec.expect_exit.is_some() { " (declared)" } else { " (the implicit default)" },
                    run.exit_code_text(),
                    indent(&run.stderr_tail(12), "    "),
                ),
            },
            report,
        );
    }
    if spec.is_refusal() {
        report.push_str(&format!(
            "refusal: exit {want} frozen; stderr RECORDED, {} needle check(s); reference needles {}",
            spec.require.content.iter().filter(|c| c.layer == "stderr.txt").count(),
            match &cell.minted.declared_narrowing {
                Some(n) => format!("n/a — DECLARED NARROWING (reference exits {})", n.ts_exit_code),
                None => format!("{} recorded (not byte-certified)", cell.minted.ts_stderr_needles.len()),
            }
        ));
    }

    // ── (3) compare, layer by layer, in the cell's DECLARED check order.
    for layer in spec.layers.iter().map(String::as_str) {
        // `load_cell` already refused a cell that declares a layer it does not freeze, so the artifact
        // must be present; `continue` here would be a silent skip of a declared layer.
        let Some(a) = cell.artifacts.iter().find(|a| a.layer == layer) else { continue };
        let golden: Vec<u8> = match (&a.file, &a.value) {
            (Some(f), _) => match std::fs::read(root.join(f)) {
                Ok(b) => b,
                Err(e) => {
                    return (
                        Verdict::IndexDesync {
                            detail: format!(
                                "  cell {} layer {layer}: frozen bytes {f} unreadable: {e}",
                                spec.id
                            ),
                        },
                        report,
                    )
                }
            },
            (None, Some(v)) => v.as_bytes().to_vec(),
            (None, None) => {
                return (
                    Verdict::GoldenUntrusted {
                        id: spec.id.clone(),
                        reason: format!("layer {layer} has neither a `file` nor an inline `value`"),
                    },
                    report,
                )
            }
        };
        // The tamper gate applies to a `recorded` layer too: it is still FROZEN DATA in the repo, and
        // "the bytes were edited out from under their own digest" is a statement about the fixture, not
        // about the comparison policy.
        if sha256_hex(&golden) != a.sha256 {
            return (
                Verdict::GoldenUntrusted {
                    id: spec.id.clone(),
                    reason: format!(
                        "layer {layer}: the frozen bytes do not match the sha256 recorded in the cell \
                         ({} on disk vs {} declared) — the fixture has been edited out from under its \
                         own digest",
                        sha256_hex(&golden),
                        a.sha256
                    ),
                },
                report,
            );
        }
        let Some(raw) = run.layer(layer) else { continue };
        // ★ W1-3: a layer declaring `normalize: ["paths"]` is compared AFTER token-reverse substitution,
        // on both sides — the frozen bytes were normalised at mint, so this is the only way the
        // comparison is apples-to-apples.  A layer that declares nothing is compared verbatim.
        let normalized: Vec<u8>;
        let current: &[u8] = if spec.normalizes_paths(layer) {
            normalized = run.paths.apply(raw);
            &normalized
        } else {
            raw
        };
        if current == golden.as_slice() {
            continue;
        }
        // ── RECORDED: stored, sha-guarded, NOT compared.  A difference is information, never a verdict
        //    — the whole reason the policy exists (a refusal-message copy-edit must not read as ENGINE
        //    CHANGED).  The content predicates below still run against the CURRENT bytes, so what the
        //    cell actually asserts about this layer is re-measured either way.
        if spec.is_recorded(layer) {
            report.push_str(&format!(
                "\n  recorded-differs: {layer} (frozen {} B sha {}…, current {} B sha {}…) — RECORDED, \
                 not compared; this cell's assertion about it is its content predicate(s), re-measured \
                 above",
                golden.len(),
                &sha256_hex(&golden)[..12],
                current.len(),
                &sha256_hex(current)[..12],
            ));
            continue;
        }
        return (
            Verdict::EngineChanged {
                id: spec.id.clone(),
                layer: layer.into(),
                detail: layer_diff_report(layer, &golden, current, &cell, &run),
            },
            report,
        );
    }

    // ── (3) NON-VACUITY, re-measured.  A cell that stopped exercising its subject is a FAILING cell.
    let stats = run.move_stats();
    let get = |name: &str| stats.iter().find(|s| s.name == name).cloned();
    for want in &spec.require.proposed {
        match get(want) {
            Some(s) if s.proposed > 0 => {}
            other => {
                return (Verdict::EngineChanged {
                    id: spec.id.clone(),
                    layer: "non-vacuity".into(),
                    detail: format!(
                        "  the move {want:?} was PROPOSED 0 times, but this cell exists to exercise it \
                         (observed: {other:?}).\n  A frozen golden that exercises nothing passes \
                         forever; that is why this is a failure and not a warning.\n  all counters: {}",
                        fmt_stats(&stats)
                    ),
                }, report)
            }
        }
    }
    for want in &spec.require.accepted {
        match get(want) {
            Some(s) if s.accepted > 0 => {}
            other => {
                return (Verdict::EngineChanged {
                    id: spec.id.clone(),
                    layer: "non-vacuity".into(),
                    detail: format!(
                        "  the move {want:?} was ACCEPTED 0 times (observed: {other:?}).  A topology/align \
                         mover that never accepts has not exercised the path this cell freezes.\n  all \
                         counters: {}",
                        fmt_stats(&stats)
                    ),
                }, report)
            }
        }
    }
    if spec.require.term_operator_proposed_at_least > 0 {
        let t = get("termOperator").map(|s| s.proposed).unwrap_or(0);
        if t < spec.require.term_operator_proposed_at_least {
            return (Verdict::EngineChanged {
                id: spec.id.clone(),
                layer: "non-vacuity".into(),
                detail: format!(
                    "  term-operator proposals = {t}, required ≥ {} — this cell's OWNER move never ran.\n  \
                     all counters: {}",
                    spec.require.term_operator_proposed_at_least,
                    fmt_stats(&stats)
                ),
            }, report);
        }
    }
    // ── (4) CONTENT non-vacuity, for cells with no move-stats to read (every subcommand).  Evaluated
    //        against the FRESH run, so it is re-measured rather than remembered, and it survives a
    //        `golden regen` that rewrites the frozen bytes.
    for c in &spec.require.content {
        if !spec.layers.iter().any(|l| l == &c.layer) {
            return (Verdict::GoldenUntrusted {
                id: spec.id.clone(),
                reason: format!(
                    "content check {:?} reads layer {:?}, which this cell does not declare (declared: {})",
                    c.check,
                    c.layer,
                    spec.layers.join(", ")
                ),
            }, report);
        }
        let Some(raw) = run.layer(&c.layer) else {
            return (Verdict::EngineChanged {
                id: spec.id.clone(),
                layer: "non-vacuity".into(),
                detail: format!("  layer {:?} produced no bytes to run the content checks against", c.layer),
            }, report);
        };
        // ★ Evaluated against the NORMALISED text for a normalised layer, so what the cell asserts is
        // what it freezes.  A needle may then legitimately name a TOKEN (`-m '{{in:lg}}'`), which is the
        // readable form and the location-independent one.
        let norm_holder: Vec<u8>;
        let bytes: &[u8] = if spec.normalizes_paths(&c.layer) {
            norm_holder = run.paths.apply(raw);
            &norm_holder
        } else {
            raw
        };
        if let Err(e) = eval_content_check(c, bytes) {
            return (Verdict::EngineChanged {
                id: spec.id.clone(),
                layer: "non-vacuity".into(),
                detail: format!(
                    "  content requirement {:?} FAILED: {e}\n  A frozen golden that exercises nothing \
                     passes forever; that is why this is a failure and not a warning.",
                    c.check
                ),
            }, report);
        }
    }
    (Verdict::Ok, report)
}

/// Indent every line of a block of text, so a nested report stays readable inside a verdict message.
fn indent(text: &str, pad: &str) -> String {
    text.lines().map(|l| format!("{pad}{l}")).collect::<Vec<_>>().join("\n")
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
fn stale_fields(
    q: &Question,
    argv: &[String],
    exec_mode: &str,
    inputs: &[InputDigest],
    expect_exit: Option<i32>,
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if q.exec_mode != exec_mode {
        out.push(format!("exec_mode: golden asks {:?}, harness supplies {:?}", q.exec_mode, exec_mode));
    }
    if q.expect_exit != expect_exit {
        out.push(format!(
            "expect_exit: golden asks {:?}, harness supplies {:?} — the DECLARED exit code is part of the \
             question, so this is a changed question and not a regression (note `None` and `Some(0)` are \
             deliberately DIFFERENT questions: one asks nothing, the other asks for success explicitly)",
            q.expect_exit, expect_exit
        ));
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
    /// Certify against the TypeScript CLI.  `ts_layers` holds the TS CLI's own bytes PER LAYER (its
    /// `-o` output under `"out.sto"`, its `--trace` under `"trace.tsv"`, its stdout under
    /// `"stdout.txt"`, an `-o <prefix>` sidecar under `"outprefix:<suffix>"`, …); the writer REFUSES
    /// unless **every** frozen layer either has TS bytes that EQUAL the native bytes, or is one of
    /// [`NATIVE_ONLY_LAYERS`].  The certification is therefore a checked fact, not a claim.
    Mint {
        ts_layers: BTreeMap<String, Vec<u8>>,
        gate_at_mint: String,
        cross_checks: Vec<String>,
        /// REFUSAL cells: needles the driver MEASURED in the reference's own stderr.  Required when the
        /// reference refuses too (it is then the only cross-tier evidence about WHY); refused when the
        /// cell declares a narrowing (a successful run has no refusal message).
        ts_stderr_needles: Vec<String>,
        /// REFUSAL cells only: present ⇒ the reference does NOT refuse, so this is a declared narrowing.
        /// The writer requires the reference's exit code to have been supplied AND to differ before it
        /// will record one.
        declared_narrowing: Option<String>,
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
    // ── The DECLARATION-level checks, shared with `load_cell`, FIRST: a mint that writes a cell the
    //    verifier would refuse to load is a fixture nobody can check, discovered one commit later.
    check_spec_policy(spec).map_err(|e| format!("mint/regen refused for {}: {e}", spec.id))?;
    // ── ★ **THE UTF-8 PRE-PASS — what the dropped two-name `normalize` allow-list was ACTUALLY
    //    protecting, derived from the bytes instead of from a list of layer names.**
    //    `PathNormalizer::apply` round-trips through `String::from_utf8_lossy`, so normalising a
    //    non-text layer would replace every invalid sequence with U+FFFD and freeze the CORRUPTION as
    //    the cell's answer — a wrong value certified, which is this tier's dominant risk.
    //
    //    ⛔ **MODE-INDEPENDENT, and that placement is a fix an adversarial review forced.**  It first
    //    landed inside the `WriteMode::Mint` arm, so a `golden regen` — the one write path that takes
    //    the engine's current bytes with NO reference certification at all — skipped the only guard
    //    installed to replace the deleted list.  It also runs BEFORE the certification loop so the
    //    refusal names the CAUSE: inside the artifact loop it surfaced as an unexplained
    //    native-vs-reference SIZE mismatch (the lossy decode expands one bad byte to three).
    for layer in spec.normalize.keys() {
        let raw = run.layer(layer).unwrap_or(&[]);
        if let Err(e) = std::str::from_utf8(raw) {
            return Err(format!(
                "mint/regen refused for {}: layer {layer:?} declares `normalize: [\"paths\"]` but its \
                 bytes are not valid UTF-8 ({e}).  Normalisation substitutes TEXT, so it would \
                 round-trip these bytes through a lossy decode and freeze the corruption as the answer. \
                 A binary layer cannot be normalised; make it location-independent at SOURCE instead.",
                spec.id
            ));
        }
    }
    // ── the certification gate: for a mint, the native bytes MUST equal the TS CLI's.
    let narrowing_record;
    let needles_record;
    // ── Every declared instrument, over the bytes about to be frozen — see
    //    [`check_content_instruments`] for why this is mode-independent and why it is safe for every
    //    existing row.
    check_content_instruments(
        spec,
        run,
        match &mode {
            WriteMode::Mint { .. } => "mint",
            WriteMode::Regen { .. } => "regen",
        },
    )?;
    let (oracle, gate, checks, git_sha, date, mut history) = match &mode {
        WriteMode::Mint {
            ts_layers,
            gate_at_mint,
            cross_checks,
            ts_stderr_needles,
            declared_narrowing,
            git_sha,
            date,
        } => {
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
            // ★ A cell with NO non-vacuity instrument passes forever.  `require` is move-stats-only, so
            // a SUBCOMMAND cell must declare `require.content`; refused here rather than discovered
            // later as a cell nobody can tell from decoration.
            if spec.require.is_empty() {
                return Err(format!(
                    "mint refused for {}: the cell declares NO non-vacuity requirement at all (no \
                     `require.proposed`/`accepted`/`term_operator_proposed_at_least`, no \
                     `require.content`).  A frozen golden that exercises nothing passes forever.",
                    spec.id
                ));
            }
            // ★ EVERY frozen layer must be accounted for: TS-certified (bytes supplied AND equal) or a
            // declared native-only artifact.  The previous `_ => "rust-regen"` fall-through would have
            // stamped an UNCERTIFIED provenance onto a mint, i.e. a cell asserting a false fact about
            // its own oracle.
            // ── ★ THE REFUSAL FAMILY'S OWN PROVENANCE RULE (and the one place a reference MISMATCH is
            //    legal).  Settled here, before the generic per-layer equality loop, because `exit-code`
            //    is the one layer whose reference bytes may legitimately DIFFER — and only under an
            //    explicit, checked declaration.
            //
            //    ⚠ PLAN CORRECTION, measured.  The plan's W1-1(c) says "`exit-code` is TS-certified by
            //    equality of the CODE", which is true for the subset where the reference refuses too
            //    (MEASURED: `--sample-tkfdp --gamma 4` ⇒ both tiers exit 1 with the identical sentence).
            //    But a large part of the refusal tranche is the OPPOSITE shape: the native tier refuses a
            //    configuration the reference RUNS (MEASURED: `--replica --rungs 2
            //    --sample-raser-persite` ⇒ native 1, reference 0; likewise `--replica --time-tree`).
            //    Those are DECLARED NARROWINGS, and under the no-capability-losses directive each one is
            //    temporary by construction — so the cell must record the trade-off, not a false
            //    certification, and must FAIL loudly the day the exit code moves to 0.
            // ★ The run must actually ANSWER the question the cell declares.  Without this the writer
            // would happily freeze an `exit-code` artifact of (say) `"0"` into a cell whose
            // `expect_exit` is 1 — mint reports success and the very first verify is red, blaming the
            // engine for a fixture defect.  `mint.ts` checks this too; the writer must not RELY on the
            // driver, which is the entire premise of the mint gate.
            if run.exit_code != Some(spec.wanted_exit()) {
                return Err(format!(
                    "mint refused for {}: the cell declares exit {} but the run returned {}.  A cell may \
                     only freeze the answer it actually asks for.",
                    spec.id,
                    spec.wanted_exit(),
                    run.exit_code_text()
                ));
            }
            if spec.is_refusal() {
                // ⛔ The mandatory panic-absent predicate, re-measured HERE as well as at verify: a mint
                // is the one moment the cell's claim "this is a clean deferral" is established, and the
                // writer must not take it from the index on trust.
                // (The refusal cell's own stderr predicate is covered by
                // `check_content_instruments` above, which since W1-5 runs for EVERY layer of EVERY
                // write mode — this used to be the only place any instrument was re-checked at mint.)
                let ts_code = ts_layers.get("exit-code").map(|b| String::from_utf8_lossy(b).trim().to_string());
                let native_code = run.exit_code_text();
                // ⚠ THREE shapes, not two, and the third must be REFUSED rather than filed as one of the
                // other two.  An earlier version defined a narrowing as merely "the codes differ", which
                // silently swept in the case where BOTH tiers refuse with DIFFERENT codes — a real
                // possibility, a genuine faithfulness question, and NOT a capability loss.  Filing it as
                // a narrowing would record a false fact and would then refuse its reference needles.
                if declared_narrowing.is_some() {
                    if let Some(ts) = ts_code.as_deref() {
                        if ts != "0" && ts != native_code {
                            return Err(format!(
                                "mint refused for {}: the reference exits {ts} and the native tier exits \
                                 {native_code} — BOTH refuse, with DIFFERENT codes.  That is neither a \
                                 shared refusal (the codes do not match) nor a declared narrowing (a \
                                 narrowing means the reference RUNS the configuration, i.e. exits 0).  It \
                                 is a faithfulness question in its own right: decide it, do not file it \
                                 as a capability loss.",
                                spec.id
                            ));
                        }
                    }
                }
                match (declared_narrowing.as_ref(), ts_code.as_deref()) {
                    (Some(_), None) => {
                        return Err(format!(
                            "mint refused for {}: a DECLARED NARROWING must be a CHECKED fact — supply the \
                             reference's own exit code with `--ts-layer exit-code=<file>` so the writer \
                             can verify the two tiers really do disagree.  Without it the declaration is \
                             an unverified claim, i.e. a blanket licence to freeze any mismatch.",
                            spec.id
                        ));
                    }
                    (Some(_), Some(ts)) if ts == native_code => {
                        return Err(format!(
                            "mint refused for {}: a DECLARED NARROWING was passed, but the reference exits \
                             {ts} here — the SAME code as the native tier.  The declaration would be a \
                             FALSE statement about this cell's own oracle.  Drop the narrowing flag: this \
                             cell IS certifiable by equality, and should record the reference's refusal \
                             needle(s) instead.",
                            spec.id
                        ));
                    }
                    (Some(why), Some(_)) if why.trim().chars().count() < 40 => {
                        return Err(format!(
                            "mint refused for {}: the declared narrowing's justification is {} character(s). \
                             Record WHAT the reference does here and WHAT the loss is — a one-word \
                             narrowing is indistinguishable from an unexplained mismatch.",
                            spec.id,
                            why.trim().chars().count()
                        ));
                    }
                    (Some(_), Some(_)) => {
                        if !ts_stderr_needles.is_empty() {
                            return Err(format!(
                                "mint refused for {}: a DECLARED NARROWING means the reference does NOT \
                                 refuse, yet {} reference REFUSAL needle(s) were supplied.  One of the two \
                                 statements is wrong — a run that succeeds has no refusal message.",
                                spec.id,
                                ts_stderr_needles.len()
                            ));
                        }
                    }
                    (None, None) => {
                        return Err(format!(
                            "mint refused for {}: a refusal cell freezes `exit-code` byte-exact, so the \
                             reference's own exit code must be supplied (`--ts-layer exit-code=<file>`). \
                             Either it AGREES — and the layer is reference-certified — or it does not, and \
                             the cell needs `--declared-narrowing <why>`.  There is no third option in \
                             which the code is frozen uncertified.",
                            spec.id
                        ));
                    }
                    (None, Some(ts)) if ts != native_code => {
                        return Err(format!(
                            "mint refused for {}: the reference exits {ts} where the native tier exits {} \
                             — so this refusal is NOT shared, and freezing it silently would record a \
                             capability difference as though it were parity.  Pass \
                             `--declared-narrowing <why>` to record it deliberately.",
                            spec.id, native_code
                        ));
                    }
                    (None, Some(_)) => {
                        // The reference refused too, with the same code.  Then its MESSAGE is the only
                        // cross-tier evidence about WHY — and 'an exit code cannot say WHICH guard
                        // fired' is this repo's own rule, so at least one measured needle is mandatory.
                        if ts_stderr_needles.is_empty() {
                            return Err(format!(
                                "mint refused for {}: the reference refuses here too, so record the \
                                 needle(s) MEASURED in its own stderr (`--ts-stderr-needle <text>`). \
                                 Without them the whole cross-tier claim is one integer, and an exit code \
                                 cannot say WHICH guard fired.",
                                spec.id
                            ));
                        }
                        // ★ ...and each needle must be a CHECKED FACT inside the writer, not a claim the
                        // driver can assert into existence by passing a flag.  That is this tier's whole
                        // premise, stated in the module docs and enforced for every other layer by the
                        // byte-equality gate; `ts_stderr_needles` was the one statement that had no
                        // re-check, so the reference's own stderr is supplied as `--ts-stderr` and
                        // RE-READ here.  (Those bytes are evidence, never frozen: the two tiers' wording
                        // differs by design, which is why `stderr.txt` is native-only in the first place.)
                        recheck_ts_stderr_needles(spec, &ts_stderr_needles, &ts_layers)?;
                    }
                }
            } else if declared_narrowing.is_some() {
                return Err(format!(
                    "mint refused for {}: `--declared-narrowing` was passed for a cell that is not a \
                     refusal (expect_exit is absent or 0).  A narrowing is a statement about a refusal the \
                     reference does not share.",
                    spec.id
                ));
            } else if spec.layers.iter().any(|l| l == "stderr.txt") {
                // ★ A NON-REFUSAL cell may freeze `stderr.txt` too, and `cli/import-sidecars` does —
                // `import`'s WARNs are the only place the `--electric-monk` advice appears, so losing
                // them would change what every converted run MEANS while every sidecar byte stayed
                // identical.  The layer is still NATIVE-ONLY, so the needle set is still its only
                // cross-tier evidence and is therefore MANDATORY here as well.
                //
                // ⛔ An earlier version refused needles outright on a non-refusal cell, asserting *"this
                // field records why the REFERENCE REFUSED; on a parity cell it asserts nothing"* — a
                // Pattern-8 claim that became false the moment such a cell existed, which is exactly
                // how it shipped with no evidence at all.
                if ts_stderr_needles.is_empty() {
                    return Err(format!(
                        "mint refused for {}: this cell freezes a `stderr.txt` layer, which is \
                         NATIVE-ONLY (the two tiers word their diagnostics differently, so it is never \
                         byte-certified) — so its ONLY cross-tier evidence is the needle set, and none \
                         was declared.  Measure what the REFERENCE says for the same argv and pass \
                         `--ts-stderr-needle <text>` for each shared sentence.  A frozen stderr with no \
                         needles asserts nothing about the reference at all.",
                        spec.id
                    ));
                }
                recheck_ts_stderr_needles(spec, &ts_stderr_needles, &ts_layers)?;
            } else if !ts_stderr_needles.is_empty() {
                return Err(format!(
                    "mint refused for {}: reference stderr needle(s) were supplied for a cell that \
                     freezes no `stderr.txt` layer (frozen: {}).  There is nothing for them to \
                     corroborate.",
                    spec.id,
                    spec.layers.join(", ")
                ));
            }
            for layer in &spec.layers {
                let native_raw = run
                    .layer(layer)
                    .ok_or_else(|| format!("cell {}: the run produced no bytes for layer {layer:?}", spec.id))?;
                // ★ CERTIFY THE BYTES THAT GET FROZEN, not the raw ones.  The artifact loop below freezes
                // the NORMALISED text for a layer declaring `normalize: ["paths"]`; comparing the RAW
                // native bytes here would certify something else entirely.
                //
                // ⚠ And it is not merely untidy — it is the reason W1-3 did not yet deliver what its plan
                // row claims.  `scripts/golden/mint.ts` renders the native and reference legs into
                // SEPARATE directories, so any echoed path differs between them BY CONSTRUCTION: a raw
                // comparison of a path-bearing layer can never be equal, so a normalised `stdout.txt`
                // cell could never mint — and `import`'s entire stdout is a path (MEASURED).  With both
                // sides in TOKEN form the equality is meaningful again, which is what makes the
                // `import`-stdout family mintable.  The driver mirrors the substitution on its own leg.
                let native_norm: Vec<u8>;
                let native: &[u8] = if spec.normalizes_paths(layer) {
                    native_norm = run.paths.apply(native_raw);
                    &native_norm
                } else {
                    native_raw
                };
                // Settled above, as a CHECKED declaration: for a declared narrowing the reference's
                // exit code is supplied and DIFFERS on purpose, so the generic equality rule below —
                // which is right for every other layer — must not re-judge it.
                if layer == "exit-code" && declared_narrowing.is_some() {
                    continue;
                }
                let native_only = NATIVE_ONLY_LAYERS.contains(&layer.as_str());
                match (ts_layers.get(layer), native_only) {
                    (Some(_), true) => {
                        return Err(format!(
                            "mint refused for {}: TS bytes were supplied for layer {layer:?}, but that \
                             layer is declared NATIVE-ONLY (the TS CLI has no counterpart for it).  One \
                             of the two statements is wrong — do not record a TS certification the \
                             reference cannot give.",
                            spec.id
                        ));
                    }
                    (None, false) => {
                        return Err(format!(
                            "mint refused for {}: layer {layer:?} has NO reference bytes, and it is not \
                             one of the declared native-only layers ({}).  Supply them with \
                             `--ts-layer {layer}=<file>` (or `--ts-output` / `--ts-trace`), or the freeze \
                             would be an uncertified native answer.",
                            spec.id,
                            NATIVE_ONLY_LAYERS.join(", ")
                        ));
                    }
                    (Some(ts), false) if ts.as_slice() != native => {
                        return Err(format!(
                            "mint refused for {}: the TS CLI's {layer:?} is NOT byte-identical to the \
                             native bytes this mint would freeze{} (TS {} bytes sha256 {}, native {} bytes \
                             sha256 {}).  A cell that cannot be shown equal to TS cannot be minted — that \
                             is the defence against quietly blessing a native-only answer.",
                            spec.id,
                            if spec.normalizes_paths(layer) {
                                "  ⚠ This layer is NORMALISED, so both sides are compared in TOKEN form: \
                                 if the reference bytes still carry a raw path, the DRIVER did not \
                                 normalise its own leg"
                            } else {
                                ""
                            },
                            ts.len(),
                            sha256_hex(ts),
                            native.len(),
                            sha256_hex(native)
                        ));
                    }
                    _ => {}
                }
            }
            // Reference bytes for a layer the cell does not freeze are a sign the driver and the index
            // disagree about what is being certified.
            for layer in ts_layers.keys() {
                // The reference-stderr EVIDENCE channel is not a layer and is never frozen; it exists
                // only so the needle declarations above can be re-checked here.  Exempted by name, and
                // only legal on a refusal cell that actually declares needles.
                if layer == TS_STDERR_EVIDENCE {
                    // ⚠ The gate is the NEEDLE SET, not `is_refusal()`.  It was the latter until a
                    // non-refusal cell froze stderr and needed exactly this channel to certify it.
                    if ts_stderr_needles.is_empty() {
                        return Err(format!(
                            "mint refused for {}: reference stderr EVIDENCE was supplied, but this cell \
                             declares no reference needles for it to check.  Evidence with nothing to \
                             corroborate is noise in the mint record.",
                            spec.id
                        ));
                    }
                    continue;
                }
                if !spec.layers.iter().any(|l| l == layer) {
                    return Err(format!(
                        "mint refused for {}: reference bytes were supplied for layer {layer:?}, which \
                         this cell does not freeze (frozen: {})",
                        spec.id,
                        spec.layers.join(", ")
                    ));
                }
            }
            narrowing_record = declared_narrowing.as_ref().map(|why| DeclaredNarrowing {
                ts_exit_code: ts_layers
                    .get("exit-code")
                    .map(|b| String::from_utf8_lossy(b).trim().to_string())
                    .unwrap_or_default(),
                why: why.trim().to_string(),
            });
            needles_record = ts_stderr_needles.clone();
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
            // A re-baseline does not re-measure the reference (it is a post-retirement operation), so the
            // refusal-family provenance it already carried is preserved verbatim rather than re-derived.
            narrowing_record = p.minted.declared_narrowing.clone();
            needles_record = p.minted.ts_stderr_needles.clone();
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

    // ── the frozen artifacts, IN THE CELL'S DECLARED CHECK ORDER.  `trajectory-digest` is 16 chars ⇒
    //    inline; the rest are sibling files named by `layer_file_name`.
    let mut artifacts: Vec<Artifact> = Vec::new();
    for layer in spec.layers.iter().map(String::as_str) {
        let raw = run.layer(layer).ok_or_else(|| format!("unknown layer {layer}"))?.to_vec();
        // ★ W1-3: what gets FROZEN is the normalised text, so the fixture is location-independent by
        // construction rather than by luck.  `verify_cell` normalises the current side the same way.
        let bytes = if spec.normalizes_paths(layer) { run.paths.apply(&raw) } else { raw };
        if bytes.is_empty() {
            return Err(format!(
                "cell {} declares layer {layer} but the run produced NO bytes for it — the argv is \
                 probably missing the corresponding sink token ({})",
                spec.id,
                sink_token_list()
            ));
        }
        // ⛔ A RENDER-TIME PATH IN FROZEN BYTES IS A LATENT CROSS-CHECKOUT FAILURE, refused at mint.
        //
        // Sink tokens and `{{in:…}}` render to absolute paths that differ per checkout and per run, so a
        // text artifact echoing one back is not location-independent — and `stderr.txt` is exactly where
        // a CLI echoes its arguments.  MEASURED, and it is why the plan's own named first demo cell could
        // not be the first one frozen: the C-mixture mixture-deferral message embeds the `-m` file's
        // absolute path.  ⚠ The remedy — declare `normalize: ["paths"]` — SHIPPED as W1-3, and W1-5 made
        // it available to a sink FILE too (`PROCESS_TEXT_LAYERS`); an earlier version of this comment
        // still read *"until that lands"* and still carried the deleted allow-list's reasoning, which an
        // adversarial review caught.  A cell carrying an UNDECLARED render-time path is still refused.
        //
        // ⚠ SCOPE: **EVERY layer**, declared or not.
        //
        // ⛔ It used to be the two PROCESS-TEXT streams always, plus any layer that DECLARED the
        // normalisation — defended as *"an undeclared sink file is NOT scanned, because a produced file
        // may legitimately contain a path the cell never claimed to normalise"*.  That rationale was
        // coherent only while a sink file COULD NOT be normalised: it left the location-independence
        // backstop OPT-IN for exactly the layer class W1-5 had just made freezable, so the one shape
        // that newly needed it was the one shape that did not get it.  An adversarial review caught the
        // incoherence, and the unconditional half's own stated reason — tell the author instead of
        // freezing a machine-local fixture — applies verbatim to a sink file now that the remedy exists.
        //
        // MEASURED before widening (T-15, row by row): `grep -rl "/home/\|/tmp/"` over every committed
        // artifact returns NOTHING, so no existing cell is newly refused; `PROCESS_TEXT_LAYERS` survives
        // as the set whose frozen bytes are ALSO verified location-independent by
        // `a_normalised_cell_verifies_from_a_different_work_dir`.
        {
            let residual = run.paths.residual(&bytes, &run.path_roots);
            // ⚠ The roots are reported on a refusal, because the set is environment-dependent: `$HOME`
            // is read from the environment and simply absent when unset, so the guard can be one prefix
            // NARROWER than usual with nothing saying so (T-17 — no silent narrowing).  Printing the
            // list at the one moment it matters turns that into visible data rather than a warning
            // nobody reads.
            if !residual.is_empty() {
                let declared = spec.normalizes_paths(layer);
                return Err(format!(
                    "mint refused for {}: the {layer} this cell would freeze still contains {} \
                     render-time path(s) AFTER normalisation: {}.\n  roots checked: {}\n  {}",
                    spec.id,
                    residual.len(),
                    residual.join(", "),
                    if run.path_roots.is_empty() {
                        "NONE — the residual backstop is empty, which means it does not exist".to_string()
                    } else {
                        run.path_roots.join(", ")
                    },
                    if declared {
                        "⛔ This layer DOES declare `normalize: [\"paths\"]`, so the render map does not \
                         know the path that survived — it is one the binary made itself (its own temp \
                         dir, say), and declaring the normalisation cannot launder it.  Make the \
                         GENERATOR deterministic at source; do NOT add a redaction list."
                    } else {
                        "Declare `normalize: [\"paths\"]` for this layer (W1-3): every rendered path is \
                         then replaced by the ARGV TOKEN that produced it, which is both \
                         location-independent and more readable than the raw path.  A frozen text layer \
                         that echoes its own arguments verifies only in the checkout that minted it."
                    }
                ));
            }
        }
        // ★ DERIVED from the mint gate above, not restated: TS bytes were REQUIRED and CHECKED for
        // every layer that is not declared native-only, so a layer's provenance follows from which
        // side witnessed it.  (The former `_ => "rust-regen"` fall-through could stamp an uncertified
        // provenance onto a mint — a cell asserting a false fact about its own oracle.)
        let certified_by = match &mode {
            // A DECLARED NARROWING's exit code is native-only BY MEASUREMENT: the reference was run,
            // disagreed, and the disagreement is recorded in `minted.declared_narrowing`.  Stamping
            // `ts-cli` here would be the exact Pattern-8 lie this field exists to prevent.
            WriteMode::Mint { declared_narrowing: Some(_), .. } if layer == "exit-code" => "native-self",
            WriteMode::Mint { .. } if !NATIVE_ONLY_LAYERS.contains(&layer) => "ts-cli",
            // The TS CLI has no `--trajectory-hash` or `--move-stats` counterpart, so the mint CANNOT
            // and does not claim TS certification for them.  Their cross-tier anchor is
            // `native-cli-trajectory-hash.test.ts` (native == wasm per move) and, for the counters, the
            // TS acceptance table recorded in `minted.non_vacuity_at_mint`.
            WriteMode::Mint { .. } => "native-self",
            WriteMode::Regen { .. } if NATIVE_ONLY_LAYERS.contains(&layer) => "native-self",
            WriteMode::Regen { .. } => "rust-regen",
        }
        .to_string();
        let (file, value) = if INLINE_LAYERS.contains(&layer) {
            (None, Some(String::from_utf8_lossy(&bytes).trim().to_string()))
        } else {
            let name = layer_file_name(&stem, layer);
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
                trace_column_policy(&String::from_utf8_lossy(run.trace_tsv()))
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
            expect_exit: spec.expect_exit,
            input_digest: input_digest(&spec.argv, "Audit", &run.inputs, spec.expect_exit),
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
            ts_stderr_needles: needles_record,
            declared_narrowing: narrowing_record,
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
            input_digest(&argv, "Audit", &[a.clone(), b.clone()], None),
            input_digest(&argv, "Audit", &[b, a], None),
            "reordering the inputs list must not change the question"
        );
    }

    #[test]
    fn input_digest_moves_with_every_question_field() {
        let argv = vec!["mcmc".to_string(), "--seed".to_string(), "42".to_string()];
        let i = vec![InputDigest { token: "a".into(), file: "f".into(), sha256: "aa".into() }];
        let base = input_digest(&argv, "Audit", &i, None);
        let seed7 = vec!["mcmc".to_string(), "--seed".to_string(), "7".to_string()];
        assert_ne!(base, input_digest(&seed7, "Audit", &i, None), "a seed change must be a question change");
        assert_ne!(base, input_digest(&argv, "Throughput", &i, None), "exec_mode is part of the question");
        let i2 = vec![InputDigest { token: "a".into(), file: "f".into(), sha256: "zz".into() }];
        assert_ne!(base, input_digest(&argv, "Audit", &i2, None), "input CONTENT is part of the question");
    }

    /// A one-token seed change must be NAMED as `seed`, not dumped as two command lines — that is what
    /// keeps a stale fixture from reading like a regression.
    #[test]
    fn stale_fields_names_the_seed() {
        let q = Question {
            argv: vec!["mcmc".into(), "--seed".into(), "42".into()],
            exec_mode: "Audit".into(),
            inputs: vec![],
            expect_exit: None,
            input_digest: "x".into(),
        };
        let f = stale_fields(&q, &["mcmc".into(), "--seed".into(), "7".into()], "Audit", &[], None);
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
            expect_exit: None,
            layer_policy: Default::default(),
            normalize: Default::default(),
            require: NonVacuity {
                content: vec![ContentCheck {
                    check: "layer-min-occurrences".into(),
                    layer: "out.sto".into(),
                    needle: "ACGT".into(),
                    at_least: 1,
                    why: "unit fixture".into(),
                    ..Default::default()
                }],
                ..Default::default()
            },
            probe: None,
            trust: "single-oracle".into(),
            note: String::new(),
        };
        let sto = b"# STOCKHOLM 1.0\nA ACGT\n//\n".to_vec();
        let run = RunOutput {
            layers: [
                ("out.sto".to_string(), sto.clone()),
                ("move-stats.tsv".to_string(), b"move\taccepted\tproposed\n".to_vec()),
            ]
            .into_iter()
            .collect(),
            inputs: vec![],
            argv_rendered: vec![],
            stdout: Vec::new(),
            stderr: Vec::new(),
            exit_code: Some(0),
            paths: Default::default(),
            path_roots: Vec::new(),
        };
        let mint = |ts: &[u8], gate: &str, checks: Vec<String>| {
            write_cell(
                &dir,
                &spec,
                &run,
                WriteMode::Mint {
                    ts_layers: [("out.sto".to_string(), ts.to_vec())].into_iter().collect(),
                    gate_at_mint: gate.into(),
                    cross_checks: checks,
                    ts_stderr_needles: vec![],
                    declared_narrowing: None,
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
        let e = mint(&sto, "   ", ok_checks()).expect_err("must refuse");
        assert!(e.contains("--gate is mandatory"), "{e}");
        // (c) no cross-checks ⇒ refused.
        let e = mint(&sto, "suite :: test", vec![]).expect_err("must refuse");
        assert!(e.contains("--cross-check is mandatory"), "{e}");
        // (d) a refused mint must have written NOTHING.
        assert!(!dir.join(&spec.file).exists(), "a refused mint must not write the cell");
        // (e) the matching case succeeds and is stamped ts-cli.
        let cell = mint(&sto, "suite :: test", ok_checks()).expect("must mint");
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

    /// ★ The mint gate, generalised: a layer that is NOT one of [`NATIVE_ONLY_LAYERS`] and for which no
    /// reference bytes were supplied must be REFUSED, not quietly stamped with a provenance nobody
    /// checked.  (The former `_ => "rust-regen"` fall-through would have written exactly that — a cell
    /// asserting a false fact about its own oracle, which is this tier's dominant risk re-entering
    /// through the writer.)  The three symmetric mistakes are gated together, because each of them is a
    /// disagreement between the index and the minting driver about WHAT is being certified.
    #[test]
    fn mint_refuses_an_uncertified_or_mis_declared_layer() {
        let dir = std::env::temp_dir().join(format!("evm-mintlayers-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("cells/cli")).expect("mkdir");

        let spec = |layers: Vec<&str>| CellSpec {
            id: "cli/unit".into(),
            family: "cli".into(),
            file: "cells/cli/unit.json".into(),
            argv: vec!["score-msa".into()],
            inputs: vec![],
            layers: layers.into_iter().map(String::from).collect(),
            expect_exit: None,
            layer_policy: Default::default(),
            normalize: Default::default(),
            require: NonVacuity {
                content: vec![ContentCheck {
                    check: "layer-min-occurrences".into(),
                    layer: "stdout.txt".into(),
                    needle: "TCS".into(),
                    at_least: 1,
                    why: "unit fixture".into(),
                    ..Default::default()
                }],
                ..Default::default()
            },
            probe: None,
            trust: "single-oracle".into(),
            note: String::new(),
        };
        let stdout = b"TCS 0.375\n".to_vec();
        let run = |layers: Vec<(&str, Vec<u8>)>| RunOutput {
            layers: layers.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
            inputs: vec![],
            argv_rendered: vec![],
            stdout: Vec::new(),
            stderr: Vec::new(),
            exit_code: Some(0),
            paths: Default::default(),
            path_roots: Vec::new(),
        };
        let go = |spec: &CellSpec, run: &RunOutput, ts: Vec<(&str, Vec<u8>)>| {
            write_cell(
                &dir,
                spec,
                run,
                WriteMode::Mint {
                    ts_layers: ts.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
                    gate_at_mint: "suite :: test".into(),
                    cross_checks: vec!["ts-only".into()],
                    ts_stderr_needles: vec![],
                    declared_narrowing: None,
                    git_sha: "sha".into(),
                    date: "2026-11-20".into(),
                },
                None,
            )
        };

        // (a) a frozen layer with NO reference bytes ⇒ refused by name, naming the flag to use.
        let e = go(&spec(vec!["stdout.txt"]), &run(vec![("stdout.txt", stdout.clone())]), vec![])
            .expect_err("must refuse an uncertified layer");
        assert!(e.contains("has NO reference bytes"), "{e}");
        assert!(e.contains("--ts-layer stdout.txt="), "the refusal must name the flag: {e}");

        // (b) reference bytes for a NATIVE-ONLY layer ⇒ refused: the TS CLI has no counterpart, so one
        //     of the two statements is wrong.
        let e = go(
            &spec(vec!["stdout.txt", "move-stats.tsv"]),
            &run(vec![("stdout.txt", stdout.clone()), ("move-stats.tsv", b"move\n".to_vec())]),
            vec![("stdout.txt", stdout.clone()), ("move-stats.tsv", b"move\n".to_vec())],
        )
        .expect_err("must refuse TS bytes for a native-only layer");
        assert!(e.contains("declared NATIVE-ONLY"), "{e}");

        // (c) reference bytes for a layer the cell does NOT freeze ⇒ refused.
        let e = go(
            &spec(vec!["stdout.txt"]),
            &run(vec![("stdout.txt", stdout.clone())]),
            vec![("stdout.txt", stdout.clone()), ("out.sto", b"x".to_vec())],
        )
        .expect_err("must refuse TS bytes for an unfrozen layer");
        assert!(e.contains("this cell does not freeze"), "{e}");

        // (d) a cell with NO non-vacuity instrument at all ⇒ refused: it would pass forever.
        let mut bare = spec(vec!["stdout.txt"]);
        bare.require = NonVacuity::default();
        let e = go(&bare, &run(vec![("stdout.txt", stdout.clone())]), vec![("stdout.txt", stdout.clone())])
            .expect_err("must refuse a cell with no instrument");
        assert!(e.contains("NO non-vacuity requirement"), "{e}");

        // (e) the correct declaration mints, and EVERY layer's provenance is the side that witnessed it.
        let cell = go(
            &spec(vec!["stdout.txt", "move-stats.tsv"]),
            &run(vec![("stdout.txt", stdout.clone()), ("move-stats.tsv", b"move\n".to_vec())]),
            vec![("stdout.txt", stdout.clone())],
        )
        .expect("must mint");
        let by = |l: &str| cell.artifacts.iter().find(|a| a.layer == l).unwrap().certified_by.clone();
        assert_eq!(by("stdout.txt"), "ts-cli");
        assert_eq!(by("move-stats.tsv"), "native-self");
        // The artifact order follows the cell's DECLARED check order, not a hardcoded list.
        assert_eq!(
            cell.artifacts.iter().map(|a| a.layer.as_str()).collect::<Vec<_>>(),
            vec!["stdout.txt", "move-stats.tsv"]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The layer-tag → frozen-file-name derivation.  The four `mcmc` names are PINNED, because changing
    /// one would orphan a committed cell's `artifacts[].file`.
    /// ★ W1-4: the `{{outdir}}` DIRECTORY sink and its `outdir:<name>` layer.
    ///
    /// Pinned because `import -o` is the one sink shape the harness could not express: `{{out}}` is one
    /// FILE and `{{outprefix}}` is a stem that siblings EXTEND (`<prefix>.clades.tsv`), whereas `import`
    /// creates a directory and writes up to four files INSIDE it.  ⚠ Asserted as a path UNDER the
    /// rendered directory rather than as a flat name, which is what distinguishes it from
    /// `{{outprefix}}` — the two would otherwise be indistinguishable at the token level and a cell
    /// could silently read `<work>/outdirinput.sto`.
    #[test]
    fn the_outdir_sink_is_a_directory_not_a_prefix() {
        let w = Path::new("/w");
        let dir = render_sink_token("{{outdir}}", w).expect("{{outdir}} is a sink token");
        assert_eq!(dir, Path::new("/w/outdir"));
        // A file INSIDE it — the `outdir:` layer's resolution.
        assert_eq!(dir.join("input.sto"), Path::new("/w/outdir/input.sto"));
        // ⛔ NOT the `{{outprefix}}` shape: a prefix CONCATENATES, a directory JOINS.
        let pre = render_sink_token("{{outprefix}}", w).expect("sink");
        let mut concat = pre.clone().into_os_string();
        concat.push(".clades.tsv");
        assert_eq!(PathBuf::from(concat), Path::new("/w/prefix.clades.tsv"));
        assert_ne!(dir, pre, "the two sinks must render to different paths");
        // The frozen artifact's name.
        assert_eq!(layer_file_name("imp", "outdir:input.sto"), "imp.input.sto");
        assert_eq!(layer_file_name("imp", "outdir:dates.tsv"), "imp.dates.tsv");
    }

    #[test]
    fn layer_file_names_are_derived_and_the_mcmc_four_are_pinned() {
        assert_eq!(layer_file_name("base-dna", "out.sto"), "base-dna.out.sto");
        assert_eq!(layer_file_name("base-dna", "trace.tsv"), "base-dna.trace.tsv");
        assert_eq!(layer_file_name("base-dna", "move-stats.tsv"), "base-dna.move-stats.tsv");
        assert_eq!(layer_file_name("x", "stdout.txt"), "x.stdout.txt");
        assert_eq!(layer_file_name("ct", "outprefix:.clades.tsv"), "ct.clades.tsv");
        assert_eq!(layer_file_name("mf", "file:emit-model.json"), "mf.emit-model.json");
    }

    /// Every content predicate must FAIL on the degenerate input it exists to exclude, and a VACUOUS
    /// parameterisation (a zero count, a missing needle) must be refused rather than passing — a
    /// requirement that cannot fail reads as coverage it does not provide.  An UNKNOWN tag is a hard
    /// failure too, so a fixture cannot declare a predicate the harness does not implement and still
    /// report OK.
    #[test]
    fn content_checks_fail_on_the_degenerate_case_and_refuse_vacuous_parameters() {
        let c = |check: &str, f: fn(&mut ContentCheck)| {
            let mut x = ContentCheck {
                check: check.into(),
                layer: "L".into(),
                why: "measured at mint".into(),
                ..Default::default()
            };
            f(&mut x);
            x
        };

        // layer-min-occurrences
        let occ = c("layer-min-occurrences", |x| {
            x.needle = "anc_".into();
            x.at_least = 2;
        });
        assert!(eval_content_check(&occ, b"anc_4 x\nanc_5 y\n").is_ok());
        let e = eval_content_check(&occ, b"anc_4 x\n").expect_err("1 < 2 must fail");
        assert!(e.contains("1×") && e.contains("measured at mint"), "{e}");
        let e = eval_content_check(&c("layer-min-occurrences", |x| x.needle = "a".into()), b"a")
            .expect_err("at_least 0 is vacuous");
        assert!(e.contains("VACUOUS"), "{e}");

        // layer-absent
        let abs = c("layer-absent", |x| x.needle = "TCS:   1.0000".into());
        assert!(eval_content_check(&abs, b"TCS:   0.3750\n").is_ok());
        assert!(eval_content_check(&abs, b"TCS:   1.0000\n").is_err());
        assert!(eval_content_check(&c("layer-absent", |_| {}), b"x").is_err(), "no needle must refuse");

        // layer-min-lines — blank lines do NOT count (a `model-finder` table has two).
        let ml = c("layer-min-lines", |x| x.at_least = 3);
        assert!(eval_content_check(&ml, b"a\n\nb\n\nc\n").is_ok());
        assert!(eval_content_check(&ml, b"a\n\nb\n").is_err());
        assert!(eval_content_check(&c("layer-min-lines", |_| {}), b"a\n").is_err());

        // layer-distinct-numeric-column-values-at-least — the HEADER is excluded by the numeric parse,
        // not positionally, so a leading prose banner needs no special case.
        let dc = c("layer-distinct-numeric-column-values-at-least", |x| {
            x.column = 1;
            x.at_least = 2;
        });
        assert!(eval_content_check(&dc, b"banner line\nname\tBIC\na\t1.5\nb\t2.5\n").is_ok());
        let e = eval_content_check(&dc, b"name\tBIC\na\t1.5\nb\t1.5\n").expect_err("constant column");
        assert!(e.contains("is CONSTANT"), "{e}");
        assert!(
            eval_content_check(&c("layer-distinct-numeric-column-values-at-least", |x| x.at_least = 1), b"x")
                .is_err(),
            "at_least 1 is the degenerate case this predicate exists to exclude"
        );

        // layer-numeric-column-rows-below
        let nb = c("layer-numeric-column-rows-below", |x| {
            x.column = 0;
            x.below = 1.0;
            x.at_least = 2;
        });
        assert!(eval_content_check(&nb, b"support\tn\n0.6000\t3\n0.6000\t3\n").is_ok());
        let e = eval_content_check(&nb, b"support\tn\n1.0000\t3\n1.0000\t3\n").expect_err("all at 1.0");
        assert!(e.contains("0 row(s)"), "{e}");

        // An unimplemented tag is a HARD failure, never a skip.
        let e = eval_content_check(&c("layer-vibes", |_| {}), b"x").expect_err("unknown tag");
        assert!(e.contains("HARD failure"), "{e}");
    }

    // ───────────────────────────────── W1-1 / W1-2: the refusal layer + refusal identity

    /// ⛔ **THE LOAD-BEARING COMPATIBILITY PIN.** `input_digest` governs all 33 committed cells, and
    /// `expect_exit` had to be added to it (it is part of the declared question) WITHOUT moving a single
    /// one of them — because re-minting an `mcmc` cell still requires the TypeScript being retired, so a
    /// mass FIXTURE STALE would break a green tier at the one moment it cannot be repaired.
    ///
    /// The test re-implements the PRE-`expect_exit` byte stream inline and asserts equality for the
    /// `None` case.  That is a genuine pin rather than a self-reference: it would fail if the new
    /// section were appended unconditionally, if its tag moved, or if the schema prefix changed.
    #[test]
    fn input_digest_is_byte_unmoved_when_expect_exit_is_absent() {
        // The old stream, spelled out: schema ‖ argv ‖ exec_mode ‖ inputs.  Nothing else.
        fn legacy(argv: &[String], exec_mode: &str, inputs: &[InputDigest]) -> String {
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
        let argv: Vec<String> =
            ["mcmc", "--input", "{{in:dna}}", "--seed", "42"].iter().map(|s| s.to_string()).collect();
        let inputs = vec![InputDigest {
            token: "dna".into(),
            file: "inputs/bd1882e6b0b1e11b/dna.sto".into(),
            sha256: "bd1882e6b0b1e11b".into(),
        }];
        assert_eq!(
            input_digest(&argv, "Audit", &inputs, None),
            legacy(&argv, "Audit", &inputs),
            "a cell that declares no expect_exit must hash to the PRE-expect_exit byte stream, or all 33 \
             committed cells go FIXTURE STALE at once"
        );
        // ...and the section must really be there when declared, in both directions.
        let some0 = input_digest(&argv, "Audit", &inputs, Some(0));
        let some1 = input_digest(&argv, "Audit", &inputs, Some(1));
        assert_ne!(
            input_digest(&argv, "Audit", &inputs, None),
            some0,
            "`None` (asks nothing) and `Some(0)` (asks for success explicitly) are DIFFERENT questions"
        );
        assert_ne!(some0, some1, "the declared code is part of the question");
    }

    /// A spec builder for the declaration-level tests.
    fn refusal_spec() -> CellSpec {
        CellSpec {
            id: "mcmc/unit-refuse".into(),
            family: "mcmc".into(),
            file: "cells/mcmc/unit-refuse.json".into(),
            argv: vec!["mcmc".into()],
            inputs: vec![],
            layers: vec!["exit-code".into(), "stderr.txt".into()],
            expect_exit: Some(1),
            layer_policy: [("stderr.txt".to_string(), "recorded".to_string())].into_iter().collect(),
            normalize: Default::default(),
            require: NonVacuity {
                content: vec![
                    ContentCheck {
                        check: "layer-absent".into(),
                        layer: "stderr.txt".into(),
                        needle: PANIC_NEEDLE.into(),
                        why: "a clean die(), never an engine panic at exit 101".into(),
                        ..Default::default()
                    },
                    ContentCheck {
                        check: "layer-min-occurrences".into(),
                        layer: "stderr.txt".into(),
                        needle: "mutually exclusive".into(),
                        at_least: 1,
                        why: "the named guard this cell freezes".into(),
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
            probe: None,
            trust: "single-oracle".into(),
            note: String::new(),
        }
    }

    /// ★ The refusal SHAPE is structural, not conventional.  Each of these four properties is one a live
    /// `native-cli-*` refusal test already asserts by hand; the harness refuses a cell that is weaker
    /// than the jest test it transcribes.
    #[test]
    fn the_refusal_shape_is_mandatory() {
        assert!(check_spec_policy(&refusal_spec()).is_ok(), "the canonical shape must be accepted");

        // (a) the panic guard is MANDATORY — without it an engine PANIC (exit 101, which also "refuses")
        //     would satisfy the cell.
        let mut s = refusal_spec();
        s.require.content.retain(|c| c.needle != PANIC_NEEDLE);
        let e = check_spec_policy(&s).expect_err("the panic guard must be mandatory");
        assert!(e.contains(PANIC_NEEDLE) && e.contains("layer-absent"), "{e}");

        // (b) a POSITIVE needle is mandatory too: the panic guard alone passes on ANY clean die(),
        //     including one that fires for the wrong reason.
        let mut s = refusal_spec();
        s.require.content.retain(|c| c.check != "layer-min-occurrences");
        let e = check_spec_policy(&s).expect_err("a positive needle must be mandatory");
        assert!(e.contains("POSITIVE stderr needle"), "{e}");

        // (c) stderr must be RECORDED — a byte-frozen message reports a copy-edit as ENGINE CHANGED.
        let mut s = refusal_spec();
        s.layer_policy.clear();
        // (the `recorded`-needs-a-content-check rule cannot fire here, so this isolates the shape rule)
        let e = check_spec_policy(&s).expect_err("stderr must be recorded");
        assert!(e.contains("recorded"), "{e}");

        // (d) ...and `exit-code` must NOT be: it is the one unambiguous part of a refusal.
        let mut s = refusal_spec();
        s.layer_policy.insert("exit-code".into(), "recorded".into());
        s.require.content.push(ContentCheck {
            check: "layer-min-occurrences".into(),
            layer: "exit-code".into(),
            needle: "1".into(),
            at_least: 1,
            why: "so the recorded-needs-a-content-check rule is not what fires".into(),
            ..Default::default()
        });
        let e = check_spec_policy(&s).expect_err("exit-code must stay frozen");
        assert!(e.contains("must stay `frozen`"), "{e}");

        // (e) the layer ORDER is pinned: exit-code first, stderr second.
        let mut s = refusal_spec();
        s.layers = vec!["stderr.txt".into(), "exit-code".into()];
        let e = check_spec_policy(&s).expect_err("the refusal layer order is pinned");
        assert!(e.contains("FIRST, in that order"), "{e}");
    }

    /// ★ A `recorded` layer that nothing reads asserts NOTHING, and a `layer_policy` key that names no
    /// declared layer is a silent no-op — the hand-maintained-list drift class, inside the mechanism
    /// that exists to stop a wrong value being blessed.
    #[test]
    fn a_recorded_layer_must_be_read_by_something_and_policies_cannot_drift() {
        // A recorded layer with no content check.  ⚠ Uses the ALLOW-LISTED layer deliberately: on any
        // other layer the allow-list rule fires first (and says so), so this isolates the rule under test.
        let mut s = refusal_spec();
        s.expect_exit = None; // not a refusal, so the refusal rules do not fire first
        s.layers = vec!["stderr.txt".into()];
        s.layer_policy = [("stderr.txt".to_string(), "recorded".to_string())].into_iter().collect();
        s.require.content.clear();
        let e = check_spec_policy(&s).expect_err("a recorded layer with no reader must be refused");
        assert!(e.contains("asserts nothing at all"), "{e}");

        // A policy for a layer the cell does not freeze.
        let mut s = refusal_spec();
        s.layer_policy.insert("out.sto".into(), "recorded".into());
        let e = check_spec_policy(&s).expect_err("a stale policy key must be refused");
        assert!(e.contains("which this cell does not freeze"), "{e}");

        // An unimplemented policy value must be a HARD failure, never a fall-back to "frozen".
        let mut s = refusal_spec();
        s.layer_policy.insert("stderr.txt".into(), "advisory".into());
        let e = check_spec_policy(&s).expect_err("an unknown policy must be refused");
        assert!(e.contains("HARD failure"), "{e}");

        // stderr before stdout, when both are frozen.  ⚠ Exercised on a NON-refusal spec deliberately:
        // on a refusal cell the stricter `REFUSAL_LAYER_ORDER` prefix rule fires first (and says so),
        // so this generic rule's own scope is the cells that freeze both WITHOUT being a refusal.
        let mut s = refusal_spec();
        s.expect_exit = None;
        s.layers = vec!["stdout.txt".into(), "stderr.txt".into()];
        let e = check_spec_policy(&s).expect_err("stderr must precede stdout");
        assert!(e.contains("must declare stderr FIRST"), "{e}");
    }

    /// ★ THE REFUSAL FAMILY'S PROVENANCE RULE, both halves.  This is the W1-1(c) gate: the mint must not
    /// be able to record a certification the reference cannot give, and the DECLARED-NARROWING escape
    /// must not become a licence to freeze any mismatch.
    #[test]
    fn mint_enforces_the_refusal_provenance_rule() {
        let dir = std::env::temp_dir().join(format!("evm-refusal-mint-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("cells/mcmc")).expect("mkdir");
        let spec = refusal_spec();
        let stderr = b"evolmoves: --a and --b are mutually exclusive; choose one.\n".to_vec();
        let run = RunOutput {
            layers: [
                ("exit-code".to_string(), b"1".to_vec()),
                ("stderr.txt".to_string(), stderr.clone()),
            ]
            .into_iter()
            .collect(),
            inputs: vec![],
            argv_rendered: vec![],
            stdout: Vec::new(),
            stderr: stderr.clone(),
            exit_code: Some(1),
            paths: Default::default(),
            path_roots: Vec::new(),
        };
        let go = |ts: Vec<(&str, Vec<u8>)>, needles: Vec<&str>, narrowing: Option<&str>| {
            write_cell(
                &dir,
                &spec,
                &run,
                WriteMode::Mint {
                    ts_layers: ts.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
                    gate_at_mint: "suite.test.ts :: test".into(),
                    cross_checks: vec!["ts-only".into()],
                    ts_stderr_needles: needles.into_iter().map(String::from).collect(),
                    declared_narrowing: narrowing.map(String::from),
                    git_sha: "sha".into(),
                    date: "2026-11-23".into(),
                },
                None,
            )
        };
        let why_text: &str =
            "the reference RUNS this configuration; the native tier refuses because the owner's latent \
             state is not carried across a block boundary";

        // (a) no reference exit code at all ⇒ refused.  There is no third option in which the frozen
        //     code is uncertified.
        let e = go(vec![], vec!["mutually exclusive"], None).expect_err("must refuse");
        assert!(e.contains("must be supplied"), "{e}");

        // (b) the reference DISAGREES but no narrowing is declared ⇒ refused: freezing it silently would
        //     record a capability difference as parity.
        let e = go(vec![("exit-code", b"0".to_vec())], vec!["x"], None).expect_err("must refuse");
        assert!(e.contains("this refusal is NOT shared"), "{e}");

        // (c) the reference AGREES but no needle is recorded ⇒ refused: an exit code cannot say WHICH
        //     guard fired.
        let e = go(vec![("exit-code", b"1".to_vec())], vec![], None).expect_err("must refuse");
        assert!(e.contains("cannot say WHICH guard fired"), "{e}");

        // (d) a narrowing declared where the two tiers AGREE ⇒ refused as a FALSE statement.  This is
        //     what stops the escape hatch becoming a blanket mismatch licence.
        let e = go(vec![("exit-code", b"1".to_vec())], vec![], Some(why_text)).expect_err("must refuse");
        assert!(e.contains("FALSE statement about this cell's own oracle"), "{e}");

        // (e) a narrowing with no reference code supplied ⇒ refused: it would be an unverified claim.
        let e = go(vec![], vec![], Some(why_text)).expect_err("must refuse");
        assert!(e.contains("CHECKED fact"), "{e}");

        // (f) a one-word narrowing ⇒ refused.
        let e = go(vec![("exit-code", b"0".to_vec())], vec![], Some("because"))
            .expect_err("must refuse an unexplained narrowing");
        assert!(e.contains("character(s)"), "{e}");

        // (g) a narrowing AND reference refusal needles ⇒ refused: a successful run has no refusal
        //     message, so one of the two statements is wrong.
        let e = go(vec![("exit-code", b"0".to_vec())], vec!["mutually exclusive"], Some(why_text))
            .expect_err("must refuse");
        assert!(e.contains("has no refusal message"), "{e}");

        // (h) reference bytes for `stderr.txt` ⇒ refused: it is declared un-byte-certifiable, so one of
        //     the two statements is wrong.  ⚠ The reference-stderr EVIDENCE channel is supplied here, so
        //     what fires is the native-only rule and not the "needles cannot be checked" one — the two
        //     are different statements about the same bytes (an ANSWER vs CORROBORATION) and this case
        //     is about the first.
        let e = go(
            vec![
                ("exit-code", b"1".to_vec()),
                ("stderr.txt", stderr.clone()),
                (TS_STDERR_EVIDENCE, stderr.clone()),
            ],
            vec!["mutually exclusive"],
            None,
        )
        .expect_err("must refuse a TS byte-certification claim for stderr");
        assert!(e.contains("declared NATIVE-ONLY"), "{e}");

        // (i) THE SHARED-REFUSAL shape mints, with the exit code reference-certified and the needle
        //     recorded SEPARATELY — and CHECKED against the reference's own stderr, supplied as evidence.
        let evidence = || (TS_STDERR_EVIDENCE, stderr.clone());
        let cell = go(vec![("exit-code", b"1".to_vec()), evidence()], vec!["mutually exclusive"], None)
            .expect("the shared-refusal shape must mint");
        let by = |l: &str| cell.artifacts.iter().find(|a| a.layer == l).unwrap().certified_by.clone();
        assert_eq!(by("exit-code"), "ts-cli", "an AGREED code is certified by equality");
        assert_eq!(by("stderr.txt"), "native-self", "the message is never byte-certified");
        assert_eq!(cell.minted.ts_stderr_needles, vec!["mutually exclusive".to_string()]);
        assert!(cell.minted.declared_narrowing.is_none());
        assert_eq!(cell.question.expect_exit, Some(1));
        // The exit code is frozen INLINE, so the cell file carries it readably.
        assert_eq!(
            cell.artifacts.iter().find(|a| a.layer == "exit-code").unwrap().value.as_deref(),
            Some("1")
        );

        // (j) THE DECLARED-NARROWING shape mints, with an HONEST provenance and the measured reference
        //     code recorded.
        let cell = go(vec![("exit-code", b"0".to_vec())], vec![], Some(why_text))
            .expect("the declared-narrowing shape must mint");
        let n = cell.minted.declared_narrowing.as_ref().expect("recorded");
        assert_eq!(n.ts_exit_code, "0", "the reference's MEASURED code, not an assertion");
        assert_eq!(
            cell.artifacts.iter().find(|a| a.layer == "exit-code").unwrap().certified_by,
            "native-self",
            "a code the reference did not agree with cannot be reference-certified"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A NARROWING on a cell that is not a refusal asserts nothing and is refused.  Needles are the
    /// subtler half, and this test was RE-BASELINED when the rule changed (T-15: broadening a predicate
    /// is a behaviour change for every row, so the rows get re-measured rather than the test deleted):
    ///
    /// ⛔ It used to assert that needles on ANY parity cell are refused, on the stated grounds that the
    /// field *"records why the REFERENCE REFUSED; on a parity cell it asserts nothing"*.  That became
    /// FALSE the moment a parity cell froze `stderr.txt` — `cli/import-sidecars` does, because
    /// `import`'s WARNs are the only place the `--electric-monk` advice appears — and because the whole
    /// needle REQUIREMENT was gated on `is_refusal()` too, that cell shipped with no cross-tier evidence
    /// at all while the reference emitted the same sentences word for word.  A completeness critic found
    /// it.  The rule is now keyed on FREEZING STDERR, so all three shapes are pinned here.
    #[test]
    fn narrowing_and_needles_are_refused_on_a_parity_cell() {
        let dir = std::env::temp_dir().join(format!("evm-refusal-parity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("cells/mcmc")).expect("mkdir");
        let mut spec = refusal_spec();
        spec.expect_exit = None;
        spec.layers = vec!["stdout.txt".into()];
        spec.layer_policy.clear();
        spec.require.content = vec![ContentCheck {
            check: "layer-min-occurrences".into(),
            layer: "stdout.txt".into(),
            needle: "TCS".into(),
            at_least: 1,
            why: "a parity cell's own instrument, measured at mint".into(),
            ..Default::default()
        }];
        let run = RunOutput {
            layers: [("stdout.txt".to_string(), b"TCS 0.375\n".to_vec())].into_iter().collect(),
            inputs: vec![],
            argv_rendered: vec![],
            stdout: b"TCS 0.375\n".to_vec(),
            stderr: Vec::new(),
            exit_code: Some(0),
            paths: Default::default(),
            path_roots: Vec::new(),
        };
        let go = |needles: Vec<&str>, narrowing: Option<&str>| {
            write_cell(
                &dir,
                &spec,
                &run,
                WriteMode::Mint {
                    ts_layers: [("stdout.txt".to_string(), b"TCS 0.375\n".to_vec())]
                        .into_iter()
                        .collect(),
                    gate_at_mint: "suite.test.ts :: test".into(),
                    cross_checks: vec!["ts-only".into()],
                    ts_stderr_needles: needles.into_iter().map(String::from).collect(),
                    declared_narrowing: narrowing.map(String::from),
                    git_sha: "sha".into(),
                    date: "2026-11-23".into(),
                },
                None,
            )
        };
        let e = go(vec![], Some("a narrowing on a cell that does not refuse means nothing at all"))
            .expect_err("must refuse");
        assert!(e.contains("A narrowing is a statement about a refusal"), "{e}");
        // (2) needles on a parity cell that freezes NO stderr layer: nothing to corroborate.
        let e = go(vec!["some reference message"], None).expect_err("must refuse");
        assert!(e.contains("freezes no `stderr.txt` layer"), "{e}");
        // (3) the plain parity shape (no stderr layer, no declarations) still mints.
        assert!(go(vec![], None).is_ok(), "the plain parity shape must still mint");

        // (4) ★ THE RE-BASELINED CASE: a PARITY cell that DOES freeze stderr must carry needles, and
        //     they must be re-checked against the reference's own stderr — the same rule a refusal gets.
        let mut sspec = spec.clone();
        // stderr FIRST: the layer order is the check order, and a failing run's diagnosis is on stderr
        // (the policy rule `check_spec_policy` enforces — the real cell obeys it too).
        sspec.layers = vec!["stderr.txt".into(), "stdout.txt".into()];
        sspec.layer_policy.insert("stderr.txt".into(), "recorded".into());
        // A `recorded` layer must carry its own content predicate (it is never byte-compared), so the
        // synthetic cell declares one — the same rule the real cell satisfies with three.
        sspec.require.content.push(ContentCheck {
            check: "layer-min-occurrences".into(),
            layer: "stderr.txt".into(),
            needle: "WARN".into(),
            at_least: 1,
            why: "the recorded layer's own instrument".into(),
            ..Default::default()
        });
        // `RunOutput` is deliberately not `Clone` (it owns a run's bytes), so the stderr-freezing
        // variant is built rather than cloned.
        let srun = RunOutput {
            layers: [
                ("stdout.txt".to_string(), b"TCS 0.375\n".to_vec()),
                ("stderr.txt".to_string(), b"WARN: both tiers say this\n".to_vec()),
            ]
            .into_iter()
            .collect(),
            inputs: vec![],
            argv_rendered: vec![],
            stdout: b"TCS 0.375\n".to_vec(),
            stderr: b"WARN: both tiers say this\n".to_vec(),
            exit_code: Some(0),
            paths: Default::default(),
            path_roots: Vec::new(),
        };
        let go_s = |needles: Vec<&str>, evidence: Option<&[u8]>| {
            let mut ts_layers: BTreeMap<String, Vec<u8>> =
                [("stdout.txt".to_string(), b"TCS 0.375\n".to_vec())].into_iter().collect();
            if let Some(ev) = evidence {
                ts_layers.insert(TS_STDERR_EVIDENCE.to_string(), ev.to_vec());
            }
            write_cell(
                &dir,
                &sspec,
                &srun,
                WriteMode::Mint {
                    ts_layers,
                    gate_at_mint: "suite.test.ts :: test".into(),
                    cross_checks: vec!["ts-only".into()],
                    ts_stderr_needles: needles.into_iter().map(String::from).collect(),
                    declared_narrowing: None,
                    git_sha: "sha".into(),
                    date: "2026-11-23".into(),
                },
                None,
            )
        };
        let e = go_s(vec![], None).expect_err("a frozen stderr with no needles must be refused");
        assert!(e.contains("ONLY cross-tier evidence"), "{e}");
        assert!(e.contains("asserts nothing about the reference"), "{e}");
        // ...and a needle is still a CHECKED fact: declared, but no reference stderr supplied.
        let e = go_s(vec!["both tiers say this"], None).expect_err("unchecked needle must be refused");
        assert!(e.contains("cannot CHECK any of them"), "{e}");
        // ...and it must actually be PRESENT in the reference's own stderr.
        let e = go_s(vec!["both tiers say this"], Some(b"the reference said something else\n"))
            .expect_err("an absent needle must be refused");
        assert!(e.contains("is NOT present in the reference's own stderr"), "{e}");
        // ...and with the evidence it mints, so the requirement is satisfiable rather than a wall.
        assert!(
            go_s(vec!["both tiers say this"], Some(b"WARN: both tiers say this, in other words\n")).is_ok(),
            "a parity cell freezing stderr WITH checked needles must mint"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// ★ The SECOND round of refusal-provenance gates — every one of these closes a hole an adversarial
    /// review found in the first round, and each is written as the hole rather than as the fix, so a
    /// future reader can see what was reachable.
    #[test]
    fn mint_closes_the_four_refusal_provenance_holes() {
        let dir = std::env::temp_dir().join(format!("evm-refusal-holes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("cells/mcmc")).expect("mkdir");
        let spec = refusal_spec();
        let stderr = b"evolmoves: --a and --b are mutually exclusive; choose one.\n".to_vec();
        let mk_run = |code: Option<i32>| RunOutput {
            layers: [
                ("exit-code".to_string(), match code {
                    Some(c) => c.to_string().into_bytes(),
                    None => b"signal".to_vec(),
                }),
                ("stderr.txt".to_string(), stderr.clone()),
            ]
            .into_iter()
            .collect(),
            inputs: vec![],
            argv_rendered: vec![],
            stdout: Vec::new(),
            stderr: stderr.clone(),
            exit_code: code,
            paths: Default::default(),
            path_roots: Vec::new(),
        };
        let go = |run: &RunOutput, ts: Vec<(&str, Vec<u8>)>, needles: Vec<&str>, narrowing: Option<&str>| {
            write_cell(
                &dir,
                &spec,
                run,
                WriteMode::Mint {
                    ts_layers: ts.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
                    gate_at_mint: "suite.test.ts :: test".into(),
                    cross_checks: vec!["ts-only".into()],
                    ts_stderr_needles: needles.into_iter().map(String::from).collect(),
                    declared_narrowing: narrowing.map(String::from),
                    git_sha: "sha".into(),
                    date: "2026-11-23".into(),
                },
                None,
            )
        };
        let evidence = || ("__ts-stderr-evidence", stderr.clone());
        let why_text: &str =
            "the reference RUNS this configuration; the native tier refuses because the owner's latent \
             state is not carried across a block boundary";

        // (1) ⛔ HOLE: the writer never checked that the RUN answered the question the cell declares, so
        //     a mint could report success for a cell that is red at its very first verify.
        let e = go(&mk_run(Some(0)), vec![("exit-code", b"0".to_vec())], vec![], Some(why_text))
            .expect_err("a run that does not answer the declared question must be refused");
        assert!(e.contains("declares exit 1 but the run returned 0"), "{e}");

        // (2) ⛔ HOLE: `ts_stderr_needles` was recorded on the DRIVER's word alone — the one provenance
        //     statement with no re-check inside the writer, in a harness whose whole premise is that the
        //     certification is a checked fact.  The reference's own stderr must now be supplied...
        let e = go(&mk_run(Some(1)), vec![("exit-code", b"1".to_vec())], vec!["mutually exclusive"], None)
            .expect_err("a needle the writer cannot check must be refused");
        assert!(e.contains("cannot CHECK any of them"), "{e}");
        //     ...and a needle that is NOT in it must be refused, not recorded.
        let e = go(
            &mk_run(Some(1)),
            vec![("exit-code", b"1".to_vec()), evidence()],
            vec!["a sentence the reference never printed"],
            None,
        )
        .expect_err("an absent needle must be refused");
        assert!(e.contains("is NOT present in the reference's own stderr"), "{e}");
        //     ...and the correct case mints.
        let cell = go(
            &mk_run(Some(1)),
            vec![("exit-code", b"1".to_vec()), evidence()],
            vec!["mutually exclusive"],
            None,
        )
        .expect("a CHECKED needle must mint");
        assert_eq!(cell.minted.ts_stderr_needles.len(), 1);
        //     ...and the evidence channel is NEVER frozen as a layer.
        assert!(
            !cell.artifacts.iter().any(|a| a.layer.starts_with("__")),
            "the evidence channel is evidence, not an answer: {:?}",
            cell.artifacts.iter().map(|a| &a.layer).collect::<Vec<_>>()
        );
        //     ...and evidence with nothing to corroborate is refused rather than recorded as noise.
        //     ⚠ Exercised on the NARROWING shape, where needles must be EMPTY: on a shared-refusal cell
        //     the "declare at least one needle" rule fires first, and that is the more actionable
        //     instruction of the two.
        let e = go(&mk_run(Some(1)), vec![("exit-code", b"0".to_vec()), evidence()], vec![], Some(why_text))
            .expect_err("evidence with no needles must be refused");
        assert!(e.contains("declares no reference needles"), "{e}");

        // (3) ⛔ HOLE: a narrowing was defined as "the two codes DIFFER", which silently swept in the
        //     case where BOTH tiers refuse with DIFFERENT codes — a real faithfulness question, and NOT
        //     a capability loss.  Filing it as one would record a false fact.
        let e = go(&mk_run(Some(1)), vec![("exit-code", b"2".to_vec())], vec![], Some(why_text))
            .expect_err("both-refuse-with-different-codes must not be filed as a narrowing");
        assert!(e.contains("BOTH refuse, with DIFFERENT codes"), "{e}");

        // (4) ⛔ HOLE: the mandatory panic-absent predicate was asserted only at VERIFY, so a mint took
        //     the cell's "this is a clean deferral" claim from the index on trust.
        let mut panicking = mk_run(Some(1));
        let bad = b"thread 'main' panicked at src/engine/state.rs:1: assertion failed\n".to_vec();
        panicking.layers.insert("stderr.txt".into(), bad.clone());
        panicking.stderr = bad;
        let e = go(&panicking, vec![("exit-code", b"1".to_vec()), evidence()], vec!["mutually exclusive"], None)
            .expect_err("a PANICKING run must never be frozen as a refusal");
        assert!(e.contains("does not hold on the run being frozen"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// ⛔ A cell may not DECLARE the panic exit code, and `recorded` is allow-listed by layer.  Both are
    /// declaration-level, so both are refused before any process runs.
    #[test]
    fn the_declaration_rules_refuse_a_panic_contract_and_an_un_frozen_answer() {
        let mut s = refusal_spec();
        s.expect_exit = Some(PANIC_EXIT_CODE);
        let e = check_spec_policy(&s).expect_err("a cell may not ask for a panic");
        assert!(e.contains("the Rust PANIC code"), "{e}");

        // `recorded` on anything but the allow-listed layer.
        let mut s = refusal_spec();
        s.expect_exit = None;
        s.layers = vec!["trace.tsv".into()];
        s.layer_policy = [("trace.tsv".to_string(), "recorded".to_string())].into_iter().collect();
        s.require.content = vec![ContentCheck {
            check: "layer-min-lines".into(),
            layer: "trace.tsv".into(),
            at_least: 1,
            why: "a deliberately weak predicate, the cover story for un-freezing an answer".into(),
            ..Default::default()
        }];
        let e = check_spec_policy(&s).expect_err("an ANSWER may not be un-frozen by a policy flip");
        assert!(e.contains("may not be declared `recorded`"), "{e}");
        assert_eq!(RECORDABLE_LAYERS, ["stderr.txt"], "widening this list needs a written argument");

        // A content check reading an UNDECLARED layer is refused at the declaration, not discovered at
        // verify and reported as a changed ANSWER.
        let mut s = refusal_spec();
        s.require.content.push(ContentCheck {
            check: "layer-min-lines".into(),
            layer: "out.sto".into(),
            at_least: 1,
            why: "reads a layer this cell does not freeze".into(),
            ..Default::default()
        });
        let e = check_spec_policy(&s).expect_err("a predicate over an uncollected layer asserts nothing");
        assert!(e.contains("which this cell does not freeze"), "{e}");

        // A VACUOUS or UNKNOWN predicate is a FIXTURE defect, so it is decided here rather than being
        // reported as ENGINE CHANGED by a verify that ran the engine for nothing.
        let mut s = refusal_spec();
        s.require.content.push(ContentCheck {
            check: "layer-vibes".into(),
            layer: "stderr.txt".into(),
            why: "an unimplemented tag".into(),
            ..Default::default()
        });
        let e = check_spec_policy(&s).expect_err("an unknown tag must be a declaration failure");
        assert!(e.contains("HARD failure"), "{e}");
        let mut s = refusal_spec();
        s.require.content.push(ContentCheck {
            check: "layer-min-occurrences".into(),
            layer: "stderr.txt".into(),
            needle: "x".into(),
            at_least: 0,
            why: "vacuous as declared".into(),
            ..Default::default()
        });
        let e = check_spec_policy(&s).expect_err("a vacuous predicate must be a declaration failure");
        assert!(e.contains("VACUOUS"), "{e}");
    }

    /// ★ **THE TOKEN-FORM CERTIFICATION — the only gate on it, and it was ENTIRELY ABSENT.**
    ///
    /// ⛔ A completeness critic MEASURED the hole: it changed the certification back to comparing RAW
    /// native bytes and **every test in the repo stayed green**.  No test anywhere supplied `ts_layers`
    /// for a layer declaring `normalize`, because the one normalised cell's `stderr.txt` is
    /// native-only AND `recorded`, so it is never byte-certified.  The mechanism that makes the
    /// `import`-stdout family mintable could therefore have been deleted with no red — T-3, in the
    /// defence that exists to stop a wrong value being blessed.
    ///
    /// Worse, that finding was filed REFUTED by the review panel (correctly for the `stderr.txt` case,
    /// wrongly for `stdout.txt` — which IS byte-certified and IS a process text stream), so the fix
    /// shipped WITHOUT a gate.  This is that gate.
    ///
    /// The scenario is the real one: the two legs render into DIFFERENT directories, so a path-bearing
    /// layer's raw bytes differ BY CONSTRUCTION.  Only in token form can the equality mean anything.
    #[test]
    fn the_mint_certifies_a_normalised_layer_in_token_form() {
        let dir = std::env::temp_dir().join(format!("evm-w13-cert-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("cells/cli")).expect("mkdir");

        // Two legs, two directories — exactly what `scripts/golden/mint.ts` does.
        let nat_dir = format!("{}/nat", dir.display());
        let ts_dir = format!("{}/ts", dir.display());
        let mut pn = PathNormalizer::default();
        pn.record(format!("{nat_dir}/out.sto"), "{{out}}");
        let paths = pn.seal();

        let spec = CellSpec {
            id: "cli/unit-cert".into(),
            family: "cli".into(),
            file: "cells/cli/unit-cert.json".into(),
            argv: vec!["score-msa".into(), "-o".into(), "{{out}}".into()],
            inputs: vec![],
            layers: vec!["stdout.txt".into()],
            expect_exit: None,
            layer_policy: Default::default(),
            // ★ stdout is NORMALIZABLE **and** byte-certified — the reachable half the refutation missed.
            normalize: [("stdout.txt".to_string(), vec!["paths".to_string()])].into_iter().collect(),
            require: NonVacuity {
                content: vec![ContentCheck {
                    check: "layer-min-occurrences".into(),
                    layer: "stdout.txt".into(),
                    needle: "wrote".into(),
                    at_least: 1,
                    why: "the subcommand reported writing its output, measured at mint".into(),
                    ..Default::default()
                }],
                ..Default::default()
            },
            probe: None,
            trust: "single-oracle".into(),
            note: String::new(),
        };
        // Each leg echoes ITS OWN output path — so the raw bytes differ and the token forms agree.
        let native_stdout = format!("wrote {nat_dir}/out.sto\n").into_bytes();
        let ts_stdout_raw = format!("wrote {ts_dir}/out.sto\n").into_bytes();
        let ts_stdout_tokenised = b"wrote {{out}}\n".to_vec();
        let run = RunOutput {
            layers: [("stdout.txt".to_string(), native_stdout.clone())].into_iter().collect(),
            inputs: vec![],
            argv_rendered: vec![],
            stdout: native_stdout,
            stderr: Vec::new(),
            exit_code: Some(0),
            paths,
            path_roots: vec![path_str(&dir)],
        };
        let go = |ts: Vec<u8>| {
            write_cell(
                &dir,
                &spec,
                &run,
                WriteMode::Mint {
                    ts_layers: [("stdout.txt".to_string(), ts)].into_iter().collect(),
                    gate_at_mint: "suite.test.ts :: test".into(),
                    cross_checks: vec!["ts-only".into()],
                    ts_stderr_needles: vec![],
                    declared_narrowing: None,
                    git_sha: "sha".into(),
                    date: "2026-11-23".into(),
                },
                None,
            )
        };

        // (a) ★ THE POSITIVE CASE, which is what the absent gate could not see: the reference bytes are
        //     in TOKEN form, so the equality holds even though the two legs rendered different paths.
        let cell = go(ts_stdout_tokenised).expect("a token-form reference must certify");
        assert_eq!(
            cell.artifacts.iter().find(|a| a.layer == "stdout.txt").unwrap().certified_by,
            "ts-cli"
        );
        let frozen = std::fs::read_to_string(
            dir.join(cell.artifacts[0].file.clone().unwrap()),
        )
        .expect("frozen stdout");
        assert_eq!(frozen, "wrote {{out}}\n", "the FROZEN bytes are the token form: {frozen:?}");
        assert!(!frozen.contains(&nat_dir), "no rendered path may survive");

        // (b) RAW reference bytes ⇒ refused, and the message must name the real cause so the reader
        //     fixes the DRIVER rather than hunting an engine divergence that does not exist.
        let e = go(ts_stdout_raw).expect_err("raw reference bytes must be refused for a normalised layer");
        assert!(e.contains("NOT byte-identical"), "{e}");
        assert!(
            e.contains("DRIVER did not normalise its own leg"),
            "the refusal must name the cause — otherwise this reads as a native-vs-reference \
             disagreement, which would be a false accusation against the engine: {e}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// ⛔ **Every `normalize`-declaration RULE — three refusals and one permission — plus the constants.**
    ///
    /// Every one of these was UNTESTED when W1-3 first landed, and an adversarial review said so.
    ///
    /// ★ **RE-BASELINED at W1-5.**  Case (3) used to assert that a SINK FILE may never be normalised —
    /// the layer allow-list — on the grounds that doing so *"rewrites the output of the thing under
    /// test"*.  That rule was WIDENED deliberately, and this test's own wording was the warning it
    /// deserved (*"widening this list is a design decision, not a tweak"*); the decision, the three
    /// measured counts behind it, and what replaced the list are recorded at
    /// [`PROCESS_TEXT_LAYERS`].  Case (3) now pins the replacement — the property-of-the-BYTES gate —
    /// because that is the part of the old rule which was genuinely load-bearing.
    #[test]
    fn every_normalize_declaration_refusal_fires_and_both_constants_are_pinned() {
        // Pinned so widening needs a deliberate edit HERE, next to the reason.
        assert_eq!(
            NORMALIZATIONS,
            ["paths"],
            "a new normalisation tag needs an argument written down, not just an entry"
        );
        assert_eq!(
            PROCESS_TEXT_LAYERS,
            ["stderr.txt", "stdout.txt"],
            "⛔ these are the layers residual-scanned UNCONDITIONALLY, because a CLI echoing its own \
             argv is where a render-time path bites.  Removing one would make a frozen stream \
             location-dependent SILENTLY; adding one claims that layer is a process text stream"
        );

        let base = || {
            let mut s = refusal_spec();
            s.normalize = [("stderr.txt".to_string(), vec!["paths".to_string()])].into_iter().collect();
            s
        };
        assert!(check_spec_policy(&base()).is_ok(), "the canonical declaration must be accepted");

        // (1) a key naming a layer the cell does not freeze.
        let mut s = base();
        s.normalize.insert("out.sto".into(), vec!["paths".into()]);
        let e = check_spec_policy(&s).expect_err("a stale normalize key must be refused");
        assert!(e.contains("which this cell does not freeze"), "{e}");

        // (2) an EMPTY list — it reads as "normalised" while nothing happens.
        let mut s = base();
        s.normalize.insert("stderr.txt".into(), vec![]);
        let e = check_spec_policy(&s).expect_err("an empty normalisation list must be refused");
        assert!(e.contains("EMPTY list"), "{e}");

        // (3) ★ a SINK FILE may now DECLARE the normalisation — W1-5, see `PROCESS_TEXT_LAYERS` — so
        //     the declaration-level refusal is gone and the guard is a property of the BYTES instead.
        let mut s = base();
        s.layers = vec!["exit-code".into(), "stderr.txt".into(), "outdir:manifest.json".into()];
        s.normalize.insert("outdir:manifest.json".into(), vec!["paths".into()]);
        assert!(
            check_spec_policy(&s).is_ok(),
            "a sink FILE may declare `paths` since W1-5; the guard moved to the bytes, not the name"
        );

        // (4) an unimplemented tag — a HARD failure, never a silent no-op.
        let mut s = base();
        s.normalize.insert("stderr.txt".into(), vec!["timestamps".into()]);
        let e = check_spec_policy(&s).expect_err("an unknown normalisation must be refused");
        assert!(e.contains("HARD failure"), "{e}");
        assert!(e.contains("frozen unnormalised while claiming otherwise"), "{e}");
    }

    /// The invariant count (b) of [`PROCESS_TEXT_LAYERS`] rests on: **distinct sink tokens render to
    /// distinct paths.**  If two ever rendered EQUAL, `PathNormalizer`'s longest-first first-match would
    /// map both to ONE token and the substitution would be silently many-to-one — losing exactly the
    /// property that makes it reverse substitution rather than redaction.  Named by an adversarial
    /// review as the unstated half of that count.
    #[test]
    fn render_sink_token_values_are_pairwise_distinct() {
        let w = Path::new("/w");
        let mut seen: BTreeMap<String, &str> = BTreeMap::new();
        for t in SINK_TOKENS {
            let p = render_sink_token(t, w).expect("every declared token renders").to_string_lossy().to_string();
            if let Some(other) = seen.insert(p.clone(), t) {
                panic!("tokens {other:?} and {t:?} both render to {p} — the substitution would be many-to-one");
            }
        }
        // The prefix families carry a payload, so DISTINCT payloads must stay distinct too.
        for tag in ["a", "b", "emit-model"] {
            let t = format!("{}{tag}}}}}", SINK_TOKEN_PREFIXES[0]);
            let p = render_sink_token(&t, w).expect("a prefix-form token renders").to_string_lossy().to_string();
            assert!(seen.insert(p.clone(), "file:").is_none(), "{t} collides at {p}");
        }
        // ...and an UNDECLARED token renders to nothing, which is what makes the constant load-bearing
        // rather than documentation.
        assert!(render_sink_token("{{nope}}", w).is_none());
    }

    /// ★ **W1-5 — the normalisation gate is now a property of the BYTES, and this is it.**
    ///
    /// Dropping the two-name layer allow-list made `normalize: ["paths"]` declarable on a sink FILE
    /// (which is what let `cli/import-manifest` be frozen at all).  What the list was ACTUALLY
    /// protecting is that [`PathNormalizer::apply`] round-trips through `String::from_utf8_lossy`: on
    /// non-text bytes it would replace every invalid sequence with U+FFFD and freeze the corruption as
    /// the cell's answer — a wrong value certified, this tier's dominant risk.  So the protection
    /// survives as a check against the bytes, and the mint refuses by name.
    #[test]
    fn a_non_utf8_layer_cannot_be_normalised() {
        let dir = std::env::temp_dir().join(format!("evm-norm-utf8-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("cells/mcmc")).expect("mkdir");
        let mut spec = refusal_spec();
        spec.expect_exit = None;
        spec.layer_policy.clear();
        spec.layers = vec!["out.sto".into()];
        spec.normalize = [("out.sto".to_string(), vec!["paths".to_string()])].into_iter().collect();
        spec.require.content = vec![ContentCheck {
            check: "layer-min-lines".into(),
            layer: "out.sto".into(),
            at_least: 1,
            why: "the cell's own instrument".into(),
            ..Default::default()
        }];
        // A lone 0xFF is not valid UTF-8 in any position.
        let bad = vec![b'o', b'k', 0xFF, b'\n'];
        let run = RunOutput {
            layers: [("out.sto".to_string(), bad.clone())].into_iter().collect(),
            inputs: vec![],
            argv_rendered: vec![],
            stdout: Vec::new(),
            stderr: Vec::new(),
            exit_code: Some(0),
            paths: Default::default(),
            path_roots: Vec::new(),
        };
        let mint = |r: &RunOutput| {
            write_cell(
                &dir,
                &spec,
                r,
                WriteMode::Mint {
                    ts_layers: [("out.sto".to_string(), bad.clone())].into_iter().collect(),
                    gate_at_mint: "suite.test.ts :: test".into(),
                    cross_checks: vec!["ts-only".into()],
                    ts_stderr_needles: vec![],
                    declared_narrowing: None,
                    git_sha: "sha".into(),
                    date: "2026-11-24".into(),
                },
                None,
            )
        };
        let e = mint(&run).expect_err("a non-UTF-8 layer declaring `paths` must be refused");
        assert!(e.contains("not valid UTF-8"), "{e}");
        assert!(e.contains("freeze the corruption as the answer"), "the refusal must say WHY: {e}");

        // The TEXT counterpart, used both as the positive case and as the regen's prior.
        let good = b"ok\n".to_vec();
        let ok_run = RunOutput {
            layers: [("out.sto".to_string(), good.clone())].into_iter().collect(),
            inputs: vec![],
            argv_rendered: vec![],
            stdout: Vec::new(),
            stderr: Vec::new(),
            exit_code: Some(0),
            paths: Default::default(),
            path_roots: Vec::new(),
        };
        // ★ AND THE REGEN PATH, which is where this nearly shipped unguarded.  The check first landed
        // inside the `Mint` arm, so `golden regen` — the one write path with NO reference certification
        // at all — skipped the only guard installed to replace the deleted allow-list.  An adversarial
        // review caught it; this is the gate for the hoist.
        // ⚠ With a REAL prior, which is the only shape a live `golden regen --cell` ever has.  An
        // earlier version passed `prior: None`, and a completeness critic measured that such a regen is
        // refused UNCONDITIONALLY ("there is no existing cell to re-baseline") — so `expect_err` could
        // not fail and the case passed by ORDERING alone: a fail-fast tidy that moved the no-prior
        // check above the pre-pass would have turned this red while the pre-pass was still correct,
        // and the natural repair would have been to relax the test.
        let prior = write_cell(
            &dir,
            &spec,
            &ok_run,
            WriteMode::Mint {
                ts_layers: [("out.sto".to_string(), b"ok\n".to_vec())].into_iter().collect(),
                gate_at_mint: "suite.test.ts :: test".into(),
                cross_checks: vec!["ts-only".into()],
                ts_stderr_needles: vec![],
                declared_narrowing: None,
                git_sha: "sha".into(),
                date: "2026-11-24".into(),
            },
            None,
        )
        .expect("the TEXT cell mints, giving the regen below a real prior");
        let e = write_cell(
            &dir,
            &spec,
            &run,
            WriteMode::Regen { reason: "a deliberate re-baseline".into(), git_sha: "sha".into(), date: "2026-11-24".into() },
            Some(&prior),
        )
        .expect_err("a REGEN of a non-UTF-8 normalised layer must be refused too");
        assert!(e.contains("not valid UTF-8"), "{e}");
        // ...and the SAME declaration on text bytes mints, so the gate is about the bytes and not a
        // reinstated list of layer names.
        let r = write_cell(
            &dir,
            &spec,
            &ok_run,
            WriteMode::Mint {
                ts_layers: [("out.sto".to_string(), good)].into_iter().collect(),
                gate_at_mint: "suite.test.ts :: test".into(),
                cross_checks: vec!["ts-only".into()],
                ts_stderr_needles: vec![],
                declared_narrowing: None,
                git_sha: "sha".into(),
                date: "2026-11-24".into(),
            },
            None,
        );
        assert!(r.is_ok(), "a TEXT sink layer may declare `paths` since W1-5: {r:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// ★ **A REGEN THAT LANDS ON A DEGENERATE ANSWER IS REFUSED — the claim two committed provenance
    /// fields make, which was FALSE until a completeness critic measured it.**
    ///
    /// ⛔ `write_cell` used to evaluate content instruments only for a REFUSAL cell and only on
    /// `stderr.txt`.  So `golden regen` — the one write path with no reference certification at all,
    /// and the one a cell's `why` fields explicitly name — froze whatever the engine said and exited
    /// 0.  MEASURED on `cli/import-manifest` with `--no-provenance` dropped from its argv: the regen
    /// wrote a live wall-clock `timestamp` and reported success.  The next `verify` caught it, so the
    /// guard was DEFERRED rather than absent — but *"this predicate is what refuses a regen"* was a
    /// Pattern-8 claim inside a provenance field, which is the one place a reader cannot check it.
    ///
    /// ⚠ T-15 measured row by row before the broadening shipped: all 14 `mcmc`+`cli` cells still regen
    /// cleanly, and `golden verify` is unmoved (`KNOWN DEFECT=3 OK=35`).
    #[test]
    fn a_regen_onto_a_degenerate_answer_is_refused_at_the_regen() {
        let dir = std::env::temp_dir().join(format!("evm-regen-degen-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("cells/mcmc")).expect("mkdir");
        let mut spec = refusal_spec();
        spec.expect_exit = None;
        spec.layer_policy.clear();
        spec.normalize.clear();
        spec.layers = vec!["out.sto".into()];
        spec.require.content = vec![ContentCheck {
            check: "layer-min-occurrences".into(),
            layer: "out.sto".into(),
            needle: "GOOD".into(),
            at_least: 1,
            why: "the quantity this cell exists to discriminate".into(),
            ..Default::default()
        }];
        let mk = |body: &'static [u8]| RunOutput {
            layers: [("out.sto".to_string(), body.to_vec())].into_iter().collect(),
            inputs: vec![],
            argv_rendered: vec![],
            stdout: Vec::new(),
            stderr: Vec::new(),
            exit_code: Some(0),
            paths: Default::default(),
            path_roots: Vec::new(),
        };
        let good = mk(b"GOOD answer\n");
        let prior = write_cell(
            &dir,
            &spec,
            &good,
            WriteMode::Mint {
                ts_layers: [("out.sto".to_string(), b"GOOD answer\n".to_vec())].into_iter().collect(),
                gate_at_mint: "suite.test.ts :: test".into(),
                cross_checks: vec!["ts-only".into()],
                ts_stderr_needles: vec![],
                declared_narrowing: None,
                git_sha: "sha".into(),
                date: "2026-11-24".into(),
            },
            None,
        )
        .expect("the healthy answer mints");

        // ★ THE CASE: the engine now produces an answer the cell's own instrument rejects.
        let e = write_cell(
            &dir,
            &spec,
            &mk(b"degenerate\n"),
            WriteMode::Regen { reason: "a deliberate re-baseline".into(), git_sha: "sha".into(), date: "d".into() },
            Some(&prior),
        )
        .expect_err("a regen onto a degenerate answer must be refused AT THE REGEN");
        assert!(e.contains("regen refused"), "the message must name the MODE: {e}");
        assert!(e.contains("non-vacuity requirement does not hold"), "{e}");
        assert!(
            e.contains("must fail HERE rather than be written"),
            "the refusal must say why this moment is the one that matters: {e}"
        );
        // ...and a regen onto a HEALTHY answer still succeeds, so the broadening is not a wall.
        assert!(
            write_cell(
                &dir,
                &spec,
                &mk(b"GOOD, but different\n"),
                WriteMode::Regen { reason: "a deliberate re-baseline".into(), git_sha: "s".into(), date: "d".into() },
                Some(&prior),
            )
            .is_ok(),
            "a legitimate re-baseline must still be possible"
        );
        // ...and the same guard fires at MINT, with the mode named differently.
        let e = write_cell(
            &dir,
            &spec,
            &mk(b"degenerate\n"),
            WriteMode::Mint {
                ts_layers: [("out.sto".to_string(), b"degenerate\n".to_vec())].into_iter().collect(),
                gate_at_mint: "suite.test.ts :: test".into(),
                cross_checks: vec!["ts-only".into()],
                ts_stderr_needles: vec![],
                declared_narrowing: None,
                git_sha: "sha".into(),
                date: "d".into(),
            },
            None,
        )
        .expect_err("and at mint");
        assert!(e.contains("mint refused"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// ★ **THE RESIDUAL SCAN COVERS EVERY LAYER, DECLARED OR NOT — and this is its gate.**
    ///
    /// ⛔ W1-5 widened the scan from "the two process streams, plus any layer that DECLARES
    /// normalisation" to EVERY layer, because the old scope left the location-independence backstop
    /// OPT-IN for exactly the class W1-5 had just made freezable (a sink FILE).  A completeness critic
    /// then measured that the widening was **asserted by nothing**: reverting it left all 17 test
    /// binaries byte-identical in pass/fail, because no test mints an UNDECLARED sink-file layer
    /// carrying a render-time path.  That is T-24's shape on the increment's own safety property.
    ///
    /// It also pins the PATH-BOUNDARY rule, which the same critic found by measuring a PRISTINE regen
    /// being refused: with a golden tree at the relative root `gt`, a bare `contains()` matched inside
    /// `"gtr": true`.
    #[test]
    fn an_undeclared_sink_layer_carrying_a_render_time_path_is_refused() {
        let dir = std::env::temp_dir().join(format!("evm-residual-sink-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("cells/mcmc")).expect("mkdir");
        let mut spec = refusal_spec();
        spec.expect_exit = None;
        spec.layer_policy.clear();
        spec.normalize.clear(); // ⚠ UNDECLARED — the whole point of the case.
        spec.layers = vec!["out.sto".into()];
        spec.require.content = vec![ContentCheck {
            check: "layer-min-lines".into(),
            layer: "out.sto".into(),
            at_least: 1,
            why: "the cell's own instrument".into(),
            ..Default::default()
        }];
        let work = dir.join("work");
        let leaked = format!("wrote {}/out.sto\n", work.display());
        let mk = |body: &str| RunOutput {
            layers: [("out.sto".to_string(), body.as_bytes().to_vec())].into_iter().collect(),
            inputs: vec![],
            argv_rendered: vec![],
            stdout: Vec::new(),
            stderr: Vec::new(),
            exit_code: Some(0),
            paths: Default::default(),
            path_roots: vec![path_str(&work)],
        };
        let go = |run: &RunOutput| {
            write_cell(
                &dir,
                &spec,
                run,
                WriteMode::Mint {
                    ts_layers: [("out.sto".to_string(), run.layer("out.sto").unwrap().to_vec())]
                        .into_iter()
                        .collect(),
                    gate_at_mint: "suite.test.ts :: test".into(),
                    cross_checks: vec!["ts-only".into()],
                    ts_stderr_needles: vec![],
                    declared_narrowing: None,
                    git_sha: "sha".into(),
                    date: "2026-11-24".into(),
                },
                None,
            )
        };

        // (1) ★ the widening itself: an UNDECLARED sink file carrying a rendered path is REFUSED.
        let e = go(&mk(&leaked)).expect_err("an undeclared sink layer with a render-time path must be refused");
        assert!(e.contains("AFTER normalisation"), "{e}");
        assert!(
            e.contains("Declare `normalize"),
            "an UNDECLARED layer must be pointed at the remedy, not told it cannot launder: {e}"
        );

        // (2) ★ the PATH-BOUNDARY rule: the same root as the PREFIX OF A LONGER WORD is NOT a path.
        //     This is the measured false refusal — golden root `gt` inside `"gtr": true`.
        let mut word_spec = spec.clone();
        word_spec.require.content[0].layer = "out.sto".into();
        let short = RunOutput {
            layers: [("out.sto".to_string(), b"{ \"gtr\": true, \"gtrBlockSize\": 8 }\n".to_vec())]
                .into_iter()
                .collect(),
            inputs: vec![],
            argv_rendered: vec![],
            stdout: Vec::new(),
            stderr: Vec::new(),
            exit_code: Some(0),
            paths: Default::default(),
            path_roots: vec!["gt".to_string()],
        };
        let r = write_cell(
            &dir,
            &word_spec,
            &short,
            WriteMode::Mint {
                ts_layers: [("out.sto".to_string(), short.layer("out.sto").unwrap().to_vec())]
                    .into_iter()
                    .collect(),
                gate_at_mint: "suite.test.ts :: test".into(),
                cross_checks: vec!["ts-only".into()],
                ts_stderr_needles: vec![],
                declared_narrowing: None,
                git_sha: "sha".into(),
                date: "2026-11-24".into(),
            },
            None,
        );
        assert!(r.is_ok(), "`gt` inside `gtr` is NOT a path occurrence and must not refuse: {r:?}");

        // (3) ...but the same short root AS A PATH still is one, so the boundary rule did not blind it.
        let as_path = RunOutput {
            layers: [("out.sto".to_string(), b"wrote gt/cells/x.json\n".to_vec())].into_iter().collect(),
            inputs: vec![],
            argv_rendered: vec![],
            stdout: Vec::new(),
            stderr: Vec::new(),
            exit_code: Some(0),
            paths: Default::default(),
            path_roots: vec!["gt".to_string()],
        };
        let e = write_cell(
            &dir,
            &word_spec,
            &as_path,
            WriteMode::Mint {
                ts_layers: [("out.sto".to_string(), as_path.layer("out.sto").unwrap().to_vec())]
                    .into_iter()
                    .collect(),
                gate_at_mint: "suite.test.ts :: test".into(),
                cross_checks: vec!["ts-only".into()],
                ts_stderr_needles: vec![],
                declared_narrowing: None,
                git_sha: "sha".into(),
                date: "2026-11-24".into(),
            },
            None,
        )
        .expect_err("`gt/` IS a path occurrence and must still refuse");
        assert!(e.contains("AFTER normalisation"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// ⛔ An EMPTY rendered string must never become a substitution — `replace("", t)` inserts between
    /// every character.  Unreachable through `run_cell` today; pinned because the consequence is total.
    #[test]
    fn the_normalizer_never_substitutes_the_empty_string() {
        let mut pn = PathNormalizer::default();
        pn.record(String::new(), "{{out}}");
        pn.record("/x/y".into(), "{{in:a}}");
        pn.record(String::new(), "{{trace}}"); // a second empty, to catch a de-dup-only guard
        let pn = pn.seal();
        assert_eq!(pn.pairs().len(), 1, "only the real pair may be recorded: {:?}", pn.pairs());
        assert_eq!(
            String::from_utf8_lossy(&pn.apply(b"abc /x/y def")),
            "abc {{in:a}} def",
            "an empty pair would have produced the between-every-character mangling"
        );
    }

    /// ★ **W1-3 — THE PATH-NORMALISATION CONTRACT, all three directions.**
    ///
    /// A CLI echoes its arguments, so a refusal message routinely embeds an absolute path — MEASURED:
    /// the C-mixture mixture-deferral message embeds the `-m` file's, which is why the plan's own named
    /// first demo cell could not be the first one frozen.  Freezing that produces a fixture that
    /// verifies only in the checkout that minted it, and fails SILENTLY anywhere else.
    ///
    /// The three cases are not symmetric and all three matter:
    ///   (a) a path-bearing layer that declares NOTHING is refused, naming the declaration to add;
    ///   (b) with `normalize: ["paths"]` the path becomes the ARGV TOKEN that produced it, and the mint
    ///       succeeds — location-independent AND more readable, because the token says what the file IS;
    ///   (c) a path the render map does NOT know still refuses, so declaring the normalisation cannot
    ///       LAUNDER a path (a temp dir the binary made itself).  Without (c) the declaration would be
    ///       exactly the `volatile_fields` redaction shape §4.5 refuses by name.
    #[test]
    fn path_normalisation_substitutes_the_token_and_refuses_what_it_cannot() {
        let dir = std::env::temp_dir().join(format!("evm-w13-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("cells/mcmc")).expect("mkdir");

        // A realistic render map: ONE input token rendered to an absolute path under the golden root.
        let model = format!("{}/inputs/9293e049/lg-c10.json", dir.display());
        let mut pn = PathNormalizer::default();
        pn.record(model.clone(), "{{in:lgc10}}");
        let paths = pn.seal();

        // The message a real refusal produces: it echoes the `-m` argument back.
        let leaky = format!(
            "evolmoves: -m '{model}' is a C-mixture profile-mixture model, which requires a \
             profile-mixture substitution factor. Deferred-by-name.\n"
        )
        .into_bytes();

        let mk = |declare: bool, stderr: Vec<u8>, roots: Vec<String>| {
            let mut spec = refusal_spec();
            spec.id = "mcmc/unit-w13".into();
            spec.file = "cells/mcmc/unit-w13.json".into();
            // The cell's positive needle names the TOKEN, which is the whole readability argument.
            spec.require.content = vec![
                ContentCheck {
                    check: "layer-absent".into(),
                    layer: "stderr.txt".into(),
                    needle: PANIC_NEEDLE.into(),
                    why: "a clean die(), never an engine panic".into(),
                    ..Default::default()
                },
                ContentCheck {
                    check: "layer-min-occurrences".into(),
                    layer: "stderr.txt".into(),
                    needle: if declare { "-m '{{in:lgc10}}'".into() } else { "profile-mixture model".into() },
                    at_least: 1,
                    why: "the refusal names the model file by TOKEN once normalised".into(),
                    ..Default::default()
                },
            ];
            if declare {
                spec.normalize = [("stderr.txt".to_string(), vec!["paths".to_string()])].into_iter().collect();
            }
            let run = RunOutput {
                layers: [
                    ("exit-code".to_string(), b"1".to_vec()),
                    ("stderr.txt".to_string(), stderr.clone()),
                ]
                .into_iter()
                .collect(),
                inputs: vec![],
                argv_rendered: vec![],
                stdout: Vec::new(),
                stderr,
                exit_code: Some(1),
                paths: paths.clone(),
                path_roots: roots,
            };
            (spec, run)
        };
        let go = |spec: &CellSpec, run: &RunOutput| {
            write_cell(
                &dir,
                spec,
                run,
                WriteMode::Mint {
                    ts_layers: [
                        ("exit-code".to_string(), b"1".to_vec()),
                        (TS_STDERR_EVIDENCE.to_string(), b"mutually exclusive\n".to_vec()),
                    ]
                    .into_iter()
                    .collect(),
                    gate_at_mint: "suite.test.ts :: test".into(),
                    cross_checks: vec!["ts-only".into()],
                    ts_stderr_needles: vec!["mutually exclusive".into()],
                    declared_narrowing: None,
                    git_sha: "sha".into(),
                    date: "2026-11-23".into(),
                },
                None,
            )
        };

        // (a) NO declaration ⇒ refused, and the refusal names the fix rather than just saying no.
        let (spec, run) = mk(false, leaky.clone(), vec![]);
        let e = go(&spec, &run).expect_err("a path-bearing text layer must be refused");
        assert!(e.contains("render-time path"), "{e}");
        assert!(e.contains("normalize: [\"paths\"]"), "the refusal must name the declaration: {e}");

        // (b) DECLARED ⇒ the path becomes the token, and the mint succeeds.
        let (spec, run) = mk(true, leaky.clone(), vec![]);
        let cell = go(&spec, &run).expect("a declared normalisation must mint");
        let frozen = std::fs::read_to_string(
            dir.join(cell.artifacts.iter().find(|a| a.layer == "stderr.txt").unwrap().file.clone().unwrap()),
        )
        .expect("frozen stderr");
        assert!(frozen.contains("-m '{{in:lgc10}}'"), "the TOKEN must replace the path: {frozen}");
        assert!(!frozen.contains(&model), "no rendered path may survive: {frozen}");
        // ...and the frozen bytes are location-independent: nothing of this machine is left in them.
        assert!(!frozen.contains("/tmp/"), "{frozen}");
        assert!(!frozen.contains(&dir.display().to_string()), "{frozen}");

        // (c) a path the render map does NOT know still refuses — declaring cannot launder it.  Here
        //     the binary printed a scratch dir of its OWN making, which no token produced.
        //
        // ⛔ **The roots are a REPLICA of production's, not the answer handed over.**  An earlier
        // version passed `vec![own_tmp]` — it told `residual()` exactly what to look for, so it proved
        // only that the function reports what it is given.  An adversarial review caught that.
        //
        // ⚠ **And a completeness critic then caught the FIX's own overreach, which is why this comment
        // no longer claims it:** an earlier wording said this case "ALSO fails if `std::env::temp_dir()`
        // is dropped from the list again".  MEASURED FALSE — dropping it from `run_cell` left this test
        // GREEN, because the list below is a hand-written replica with its own copy.  A lib unit test
        // cannot drive `run_cell` (there is no binary to spawn), so the replica is unavoidable here and
        // the real list is pinned where a production run exists:
        // `golden_mcmc.rs::path_normalizer_pairs_are_not_a_naive_zip` asserts `path_roots` contains the
        // work dir, the golden root, the system temp dir and the cwd BY NAME.  What THIS case proves is
        // narrower and still worth proving: that a path outside every root is refused even when the
        // layer declares `paths`.  The constructed path is a SIBLING of the work dir, the realistic
        // shape — a binary's own `mkdtemp` lands next to ours, not inside it.
        let production_roots =
            vec![path_str(&dir.join("work")), path_str(&dir), path_str(&std::env::temp_dir())];
        let own_tmp = format!("{}/evm-selfmade-7f3", std::env::temp_dir().display());
        assert!(
            !production_roots.contains(&own_tmp),
            "the constructed path must NOT be one of the roots, or this case is hand-fed again"
        );
        let mut unknown = leaky.clone();
        unknown.extend_from_slice(format!("note: scratch dir {own_tmp}\n").as_bytes());
        let (spec, run) = mk(true, unknown, production_roots);
        let e = go(&spec, &run).expect_err("a residual path must be refused even when declared");
        assert!(e.contains("AFTER normalisation"), "{e}");
        assert!(e.contains("cannot launder"), "the refusal must say declaring does not help: {e}");
        assert!(
            e.contains(&path_str(&std::env::temp_dir())),
            "it must NAME the root that caught it, which is how the reader finds the unknown path: {e}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The exit status is rendered as `"signal"` when the process was killed, precisely so it can never
    /// be silently EQUAL to a declared numeric code.
    #[test]
    fn a_signal_death_can_never_satisfy_a_declared_exit_code() {
        let run = RunOutput {
            layers: Default::default(),
            inputs: vec![],
            argv_rendered: vec![],
            stdout: Vec::new(),
            stderr: Vec::new(),
            exit_code: None,
            paths: Default::default(),
            path_roots: Vec::new(),
        };
        assert_eq!(run.exit_code_text(), "signal");
        let spec = refusal_spec();
        assert_ne!(run.exit_code, Some(spec.wanted_exit()), "a signal death is not a declared refusal");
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
