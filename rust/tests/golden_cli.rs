//! GOLDEN FIXTURES, `cli` family — the frozen answers of the NON-`mcmc` subcommands.
//!
//! ## Why this family exists separately from `mcmc`
//! `golden_mcmc.rs` filters `family == "mcmc"` in every one of its load-time gates
//! (`every_golden_cell_is_certified_and_audit_minted`, `single_oracle_cells_are_a_declared_countable_list`,
//! the ExecMode control), so a `cli`-family cell dropped into the index would get **no** cargo-side
//! assertion at all.  This file is that family's gates.  The independence claim is the same and is
//! enforced by the SHARED structural scanner in `golden_mcmc.rs`, which globs every `golden_*.rs` in
//! this directory — so this file is scanned for TypeScript/python references by construction.
//!
//! ## ★ What is DIFFERENT about this family, stated rather than left implicit
//!
//! **(1) No `--move-stats`, so non-vacuity is CONTENT-based.**  A subcommand runs no chain, so
//! `require.proposed` / `require.accepted` have nothing to read and would be silently empty — the
//! "a frozen golden that exercises nothing passes forever" failure this repo has been bitten by twice.
//! Every `cli` cell therefore declares `require.content`, a tagged-data predicate list evaluated by
//! `cli::golden::eval_content_check` on every verify.  `cli_cells_declare_a_content_instrument` makes
//! that mandatory rather than conventional.
//!
//! **(1b) ⛔⛔ A FROZEN RENDERED FLOAT TABLE LIVES IN THIS FAMILY, and the tie convention is DECIDED.**
//! `cli/model-finder` freezes `stdout.txt` — an IC table of rendered floats, `certified_by: "ts-cli"`.
//! ✔ MEASURED 2026-12-21 (port-debt B-4): Rust's `{:.N}` rounds **half-to-EVEN** and JS `toFixed`
//! **half-AWAY-from-zero**, so `4.0625` prints `4.062` here and `4.063` there.  The register called
//! this *"invisible today (no golden cell freezes a rendered table)"* — ⛔ that is STALE: this cell
//! freezes one, and it was MINTED by byte-equality against the reference.  It is green only because no
//! value in THIS table currently lands on a tie.
//!
//! ★ **OWNER DECISION (2026-12-16): CANONICALIZE THE RUST VERSION.**  Rust's half-to-even IS the
//! convention; the reference is the tier that differs on a tie.  ⇒ if this cell ever fails on a
//! rendered float, **RE-BASELINE it** — do NOT re-implement JS rounding to make it match.  A shim
//! would bend the port to a JS formatting accident and would have to live at every one of the
//! user-facing sites.
//! ✔ SCOPE, re-measured because the row's "30 sites" could not be reproduced under any scoping:
//! **134 of the 199 `{:.N}` sites are TEST-ONLY**, 4 are panic/assert messages, 4 other production,
//! and **~59 are USER-FACING** — concentrated in `cli/golden_probes.rs` (25, a developer-facing verify
//! report), `analysis/model_finder.rs` (**18, THIS cell's table**) and the consensus renderers (7).
//! ⇒ the decision's blast radius is the model-finder table plus the consensus reports, not 153 sites.
//!
//! **(2) ⛔ The ExecMode control is DELIBERATELY ABSENT, and the measured premise is PINNED instead.**
//! `golden_mcmc.rs`'s `golden_fails_as_engine_changed_when_the_execution_mode_changes` drops
//! `--reproducible` to engage the Throughput (reassociated / SIMD) kernels — a real, zero-edit
//! behaviour change — and asserts the trajectory digest moves on 4/4 cells.  **MEASURED: every
//! subcommand in this family is ExecMode-INSENSITIVE on every layer it freezes**
//! (`score-msa`, `consensus-tree`, `consensus-alignment`, `model-finder`, `init`: identical bytes with
//! and without `--reproducible`).  Inheriting that control here would make it VACUOUS — and the
//! control's own assertion says going vacuous is the real risk, so a vacuous copy would be worse than
//! none.  `the_execmode_control_is_absent_because_this_family_is_execmode_insensitive` pins the
//! measured premise in the honest direction: it FAILS if a `cli` cell ever becomes ExecMode-sensitive,
//! at which point the control becomes available and should be added.
#![cfg(feature = "cli")]

use evolmoves::cli::golden::{self, load_cell, verify_cell, CellSpec, GoldenIndex};
use std::path::{Path, PathBuf};

const BIN: &str = env!("CARGO_BIN_EXE_evolmoves");

fn golden_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("golden")
}

fn load() -> (GoldenIndex, PathBuf) {
    golden::load_index(&golden_root().join("INDEX.json")).expect("the golden INDEX.json must load")
}

fn cli_specs(idx: &GoldenIndex) -> Vec<&CellSpec> {
    idx.cells.iter().filter(|c| c.family == "cli").collect()
}

fn work(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("evm-goldcli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir work");
    d
}

// ───────────────────────────────────────────────────────────── the frozen cells

/// Every `cli`-family cell: re-run, compare all declared layers byte-for-byte, then RE-MEASURE the
/// content requirements.  One test over the set (a desync verdict is a property of the SET, and the
/// whole family verifies in well under a second apart from `model-finder`'s ~0.2 s sweep).
#[test]
fn cli_golden_cells_match_their_frozen_artifacts() {
    let (idx, root) = load();
    let cells = cli_specs(&idx);
    assert!(
        cells.len() >= 5,
        "the cli family must declare at least the first batch's five cells, found {}",
        cells.len()
    );
    let mut bad: Vec<String> = Vec::new();
    for spec in &cells {
        let w = work(&spec.id.replace('/', "-"));
        let (v, report) = verify_cell(Path::new(BIN), &root, spec, &w);
        let _ = std::fs::remove_dir_all(&w);
        // Surfaced rather than discarded, for the reason spelled out in `golden_mcmc.rs`: a `recorded`
        // layer's difference is informational BY DESIGN, so a tier that throws the report away is
        // silent about drift rather than green about correctness.  ⚠ This was wired BEFORE any `cli`
        // cell recorded a layer; `cli/import-sidecars` (W1-4) is now the first that does, so the path
        // is live rather than anticipatory.
        if !report.is_empty() {
            eprintln!("golden {}: {report}", spec.id);
        }
        if !v.is_ok() {
            bad.push(format!("{v}"));
        }
    }
    assert!(
        bad.is_empty(),
        "\n\n{}\n\n⛔ A frozen golden disagreeing with a GREEN live TS gate is INFORMATION, not a merge \
         conflict: investigate, do NOT `golden regen` it away.\n",
        bad.join("\n\n")
    );
}

/// Every `cli` cell must be eligible to be BELIEVED, on the same terms as the `mcmc` family:
/// Audit-minted, naming the live differential jest test that was green, declaring its cross-checks,
/// and recording per-layer provenance that matches which side actually witnessed the layer.
#[test]
fn every_cli_golden_cell_is_certified_and_audit_minted() {
    let (idx, root) = load();
    for spec in cli_specs(&idx) {
        let cell = load_cell(&root, spec).unwrap_or_else(|v| panic!("{v}"));
        assert_eq!(cell.build.exec_mode, "Audit", "{}", spec.id);
        assert_eq!(cell.question.exec_mode, "Audit", "{}", spec.id);
        assert!(!cell.minted.gate_at_mint.trim().is_empty(), "{}", spec.id);
        // The gate must name a real jest file, not a prose claim: a freeze transcribes existing
        // evidence, and a reader has to be able to go and run the thing that was green.
        assert!(
            cell.minted.gate_at_mint.contains(".test.ts"),
            "{}: gate_at_mint must NAME the live differential jest suite, got {:?}",
            spec.id,
            cell.minted.gate_at_mint
        );
        assert!(!cell.minted.cross_checks.is_empty(), "{}", spec.id);
        assert!(
            cell.minted.oracle == "ts-cli" || cell.minted.oracle == "rust-regen",
            "{}: unknown oracle {:?}",
            spec.id,
            cell.minted.oracle
        );
        for a in &cell.artifacts {
            let native_only = golden::NATIVE_ONLY_LAYERS.contains(&a.layer.as_str());
            let want = if native_only {
                "native-self"
            } else if cell.minted.oracle == "ts-cli" {
                "ts-cli"
            } else {
                "rust-regen"
            };
            assert_eq!(
                a.certified_by, want,
                "{}: layer {} provenance must be the side that witnessed it",
                spec.id, a.layer
            );
        }
        assert!(cell.build.rustc_version.contains("LLVM version"), "{}", spec.id);
        assert_eq!(cell.build.float_deps.len(), 4, "{}: {:?}", spec.id, cell.build.float_deps);
    }
}

/// ★ Non-vacuity is MANDATORY and, for this family, must be CONTENT-based.
///
/// A subcommand produces no `--move-stats`, so `require.proposed`/`accepted` cannot apply: without
/// this gate a `cli` cell's `require` would be `{}` and the cell would pass forever.  Also asserted:
/// every content check reads a layer the cell actually freezes (otherwise it can never run), and
/// every check carries a `why` recording the MEASURED value — a requirement whose rationale is not
/// written down is one nobody can tell from decoration.
#[test]
fn cli_cells_declare_a_content_instrument() {
    let (idx, _root) = load();
    for spec in cli_specs(&idx) {
        assert!(
            !spec.require.content.is_empty(),
            "{}: a cli cell must declare require.content — it has no --move-stats, so the move-based \
             requirements are structurally empty and the cell would pass forever",
            spec.id
        );
        for c in &spec.require.content {
            assert!(
                spec.layers.iter().any(|l| l == &c.layer),
                "{}: content check {:?} reads layer {:?}, which the cell does not freeze (declared: {})",
                spec.id,
                c.check,
                c.layer,
                spec.layers.join(", ")
            );
            assert!(
                c.why.trim().len() >= 20,
                "{}: content check {:?} on {:?} has no substantive `why` — record the MEASURED value \
                 and what a failure would mean, got {:?}",
                spec.id,
                c.check,
                c.layer,
                c.why
            );
        }
    }
}

/// ★ Each content predicate must actually BITE.  Re-measured by running every cell's checks against
/// its own FROZEN bytes (which is what a verify compares) and against a DEGENERATE substitute, and
/// asserting the first passes and the second fails.
///
/// This is the perturbation test for the instrument itself: without it a `why` could record a
/// measurement nobody re-derives, and a predicate that cannot fail would read as coverage.
#[test]
fn every_cli_content_check_passes_on_the_frozen_bytes_and_fails_on_a_degenerate_substitute() {
    let (idx, root) = load();
    let mut checked = 0usize;
    for spec in cli_specs(&idx) {
        let cell = load_cell(&root, spec).unwrap_or_else(|v| panic!("{v}"));
        for c in &spec.require.content {
            let a = cell
                .artifacts
                .iter()
                .find(|a| a.layer == c.layer)
                .unwrap_or_else(|| panic!("{}: no frozen artifact for layer {}", spec.id, c.layer));
            let frozen: Vec<u8> = match (&a.file, &a.value) {
                (Some(f), _) => std::fs::read(root.join(f)).expect("read frozen bytes"),
                (None, Some(v)) => v.as_bytes().to_vec(),
                _ => unreachable!(),
            };
            golden::eval_content_check(c, &frozen).unwrap_or_else(|e| {
                panic!("{}: content check {:?} does not hold on its OWN frozen bytes: {e}", spec.id, c.check)
            });
            // The degenerate substitute per predicate: the shape each one exists to EXCLUDE.
            let degenerate: Vec<u8> = match c.check.as_str() {
                // No occurrences of the needle at all.
                "layer-min-occurrences" => b"nothing of interest here\n".to_vec(),
                // The needle the cell requires to be ABSENT, present.
                "layer-absent" => format!("{}\n", c.needle).into_bytes(),
                // One line.
                "layer-min-lines" => b"only one line\n".to_vec(),
                // A column that is CONSTANT.
                "layer-distinct-numeric-column-values-at-least" => {
                    let pad = "x\t".repeat(c.column);
                    format!("{pad}1\n{pad}1\n{pad}1\n").into_bytes()
                }
                // A column every row of which is at the bound rather than below it.
                "layer-numeric-column-rows-below" => {
                    let pad = "x\t".repeat(c.column);
                    format!("{pad}{}\n{pad}{}\n", c.below, c.below).into_bytes()
                }
                other => panic!("{}: no degenerate substitute defined for predicate {other:?}", spec.id),
            };
            assert!(
                golden::eval_content_check(c, &degenerate).is_err(),
                "{}: content check {:?} on layer {:?} PASSES on a degenerate substitute — it cannot \
                 fail, so it is decoration rather than an instrument",
                spec.id,
                c.check,
                c.layer
            );
            checked += 1;
        }
    }
    // MEASURED: the first batch declares 13 content instruments — score-msa 2, consensus-tree 3,
    // consensus-alignment 3, model-finder 3, init 2.
    assert!(
        checked >= 31,
        "expected 31 content instruments — the first batch's 13, `cli/import-sidecars`' 7 and \
         `cli/import-manifest`' 11 — exercised {checked}.  ⚠ This floor was left at 13 when the SIBLING \
         layer floor was re-measured 9 -> 13, so a new cell's instruments went unasserted; an \
         adversarial review caught that asymmetry, which is why it is now re-measured with every cell"
    );
    eprintln!("golden cli: {checked} content instrument(s) proven to bite");
}

/// How many `cli` cells rest on ONE implementation.  Not a threshold — a visible, countable statement,
/// printed so it cannot quietly grow.  (Every cell of the first batch is `single-oracle`: the TS CLI
/// is the only oracle for a subcommand's text output.)
#[test]
fn single_oracle_cli_cells_are_a_declared_countable_list() {
    let (idx, root) = load();
    let mut single: Vec<&str> = Vec::new();
    for spec in cli_specs(&idx) {
        let cell = load_cell(&root, spec).unwrap_or_else(|v| panic!("{v}"));
        let ts_only = cell.minted.cross_checks.iter().any(|c| c == "ts-only");
        assert_eq!(
            ts_only,
            spec.trust == "single-oracle",
            "{}: trust {:?} must agree with the presence of the `ts-only` cross-check",
            spec.id,
            spec.trust
        );
        if ts_only {
            single.push(&spec.id);
        }
    }
    eprintln!(
        "golden: {} of {} cli cells are SINGLE-ORACLE (the TS CLI was the only witness): {}",
        single.len(),
        cli_specs(&idx).len(),
        single.join(", ")
    );
}

// ───────────────────────────────────────────── the H9 scope statement, as a CHECKED premise

/// ★ **THE `cli/import-manifest` CELL'S INSTRUMENTS MUST DISCRIMINATE ITS OWN CONVERSION — and this
/// is the gate for the strongest finding W1-5's adversarial review produced.**
///
/// MEASURED at the time: the cell's first EIGHT content instruments (a line count, three provenance
/// defaults, three out-dir paths, `"timeTree": true`, `"gtr": true`) ALL PASSED on three SIBLING
/// corpus conversions — `b-exponential-growth-coalescent`, `c-bdsky-serial-epi` and
/// `g-dated-tip-coalescent` — which differ from this fixture in the CLOCK and the TREE PRIOR, i.e. in
/// the two things it exists to pin.  `"timeTree": true` holds for 13/13 corpus fixtures and
/// `"gtr": true` for 10/13, so neither carried fixture-specific information.  A `golden regen` after
/// an importer change that re-mapped the UCLN relaxed clock to a strict clock would have been blessed:
/// the byte freeze is re-taken from whatever the generator says, so on a regen the content instruments
/// are the ONLY defence (T-2).
///
/// Three instruments were added — `"strictClock": false` positively, plus `"bdsky": true` and
/// `"growthCoalescentExp": true` required ABSENT (the default constant coalescent sets no flag, so
/// absence is the only way to assert it).  ⛔ This test is what keeps that true: it runs the REAL
/// predicate (`eval_content_check`) over each sibling's REAL conversion and requires every one to be
/// REJECTED.  Measuring it once in a `why` is what let eight instruments look like coverage.
#[test]
fn the_import_manifest_cell_rejects_its_sibling_conversions() {
    let (idx, root) = load();
    let spec = idx
        .cells
        .iter()
        .find(|c| c.id == "cli/import-manifest")
        .expect("the cell must exist; it is the W1-5 artifact");
    let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("../doc/examples/beast");
    // Deliberately NOT a glob: these three are the fixtures MEASURED to defeat the original
    // instrument set, named so a reader can see which question each one asks.
    let siblings = ["b-exponential-growth-coalescent", "c-bdsky-serial-epi", "g-dated-tip-coalescent"];

    // (1) the cell's own conversion must still PASS every instrument — else the test is inverted.
    let run_import = |xml: &Path, w: &Path| -> Vec<u8> {
        let out = w.join("outdir");
        let st = std::process::Command::new(BIN)
            .args(["import", xml.to_str().unwrap(), "-o", out.to_str().unwrap(), "--no-provenance", "-q"])
            .output()
            .expect("spawn import");
        assert!(st.status.success(), "import {}: {}", xml.display(), String::from_utf8_lossy(&st.stderr));
        let raw = std::fs::read(out.join("manifest.json")).expect("read manifest");
        // The cell freezes this layer in TOKEN form, so the instruments are written against tokens.
        let rendered = out.to_string_lossy().to_string();
        String::from_utf8_lossy(&raw).replace(&rendered, "{{outdir}}").into_bytes()
    };

    let own_xml = root.join(&spec.inputs[0].file);
    let w = work("imp-own");
    let own = run_import(&own_xml, &w);
    for c in &spec.require.content {
        golden::eval_content_check(c, &own)
            .unwrap_or_else(|e| panic!("the cell's OWN conversion must satisfy every instrument: {e}"));
    }
    let _ = std::fs::remove_dir_all(&w);

    // (2) ...and every sibling must be REJECTED by at least one.
    let mut rejected = 0usize;
    for name in siblings {
        let xml = corpus.join(format!("{name}.xml"));
        if !xml.is_file() {
            panic!("corpus fixture {} is missing; this test's premise is that it exists", xml.display());
        }
        let w = work(&format!("imp-{name}"));
        let bytes = run_import(&xml, &w);
        let failures: Vec<String> = spec
            .require
            .content
            .iter()
            .filter_map(|c| golden::eval_content_check(c, &bytes).err())
            .collect();
        let _ = std::fs::remove_dir_all(&w);
        assert!(
            !failures.is_empty(),
            "cli/import-manifest's instruments PASS on the sibling conversion {name} — so they do not \
             discriminate this fixture's clock/tree-prior semantics, which is exactly the hole an \
             adversarial review measured in the first eight.  Add a needle that separates them."
        );
        rejected += 1;
        eprintln!("  {name}: rejected by {} instrument(s)", failures.len());
    }
    assert_eq!(rejected, siblings.len());
}

/// ⛔ The ExecMode control is deliberately NOT inherited here, and this test is why that is a scope
/// statement rather than an omission.
///
/// MEASURED (2026-11-20, all five first-batch subcommands): dropping `--reproducible` — which engages
/// the Throughput reassociated/SIMD kernels and moves the `mcmc` family's trajectory digest on 4/4
/// cells — leaves EVERY layer of EVERY `cli` cell byte-identical.  So the control would be vacuous,
/// and `golden_mcmc.rs`'s own assertion is that a vacuous control asserts nothing.
///
/// This test pins that premise in the honest direction: it FAILS the day a `cli` cell becomes
/// ExecMode-SENSITIVE, which is exactly when the control becomes available and should be added
/// (as it already is for the two mcmc-shaped `treeless-bionj` / `rate4site` cells, whose digests DO
/// move).  Discovering the premise has changed is the useful event; silently keeping no control is not.
#[test]
fn the_execmode_control_is_absent_because_this_family_is_execmode_insensitive() {
    let (idx, root) = load();
    let mut sensitive: Vec<String> = Vec::new();
    let mut compared = 0usize;
    // Counted, not silently dropped: a tier that skips layers must say how many (T-17).
    let mut recorded_skipped = 0usize;
    for spec in cli_specs(&idx) {
        let cell = load_cell(&root, spec).unwrap_or_else(|v| panic!("{v}"));
        let w = work(&format!("fast-{}", spec.id.replace('/', "-")));
        // Deliberately NOT `golden::run_cell`, which always prepends `--reproducible` — but THROUGH the
        // same renderer, so the `(rendered, token)` map is the production one.
        //
        // ⚠ The map is load-bearing here, not incidental: the FROZEN bytes of a layer declaring
        // `normalize: ["paths"]` are in TOKEN form, so comparing them against this run's RAW bytes would
        // report every such cell as ExecMode-SENSITIVE — a false positive produced by normalisation
        // rather than by the execution mode, in the one test whose job is to say whether the premise
        // still holds.  MEASURED when `cli/import-sidecars` landed.
        let (argv, paths) =
            golden::render_argv_with_paths(spec, &root, &w).expect("render the cell's argv");
        let st = std::process::Command::new(BIN).args(&argv).output().expect("spawn");
        // ⛔ The cell's OWN declared exit code, not `success()`.  A `cli` REFUSAL cell is already
        // expressible (W1-1 shipped the shape and §4.2 schedules this family's refusal halves), and
        // `assert!(status.success())` would have failed the first one with the WRONG diagnosis — "the
        // Throughput-tier run failed" — rather than comparing its layers, which is this test's job.
        // Checking the declaration instead ALSO turns a refusal whose exit code moves under Throughput
        // into the signal this test exists to report.  An adversarial review caught it before such a
        // cell landed.
        let want_exit = spec.expect_exit.unwrap_or(0);
        assert_eq!(
            st.status.code(),
            Some(want_exit),
            "{}: the Throughput-tier run exited {:?}, but the cell declares exit {want_exit}: {}",
            spec.id,
            st.status.code(),
            String::from_utf8_lossy(&st.stderr)
        );
        for a in &cell.artifacts {
            let frozen: Vec<u8> = match (&a.file, &a.value) {
                (Some(f), _) => std::fs::read(root.join(f)).expect("read frozen bytes"),
                (None, Some(v)) => v.as_bytes().to_vec(),
                _ => unreachable!(),
            };
            // ⛔ A `recorded` layer is NOT byte-compared anywhere else, and it must not be compared
            // here either: its whole reason for existing is that its bytes legitimately move (a WARN
            // prose edit across ~330 die()/warn sites).  Comparing it would report a copy-edit as
            // "ExecMode-SENSITIVE" — a false positive in the one test whose job is to say whether this
            // family's premise still holds, and with the WRONG word attached, which is how a tier
            // teaches people to ignore it.  MEASURED when `cli/import-sidecars` froze the first
            // recorded `cli` layer; an adversarial review caught it.
            if spec.is_recorded(&a.layer) {
                recorded_skipped += 1;
                continue;
            }
            let raw = fast_layer_bytes(&a.layer, spec, &w, &st);
            let fast = if spec.normalizes_paths(&a.layer) { paths.apply(&raw) } else { raw };
            compared += 1;
            if fast != frozen {
                sensitive.push(format!("{} layer {}", spec.id, a.layer));
            }
        }
        let _ = std::fs::remove_dir_all(&w);
    }
    // MEASURED: score-msa 1, consensus-tree 3, consensus-alignment 2, model-finder 2, init 1 = the
    // first batch's 9, plus `cli/import-sidecars`' 4 (two sidecars, stdout, stderr) and
    // `cli/import-manifest`' 1 = 14 FROZEN — of which stderr is `recorded` and therefore skipped, so
    // 13 are COMPARED.  A lower count means a cell
    // lost a layer; a rising `recorded_skipped` means more of this family is stored-but-unasserted,
    // which is a fact worth seeing rather than a silent narrowing.
    assert!(
        compared >= 13,
        "expected 13 COMPARED cli layers (14 frozen minus the 1 `recorded`), compared {compared} and \
         skipped {recorded_skipped}"
    );
    assert!(
        sensitive.is_empty(),
        "A cli cell is now ExecMode-SENSITIVE: {}.\n★ That CHANGES this family's measured premise.  \
         The ExecMode control (drop --reproducible, assert the bytes move) was omitted from \
         golden_cli.rs ONLY because it was measured vacuous on every cell; it is now available and \
         should be added, with the sensitive cells named.  Read the module docs before adjusting \
         anything.",
        sensitive.join(", ")
    );
    eprintln!(
        "golden cli ExecMode premise: {compared} layer(s) across {} cell(s) are byte-identical with \
         and without --reproducible — the control would be vacuous, as recorded.  {recorded_skipped} \
         `recorded` layer(s) were not compared (their bytes are meant to move; their content predicates \
         are what assert them)",
        cli_specs(&idx).len()
    );
}

/// The Throughput-run bytes of one layer.  Mirrors `cli::golden::collect_layer`, which is private;
/// kept deliberately small, and the two cannot silently diverge because the test above asserts
/// equality against the frozen bytes that `collect_layer` produced.
fn fast_layer_bytes(layer: &str, spec: &CellSpec, w: &Path, out: &std::process::Output) -> Vec<u8> {
    let rd = |p: PathBuf| std::fs::read(p).unwrap_or_default();
    let sink = |tok: &str| golden::render_sink_token(tok, w).expect("sink token");
    if layer == "stdout.txt" {
        return out.stdout.clone();
    }
    if layer == "stderr.txt" {
        return out.stderr.clone();
    }
    if layer == "exit-code" {
        return match out.status.code() {
            Some(c) => c.to_string().into_bytes(),
            None => b"signal".to_vec(),
        };
    }
    // W1-4: one named file inside the `{{outdir}}` DIRECTORY.
    //
    // ⚠ Two different kinds of divergence, and only ONE of them is loud — stated because an earlier
    // version of this comment claimed both were.  An UNKNOWN layer tag panics by name (the fall-through
    // at the end), which is how the `outdir:` form was caught the moment the first cell used it.  But a
    // known tag whose FILE is missing reads as empty bytes via `unwrap_or_default()` below, which would
    // show up as an ExecMode-SENSITIVE layer rather than as a missing file — misleading, though not
    // silent.  Left as-is because `verify_cell` would already have failed that cell on its own layer
    // comparison before this test's premise could matter.
    if let Some(name) = layer.strip_prefix("outdir:") {
        return rd(sink("{{outdir}}").join(name));
    }
    if let Some(suffix) = layer.strip_prefix("outprefix:") {
        let mut s = sink("{{outprefix}}").into_os_string();
        s.push(suffix);
        return rd(PathBuf::from(s));
    }
    if let Some(tag) = layer.strip_prefix("file:") {
        return rd(sink(&format!("{{{{file:{tag}}}}}")));
    }
    match layer {
        "out.sto" => rd(sink("{{out}}")),
        "trace.tsv" => rd(sink("{{trace}}")),
        "move-stats.tsv" => rd(sink("{{stats}}")),
        "trajectory-digest" => {
            String::from_utf8_lossy(&rd(sink("{{hash}}"))).trim().as_bytes().to_vec()
        }
        other => panic!("{}: unknown layer {other:?}", spec.id),
    }
}

// ───────────────────────────────────────────── the family census: a new family must get a gate

/// ★ Every `family` declared in the index must have a cargo gate file, and the mapping is asserted
/// against the files on disk.
///
/// Without this, adding a SIXTH family (or renaming one) would produce cells that no cargo test
/// iterates — the same silent-shrinkage failure as a deleted cell, arriving from the other direction.
/// It is also the drift guard that would have caught the `cli` family itself: before this batch,
/// `golden_mcmc.rs` and `golden_kernel.rs` between them covered only `mcmc` and `kernel`.
#[test]
fn every_golden_family_has_a_cargo_gate_file() {
    let (idx, _root) = load();
    // family → the test file that iterates it.  A hand-written mapping is acceptable ONLY because the
    // assertion below is an EXHAUSTIVE set equality against the index, so an unlisted family fails.
    let gates: &[(&str, &str)] = &[
        ("mcmc", "golden_mcmc.rs"),
        ("kernel", "golden_kernel.rs"),
        ("cli", "golden_cli.rs"),
    ];
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let mut families: Vec<&str> = idx.cells.iter().map(|c| c.family.as_str()).collect();
    families.sort_unstable();
    families.dedup();
    for f in &families {
        let file = gates
            .iter()
            .find(|(fam, _)| fam == f)
            .map(|(_, file)| *file)
            .unwrap_or_else(|| {
                panic!(
                    "INDEX.json declares family {f:?}, which no cargo gate file claims.  A family with \
                     no gate is asserted by nothing — add it to this mapping together with the \
                     `rust/tests/golden_<family>.rs` that iterates it."
                )
            });
        assert!(
            dir.join(file).is_file(),
            "family {f:?} names gate file {file}, which does not exist in {}",
            dir.display()
        );
    }
    // And the other direction: a mapping entry whose family has no cells is stale.
    for (fam, file) in gates {
        assert!(
            families.contains(fam),
            "the gate mapping claims family {fam:?} (in {file}) but INDEX.json declares no such cell — \
             a STALE entry reads as coverage that does not exist"
        );
    }
    eprintln!("golden families: {} — each with a cargo gate", families.join(", "));
}
