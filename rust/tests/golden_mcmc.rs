//! GOLDEN FIXTURES, `mcmc` family — the assertion that executes where TypeScript cannot exist.
//!
//! **Principle: the assertion must run where TS cannot.**  That rules out jest, which is the host for
//! every differential gate in this repo.  So each frozen cell is verified by a `#[test]` here, run by
//! `cargo test --release --features cli`, spawning `env!("CARGO_BIN_EXE_evolmoves")` — which works
//! despite the binary's `required-features = ["cli"]` because this file is `cfg`'d on that feature and
//! the same cargo invocation builds the bin.
//!
//! ## Additive, not a replacement
//! Frozen fixtures are ADDITIVE until TS is actually retired: both a golden and its live differential
//! twin must pass.  **If a frozen value disagrees with a green TS gate, that is INFORMATION — report
//! it, do not regenerate it away.**  The goldens here were minted by `scripts/golden/mint.ts`, which
//! refuses to write a cell whose native bytes are not byte-identical to the TypeScript CLI's.
//!
//! ## The four verdicts
//! `cli::golden::Verdict` separates "the question changed" (FIXTURE STALE) from "the answer changed"
//! (ENGINE CHANGED) from a deleted/undeclared cell (INDEX DESYNC) from an uncertified or non-Audit
//! fixture (GOLDEN UNTRUSTED).  A regen cannot be dressed up as a stale fixture and a stale fixture
//! cannot masquerade as green.
//!
//! ## The four controls
//! The tests below do not only assert green; they assert that the harness FAILS for the right reason:
//!   * `golden_fails_as_engine_changed_when_the_execution_mode_changes` — drop `--reproducible` so the
//!     Throughput (reassociated/SIMD) kernels engage.  A real, zero-edit behaviour change.
//!     ⚠ MEASURED: this bites at the TRAJECTORY-DIGEST layer on 4/4 cells and at `out.sto` on **0/4** —
//!     so the control is non-vacuous, and the artifact every existing `native-cli-*` gate compares
//!     would have been blind to it.  (The vacuity risk was real: on some configurations `--fast` and
//!     `--reproducible` produce identical trajectories.)
//!   * `golden_fails_as_fixture_stale_when_the_seed_changes` — supply `--seed 7`; must report STALE,
//!     name `seed`, and not be an ENGINE CHANGED.
//!   * `golden_fails_as_index_desync_when_a_cell_is_deleted` — remove a cell file; must FAIL, not pass
//!     with fewer cells.
//!   * `golden_fails_as_untrusted_when_the_certification_is_missing` — blank `gate_at_mint` / empty
//!     `cross_checks` / a non-Audit `exec_mode`; each refused at load.
//! Plus `the_harness_spawns_only_the_native_binary`, a structural assertion that nothing in
//! `rust/tests/golden_*.rs` spawns `node`/`npx`/`tsx`.
#![cfg(feature = "cli")]

use evolmoves::cli::golden::{
    self, check_index_sync, load_cell, verify_cell, CellSpec, GoldenCell, GoldenIndex, Verdict,
};
use std::path::{Path, PathBuf};

const BIN: &str = env!("CARGO_BIN_EXE_evolmoves");

fn golden_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("golden")
}

fn index_path() -> PathBuf {
    golden_root().join("INDEX.json")
}

fn load() -> (GoldenIndex, PathBuf) {
    golden::load_index(&index_path()).expect("the golden INDEX.json must load")
}

/// A fresh scratch dir; no `tempfile` dependency.
fn work(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("evm-goldtest-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir work");
    d
}

/// Copy the whole golden tree to a scratch root, so a control can perturb the index or delete a cell
/// without touching the committed fixtures.
fn clone_tree(tag: &str) -> PathBuf {
    let dst = work(&format!("tree-{tag}"));
    copy_dir(&golden_root(), &dst);
    dst
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).expect("mkdir");
    for e in std::fs::read_dir(from).expect("read_dir").filter_map(Result::ok) {
        let p = e.path();
        let t = to.join(e.file_name());
        if p.is_dir() {
            copy_dir(&p, &t);
        } else {
            std::fs::copy(&p, &t).expect("copy");
        }
    }
}

// ───────────────────────────────────────────────────────────── the frozen cells

/// Every `mcmc`-family cell: re-run and compare all declared layers, then re-measure non-vacuity.
///
/// One test over all cells rather than one per cell, because a desync verdict is a property of the SET
/// and because the whole tranche runs in well under a second (measured: 0.05–0.18 s per cell).
#[test]
fn mcmc_golden_cells_match_their_frozen_artifacts() {
    let (idx, root) = load();
    let mcmc: Vec<&CellSpec> = idx.cells.iter().filter(|c| c.family == "mcmc").collect();
    assert!(
        mcmc.len() >= 4,
        "the mcmc family must declare at least the first tranche's four cells, found {}",
        mcmc.len()
    );
    let mut bad: Vec<String> = Vec::new();
    for spec in &mcmc {
        let w = work(&spec.id.replace('/', "-"));
        let v = verify_cell(Path::new(BIN), &root, spec, &w);
        let _ = std::fs::remove_dir_all(&w);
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

/// ★ The layer check order is per-cell DATA (`CellSpec::layers`), but the `mcmc` family's order was
/// MEASURED — against a real execution-mode change, on these cells — and `cli::golden::MCMC_LAYER_ORDER`
/// records that measurement.  This pins the two together: every `mcmc` cell must declare exactly that
/// order, so the rationale in `cli::golden`'s module docs cannot drift away from the cells it was
/// measured on, and a future cell cannot silently freeze a narrower or re-ordered set.
#[test]
fn every_mcmc_cell_declares_the_measured_layer_order() {
    let (idx, _root) = load();
    let want: Vec<String> = golden::MCMC_LAYER_ORDER.iter().map(|s| s.to_string()).collect();
    let mut n = 0;
    for spec in idx.cells.iter().filter(|c| c.family == "mcmc") {
        assert_eq!(
            spec.layers, want,
            "{}: the mcmc family's layer order is the MEASURED one (out.sto is blind to an ExecMode \
             change on 4/4 cells, the trajectory digest catches all 4) — declaring a different order or \
             a narrower set would make `cli::golden::MCMC_LAYER_ORDER`'s recorded rationale false",
            spec.id
        );
        n += 1;
    }
    assert!(n >= 4, "expected the first tranche's four mcmc cells, found {n}");
}

/// INDEX ↔ filesystem set equality, standalone, so a desync is reported even if every surviving cell
/// verifies.  (Mirrors the two dump drift-guards: the only defence against silent shrinkage is an
/// asserted set equality.)
#[test]
fn golden_index_is_in_sync_with_the_cell_files_on_disk() {
    let (idx, root) = load();
    let v = check_index_sync(&root, &idx);
    assert!(v.is_ok(), "{v}");
}

/// Every cell must be eligible to be BELIEVED: Audit-minted, naming the live gate that was green, and
/// declaring its cross-checks (with the weakest tagged `single-oracle`).
#[test]
fn every_golden_cell_is_certified_and_audit_minted() {
    let (idx, root) = load();
    // ⚠ `mcmc` only: a `kernel` cell freezes a high-precision ORACLE plus its derivation, not artifact
    // bytes, and its provenance rule is deliberately DIFFERENT (`gate_at_mint` cannot apply to a cell
    // that CREATES evidence no gate had).  Its own gates live in `golden_kernel.rs`.
    for spec in idx.cells.iter().filter(|c| c.family == "mcmc") {
        let cell = load_cell(&root, spec).unwrap_or_else(|v| panic!("{v}"));
        assert_eq!(cell.build.exec_mode, "Audit", "{}", spec.id);
        assert_eq!(cell.question.exec_mode, "Audit", "{}", spec.id);
        assert!(!cell.minted.gate_at_mint.trim().is_empty(), "{}", spec.id);
        assert!(!cell.minted.cross_checks.is_empty(), "{}", spec.id);
        assert!(
            cell.minted.oracle == "ts-cli" || cell.minted.oracle == "rust-regen",
            "{}: unknown oracle {:?}",
            spec.id,
            cell.minted.oracle
        );
        // The trajectory digest is a NATIVE-ONLY artifact; the mint must not claim TS certified it.
        for a in &cell.artifacts {
            match a.layer.as_str() {
                "trajectory-digest" | "move-stats.tsv" => assert_eq!(
                    a.certified_by, "native-self",
                    "{}: layer {} has no TS counterpart, so it cannot be TS-certified",
                    spec.id, a.layer
                ),
                "out.sto" | "trace.tsv" if cell.minted.oracle == "ts-cli" => assert_eq!(
                    a.certified_by, "ts-cli",
                    "{}: layer {} was minted against TS",
                    spec.id, a.layer
                ),
                _ => {}
            }
        }
        // Provenance must actually be populated — an `unknown` block makes the freeze uninterpretable.
        assert!(cell.build.rustc_version.contains("LLVM version"), "{}", spec.id);
        assert_eq!(cell.build.float_deps.len(), 4, "{}: {:?}", spec.id, cell.build.float_deps);
    }
}

/// How many cells rest on ONE implementation.  Not a threshold — a visible, countable statement of how
/// much of the freeze is single-oracle, printed so it cannot quietly grow unnoticed.
#[test]
fn single_oracle_cells_are_a_declared_countable_list() {
    let (idx, root) = load();
    let mut single: Vec<&str> = Vec::new();
    // The THREE-level census (including `high-precision`) plus the kernel-coverage matrix lives in
    // `golden_kernel.rs::golden_trust_census_counts_all_three_levels_and_prints_kernel_coverage`; this
    // one stays the mcmc family's own countable list.
    for spec in idx.cells.iter().filter(|c| c.family == "mcmc") {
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
        "golden: {} of {} mcmc cells are SINGLE-ORACLE (TS was the only witness): {}",
        single.len(),
        idx.cells.iter().filter(|c| c.family == "mcmc").count(),
        single.join(", ")
    );
}

// ───────────────────────────────────────────────────────────── control 1: ENGINE CHANGED

/// ★ The control that makes the whole tier meaningful: the harness must FAIL, as ENGINE CHANGED, when
/// the engine's behaviour changes — with no source edit.
///
/// Dropping `--reproducible` engages ExecMode::Throughput (the reassociated / `f64x4` SIMD hot
/// kernels), which is a real behaviour change by construction.  MEASURED on these four cells:
/// the trajectory digest differs on **4/4**, the trace on 2/4, and `out.sto` on **0/4** — the
/// reassociation shifts `log_hr` by ~1 ULP without flipping an accept over 20-100 iterations.
///
/// So this test ALSO records the finding that justifies the three-layer freeze: a golden that froze
/// only `out.sto` (the artifact every existing `native-cli-*` gate compares) would have passed an
/// execution-mode change silently on every cell of this tranche.
#[test]
fn golden_fails_as_engine_changed_when_the_execution_mode_changes() {
    let (idx, root) = load();
    let mut digest_bit = 0usize;
    let mut sto_bit = 0usize;
    for spec in idx.cells.iter().filter(|c| c.family == "mcmc") {
        let cell = load_cell(&root, spec).unwrap_or_else(|v| panic!("{v}"));
        let w = work(&format!("fast-{}", spec.id.replace('/', "-")));
        let fast = run_without_reproducible(&root, spec, &w);
        let _ = std::fs::remove_dir_all(&w);

        let frozen = |layer: &str| -> String {
            let a = cell.artifacts.iter().find(|a| a.layer == layer).expect("layer");
            match (&a.file, &a.value) {
                (Some(f), _) => String::from_utf8_lossy(&std::fs::read(root.join(f)).expect("read")).to_string(),
                (None, Some(v)) => v.clone(),
                _ => unreachable!(),
            }
        };
        if fast.0.trim() != frozen("trajectory-digest").trim() {
            digest_bit += 1;
        }
        if fast.1 != frozen("out.sto") {
            sto_bit += 1;
        }
    }
    let n = idx.cells.iter().filter(|c| c.family == "mcmc").count();
    // The control MUST bite, or it proves nothing.
    assert_eq!(
        digest_bit, n,
        "the ExecMode control is VACUOUS on {} of {n} cells at the trajectory-digest layer — a frozen \
         tier whose failure control does not fire is asserting nothing.  Substitute a perturbation that \
         does bite and record which cells needed it.",
        n - digest_bit
    );
    // ...and the measured blindness of the `out.sto` layer is itself pinned, because it is the reason
    // the trajectory digest is load-bearing rather than a cheap extra.
    assert_eq!(
        sto_bit, 0,
        "`out.sto` now DISCRIMINATES the execution mode on {sto_bit} cell(s).  That is a change in the \
         measured premise of this freeze (it was blind on 0/{n}); re-read the layer-ordering rationale \
         in cli::golden before adjusting anything."
    );
    eprintln!(
        "golden ExecMode control: trajectory-digest discriminates {digest_bit}/{n}, out.sto {sto_bit}/{n}"
    );
}

/// Run a cell WITHOUT `--reproducible` (so Throughput engages) and return `(digest, out.sto)`.
/// Deliberately bypasses `golden::run_cell`, which always prepends `--reproducible`.
fn run_without_reproducible(root: &Path, spec: &CellSpec, w: &Path) -> (String, String) {
    let out_p = w.join("out.sto");
    let argv: Vec<String> = spec
        .argv
        .iter()
        .map(|t| match t.as_str() {
            "{{out}}" => out_p.to_string_lossy().to_string(),
            "{{trace}}" => w.join("trace.tsv").to_string_lossy().to_string(),
            "{{hash}}" => w.join("h").to_string_lossy().to_string(),
            "{{stats}}" => w.join("s").to_string_lossy().to_string(),
            t if t.starts_with("{{in:") => {
                let name = &t[5..t.len() - 2];
                let ir = spec.inputs.iter().find(|i| i.token == name).expect("input token");
                root.join(&ir.file).to_string_lossy().to_string()
            }
            t => t.to_string(),
        })
        .collect();
    let st = std::process::Command::new(BIN).args(&argv).output().expect("spawn");
    assert!(st.status.success(), "fast run failed: {}", String::from_utf8_lossy(&st.stderr));
    (
        std::fs::read_to_string(w.join("h")).unwrap_or_default(),
        std::fs::read_to_string(&out_p).unwrap_or_default(),
    )
}

/// The companion to the ExecMode control: that one proves the BYTES move, this one proves the harness
/// renders the right VERDICT, at the right LAYER, with a usable diagnosis.
///
/// `verify_cell` always spawns `--reproducible`, so a drifted engine cannot be simulated by changing
/// the mode; instead the FROZEN side is moved (bytes AND the cell's recorded sha256 together, so the
/// tamper guard does not fire first) and the current engine becomes the one that "disagrees".  Two
/// cases, one per layer that matters:
///   * the trajectory digest — the layer that catches a change flipping no accept;
///   * the trace's `log_likelihood`, perturbed by exactly ONE ULP, which must be REPORTED as 1 ULP.
///     In this project a ~1e-14 residual is a canary for an unported fast path, so "1 ULP" vs "10^6
///     ULP" is the difference between chasing it and shrugging — the report has to say which.
#[test]
fn golden_reports_engine_changed_at_the_right_layer_with_a_ulp_distance() {
    // ── (a) the trajectory-digest layer.
    {
        let root = clone_tree("changed-digest");
        let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
        let spec = idx.cells.iter().find(|c| c.id == "mcmc/base-dna").expect("cell").clone();
        let mut cell = load_cell(&root, &spec).expect("load");
        let a = cell.artifacts.iter_mut().find(|a| a.layer == "trajectory-digest").expect("layer");
        // Flip the last hex nibble to something that is CERTAIN to differ.  ⚠ This used to force it
        // to `'0'`, which is a no-op for the 1-in-16 digests that already end in `'0'` — and the
        // 2026-11-19 re-baseline (task #190 stage 1) landed on exactly such a digest
        // (`…9f1ff0`), so the perturbation became vacuous and the `assert_ne!` below fired.  The
        // assert did its job; the generator was the bug.  Flipping is unconditional.
        let old = a.value.clone().unwrap();
        let last = old.chars().last().expect("non-empty digest");
        let flipped = if last == '0' { '1' } else { '0' };
        let moved = format!("{}{}", &old[..old.len() - 1], flipped);
        assert_ne!(moved, old);
        a.value = Some(moved);
        a.sha256 = evolmoves::numerics::sha256::sha256_hex(a.value.as_ref().unwrap().as_bytes());
        std::fs::write(root.join(&spec.file), serde_json::to_string_pretty(&cell).unwrap()).expect("write");

        let w = work("changed-digest");
        match verify_cell(Path::new(BIN), &root, &spec, &w) {
            Verdict::EngineChanged { layer, detail, .. } => {
                assert_eq!(layer, "trajectory-digest");
                assert!(detail.contains("golden digest"), "{detail}");
                // The provenance block is UNCHANGED here, and the report must say so rather than
                // offering the toolchain as an excuse.
                assert!(detail.contains("toolchain provenance: IDENTICAL"), "{detail}");
            }
            other => panic!("expected ENGINE CHANGED, got {}:\n{other}", other.class()),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    // ── (b) the trace layer, with a ONE-ULP log_likelihood perturbation.
    {
        let root = clone_tree("changed-ulp");
        let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
        let spec = idx.cells.iter().find(|c| c.id == "mcmc/base-dna").expect("cell").clone();
        let mut cell = load_cell(&root, &spec).expect("load");
        let tf = cell
            .artifacts
            .iter()
            .find(|a| a.layer == "trace.tsv")
            .and_then(|a| a.file.clone())
            .expect("trace file");
        let txt = std::fs::read_to_string(root.join(&tf)).expect("read trace");
        let mut lines: Vec<String> = txt.lines().map(str::to_string).collect();
        // Nudge row 1's logL by exactly one ULP, re-emitting it the way the writer does (`{}`).
        let mut cols: Vec<String> = lines[1].split('\t').map(str::to_string).collect();
        let v: f64 = cols[1].parse().expect("logL");
        let bumped = f64::from_bits(v.to_bits() + 1);
        cols[1] = format!("{bumped}");
        lines[1] = cols.join("\t");
        let new_txt = format!("{}\n", lines.join("\n"));
        std::fs::write(root.join(&tf), &new_txt).expect("write trace");
        {
            let a = cell.artifacts.iter_mut().find(|a| a.layer == "trace.tsv").expect("layer");
            a.sha256 = evolmoves::numerics::sha256::sha256_hex(new_txt.as_bytes());
            a.bytes = new_txt.len();
        }
        cell.scalars.log_likelihood_hex[0] = format!("{:016x}", bumped.to_bits());
        std::fs::write(root.join(&spec.file), serde_json::to_string_pretty(&cell).unwrap()).expect("write");

        let w = work("changed-ulp");
        match verify_cell(Path::new(BIN), &root, &spec, &w) {
            Verdict::EngineChanged { layer, detail, .. } => {
                assert_eq!(layer, "trace.tsv", "the digest layer must still match, so the TRACE is what breaks");
                assert!(detail.contains("first differing line 2"), "{detail}");
                assert!(
                    detail.contains("ULP distance 1)"),
                    "a one-ULP difference must be REPORTED as one ULP, not as two decimal strings:\n{detail}"
                );
            }
            other => panic!("expected ENGINE CHANGED, got {}:\n{other}", other.class()),
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}

// ───────────────────────────────────────────────────────────── control 2: FIXTURE STALE

/// A changed QUESTION must report FIXTURE STALE, name the field, and never be an ENGINE CHANGED.
#[test]
fn golden_fails_as_fixture_stale_when_the_seed_changes() {
    let root = clone_tree("seed");
    let (mut idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
    let spec = idx
        .cells
        .iter_mut()
        .find(|c| c.id == "mcmc/base-dna")
        .expect("mcmc/base-dna");
    let at = spec.argv.iter().position(|a| a == "--seed").expect("--seed in argv") + 1;
    assert_eq!(spec.argv[at], "42");
    spec.argv[at] = "7".into();
    let spec = spec.clone();

    let w = work("stale-seed");
    let v = verify_cell(Path::new(BIN), &root, &spec, &w);
    match &v {
        Verdict::FixtureStale { id, fields } => {
            assert_eq!(id, "mcmc/base-dna");
            assert!(
                fields.iter().any(|f| f.starts_with("seed: golden asks \"42\", harness supplies \"7\"")),
                "the stale report must NAME the field that moved, not dump two command lines: {fields:?}"
            );
        }
        other => panic!(
            "a changed seed must be FIXTURE STALE, never a regression — got {}:\n{other}",
            other.class()
        ),
    }
    // And it must be reported BEFORE the binary runs, so it cannot be mistaken for a regression even
    // when the engine would also have produced different bytes.
    assert!(!matches!(v, Verdict::EngineChanged { .. }));
    let _ = std::fs::remove_dir_all(&root);
}

/// A changed INPUT FILE is the other half of "the question changed" — it must also be STALE, naming the
/// input, rather than reading as an engine regression.
#[test]
fn golden_fails_as_fixture_stale_when_an_input_file_changes() {
    let root = clone_tree("input");
    let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
    let spec = idx.cells.iter().find(|c| c.id == "mcmc/base-dna").expect("cell").clone();
    let f = root.join(&spec.inputs[0].file);
    let mut bytes = std::fs::read(&f).expect("read input");
    // Flip one residue: a different alignment is a different question, not a different answer.
    let at = bytes.iter().position(|&b| b == b'T').expect("a T in the fixture");
    bytes[at] = b'A';
    std::fs::write(&f, &bytes).expect("write input");

    let w = work("stale-input");
    match verify_cell(Path::new(BIN), &root, &spec, &w) {
        Verdict::FixtureStale { fields, .. } => assert!(
            fields.iter().any(|x| x.contains("the INPUT FILE changed")),
            "{fields:?}"
        ),
        other => panic!("an edited input must be FIXTURE STALE, got {}:\n{other}", other.class()),
    }
    let _ = std::fs::remove_dir_all(&root);
}

// ───────────────────────────────────────────────────────────── control 3: INDEX DESYNC

/// Deleting a frozen cell must FAIL, not silently pass with fewer cells.  Both directions: a declared
/// cell with no file, and a file no index entry declares.
#[test]
fn golden_fails_as_index_desync_when_a_cell_is_deleted() {
    let root = clone_tree("desync");
    let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
    let victim = idx.cells.iter().find(|c| c.id == "mcmc/gtr").expect("cell").clone();
    std::fs::remove_file(root.join(&victim.file)).expect("delete the cell file");
    match check_index_sync(&root, &idx) {
        Verdict::IndexDesync { detail } => assert!(detail.contains("declared but MISSING on disk"), "{detail}"),
        other => panic!("a deleted cell must be INDEX DESYNC, got {}", other.class()),
    }

    // The other direction: an UNDECLARED golden on disk is asserted by nothing, so it must fail too.
    let root2 = clone_tree("desync2");
    let (idx2, _) = golden::load_index(&root2.join("INDEX.json")).expect("load");
    std::fs::create_dir_all(root2.join("cells/mcmc")).expect("mkdir");
    std::fs::write(root2.join("cells/mcmc/undeclared.json"), "{}").expect("write");
    match check_index_sync(&root2, &idx2) {
        Verdict::IndexDesync { detail } => {
            assert!(detail.contains("present on disk but NOT declared"), "{detail}")
        }
        other => panic!("an undeclared golden must be INDEX DESYNC, got {}", other.class()),
    }

    // And the third shape: a cell deleted TOGETHER WITH its index entry, leaving its frozen bytes
    // behind.  Without an orphan check that passes, which is the same silent shrinkage from the other
    // side.
    let root3 = clone_tree("desync3");
    let (mut idx3, _) = golden::load_index(&root3.join("INDEX.json")).expect("load");
    let gone = idx3.cells.iter().position(|c| c.id == "mcmc/gamma4").expect("cell");
    let gone = idx3.cells.remove(gone);
    std::fs::remove_file(root3.join(&gone.file)).expect("delete the cell json");
    match check_index_sync(&root3, &idx3) {
        Verdict::IndexDesync { detail } => assert!(
            detail.contains("ORPHANED frozen artifact"),
            "the leftover .out.sto / .trace.tsv must be reported as orphaned:\n{detail}"
        ),
        other => panic!("orphaned frozen bytes must be INDEX DESYNC, got {}", other.class()),
    }
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&root2);
    let _ = std::fs::remove_dir_all(&root3);
}

// ───────────────────────────────────────────────────────────── control 4: GOLDEN UNTRUSTED

/// You cannot freeze a value nobody validated, and you cannot freeze a Throughput float.  Each of the
/// four load-time refusals must fire.
#[test]
fn golden_fails_as_untrusted_when_the_certification_is_missing() {
    let cases: Vec<(&str, fn(&mut GoldenCell), &str)> = vec![
        ("blank gate_at_mint", |c| c.minted.gate_at_mint = "  ".into(), "gate_at_mint is empty"),
        ("empty cross_checks", |c| c.minted.cross_checks.clear(), "cross_checks is empty"),
        ("non-Audit build", |c| c.build.exec_mode = "Throughput".into(), "not \"Audit\""),
        ("non-Audit question", |c| c.question.exec_mode = "GpuF32".into(), "not \"Audit\""),
        ("no artifacts", |c| c.artifacts.clear(), "there is nothing frozen"),
        // A NARROWED freeze: the index declares four layers, the cell carries three.  Without this
        // gate `verify_cell` would skip the missing one and still report OK.
        (
            "a declared layer is not frozen",
            |c| c.artifacts.retain(|a| a.layer != "trajectory-digest"),
            "the index declares layer \"trajectory-digest\" but the cell freezes no artifact for it",
        ),
    ];
    for (name, mutate, needle) in cases {
        let root = clone_tree(&format!("untrusted-{}", name.replace(' ', "-")));
        let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
        let spec = idx.cells.iter().find(|c| c.id == "mcmc/base-dna").expect("cell").clone();
        let mut cell = load_cell(&root, &spec).expect("the committed cell must load");
        mutate(&mut cell);
        std::fs::write(root.join(&spec.file), serde_json::to_string_pretty(&cell).unwrap()).expect("write");
        match load_cell(&root, &spec) {
            Err(Verdict::GoldenUntrusted { reason, .. }) => assert!(
                reason.contains(needle),
                "[{name}] expected a refusal mentioning {needle:?}, got: {reason}"
            ),
            Err(other) => panic!("[{name}] expected GOLDEN UNTRUSTED, got {}", other.class()),
            Ok(_) => panic!("[{name}] an uncertified / non-Audit cell was ACCEPTED — the trust gate is not firing"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}

/// ★ `golden regen` / `golden mint` on a `kernel` cell must refuse BY NAME, with the TRUE reason.
///
/// The capability was always closed in substance — `write_kernel_cell` takes no `WriteMode`, so no
/// regen path exists in the library at all — but the driver routed `--cell kernel/...` into THIS
/// family's loader, so the user saw *"the cell file does not parse: missing field `argv`"*.  Exit 1, so
/// nothing was blessed; but the message asserted a FALSE fact (the cell parses perfectly — it was
/// handed to the wrong parser) and omitted the one thing a reader needs: that there is no legitimate
/// re-baseline of a mathematical truth, which is precisely WHY the path is absent.  This repo's
/// Pattern 8, inside the mechanism built to stop a wrong answer being blessed.
///
/// Pinned on the MESSAGE, not merely on the exit code: an exit code cannot say which guard fired, and
/// this project has been bitten by exactly that circularity (a refusal pinned on `status != 0`
/// survived a release while asserting something false).  Three things are asserted per verb — the true
/// reason is stated, the old FALSE claim is gone, and the cell on disk is byte-unchanged.
#[test]
fn golden_regen_and_mint_refuse_a_kernel_cell_by_name() {
    let (idx, root) = load();
    let spec = idx.cells.iter().find(|c| c.family == "kernel").expect("a kernel cell must exist").clone();
    let before = std::fs::read(root.join(&spec.file)).expect("the kernel cell file must be readable");
    let ip = index_path().to_string_lossy().to_string();

    let cases: &[(&str, &[&str], &[&str])] = &[
        (
            "regen",
            &["--reason", "testing the refusal"],
            &[
                "has NO regen path",
                "no legitimate re-baseline of a mathematical truth",
                "ENGINE INACCURATE",
                "mint-kernel",
            ],
        ),
        ("mint", &["--ts-output", "/dev/null", "--gate", "none"], &["mints an `mcmc` cell", "mint-kernel"]),
    ];

    for (verb, extra, needles) in cases {
        let mut argv: Vec<String> = vec![
            "golden".into(),
            (*verb).into(),
            "--index".into(),
            ip.clone(),
            "--cell".into(),
            spec.id.clone(),
            "--git-sha".into(),
            "0000000".into(),
            "--date".into(),
            "2026-11-20".into(),
        ];
        argv.extend(extra.iter().map(|s| (*s).to_string()));
        let st = std::process::Command::new(BIN).args(&argv).output().expect("spawn");
        let err = String::from_utf8_lossy(&st.stderr).to_string();
        assert!(!st.status.success(), "[{verb}] a kernel cell must not be re-baselined; stderr: {err}");
        assert_eq!(st.status.code(), Some(1), "[{verb}] refusal exit code; stderr: {err}");
        for n in *needles {
            assert!(err.contains(n), "[{verb}] the refusal must say {n:?}, got:\n{err}");
        }
        // ⛔ The OLD, FALSE claim. `argv` is the field the `mcmc` parser demanded of a cell that has
        // none; if this needle ever comes back, the verb is being dispatched to the wrong parser again.
        assert!(
            !err.contains("does not parse"),
            "[{verb}] the refusal claims the cell does not parse — it parses; it reached the wrong \
             parser.  Dispatch on `spec.probe.is_some()`.\n{err}"
        );
        assert!(
            !err.contains("missing field"),
            "[{verb}] the refusal names a missing field of a DIFFERENT family's schema:\n{err}"
        );
        // Nothing blessed, nothing touched.
        assert_eq!(
            std::fs::read(root.join(&spec.file)).expect("read back"),
            before,
            "[{verb}] the frozen cell was MODIFIED by a refused re-baseline"
        );
    }
}

/// Editing the frozen bytes out from under the cell's own recorded sha256 must be refused, so a
/// hand-tweaked artifact cannot pass as a mint.
#[test]
fn golden_fails_when_frozen_bytes_are_edited_under_their_digest() {
    let root = clone_tree("tamper");
    let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
    let spec = idx.cells.iter().find(|c| c.id == "mcmc/base-dna").expect("cell").clone();
    let cell = load_cell(&root, &spec).expect("load");
    let sto = cell
        .artifacts
        .iter()
        .find(|a| a.layer == "out.sto")
        .and_then(|a| a.file.clone())
        .expect("out.sto layer has a file");
    let mut bytes = std::fs::read(root.join(&sto)).expect("read");
    bytes.push(b'\n');
    std::fs::write(root.join(&sto), &bytes).expect("write");
    let w = work("tamper");
    match verify_cell(Path::new(BIN), &root, &spec, &w) {
        Verdict::GoldenUntrusted { reason, .. } => assert!(
            reason.contains("do not match the sha256 recorded in the cell"),
            "{reason}"
        ),
        other => panic!("tampered frozen bytes must be GOLDEN UNTRUSTED, got {}:\n{other}", other.class()),
    }
    let _ = std::fs::remove_dir_all(&root);
}

// ───────────────────────────────────────────────────────────── the independence claim, structurally

/// ★ The claim this whole file exists to support: the frozen tier runs with NO TypeScript.
///
/// Asserted STRUCTURALLY rather than by trusting the environment: no `golden_*.rs` may spawn anything
/// but the native binary.  (The complementary end-to-end check — running `cargo test --test
/// golden_mcmc` under a PATH with no `node`/`npx` — is recorded in
/// `doc/plans/rust-port-ts-retirement.md`; a test cannot reliably strip its own PATH.)
#[test]
fn the_harness_spawns_only_the_native_binary() {
    // ⚠ Every needle is ASSEMBLED AT RUNTIME from halves, so the scanner's own source lines do not
    // trip the scan.  (The first version of this test failed on itself — a small but real reminder that
    // a source-text guard must not be stated in the text it guards.)
    // ⛔ WIDENED for the `kernel` family's GENERATION-TIME dependency.  A needle list that covered
    // TypeScript but not python/mpmath would be a textbook [[hand-maintained-list-drift-class]]
    // instance — the very class this repo keeps finding — so the python needles land in the SAME
    // change as the family that introduces them.
    let banned: Vec<String> = [
        ("\"np", "x\""),
        ("\"no", "de\""),
        ("\"ts", "x\""),
        ("npm", " run"),
        ("evolmoves", ".ts"),
        // ★ The python needles are QUOTED-COMMAND / QUOTED-PATH shaped, exactly like the TS ones — a
        // spawn target or an `include_str!` argument — NOT bare library names.  A bare `mpmath`
        // needle was tried first and was WRONG: a verify-path test legitimately asserts that a cell's
        // recorded `derivation.tool` NAMES mpmath, which is a provenance assertion, not a dependency.
        // Needling the bare word would have forced an allow-list, i.e. the very
        // [[hand-maintained-list-drift-class]] this widening exists to avoid.
        ("\"pyth", "on"),
        (".p", "y\""),
    ]
    .iter()
    .map(|(a, b)| format!("{a}{b}"))
    .collect();
    let spawn_needle = format!("{}{}", "Command:", ":new");
    let allowed_needle = format!("{spawn_needle}(BIN)");

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let mut checked = 0;
    let mut spawners = 0;
    let mut spawn_free = 0;
    for e in std::fs::read_dir(&dir).expect("read tests/").filter_map(Result::ok) {
        let p = e.path();
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if !name.starts_with("golden_") || !name.ends_with(".rs") {
            continue;
        }
        checked += 1;
        let src = std::fs::read_to_string(&p).expect("read");
        for (i, line) in src.lines().enumerate() {
            // Skip comments: the prose necessarily MENTIONS the TypeScript CLI it is independent of.
            if line.trim_start().starts_with("//") {
                continue;
            }
            for b in &banned {
                assert!(
                    !line.contains(b.as_str()),
                    "{name}:{}: the golden tier must not depend on TypeScript, but this line references \
                     {b}:\n  {line}",
                    i + 1
                );
            }
        }
        // The only permitted spawn target.
        let spawns = src.matches(spawn_needle.as_str()).count();
        let allowed = src.matches(allowed_needle.as_str()).count();
        assert_eq!(
            spawns, allowed,
            "{name}: every process spawn must target the native binary (BIN = CARGO_BIN_EXE_evolmoves); \
             found {spawns} spawn(s), {allowed} of them targeting BIN"
        );
        if allowed == 0 {
            // ★ A family that spawns NOTHING is a STRONGER independence claim than one that spawns the
            // binary, and `zero` is an absolute rather than an allow-list, so it cannot drift.  But it
            // must be genuine: no process module may even be referenced.
            // The child-process TYPE, so an aliased import is caught too.  (Deliberately not
            // `std::process`, which legitimately appears for `process::id()`.)
            let proc_ty = format!("{}{}", "Comm", "and");
            assert!(
                !src.lines().any(|l| !l.trim_start().starts_with("//") && l.contains(proc_ty.as_str())),
                "{name}: spawns nothing yet references the child-process type — a spawn under an alias \
                 is still a spawn"
            );
            spawn_free += 1;
        } else {
            spawners += 1;
        }
    }
    assert!(checked >= 1, "no golden_*.rs files found in {}", dir.display());
    assert!(spawners >= 1, "at least one golden_*.rs must actually spawn the native binary");
    eprintln!(
        "golden harness independence: {checked} file(s) scanned, {spawners} spawn only BIN, \
         {spawn_free} spawn NOTHING"
    );
}
