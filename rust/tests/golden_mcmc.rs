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
    // ★ The REPORT is surfaced, not discarded.  `verify_cell` prints on a PASS too — the count of
    // reference-measured needles a refusal rests on, and any `recorded` layer whose bytes have moved.
    // A difference in a `recorded` layer is deliberately NOT a verdict (that is the whole reason the
    // policy exists), so if the only automated tier threw the report away, a refusal message could
    // change its MEANING while CI stayed green AND silent — green for the right reason, silent for the
    // wrong one.  Printed here, and the drift is counted so it cannot hide in per-cell prose.
    let mut drift = 0usize;
    for spec in &mcmc {
        let w = work(&spec.id.replace('/', "-"));
        let (v, report) = verify_cell(Path::new(BIN), &root, spec, &w);
        let _ = std::fs::remove_dir_all(&w);
        if !report.is_empty() {
            drift += report.matches("recorded-differs:").count();
            eprintln!("golden {}: {report}", spec.id);
        }
        if !v.is_ok() {
            bad.push(format!("{v}"));
        }
    }
    if drift > 0 {
        eprintln!(
            "⚠ golden mcmc: {drift} RECORDED layer(s) differ from their frozen bytes.  Informational by \
             design — they are asserted by their content predicates, which passed — but a rising count \
             means refusal messages are drifting and the cells should be re-minted deliberately."
        );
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
/// records that measurement.  This pins the two together: every CHAIN cell must declare exactly that
/// order, so the rationale in `cli::golden`'s module docs cannot drift away from the cells it was
/// measured on, and a future cell cannot silently freeze a narrower or re-ordered set.
///
/// ⚠ **SCOPED to the cells the measurement was taken on, and the scope is itself pinned.**  A REFUSAL
/// cell runs no chain: it produces no trajectory digest, no trace and no `-o` output, so requiring the
/// four-sink order of it would be requiring four layers that do not exist.  Its order is the equally
/// measured `REFUSAL_LAYER_ORDER`, asserted in the same loop — so neither family-within-a-family can
/// drift, and the split is VISIBLE rather than an exemption.
#[test]
fn every_mcmc_cell_declares_the_measured_layer_order() {
    let (idx, _root) = load();
    let chain: Vec<String> = golden::MCMC_LAYER_ORDER.iter().map(|s| s.to_string()).collect();
    let refusal: Vec<String> = golden::REFUSAL_LAYER_ORDER.iter().map(|s| s.to_string()).collect();
    let (mut n_chain, mut n_refusal) = (0, 0);
    for spec in idx.cells.iter().filter(|c| c.family == "mcmc") {
        if spec.is_refusal() {
            // `check_spec_policy` enforces the order as a PREFIX (a refusal cell may additionally
            // freeze stdout); here the WHOLE declared set is pinned for the cells that freeze exactly
            // the two, so a silently WIDENED refusal cell is reported too.
            assert_eq!(
                spec.layers, refusal,
                "{}: a refusal cell freezes exactly {refusal:?} — the exit code FIRST (the most \
                 discriminating thing a refusal has: a deferral that starts PANICKING still exits \
                 non-zero), then the message.  A different set needs its own measurement and its own \
                 note, not a silent widening.",
                spec.id
            );
            n_refusal += 1;
            continue;
        }
        assert_eq!(
            spec.layers, chain,
            "{}: the mcmc family's CHAIN layer order is the MEASURED one (out.sto is blind to an \
             ExecMode change on 4/4 cells, the trajectory digest catches all 4) — declaring a different \
             order or a narrower set would make `cli::golden::MCMC_LAYER_ORDER`'s recorded rationale \
             false",
            spec.id
        );
        n_chain += 1;
    }
    assert!(n_chain >= 4, "expected the first tranche's four CHAIN mcmc cells, found {n_chain}");
    assert!(
        n_refusal >= 2,
        "expected the two first refusal cells (the shared-refusal and the declared-narrowing shapes), \
         found {n_refusal} — if they were removed, the refusal-order pin above is asserting nothing"
    );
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
                // The reference DOES produce stderr, but the two tiers word their refusals differently
                // by design, so byte equality is impossible rather than merely unmeasured.  Its
                // cross-tier evidence is `minted.ts_stderr_needles`, recorded separately.
                "stderr.txt" => assert_eq!(
                    a.certified_by, "native-self",
                    "{}: a refusal MESSAGE is never byte-certified against the reference — the two \
                     tiers' wording differs by design",
                    spec.id
                ),
                // An exit code IS one integer both tiers emit, so it is certifiable by equality —
                // UNLESS the cell declares a narrowing, in which case the reference disagreed and the
                // honest provenance is native-self.  Both directions asserted, so neither statement can
                // be made without the other.
                "exit-code" if cell.minted.oracle == "ts-cli" => {
                    let want = if cell.minted.declared_narrowing.is_some() { "native-self" } else { "ts-cli" };
                    assert_eq!(
                        a.certified_by, want,
                        "{}: declared_narrowing {} ⇒ exit-code must be certified_by {want:?}",
                        spec.id,
                        if cell.minted.declared_narrowing.is_some() { "PRESENT" } else { "absent" }
                    );
                }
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
/// ⚠ **SCOPED to CHAIN cells, with the scope pinned.**  A refusal cell has no trajectory digest and no
/// `out.sto` to compare — it exercises a config-time guard that fires before any kernel runs — so
/// including it here would not weaken the control, it would make it crash on a missing layer.  The
/// refusal family's own control is the pair of perturbation tests below
/// (`golden_fails_when_a_refusal_exit_code_moves`, `..._when_a_refusal_needle_disappears`), which is the
/// right instrument for it: an ExecMode change cannot move a config-time refusal, by construction.
#[test]
fn golden_fails_as_engine_changed_when_the_execution_mode_changes() {
    let (idx, root) = load();
    let mut digest_bit = 0usize;
    let mut sto_bit = 0usize;
    for spec in idx.cells.iter().filter(|c| c.family == "mcmc" && !c.is_refusal()) {
        let cell = load_cell(&root, spec).unwrap_or_else(|v| panic!("{v}"));
        let w = work(&format!("fast-{}", spec.id.replace('/', "-")));
        // ⛔ This control byte-compares RAW Throughput bytes against the FROZEN ones, and a layer that
        // declares `normalize: ["paths"]` is frozen in TOKEN form — so such a cell would read as
        // ExecMode-SENSITIVE for a reason that has nothing to do with the execution mode.  No `mcmc`
        // chain cell declares normalisation today; pinning that premise is how this control stays
        // honest if one ever does (the sibling `golden_cli.rs` control, where a normalised cell DOES
        // exist, applies the map instead — the two answers differ because the two scopes differ).
        for a in &cell.artifacts {
            assert!(
                !spec.normalizes_paths(&a.layer),
                "{}: layer {} declares path normalisation, so its frozen bytes are in TOKEN form and \
                 this control would report a false ExecMode sensitivity.  Apply the renderer's map \
                 (as golden_cli.rs does) before extending the control to such a cell.",
                spec.id,
                a.layer
            );
        }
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
    let n = idx.cells.iter().filter(|c| c.family == "mcmc" && !c.is_refusal()).count();
    assert!(
        n >= 4,
        "the ExecMode control now covers only {n} chain cell(s).  It is SCOPED to chain cells by \
         construction (a refusal has no digest), so if that scope ever empties the control has gone \
         vacuous — which this family's own assertion calls the real risk."
    );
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
    // ⚠ THROUGH the shared renderer, not a hand-written replica.  An earlier version of this function
    // had its own `match` over the sink tokens — a THIRD copy of the render map, which an adversarial
    // review found while checking `render_argv_with_paths`'s "two consumers" claim.  A replica here
    // would have silently rendered `{{hash}}`/`{{stats}}` to DIFFERENT filenames than production
    // (`h`/`s` rather than `trajectory.hash`/`move-stats.tsv`), which is exactly what it did.
    let (argv, _paths) = golden::render_argv_with_paths(spec, root, w).expect("render the cell's argv");
    let out_p = golden::render_sink_token("{{out}}", w).expect("the mcmc family always has an {{out}}");
    let st = std::process::Command::new(BIN).args(&argv).output().expect("spawn");
    assert!(st.status.success(), "fast run failed: {}", String::from_utf8_lossy(&st.stderr));
    (
        std::fs::read_to_string(
            golden::render_sink_token("{{hash}}", w).expect("the mcmc family always has a {{hash}}"),
        )
        .unwrap_or_default(),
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
        match verify_cell(Path::new(BIN), &root, &spec, &w).0 {
            Verdict::EngineChanged { layer, detail, .. } => {
                assert_eq!(layer, "trajectory-digest");
                assert!(detail.contains("golden digest"), "{detail}");
                // The report must name the provenance situation rather than staying silent about it
                // — when the build matches the mint it must SAY SO (so the toolchain is not offered
                // as an excuse for an engine change), and when it does not it must name the fields
                // AND carry the candidate-causes caveat.
                //
                // ⛔ THIS ASSERTION USED TO DEMAND "IDENTICAL" UNCONDITIONALLY, and that was a
                //    premise it never stated: that the test is running under the SAME build the
                //    cells were minted from.  ✔ MEASURED 2026-11-25 — under
                //    `--features "cli gpu"` it fails, and the failure is PURELY the provenance
                //    sentence: the only differing field is `cargo_features`, every frozen layer of
                //    `mcmc/base-dna` is BYTE-IDENTICAL between the two builds (digest
                //    `3596ac42a66ac461` both, deterministic over repeat runs), and `golden verify`
                //    reads `KNOWN DEFECT=3 OK=41` exit 0 under each.  So it failed on a build
                //    difference that moved no float — in the ONE place a provenance field decided
                //    pass/fail, which `rust/build.rs`'s own module docs forbid ("diagnostic context,
                //    EXCLUDED from the golden pass/fail comparison").
                //
                // ⚠ `exec_mode` is in the block too and is a process GLOBAL, so this was also
                //   sensitive to an `ExecModeGuard` leak from a concurrently-scheduled test — a
                //   second unstated premise, and the shape that produced this repo's `EXEC_MODE
                //   _TEST_LOCK` discipline in the first place.
                //
                // ★ The comparison is deliberately NOT `differing_fields` — asserting with the
                //   function under test would be self-referential.  Whole-struct equality is an
                //   independent oracle: it catches `differing_fields` inventing a difference AND
                //   missing one.
                let same = cell.build == evolmoves::cli::build_info::BuildInfo::current();
                if same {
                    assert!(detail.contains("toolchain provenance: IDENTICAL"), "{detail}");
                } else {
                    assert!(detail.contains("toolchain provenance differs in:"), "{detail}");
                    assert!(detail.contains("CANDIDATE causes only"), "{detail}");
                }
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
        match verify_cell(Path::new(BIN), &root, &spec, &w).0 {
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

/// ★ The OTHER half of the provenance report: when the running build really does differ from the
/// mint, the message must NAME the differing field and carry the candidate-causes caveat.
///
/// ⛔ WHY THIS EXISTS AS ITS OWN TEST.  The sibling above now asserts the provenance sentence that
/// matches the build it happens to be running under, which means that on the canonical
/// `--release --features cli` build the `else` branch is never taken and would be DEAD — a
/// green-forever branch in the exact mechanism whose job is to keep a report honest (T-3).  Here the
/// difference is CONSTRUCTED, so both branches are covered under every build.
///
/// ★ And it pins the property that makes the whole provenance block safe: it is a DIAGNOSTIC, never
/// a verdict.  The constructed difference is `rustc_version` — the field most likely to be blamed —
/// and the cell must STILL be reported as `EngineChanged` at the layer that actually broke, with the
/// toolchain offered only as a candidate.  A harness that promoted a provenance mismatch to its own
/// verdict would turn the frozen tier red on every rustc bump, and the natural response to a red
/// frozen tier is a mass regen: the rubber stamp the freeze exists to prevent.
#[test]
fn a_differing_toolchain_is_reported_as_a_candidate_cause_not_a_verdict() {
    let root = clone_tree("provenance-differs");
    let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
    let spec = idx.cells.iter().find(|c| c.id == "mcmc/base-dna").expect("cell").clone();
    let mut cell = load_cell(&root, &spec).expect("load");

    // Break the digest the same way the sibling does, so there IS a report to inspect...
    let a = cell.artifacts.iter_mut().find(|a| a.layer == "trajectory-digest").expect("layer");
    let old = a.value.clone().unwrap();
    let last = old.chars().last().expect("non-empty digest");
    let flipped = if last == '0' { '1' } else { '0' };
    a.value = Some(format!("{}{}", &old[..old.len() - 1], flipped));
    a.sha256 = evolmoves::numerics::sha256::sha256_hex(a.value.as_ref().unwrap().as_bytes());

    // ...and claim the cell was minted under a different compiler.  ⚠ Deliberately a field NOTHING
    // else validates: `input_digest` covers `argv ‖ exec_mode ‖ inputs` and the sha256s cover the
    // artifact bytes, so editing `build` changes the diagnosis and nothing else — which is the
    // separation being asserted.
    assert_ne!(cell.build.rustc_version, "rustc 0.0.0-not-a-real-compiler");
    cell.build.rustc_version = "rustc 0.0.0-not-a-real-compiler".into();
    std::fs::write(root.join(&spec.file), serde_json::to_string_pretty(&cell).unwrap()).expect("write");

    let w = work("provenance-differs");
    match verify_cell(Path::new(BIN), &root, &spec, &w).0 {
        Verdict::EngineChanged { layer, detail, .. } => {
            // The VERDICT is still about the engine, at the layer that broke.
            assert_eq!(layer, "trajectory-digest");
            assert!(detail.contains("golden digest"), "{detail}");
            // The toolchain is NAMED...
            assert!(detail.contains("toolchain provenance differs in: rustc_version"), "{detail}");
            // ...and explicitly demoted to a candidate, with both blocks printed so a reader can
            // check the claim rather than take it.
            assert!(detail.contains("CANDIDATE causes only"), "{detail}");
            assert!(detail.contains("Investigate the engine first"), "{detail}");
            assert!(detail.contains("not-a-real-compiler"), "{detail}");
            // ⛔ It must NOT have claimed identity — the bug this pair was written for was the two
            //    sentences being reachable under conditions nobody had stated.
            assert!(!detail.contains("provenance: IDENTICAL"), "{detail}");
        }
        other => panic!(
            "a provenance mismatch must not change the VERDICT; expected ENGINE CHANGED, got {}:\n{other}",
            other.class()
        ),
    }
    let _ = std::fs::remove_dir_all(&root);
}

// ────────────────────────────────── control 1b: the REFUSAL family's own three controls

/// A refusal cell, by id, cloned into a scratch tree so it can be perturbed.
fn refusal_cell_in(tag: &str) -> (PathBuf, CellSpec, GoldenCell) {
    let root = clone_tree(tag);
    let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
    let spec = idx
        .cells
        .iter()
        .find(|c| c.id == "mcmc/refuse-tkfdp-gamma")
        .expect("the shared-refusal demo cell")
        .clone();
    let cell = load_cell(&root, &spec).expect("load cell");
    (root, spec, cell)
}

/// ★ (a) A CHANGED EXIT CODE FAILS.  The control that makes a refusal cell worth having: the whole
/// family exists because 51 of 73 `native-cli-*` suites assert a clean non-zero exit, and the two ways
/// that assertion can rot are the guard ceasing to fire (exit 0 — the capability was ported) and the
/// guard becoming a crash (exit 101 — an engine `assert!` with no CLI mirror, a class this repo has hit
/// four times).  Both must be loud.
///
/// `verify_cell` always runs the real binary, so the perturbation moves the FROZEN side instead — the
/// same technique the trajectory-digest control uses, and the comparison is symmetric.
#[test]
fn golden_fails_when_a_refusal_exit_code_moves() {
    for moved in ["0", "101"] {
        let (root, spec, mut cell) = refusal_cell_in(&format!("refusal-exit-{moved}"));
        {
            let a = cell.artifacts.iter_mut().find(|a| a.layer == "exit-code").expect("exit-code layer");
            assert_eq!(a.value.as_deref(), Some("1"), "the demo cell freezes exit 1");
            a.value = Some(moved.to_string());
            a.sha256 = evolmoves::numerics::sha256::sha256_hex(moved.as_bytes());
            a.bytes = moved.len();
        }
        std::fs::write(root.join(&spec.file), serde_json::to_string_pretty(&cell).unwrap()).expect("write");
        let w = work(&format!("refusal-exit-{moved}"));
        // ⚠ The DECLARATION (`expect_exit`) is unchanged, so the cell still asks for 1 and the binary
        // still returns 1 — what moved is the frozen artifact.  The verdict must therefore be
        // ENGINE CHANGED at the `exit-code` LAYER, naming the layer and not "spawn".
        match verify_cell(Path::new(BIN), &root, &spec, &w).0 {
            Verdict::EngineChanged { layer, .. } => assert_eq!(
                layer, "exit-code",
                "a moved exit code must be reported AT the exit-code layer, so the diagnosis names the \
                 thing that moved"
            ),
            other => panic!("expected ENGINE CHANGED, got {}:\n{other}", other.class()),
        }
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&w);
    }
}

/// ★ (b) A DELETED NEEDLE FAILS.  The exit code alone cannot say WHICH guard fired, so the needle set is
/// what ties the cell to a named refusal.  Perturbing the DECLARED needle to text the engine does not
/// emit is the same comparison as the engine ceasing to emit it — and it must be a failure, not a
/// recorded-differs line, because `require.content` is the cell's whole assertion about a `recorded`
/// layer.
#[test]
fn golden_fails_when_a_refusal_needle_disappears() {
    let (root, mut spec, _cell) = refusal_cell_in("refusal-needle");
    {
        let c = spec
            .require
            .content
            .iter_mut()
            .find(|c| c.check == "layer-min-occurrences")
            .expect("the positive needle");
        c.needle = "a sentence this binary has never printed".into();
    }
    let w = work("refusal-needle");
    match verify_cell(Path::new(BIN), &root, &spec, &w).0 {
        Verdict::EngineChanged { layer, detail, .. } => {
            assert_eq!(layer, "non-vacuity", "a missing needle is a non-vacuity failure");
            assert!(detail.contains("never printed"), "the report must NAME the missing needle: {detail}");
        }
        other => panic!("expected ENGINE CHANGED, got {}:\n{other}", other.class()),
    }
    // ...and the MANDATORY panic guard is an instrument, not decoration: a `layer-absent` check on
    // this layer must FAIL when its needle is present, which is what would happen if the clean die()
    // became an engine panic.
    //
    // ⚠ Simulated by ADDING a second `layer-absent` check whose needle IS present, deliberately NOT by
    // re-pointing the mandatory one: `check_spec_policy` refuses a refusal cell that does not declare
    // `layer-absent "panicked at"` verbatim, so re-pointing it is reported as GOLDEN UNTRUSTED at load
    // — the shape rule firing first, which is itself the right behaviour and was MEASURED here.
    let (root2, mut spec2, _c2) = refusal_cell_in("refusal-panic-guard");
    {
        let mut extra = spec2
            .require
            .content
            .iter()
            .find(|c| c.check == "layer-absent")
            .expect("the panic guard")
            .clone();
        extra.needle = "mutually exclusive".into(); // present in the real stderr
        spec2.require.content.push(extra);
    }
    let w2 = work("refusal-panic-guard");
    match verify_cell(Path::new(BIN), &root2, &spec2, &w2).0 {
        Verdict::EngineChanged { layer, .. } => assert_eq!(layer, "non-vacuity"),
        other => panic!("the layer-absent guard must BITE, got {}:\n{other}", other.class()),
    }
    for d in [&root, &w, &root2, &w2] {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// ★ (c) A MESSAGE COPY-EDIT DOES **NOT** TURN THE TIER RED — the decision D-I ratified, and the reason
/// `stderr.txt` is `recorded` rather than frozen.
///
/// A refusal-message edit is a frequent legitimate change across ~330 `die()` sites.  If a byte freeze
/// reported it as ENGINE CHANGED, the natural response would be a regen — the re-baseline risk
/// re-entering through the most-edited surface in the binary.  So: perturb the frozen message, keep its
/// needles intact, and assert the verdict is still OK while the difference is REPORTED and counted.
#[test]
fn a_refusal_message_copy_edit_is_reported_but_does_not_fail() {
    let (root, spec, mut cell) = refusal_cell_in("refusal-copyedit");
    let f = cell
        .artifacts
        .iter()
        .find(|a| a.layer == "stderr.txt")
        .and_then(|a| a.file.clone())
        .expect("the frozen stderr file");
    let txt = std::fs::read_to_string(root.join(&f)).expect("read frozen stderr");
    // A realistic copy-edit: re-word the prefix, KEEPING both needles and introducing no panic text.
    let edited = txt.replace("evolmoves: ", "evolmoves: refusing -- ");
    assert_ne!(edited, txt, "the perturbation must actually change the bytes");
    assert!(edited.contains("mutually exclusive (distinct substitution sub-models); choose one."));
    assert!(!edited.contains("panicked at"));
    std::fs::write(root.join(&f), &edited).expect("write");
    {
        let a = cell.artifacts.iter_mut().find(|a| a.layer == "stderr.txt").expect("layer");
        a.sha256 = evolmoves::numerics::sha256::sha256_hex(edited.as_bytes());
        a.bytes = edited.len();
    }
    std::fs::write(root.join(&spec.file), serde_json::to_string_pretty(&cell).unwrap()).expect("write");

    let w = work("refusal-copyedit");
    let (v, report) = verify_cell(Path::new(BIN), &root, &spec, &w);
    assert!(
        v.is_ok(),
        "a refusal-message copy-edit must NOT be a verdict — that is the whole reason stderr is \
         `recorded`.  Got {}:\n{v}",
        v.class()
    );
    assert!(
        report.contains("recorded-differs: stderr.txt"),
        "...but it must be REPORTED and counted, or a silently drifting message would be invisible: \
         {report}"
    );
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&w);
}

/// ⛔ The tamper gate still applies to a `recorded` layer: "stored, not compared" is a statement about
/// the COMPARISON, never a licence to edit frozen bytes out from under their own digest.
#[test]
fn a_recorded_layer_is_still_tamper_guarded() {
    let (root, spec, _cell) = refusal_cell_in("refusal-tamper");
    let f = {
        let cell = load_cell(&root, &spec).expect("load");
        cell.artifacts.iter().find(|a| a.layer == "stderr.txt").and_then(|a| a.file.clone()).expect("file")
    };
    // Edit the bytes WITHOUT updating the recorded sha256.
    let txt = std::fs::read_to_string(root.join(&f)).expect("read");
    std::fs::write(root.join(&f), format!("{txt}tampered\n")).expect("write");
    let w = work("refusal-tamper");
    match verify_cell(Path::new(BIN), &root, &spec, &w).0 {
        Verdict::GoldenUntrusted { reason, .. } => {
            assert!(reason.contains("edited out from under its own digest"), "{reason}")
        }
        other => panic!("expected GOLDEN UNTRUSTED, got {}:\n{other}", other.class()),
    }
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&w);
}

/// ⛔ **A CELL MAY NOT NAME A TEST THAT DOES NOT EXIST** — the mechanism-level fix for a class that bit
/// this increment TWICE.
///
/// `gate_at_mint` and `cross_checks` are the tier's six mechanical defences in written form: a cell's
/// claim that some live gate was green, and that some named instrument re-proves it. ⚠ Nothing checked
/// that the names RESOLVE. Measured in one increment: a `cli::golden` doc comment cited
/// `path_normalizer_pairs_are_not_a_naive_zip` before it existed, and a frozen cell's `cross_checks`
/// cited `a_normalised_cell_verifies_from_a_DIFFERENT_work_dir` with the wrong case. Both read as
/// coverage; neither was. That is this repo's single most common defect class, and a provenance field
/// is the worst place for it, because provenance is precisely what a reader cannot verify by reading.
///
/// So: every RUST-test-shaped identifier named in a cell's provenance must exist as a `#[test]` under
/// `rust/`, and every `.test.ts` named must exist on disk. ⚠ Deliberately NOT a list of known names —
/// the identifiers are EXTRACTED from the cells, so a new cell is covered with no edit here.
#[test]
fn every_test_a_cell_names_in_its_provenance_actually_exists() {
    let (idx, root) = load();
    // Every `#[test] fn NAME` in the crate, harvested once.
    let mut rust_tests: Vec<String> = Vec::new();
    let mut files: Vec<PathBuf> = Vec::new();
    collect_rs(Path::new(env!("CARGO_MANIFEST_DIR")).join("src").as_path(), &mut files);
    collect_rs(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").as_path(), &mut files);
    for f in &files {
        let Ok(txt) = std::fs::read_to_string(f) else { continue };
        let lines: Vec<&str> = txt.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            if !line.trim_start().starts_with("fn ") || i == 0 {
                continue;
            }
            // A `fn` is a test when `#[test]` appears within the few preceding attribute lines
            // (`#[test]` may be followed by `#[ignore]`, a `#[cfg(...)]`, or doc comments).
            let from = i.saturating_sub(6);
            if lines[from..i].iter().any(|l| l.trim_start().starts_with("#[test]")) {
                if let Some(rest) = line.trim_start().strip_prefix("fn ") {
                    let name = rest.split(['(', '<', ' ']).next().unwrap_or("");
                    if !name.is_empty() {
                        rust_tests.push(name.to_string());
                    }
                }
            }
        }
    }
    assert!(
        rust_tests.len() > 200,
        "the harvester found only {} #[test] fns — it has stopped working, so this guard would pass \
         vacuously",
        rust_tests.len()
    );

    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut missing: Vec<String> = Vec::new();
    let mut checked = 0usize;
    for spec in idx.cells.iter().filter(|c| c.family == "mcmc" || c.family == "cli") {
        let Ok(cell) = load_cell(&root, spec) else { continue };
        let texts: Vec<&str> = std::iter::once(cell.minted.gate_at_mint.as_str())
            .chain(cell.minted.cross_checks.iter().map(String::as_str))
            .collect();
        for t in texts {
            // A jest suite named in the text must exist on disk.
            for tok in t.split(|c: char| c.is_whitespace() || c == '`' || c == '"') {
                let tok = tok.trim_matches(|c: char| !c.is_ascii_graphic());
                if tok.ends_with(".test.ts") {
                    checked += 1;
                    if !repo.join(tok).is_file() {
                        missing.push(format!("{}: jest suite {tok} does not exist", spec.id));
                    }
                } else if tok.len() > 12
                    && tok.matches('_').count() >= 2
                    && tok.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                {
                    // A rust-test-shaped identifier: snake_case, several words, long enough not to be
                    // a field name (`input_digest` has one underscore and is excluded).
                    //
                    // ⛔ **CASE-INSENSITIVE in the char set, and that is the whole point.**  The first
                    // version required `is_ascii_lowercase()`, so an identifier differing only by CASE —
                    // which is the EXACT defect this guard was written for, measured on this very cell —
                    // failed the shape test and was never examined.  A guard blind to its own motivating
                    // case is worse than none: it reports green about the thing it cannot see.  Proven by
                    // perturbation both ways.
                    //
                    // ⚠ Only ASSERTED when it is plausibly a test name; a false positive would refuse
                    // legitimate prose, so a token matching NOTHING is passed over in silence while a
                    // token matching only under a different case is a hard failure.
                    if rust_tests.iter().any(|n| n == tok) {
                        checked += 1;
                    } else if rust_tests.iter().any(|n| n.eq_ignore_ascii_case(tok)) {
                        missing.push(format!(
                            "{}: provenance names {tok:?}, which exists only under a DIFFERENT CASE — \
                             the name does not resolve, so it reads as coverage it does not provide",
                            spec.id
                        ));
                    }
                }
            }
        }
    }
    assert!(checked > 0, "no provenance name was checked; this guard would pass vacuously");
    assert!(
        missing.is_empty(),
        "a cell names a test that does not exist:\n  {}\n★ Provenance is exactly what a reader cannot \
         verify by reading, so a name that does not resolve is worse than no name.",
        missing.join("\n  ")
    );
    eprintln!("golden provenance: {checked} named gate(s)/instrument(s) all resolve");
}

/// Every `.rs` under `dir`, recursively.
fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.filter_map(Result::ok) {
        let p = e.path();
        if p.is_dir() {
            collect_rs(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// ⛔ **THE OFF-BY-ONE TRAP, pinned — and this test exists because a doc comment NAMED it before it did.**
///
/// `PathNormalizer`'s pairs are recorded INSIDE `run_cell`'s render loop, where both halves of each pair
/// are in hand.  The tempting tidy-up is to build them afterwards by zipping `spec.argv` against
/// `RunOutput::argv_rendered` — and that is WRONG, because `run_cell` PREPENDS `--reproducible`, so
/// `argv_rendered[i]` is the render of `spec.argv[i - 1]`.  A naive zip would therefore map every
/// path-bearing token to the render of the PRECEDING token: tokens and paths both plausible, pairing
/// nonsense, and the only symptom a frozen cell whose substitutions silently do nothing.
///
/// ⚠ `cli::golden`'s doc comment claimed this test pinned the trap while it did not exist — a
/// Pattern-8 lie in a load-bearing comment, found by an adversarial review.  It exists now, and it
/// asserts the trap is REAL (so it cannot rot into a tautology) as well as that the real pairs are right.
#[test]
fn path_normalizer_pairs_are_not_a_naive_zip() {
    let (idx, root) = load();
    let spec = idx
        .cells
        .iter()
        .find(|c| c.id == "mcmc/narrow-profile-mixture-no-owner")
        .expect("the path-normalised demo cell")
        .clone();
    let w = work("w13-zip");
    let run = golden::run_cell(Path::new(BIN), &root, &spec, &w).expect("run");

    // (1) The CAUSE of the offset, asserted so a reader does not have to infer it.
    assert_eq!(
        run.argv_rendered.first().map(String::as_str),
        Some("--reproducible"),
        "the offset exists because the harness prepends this; if that ever changes, re-derive the trap"
    );
    assert_eq!(run.argv_rendered.len(), spec.argv.len() + 1);

    // (2) The pairs are CORRECT: every path-bearing token maps to its OWN render.
    let pairs = run.paths.pairs();
    assert!(!pairs.is_empty(), "a cell with two {{{{in:…}}}} tokens and {{{{out}}}} must record pairs");
    for (rendered, token) in pairs {
        let i = spec.argv.iter().position(|t| t == token).expect("the token is in the cell's argv");
        assert_eq!(
            &run.argv_rendered[i + 1], rendered,
            "token {token:?} must pair with ITS OWN render (argv_rendered[i+1]), not a neighbour's"
        );
    }

    // (3) ★ The trap is REAL, not hypothetical: for at least one path-bearing token the NAIVE pairing
    //     (`spec.argv[i]` with `argv_rendered[i]`) differs from the right one.  Without this assertion
    //     the test would still pass if the offset vanished, and would then be pinning nothing.
    let naive_is_wrong = pairs.iter().any(|(rendered, token)| {
        let i = spec.argv.iter().position(|t| t == token).unwrap();
        &run.argv_rendered[i] != rendered
    });
    assert!(
        naive_is_wrong,
        "the naive zip must MIS-pair at least one token, or this test pins a trap that no longer exists \
         — in which case delete it and the comment that cites it, deliberately"
    );

    // (4) Only PATH-BEARING tokens are recorded: a `--seed`/`42`/`mcmc` pair would make `apply()`
    //     rewrite every unrelated digit in a text layer.
    for (_, token) in pairs {
        assert!(
            token.starts_with("{{"),
            "only a sink or {{{{in:…}}}} token may be a substitution; found {token:?}"
        );
    }

    // ── (5) ★ THE REAL `path_roots`, asserted HERE because this is the only place a PRODUCTION
    //        `run_cell` is driven.  The lib unit test for the residual guard must build a replica, and a
    //        replica DRIFTS: a completeness critic measured exactly that — it dropped `temp_dir` from
    //        production and the unit test still passed, because the replica had its own copy.  So the
    //        list is pinned against the live function, both directions.
    //
    //        ⚠ It was also briefly EMPTY in this very increment: a review agent edited it to
    //        `Vec::new()` while reproducing a finding and did not restore it.  Nothing would have
    //        noticed — the residual backstop would simply have stopped existing.
    let roots = &run.path_roots;
    assert!(!roots.is_empty(), "the residual backstop must not be empty — it would silently not exist");
    for (what, want) in [
        ("the work dir", path_str_t(&w)),
        ("the golden root", path_str_t(&root)),
        ("the system temp dir", path_str_t(&std::env::temp_dir())),
    ] {
        assert!(
            roots.iter().any(|r| r == &want),
            "{what} ({want}) must be a residual root; got {roots:?}.  ⛔ `std::env::temp_dir()` in \
             particular was LOST once already — the pre-W1-3 guard had it, the first rewrite dropped it, \
             and a binary's own `mkdtemp` output stopped being caught."
        );
    }
    // The cwd is derived, so assert it is PRESENT rather than assert its value.
    if let Ok(cwd) = std::env::current_dir() {
        assert!(
            roots.iter().any(|r| r == &path_str_t(&cwd)),
            "the cwd must be a residual root: a binary that derives a path from `current_dir()` — which \
             `import` does when given no `-o` — produces a path NO token can substitute, so the cwd is \
             the only thing that can catch it.  got {roots:?}"
        );
    }
    // ⚠ `$HOME` is environment-dependent, so its ABSENCE is a legitimate state — but a silently
    // narrower guard is not (T-17).  Asserted conditionally, and `write_cell`'s refusal PRINTS the roots
    // it checked, so the narrowing is visible at the one moment it matters.
    match std::env::var_os("HOME") {
        Some(h) => assert!(
            roots.iter().any(|r| r == &h.to_string_lossy().to_string()),
            "HOME is set, so it must be a residual root; got {roots:?}"
        ),
        None => eprintln!(
            "⚠ golden: HOME is unset, so the residual backstop is one prefix NARROWER than usual — a \
             path under the home directory would not be caught.  Stated rather than silent."
        ),
    }
    let _ = std::fs::remove_dir_all(&w);
}

/// `Path` → `String`, the same way `cli::golden` renders one.
fn path_str_t(p: &Path) -> String {
    p.to_string_lossy().to_string()
}

/// ★ **W1-3's "done when", as the assertion rather than as a claim: a NORMALISED cell verifies from a
/// DIFFERENT work dir — and the control PROVES the dependence by failing without the normalisation.**
///
/// `verify_cell` already runs each cell in a fresh per-process scratch dir, so "it passed" is weak
/// evidence: the paths differ only in a pid. This forces the question both ways:
///   1. the cell verifies OK from a work dir with a deliberately different name — the property;
///   2. with the `normalize` declaration STRIPPED, the same cell reports ENGINE CHANGED at `stderr.txt`
///      — so the property is CAUSED by the normalisation and not by the message happening to be
///      path-free. ⛔ Without step 2 this test would pass just as well on a cell that never contained a
///      path, which is exactly the vacuous-gate shape (T-3).
#[test]
fn a_normalised_cell_verifies_from_a_different_work_dir() {
    let (idx, root) = load();
    let spec = idx
        .cells
        .iter()
        .find(|c| c.id == "mcmc/narrow-profile-mixture-no-owner")
        .expect("the path-normalised demo cell")
        .clone();
    assert!(
        spec.normalizes_paths("stderr.txt"),
        "the fixture under test must BE a normalised cell, or this proves nothing"
    );

    // ⚠ **VARY THE DIRECTORY THE FROZEN TEXT ACTUALLY CONTAINS.**  An earlier version varied only the
    // WORK dir — and this cell's frozen message carries `-m '{{in:lgc10}}'`, i.e. an INPUT path under
    // the golden ROOT, so changing the work dir exercised nothing about the substitution that matters.
    // An adversarial review caught that.  The ROOT is what must move, and `clone_tree` already does it.
    //
    // (1a) From a CLONED golden tree at a different absolute path — the real "frozen here, verifies
    //      there" question.
    {
        let elsewhere = clone_tree("w13-elsewhere");
        assert_ne!(elsewhere, root, "the clone must be at a DIFFERENT path or this proves nothing");
        let (idx2, _) = golden::load_index(&elsewhere.join("INDEX.json")).expect("load the clone");
        let spec2 = idx2.cells.iter().find(|c| c.id == spec.id).expect("the cell in the clone").clone();
        let w = work("w13-elsewhere-run");
        let (v, report) = verify_cell(Path::new(BIN), &elsewhere, &spec2, &w);
        assert!(
            v.is_ok(),
            "a path-normalised cell must verify from a golden tree at a DIFFERENT absolute path \
             (here {}): {v}",
            elsewhere.display()
        );
        assert!(report.contains("refusal: exit 1 frozen"), "{report}");
        let _ = std::fs::remove_dir_all(&elsewhere);
        let _ = std::fs::remove_dir_all(&w);
    }

    // (1b) ...and from two work dirs whose names differ in more than a pid, which covers a SINK path
    //      appearing in a future normalised cell's text even though this one's does not.
    for tag in ["w13-alpha-aaaaaaaaaaaa", "w13-b"] {
        let w = work(tag);
        let (v, report) = verify_cell(Path::new(BIN), &root, &spec, &w);
        assert!(
            v.is_ok(),
            "a path-normalised cell must verify from ANY work dir (here {}): {v}",
            w.display()
        );
        assert!(report.contains("refusal: exit 1 frozen"), "{report}");
        let _ = std::fs::remove_dir_all(&w);
    }

    // (1c) ★ The STRONGEST evidence, and it is free because it is already how the tier runs: this very
    //      cell is verified by BOTH `evolmoves golden verify` (whose default `--index` is RELATIVE, so
    //      the input renders to `rust/tests/golden/inputs/…`) AND by this cargo test (whose root is
    //      `CARGO_MANIFEST_DIR`, so it renders ABSOLUTE) — two DIFFERENT rendered forms, one set of
    //      frozen bytes.  That is a property no single-process test can demonstrate, so it is asserted
    //      here as the relationship between the two: the frozen text must contain neither form.
    {
        let cell = load_cell(&root, &spec).expect("load");
        let a = cell.artifacts.iter().find(|a| a.layer == "stderr.txt").expect("layer");
        let frozen = std::fs::read_to_string(root.join(a.file.clone().unwrap())).expect("frozen bytes");
        assert!(frozen.contains("{{in:lgc10}}"), "the frozen text must be in TOKEN form: {frozen}");
        assert!(
            !frozen.contains(&root.to_string_lossy().to_string()),
            "no ABSOLUTE form may survive: {frozen}"
        );
        assert!(
            !frozen.contains("rust/tests/golden/inputs/"),
            "and no RELATIVE form either — `golden verify`'s default index is relative, so a frozen \
             relative path would make the two drivers disagree: {frozen}"
        );
    }

    // (2) THE CONTROL: strip the declaration and the same cell must FAIL — proving the pass above is
    //     caused by the normalisation.  The frozen bytes hold the TOKEN, so comparing them against a
    //     raw run (which holds this machine's absolute path) is exactly the mismatch.
    let mut bare = spec.clone();
    bare.normalize.clear();
    let w = work("w13-control");
    match verify_cell(Path::new(BIN), &root, &bare, &w).0 {
        Verdict::EngineChanged { layer, detail, .. } => {
            // ⚠ MEASURED: it breaks at `non-vacuity`, NOT at `stderr.txt`, and the reason is a genuine
            // interaction worth recording.  `stderr.txt` is `recorded`, so a byte difference there is
            // informational BY DESIGN (W1-2) — it is the CONTENT needle naming the token that fails,
            // against raw text carrying this machine's absolute path instead.  That is the stronger
            // failure of the two: it says the cell's own assertion stopped holding, not merely that
            // some bytes moved.
            assert_eq!(
                layer, "non-vacuity",
                "the control must break where the cell's ASSERTION lives; a recorded layer's byte \
                 difference is informational by design"
            );
            assert!(
                detail.contains("{{in:lgc10}}"),
                "the report must name the TOKEN needle that is absent from un-normalised text: {detail}"
            );
        }
        other => panic!(
            "WITHOUT the `normalize` declaration this cell must FAIL — if it passes, the frozen bytes \
             contain no path and this test is vacuous.  Got {}:\n{other}",
            other.class()
        ),
    }
    let _ = std::fs::remove_dir_all(&w);
}

/// ★ **R-D: a NAMED DIAGNOSTIC — does the binary verifying these cells share the profile that minted
/// them?**  Reported, never folded into pass/fail, and the distinction is the whole design.
///
/// The cells were minted by a `--release --features cli` binary, and `BuildInfo` records the release
/// profile knobs INCLUDING `debug_assertions`, which this repo records as load-bearing (Batch C ⑨
/// converted two release-only `debug_assert!`s to `assert!` precisely because the two builds were not
/// equivalent).  ⚠ MEASURED: the two profiles do not even run the same cargo test SET — there is a
/// `#[cfg(all(test, debug_assertions))]` case in `engine/topology/carried_clv.rs` — and CI ran a DEBUG
/// `cargo test` until 2026-11-23, so `golden_*.rs` spawned a DEBUG binary against release-minted cells
/// for months.  The tier was green throughout, so the profile is EMPIRICALLY neutral here.
///
/// ⛔ Which is exactly why this must be a DIAGNOSTIC and not an assertion.  The provenance block is
/// deliberately excluded from the comparison (see `cli::build_info`): folding it in would turn the tier
/// red on every rustc bump or profile change, and the natural response to a red frozen tier is a mass
/// regen — the rubber stamp the freeze exists to prevent.  So this test PRINTS the differing fields and
/// passes; what it buys is that a profile divergence is visible in the log instead of being a fact
/// nobody can see.
#[test]
fn the_golden_cells_were_minted_under_this_profile() {
    let (idx, root) = load();
    let here = evolmoves::cli::build_info::BuildInfo::current();
    let mut mismatched: Vec<String> = Vec::new();
    let mut checked = 0usize;
    for spec in idx.cells.iter().filter(|c| c.family == "mcmc" || c.family == "cli") {
        let Ok(cell) = load_cell(&root, spec) else { continue };
        checked += 1;
        let m = cell.build.profile.clone();
        if m.name != here.profile.name || m.debug_assertions != here.profile.debug_assertions {
            mismatched.push(format!(
                "{}: minted under profile {:?} (debug_assertions {}), verifying under {:?} \
                 (debug_assertions {})",
                spec.id, m.name, m.debug_assertions, here.profile.name, here.profile.debug_assertions
            ));
        }
    }
    assert!(checked > 0, "no artifact-family cell loaded; this diagnostic would report nothing");
    if mismatched.is_empty() {
        eprintln!(
            "golden profile diagnostic: all {checked} artifact cell(s) were minted under the profile \
             now verifying them ({}, debug_assertions {})",
            here.profile.name, here.profile.debug_assertions
        );
    } else {
        eprintln!(
            "⚠ golden profile DIAGNOSTIC (not a failure — the provenance block is deliberately excluded \
             from pass/fail): {} of {checked} cell(s) were minted under a DIFFERENT cargo profile than \
             the binary verifying them.  The tier is green, so the profile is empirically neutral; this \
             line exists so that stops being invisible.  Run the golden jobs as `cargo test --release \
             --features cli` to match the mint.\n  {}",
            mismatched.len(),
            mismatched.join("\n  ")
        );
    }
}

/// ⛔ **`check_index_sync` must not treat a `kernel` cell as un-loadable.**
///
/// ★ This control exists because tightening that function's error path — a correct fix for a REAL
/// false-orphan report — broke all 24 `kernel` cells at once and turned the whole tier INDEX DESYNC.
/// A kernel cell's file is a `KernelCell` (`probe`/`oracle`/`derivation`), not a `GoldenCell`
/// (`argv`/`artifacts`), so the `mcmc` loader can never parse one; the former blanket `if let Ok(cell)`
/// skip was LOAD-BEARING and nothing wrote that down.  This is the T-15 shape — broadening a guard's
/// predicate is a behaviour change for EVERY row — caught only because a completeness critic re-measured
/// the tree AFTER the remediation rather than before it.
///
/// Asserted at the level that matters: the committed index, in sync, with the kernel family present.
#[test]
fn index_sync_is_clean_with_every_family_present_including_kernel() {
    let (idx, root) = load();
    let kernel = idx.cells.iter().filter(|c| c.family == "kernel").count();
    assert!(
        kernel >= 24,
        "this control is about the KERNEL family's different cell schema; found {kernel} kernel cells"
    );
    let v = check_index_sync(&root, &idx);
    assert!(
        v.is_ok(),
        "INDEX ↔ filesystem sync must be clean with all families present.  A kernel cell is loaded by \
         `verify_kernel_cell`, not `load_cell`, and freezes its values INLINE, so it references no \
         sibling artifact file — reporting it as un-loadable is a harness defect, not a fixture one.\n{v}"
    );
}

/// ⛔ **A `golden regen` of a DECLARED-NARROWING cell must still LOAD.**
///
/// ★ This control exists because the first version of the increment failed it, and the failure mode was
/// the nastiest kind: `write_cell`'s Regen arm decays provenance to `"rust-regen"` **by design**, while
/// `load_cell`'s narrowing branch demanded exactly `"native-self"` — so a regen wrote a fixture the
/// verifier then refused as GOLDEN UNTRUSTED, permanently, with no route back but hand-editing. Nothing
/// else in the tier would have caught it: a regen is a post-retirement operation nobody exercises until
/// they need it, which is the worst moment to discover the path is broken.
///
/// The rule is now stated as the thing that must never be true — a narrowing's exit code must not be
/// REFERENCE-certified — which both a mint (`native-self`) and a regen (`rust-regen`) satisfy.
#[test]
fn a_regen_of_a_declared_narrowing_cell_still_loads() {
    let root = clone_tree("regen-narrowing");
    let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
    let spec = idx
        .cells
        .iter()
        .find(|c| c.id == "mcmc/narrow-replica-masco-adapt-interval")
        .expect("the declared-narrowing demo cell")
        .clone();
    let prior = load_cell(&root, &spec).expect("the committed cell must load");
    assert!(prior.minted.declared_narrowing.is_some(), "the fixture under test must BE a narrowing");

    let w = work("regen-narrowing");
    let run = golden::run_cell(Path::new(BIN), &root, &spec, &w).expect("run");
    let written = golden::write_cell(
        &root,
        &spec,
        &run,
        golden::WriteMode::Regen {
            reason: "control: prove a regen of a narrowing cell is still loadable".into(),
            git_sha: "test".into(),
            date: "2026-11-23".into(),
        },
        Some(&prior),
    )
    .expect("the regen itself must succeed");
    assert_eq!(written.minted.oracle, "rust-regen", "a regen decays the oracle, as designed");
    assert!(
        written.minted.declared_narrowing.is_some(),
        "a regen must CARRY the narrowing forward — it does not re-measure the reference, so dropping it \
         would silently convert a declared capability difference into an unexplained native answer"
    );
    // The point of the control: the written cell must be loadable.
    let reloaded = load_cell(&root, &spec).unwrap_or_else(|v| {
        panic!(
            "a regen of a declared-narrowing cell produced a fixture that CANNOT BE LOADED — the \
             provenance the writer stamps and the provenance the loader demands have diverged:\n{v}"
        )
    });
    assert_eq!(reloaded.minted.oracle, "rust-regen");
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&w);
}

/// ⛔ **`recorded` is an ALLOW-LIST, not a free choice** — the hole that would let a reference-certified
/// answer be un-frozen with one line of `layer_policy`.
///
/// `layer_policy` is deliberately outside `input_digest` (it states what is ASSERTED, not what was
/// ASKED), so there is no FIXTURE STALE to catch a change to it. Without the allow-list, flipping a
/// chain cell's `trace.tsv` to `recorded` plus one weak content check would take a TS-certified answer
/// out of byte comparison while `golden verify` still exited 0 — a silent re-baseline arriving through a
/// policy field instead of through `regen --reason`, where it would have left a record.
#[test]
fn a_chain_layer_cannot_be_silently_un_frozen_by_a_policy_flip() {
    let root = clone_tree("policy-unfreeze");
    let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
    let mut spec = idx.cells.iter().find(|c| c.id == "mcmc/base-dna").expect("cell").clone();
    spec.layer_policy.insert("trace.tsv".into(), "recorded".into());
    spec.require.content.push(golden::ContentCheck {
        check: "layer-min-lines".into(),
        layer: "trace.tsv".into(),
        at_least: 1,
        why: "a deliberately weak predicate: the attacker's cover story for un-freezing the trace".into(),
        ..Default::default()
    });
    let w = work("policy-unfreeze");
    match verify_cell(Path::new(BIN), &root, &spec, &w).0 {
        Verdict::GoldenUntrusted { reason, .. } => {
            assert!(reason.contains("may not be declared `recorded`"), "{reason}");
            assert!(reason.contains("re-baseline"), "the refusal must name what is really going on: {reason}");
        }
        other => panic!(
            "a chain layer flipped to `recorded` must be REFUSED, not quietly un-compared — got {}:\n{other}",
            other.class()
        ),
    }
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&w);
}

/// ★ The refusal SHAPE rule is wired into the LOADER, not only into the mint — proven against a REAL
/// committed cell rather than a synthetic spec.
///
/// Why this matters separately from the unit tests in `cli::golden`: `write_cell` and `load_cell` call
/// the same `check_spec_policy`, and the mint-side call is what stops a bad cell being written — but a
/// cell can also be weakened AFTER it is minted, by editing `INDEX.json` (which is not covered by the
/// cell's own sha256, and whose `require`/`layer_policy` are deliberately NOT in `input_digest`).  The
/// loader is therefore the backstop, and this asserts it fires with the full diagnosis.
#[test]
fn weakening_a_committed_refusal_cell_in_the_index_is_refused_at_load() {
    // (a) delete the mandatory panic guard.
    let (root, mut spec, _c) = refusal_cell_in("refusal-weaken-panic");
    spec.require.content.retain(|c| c.needle != "panicked at");
    let w = work("refusal-weaken-panic");
    match verify_cell(Path::new(BIN), &root, &spec, &w).0 {
        Verdict::GoldenUntrusted { reason, .. } => {
            assert!(reason.contains("panicked at"), "{reason}");
            assert!(reason.contains("a clean deferral and a crash"), "{reason}");
        }
        other => panic!("expected GOLDEN UNTRUSTED, got {}:\n{other}", other.class()),
    }
    // (b) flip the exit code to `recorded`, i.e. stop comparing the one unambiguous layer.
    let (root2, mut spec2, _c2) = refusal_cell_in("refusal-weaken-policy");
    spec2.layer_policy.insert("exit-code".into(), "recorded".into());
    let w2 = work("refusal-weaken-policy");
    match verify_cell(Path::new(BIN), &root2, &spec2, &w2).0 {
        Verdict::GoldenUntrusted { reason, .. } => assert!(reason.contains("must stay `frozen`"), "{reason}"),
        other => panic!("expected GOLDEN UNTRUSTED, got {}:\n{other}", other.class()),
    }
    for d in [&root, &w, &root2, &w2] {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// ★ The declared-narrowing cell's SECOND half: it must carry the honest provenance AND the measured
/// reference code, and the cell is explicitly temporary.  Pinned so a future reader cannot mistake it
/// for a parity cell, and so the register of narrowings is countable at the cargo level.
#[test]
fn declared_narrowings_are_a_countable_list_with_an_honest_provenance() {
    let (idx, root) = load();
    let mut narrowed: Vec<(&str, String)> = Vec::new();
    for spec in idx.cells.iter().filter(|c| c.family == "mcmc") {
        let cell = load_cell(&root, spec).unwrap_or_else(|v| panic!("{v}"));
        if let Some(n) = &cell.minted.declared_narrowing {
            assert!(spec.is_refusal(), "{}: a narrowing is a statement about a REFUSAL", spec.id);
            // ⚠ Compared against the cell's OWN declared code, never a literal: an earlier version
            // hardcoded "1", which is vacuous for any refusal cell that exits anything else — the T-7
            // shape (an assertion that cannot fail for the case it is written about) inside the gate
            // that exists to keep this register honest.
            let native = spec.wanted_exit().to_string();
            assert!(
                !n.ts_exit_code.is_empty() && n.ts_exit_code != native,
                "{}: the recorded reference code {:?} must be the MEASURED one and must DIFFER from this \
                 cell's own declared native code ({native}), or the declaration asserts nothing",
                spec.id,
                n.ts_exit_code
            );
            assert_eq!(
                n.ts_exit_code, "0",
                "{}: a DECLARED NARROWING means the reference RUNS the configuration, i.e. exits 0.  A \
                 non-zero reference code means BOTH tiers refuse with different codes — a faithfulness \
                 question in its own right, not a capability loss, and the writer refuses to file it as \
                 one.",
                spec.id
            );
            assert!(
                n.why.contains("MEASURED"),
                "{}: a narrowing's justification must record what was MEASURED about the reference, not \
                 what was assumed",
                spec.id
            );
            narrowed.push((&spec.id, n.ts_exit_code.clone()));
        }
    }
    // ★ The expected count is DECLARED here on purpose, and asserted in BOTH directions.  Adding a
    // declared narrowing therefore requires an explicit edit to this number — which IS the visibility
    // the register exists for — and silently DROPPING one fails too, so the list cannot shrink by
    // accident either (a removed narrowing is either a ported capability, which deserves a note, or a
    // lost record of one).
    //
    // ⛔ Not a budget.  Under the no-capability-losses directive every entry is W6.B work and every
    // entry is temporary by construction: when its capability is ported the cell's exit code moves and
    // the cell fails at its `exit-code` layer.  A rising number is a fact to look at, not a quota.
    const DECLARED_NARROWINGS_EXPECTED: usize = 2;
    assert_eq!(
        narrowed.len(),
        DECLARED_NARROWINGS_EXPECTED,
        "the declared-narrowing register has {} entr{}, the expected count is {DECLARED_NARROWINGS_EXPECTED}: \
         {narrowed:?}.  Update the constant AND say which capability the new entry is waiting on — or, \
         if one disappeared, record whether it was ported or merely dropped.",
        narrowed.len(),
        if narrowed.len() == 1 { "y" } else { "ies" }
    );
    eprintln!(
        "golden: {} DECLARED NARROWING cell(s) (native refuses, reference runs): {}",
        narrowed.len(),
        narrowed.iter().map(|(id, c)| format!("{id} (reference exits {c})")).collect::<Vec<_>>().join(", ")
    );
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
    let (v, _report) = verify_cell(Path::new(BIN), &root, &spec, &w);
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
    match verify_cell(Path::new(BIN), &root, &spec, &w).0 {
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
    match verify_cell(Path::new(BIN), &root, &spec, &w).0 {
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

/// ★★ **W2-2 — the wasm-tier harness must import NO TypeScript kernel module.**
///
/// `scripts/wasm-tier/verify.mjs` is the wasm tier's oracle AFTER the TS kernel is deleted: it feeds the
/// native binary's own resolved engine question to the WASM build and compares the trajectory digest
/// against a frozen golden cell.
///
/// ⛔ **If it imported the TS kernel it would be the very thing it replaces** — and it would stop working
/// on precisely the day it is most needed, with the breakage surfacing as a module-not-found error long
/// after anyone remembers why. Its own header asserts "imports NO `ts/` kernel module, by construction";
/// this is what makes that a checked fact rather than a comment.
///
/// ⚠ **Needles assembled at runtime**, for the same reason the sibling scanner does it: a source-text
/// guard stated plainly in the text it guards trips on itself. (That sibling's first version did exactly
/// that.)
///
/// ⚠ **Scoped to the KERNEL, not to all of `ts/`.** The harness may legitimately reference a `ts/` PATH in
/// prose — its header explains why `ts/ledger/kernel-provenance.generated.ts` cannot serve as the
/// staleness record. What must not appear is an `import`/`require` of a kernel module.
#[test]
fn the_wasm_tier_harness_imports_no_typescript_kernel() {
    const HARNESS: &str = include_str!("../../scripts/wasm-tier/verify.mjs");
    const WRITER: &str = include_str!("../../scripts/wasm-tier/write-provenance.mjs");

    // An import/require whose specifier reaches into `ts/`.  Assembled so this file does not match.
    let import_forms: Vec<String> = [("imp", "ort"), ("requ", "ire")]
        .iter().map(|(a, b)| format!("{a}{b}")).collect();
    let ts_specifiers: Vec<String> = ["'../../ts/", "\"../../ts/", "'../ts/", "\"../ts/", "'./ts/", "\"./ts/"]
        .iter().map(|s| s.to_string()).collect();

    for (label, src) in [("verify.mjs", HARNESS), ("write-provenance.mjs", WRITER)] {
        for line in src.lines() {
            // Only statement lines, not prose: a doc line mentioning a path is fine and is EXPECTED
            // (the header explains why the gitignored TS provenance file cannot be used).
            let t = line.trim_start();
            if t.starts_with('*') || t.starts_with("//") || t.starts_with("/*") {
                continue;
            }
            if import_forms.iter().any(|k| t.contains(k.as_str()))
                && ts_specifiers.iter().any(|s| line.contains(s.as_str()))
            {
                panic!(
                    "{label} imports a TypeScript module:\n    {line}\n\
                     This harness IS the wasm tier's post-retirement oracle. Importing `ts/` makes it die \
                     with the kernel it was built to outlive."
                );
            }
        }
    }

    // Non-vacuity: the scanner must actually be reading the files, or the loop above is vacuous for
    // any reason (a renamed path, an empty include).  Both carry their own name in the header.
    assert!(HARNESS.contains("wasm-tier"), "the harness source did not load");
    assert!(WRITER.contains("provenance"), "the writer source did not load");
    // And it must see real import statements, or the `import_forms` needle has drifted and would never
    // match a BAD line either.
    let imports_seen = HARNESS.lines().filter(|l| {
        let t = l.trim_start();
        !t.starts_with('*') && !t.starts_with("//") && import_forms.iter().any(|k| t.contains(k.as_str()))
    }).count();
    assert!(imports_seen >= 3, "the import scanner found only {imports_seen} import statements — the needle has drifted");
}
