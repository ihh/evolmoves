//! `evolmoves golden {verify,mint,regen}` — the golden-fixture harness driver.
//!
//! The same three operations the cargo integration test (`rust/tests/golden_mcmc.rs`) performs, exposed
//! on the CLI so the freeze can be checked outside cargo (CI, a release artifact) and so minting has a
//! single Rust-side writer.  All the logic lives in `evolmoves::cli::golden`; this module is argv glue
//! plus the four-way exit discipline.
//!
//! Exit codes: `0` all OK (or a DECLARED known defect) · `1` ENGINE CHANGED · `2` FIXTURE STALE ·
//! `3` INDEX DESYNC · `4` GOLDEN UNTRUSTED · `5` ENGINE INACCURATE · `6` KNOWN DEFECT RESOLVED.
//! Distinct codes so a script cannot tally a changed question as a regression — and so the `kernel`
//! family's "wrong against an independent high-precision reference" can never be confused with the
//! `mcmc` family's "the answer moved", whose correct responses are opposite (the first must NEVER be
//! regenerated away).

#[allow(unused_imports)]
use crate::*;

use evolmoves::cli::golden::{
    self, load_index, run_cell, verify_cell, write_cell, CellSpec, GoldenIndex, Verdict, WriteMode,
};
use evolmoves::cli::golden_probes::{self as probes, OracleBundle};
use std::path::{Path, PathBuf};

pub(crate) fn run(cmd: Cmd) {
    let Cmd::Golden { action } = cmd else { unreachable!() };
    // ★ The golden tier IS the Audit tier, by definition: `run_cell` prepends `--reproducible` to every
    // spawn, because a Throughput float is not a cross-tier fact.  Force the PARENT process into Audit
    // too, so the `BuildInfo` recorded at mint says `exec_mode: "Audit"` and matches what was actually
    // run.  Without this, `evolmoves golden mint` (no global `--reproducible`) would stamp
    // `"Throughput"` into a cell whose artifacts came from an Audit run — and the cell would then be
    // correctly but confusingly refused at load as GOLDEN UNTRUSTED.
    evolmoves::numerics::detgemm::set_reproducible(true);
    match action {
        GoldenCmd::Verify { index, filter } => verify(&index, filter.as_deref()),
        GoldenCmd::Mint {
            index,
            cell,
            ts_output,
            ts_trace,
            ts_layer,
            gate,
            cross_check,
            ts_stderr_needle,
            declared_narrowing,
            git_sha,
            date,
        } => {
            // ★ `--ts-output` / `--ts-trace` are SHORTHANDS for the two layers they always meant, so
            // there is one code path for reference bytes rather than two that can drift.
            let mut specs: Vec<String> = Vec::new();
            if let Some(p) = ts_output {
                specs.push(format!("out.sto={p}"));
            }
            if let Some(p) = ts_trace {
                specs.push(format!("trace.tsv={p}"));
            }
            specs.extend(ts_layer);
            mint(
                &index,
                &cell,
                &specs,
                &gate,
                cross_check,
                ts_stderr_needle,
                declared_narrowing,
                &git_sha,
                &date,
            )
        }
        GoldenCmd::Regen { index, cell, reason, git_sha, date } => {
            regen(&index, &cell, &reason, &git_sha, &date)
        }
        GoldenCmd::MintKernel { index, cell, oracle, motivated_by, git_sha, date } => {
            mint_kernel(&index, &cell, &oracle, &motivated_by, &git_sha, &date)
        }
    }
}

/// The exit code for a verdict class.  Distinct per class — the whole design rests on a stale fixture
/// and a regression being impossible to confuse.
fn code(v: &Verdict) -> i32 {
    match v {
        Verdict::Ok => 0,
        Verdict::EngineChanged { .. } => 1,
        Verdict::FixtureStale { .. } => 2,
        Verdict::IndexDesync { .. } => 3,
        Verdict::GoldenUntrusted { .. } => 4,
        // ⛔ Its OWN code, because its correct response is the OPPOSITE of ENGINE CHANGED's: never
        // regen.  A shared code would let a script (or a human) treat "wrong" as "moved".
        Verdict::EngineInaccurate { .. } => 5,
        // A DECLARED, tracked, counted failure — printed loudly, but not red forever.
        Verdict::KnownDefect { .. } => 0,
        // The declaration is now the lie: hard failure until it is removed.
        Verdict::KnownDefectResolved { .. } => 6,
    }
}

/// The repository root, derived from the golden ROOT (`<repo>/rust/tests/golden`).  Needed because a
/// kernel cell's `derivation.generator` is a REPO-RELATIVE path whose sha256 is re-hashed at load.
fn repo_root_of(golden_root: &Path) -> PathBuf {
    golden_root.join("..").join("..").join("..")
}

fn load(index: &str) -> (GoldenIndex, PathBuf) {
    load_index(Path::new(index)).unwrap_or_else(|e| die(format!("golden: {e}")))
}

fn bin_path() -> PathBuf {
    // Verify by spawning THIS binary: the frozen artifact is the CLI's output, so the CLI — including
    // every layer of arg/config glue — is what must be exercised, not an in-process engine call.
    std::env::current_exe().unwrap_or_else(|e| die(format!("golden: current_exe: {e}")))
}

/// A deterministic per-cell scratch directory under the system temp dir.  No `tempfile` dependency;
/// the path is derived from the cell id + the pid so concurrent runs cannot collide.
fn workdir(id: &str) -> PathBuf {
    let safe: String = id.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
    let d = std::env::temp_dir().join(format!("evm-golden-{safe}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap_or_else(|e| die(format!("golden: mkdir {}: {e}", d.display())));
    d
}

fn verify(index: &str, filter: Option<&str>) {
    let (idx, root) = load(index);
    let bin = bin_path();
    let mut worst = 0;
    // INDEX ↔ filesystem set equality FIRST: a deleted cell must fail, not pass with fewer cells.
    let sync = golden::check_index_sync(&root, &idx);
    if !sync.is_ok() {
        eprintln!("{sync}");
        worst = worst.max(code(&sync));
    }
    let mut tally: std::collections::BTreeMap<&str, usize> = Default::default();
    let mut recorded_differs = 0usize;
    for spec in &idx.cells {
        if let Some(f) = filter {
            if !spec.id.contains(f) {
                continue;
            }
        }
        // ★ Dispatched by the PRESENCE of a `probe` block: a kernel cell is verified IN PROCESS
        // against a frozen high-precision reference (no spawn at all), an mcmc cell by spawning the
        // binary and comparing artifact bytes.
        let (v, report) = if spec.probe.is_some() {
            probes::verify_kernel_cell(&root, &repo_root_of(&root), spec)
        } else {
            let work = workdir(&spec.id);
            let r = verify_cell(&bin, &root, spec, &work);
            let _ = std::fs::remove_dir_all(&work);
            r
        };
        *tally.entry(v.class()).or_default() += 1;
        // A `recorded` layer whose bytes moved is INFORMATION, never a verdict (W1-2) — but it is
        // COUNTED, so "every refusal message in the repo drifted" cannot hide in per-cell prose.
        recorded_differs += report.matches("recorded-differs:").count();
        // The fraction-of-bound is printed on a PASS as well, so degradation is visible as
        // "now at 0.47 of bound" rather than flipping silently from pass to fail.
        let suffix = if report.is_empty() { String::new() } else { format!("  {report}") };
        if v.is_ok() {
            println!("ok       {}{suffix}", spec.id);
        } else if v.is_declared_defect() {
            println!("DECLARED {}  [{}]{suffix}", spec.id, v.class());
            eprintln!("{v}\n");
        } else {
            println!("FAIL     {}  [{}]{suffix}", spec.id, v.class());
            eprintln!("{v}\n");
            worst = worst.max(code(&v));
        }
    }
    let summary: Vec<String> = tally.iter().map(|(k, n)| format!("{k}={n}")).collect();
    println!("golden verify: {}", summary.join(" "));
    // Printed only when non-zero, so the summary of a clean run is unchanged.
    if recorded_differs > 0 {
        println!(
            "golden verify: {recorded_differs} RECORDED layer(s) differ from their frozen bytes — \
             informational, not a verdict (they are asserted by their content predicates, re-measured \
             above).  A rising count means refusal messages are drifting; re-mint when that is intended."
        );
    }
    if worst != 0 {
        exit(worst);
    }
}

fn spec_of<'a>(idx: &'a GoldenIndex, id: &str) -> &'a CellSpec {
    idx.cells.iter().find(|c| c.id == id).unwrap_or_else(|| {
        die(format!(
            "golden: no cell {id:?} in the index.  Declared: {}",
            idx.cells.iter().map(|c| c.id.as_str()).collect::<Vec<_>>().join(", ")
        ))
    })
}

#[allow(clippy::too_many_arguments)]
fn mint(
    index: &str,
    cell: &str,
    ts_layer_specs: &[String],
    gate: &str,
    cross_check: Vec<String>,
    ts_stderr_needle: Vec<String>,
    declared_narrowing: Option<String>,
    git_sha: &str,
    date: &str,
) {
    let (idx, root) = load(index);
    let spec = spec_of(&idx, cell);
    // ★ The SAME `probe`-presence dispatch `verify` uses — see `regen` below for why routing a kernel
    // cell into this family's loader is a correctness problem and not a cosmetic one.
    if spec.probe.is_some() {
        die(probes::mint_refused_for_kernel_cell(&spec.id));
    }
    let bin = bin_path();
    let work = workdir(&spec.id);
    let run = run_cell(&bin, &root, spec, &work).unwrap_or_else(|e| die(format!("golden mint: {e}")));
    let mut ts_layers: std::collections::BTreeMap<String, Vec<u8>> = Default::default();
    for s in ts_layer_specs {
        let (layer, path) = s.split_once('=').unwrap_or_else(|| {
            die(format!("golden mint: --ts-layer expects <layer>=<file>, got {s:?}"))
        });
        let bytes = std::fs::read(path)
            .unwrap_or_else(|e| die(format!("golden mint: read --ts-layer {layer} from {path}: {e}")));
        if ts_layers.insert(layer.to_string(), bytes).is_some() {
            die(format!("golden mint: reference bytes for layer {layer:?} were supplied twice"));
        }
    }
    // The PRIOR cell, if any, so a re-mint carries its history forward.
    let prior = golden::load_cell(&root, spec).ok();
    let written = write_cell(
        &root,
        spec,
        &run,
        WriteMode::Mint {
            ts_layers,
            gate_at_mint: gate.to_string(),
            cross_checks: cross_check,
            ts_stderr_needles: ts_stderr_needle,
            declared_narrowing,
            git_sha: git_sha.to_string(),
            date: date.to_string(),
        },
        prior.as_ref(),
    )
    .unwrap_or_else(|e| die(format!("golden mint: {e}")));
    let _ = std::fs::remove_dir_all(&work);
    report(&written);
}

fn regen(index: &str, cell: &str, reason: &str, git_sha: &str, date: &str) {
    let (idx, root) = load(index);
    let spec = spec_of(&idx, cell);
    // ⛔ Dispatch on the PRESENCE of a `probe` block, exactly as `verify` does.  Without this a
    // `golden regen --cell kernel/...` was handed to the `mcmc` loader and refused with "the cell file
    // does not parse: missing field `argv`" — exit 1, so nothing was ever blessed, but the message
    // asserted a FALSE fact (the cell parses; it reached the wrong parser) and said nothing about the
    // real reason the path is absent.  Pattern 8 inside the mechanism that exists to stop a wrong
    // answer being blessed; §7.4 of `doc/findings/absolute-reference-tier-2026-11-19.md`.
    if spec.probe.is_some() {
        die(probes::regen_refused_for_kernel_cell(&spec.id));
    }
    let bin = bin_path();
    let prior = golden::load_cell(&root, spec).unwrap_or_else(|v| die(format!("golden regen: {v}")));
    let work = workdir(&spec.id);
    let run = run_cell(&bin, &root, spec, &work).unwrap_or_else(|e| die(format!("golden regen: {e}")));
    let written = write_cell(
        &root,
        spec,
        &run,
        WriteMode::Regen { reason: reason.to_string(), git_sha: git_sha.to_string(), date: date.to_string() },
        Some(&prior),
    )
    .unwrap_or_else(|e| die(format!("golden regen: {e}")));
    let _ = std::fs::remove_dir_all(&work);
    eprintln!(
        "note: cell {} RE-BASELINED — minted.oracle is now \"rust-regen\" (no longer TS-certified) and \
         history[] has {} entr{}.",
        written.id,
        written.history.len(),
        if written.history.len() == 1 { "y" } else { "ies" }
    );
    report(&written);
}

fn report(c: &evolmoves::cli::golden::GoldenCell) {
    println!("cell      {}", c.id);
    println!("oracle    {}", c.minted.oracle);
    println!("gate      {}", c.minted.gate_at_mint);
    println!("question  {}", c.question.input_digest);
    for a in &c.artifacts {
        println!("  {:<18} {} ({} bytes, certified_by={})", a.layer, a.sha256, a.bytes, a.certified_by);
    }
    println!("counters  {}", c.minted.non_vacuity_at_mint);
    if let Some(e) = c.question.expect_exit {
        println!("exit      {e} (DECLARED)");
    }
    if !c.minted.ts_stderr_needles.is_empty() {
        println!(
            "ref-needles {} measured in the reference's own stderr (recorded, NOT byte-certified):",
            c.minted.ts_stderr_needles.len()
        );
        for n in &c.minted.ts_stderr_needles {
            println!("  · {n}");
        }
    }
    if let Some(n) = &c.minted.declared_narrowing {
        println!("⚠ DECLARED NARROWING — the reference exits {} here, the native tier refuses.", n.ts_exit_code);
        println!("  why: {}", n.why);
    }
}

/// `golden mint-kernel` — freeze a HIGH-PRECISION reference cell from a generator bundle.
///
/// The bundle comes from `scripts/golden/reference/kernel_oracles.py` (mpmath, generation-time only).
/// Every safeguard lives in [`probes::write_kernel_cell`], which refuses a mint whose engine value is
/// outside the bound, whose generator sha256 does not match the file on disk, whose frozen value
/// violates its own declared structural invariants, or whose written cell cannot be LOADED back.
fn mint_kernel(index: &str, cell: &str, oracle: &str, motivated_by: &str, git_sha: &str, date: &str) {
    let (idx, root) = load(index);
    let spec = spec_of(&idx, cell);
    let txt = std::fs::read_to_string(oracle)
        .unwrap_or_else(|e| die(format!("golden mint-kernel: read --oracle {oracle}: {e}")));
    let bundle: OracleBundle = serde_json::from_str(&txt)
        .unwrap_or_else(|e| die(format!("golden mint-kernel: parse {oracle}: {e}")));
    let written = probes::write_kernel_cell(
        &root,
        &repo_root_of(&root),
        spec,
        &bundle,
        git_sha,
        date,
        motivated_by,
    )
    .unwrap_or_else(|e| die(format!("golden mint-kernel: {e}")));
    println!("cell       {}", written.id);
    println!("probe      {} {}", written.question.probe, written.question.params);
    println!("oracle     {} @ dps {} (hi {})", written.oracle.method, written.oracle.dps, written.oracle.dps_hi);
    println!("generator  {} sha256 {}", written.derivation.generator, written.derivation.generator_sha256);
    println!("bound      {:?}", written.oracle.bound);
    println!("values     {} frozen, invariants [{}]", written.oracle.values_dec.len(), written.oracle.invariants.join(", "));
    for r in &written.oracle.cross_checks {
        println!("cross      {} @dps={} ({} sig figs, {} disagreements)", r.method, r.dps, r.sig_digits, r.disagreements.len());
    }
    println!(
        "engine     worst {:.3} of bound @ {} [{}] (err {:.3e}, allowed {:.3e})",
        written.engine_at_mint.worst_fraction_of_bound.unwrap_or(f64::INFINITY),
        written.engine_at_mint.worst_index,
        written.engine_at_mint.worst_label,
        written.engine_at_mint.worst_abs_error,
        written.engine_at_mint.worst_allowed
    );
    if let Some(k) = &written.known_defect {
        println!("⚠ DECLARED KNOWN DEFECT  {}  (tracked as: {})", k.id, k.tracked_as);
    }
}
