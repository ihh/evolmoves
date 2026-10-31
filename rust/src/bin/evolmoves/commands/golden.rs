//! `evolmoves golden {verify,mint,regen}` — the golden-fixture harness driver.
//!
//! The same three operations the cargo integration test (`rust/tests/golden_mcmc.rs`) performs, exposed
//! on the CLI so the freeze can be checked outside cargo (CI, a release artifact) and so minting has a
//! single Rust-side writer.  All the logic lives in `evolmoves::cli::golden`; this module is argv glue
//! plus the four-way exit discipline.
//!
//! Exit codes: `0` all OK · `1` ENGINE CHANGED · `2` FIXTURE STALE · `3` INDEX DESYNC · `4` GOLDEN
//! UNTRUSTED.  Distinct codes so a script cannot tally a changed question as a regression.

#[allow(unused_imports)]
use crate::*;

use evolmoves::cli::golden::{
    self, load_index, run_cell, verify_cell, write_cell, CellSpec, GoldenIndex, Verdict, WriteMode,
};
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
        GoldenCmd::Mint { index, cell, ts_output, ts_trace, gate, cross_check, git_sha, date } => {
            mint(&index, &cell, &ts_output, ts_trace.as_deref(), &gate, cross_check, &git_sha, &date)
        }
        GoldenCmd::Regen { index, cell, reason, git_sha, date } => {
            regen(&index, &cell, &reason, &git_sha, &date)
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
    }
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
    for spec in &idx.cells {
        if let Some(f) = filter {
            if !spec.id.contains(f) {
                continue;
            }
        }
        let work = workdir(&spec.id);
        let v = verify_cell(&bin, &root, spec, &work);
        let _ = std::fs::remove_dir_all(&work);
        *tally.entry(v.class()).or_default() += 1;
        if v.is_ok() {
            println!("ok       {}", spec.id);
        } else {
            println!("FAIL     {}  [{}]", spec.id, v.class());
            eprintln!("{v}\n");
            worst = worst.max(code(&v));
        }
    }
    let summary: Vec<String> = tally.iter().map(|(k, n)| format!("{k}={n}")).collect();
    println!("golden verify: {}", summary.join(" "));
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
    ts_output: &str,
    ts_trace: Option<&str>,
    gate: &str,
    cross_check: Vec<String>,
    git_sha: &str,
    date: &str,
) {
    let (idx, root) = load(index);
    let spec = spec_of(&idx, cell);
    let bin = bin_path();
    let work = workdir(&spec.id);
    let run = run_cell(&bin, &root, spec, &work).unwrap_or_else(|e| die(format!("golden mint: {e}")));
    let ts_out = std::fs::read(ts_output)
        .unwrap_or_else(|e| die(format!("golden mint: read --ts-output {ts_output}: {e}")));
    let ts_tr = ts_trace.map(|p| {
        std::fs::read(p).unwrap_or_else(|e| die(format!("golden mint: read --ts-trace {p}: {e}")))
    });
    if spec.layers.iter().any(|l| l == "trace.tsv") && ts_tr.is_none() {
        die("golden mint: this cell freezes the trace.tsv layer, so --ts-trace is required".to_string());
    }
    // The PRIOR cell, if any, so a re-mint carries its history forward.
    let prior = golden::load_cell(&root, spec).ok();
    let written = write_cell(
        &root,
        spec,
        &run,
        WriteMode::Mint {
            ts_output: ts_out,
            ts_trace: ts_tr,
            gate_at_mint: gate.to_string(),
            cross_checks: cross_check,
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
}
