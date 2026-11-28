//! ★ **W5-1 — `evolmoves simulate`, the deterministic provenanced generator.**
//!
//! The plan's gate is *"same seed ⇒ byte-identical twice; different seeds ⇒ differ"*. That is the
//! contract everything downstream rests on: W5-3's large-alignment fixture, a surface for
//! `engine-simulator-parity`, and a reproducible replacement for W3.C's 33 committed-blob fixtures.
//!
//! ⛔ **This tier spawns only `CARGO_BIN_EXE_evolmoves` and reads no TypeScript**, like the golden
//! tiers — the subcommand is a native-only ADDITION (the TS CLI has no `simulate`), so there is no
//! cross-tier oracle to consult and self-consistency is the whole contract.
//!
//! Two behaviours beyond the plan's gate are pinned here because both were MEASURED and both are
//! surprising enough to be rediscovered as bugs: the cap is a rejection sampler rather than a
//! truncation, and exhausting it must refuse BY NAME rather than panic.

use std::process::Command;

const TREE: &str = "((A:0.3,B:0.4)P:0.2,(C:0.25,D:0.35)Q:0.15)R;";

fn run(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_evolmoves"))
        .args(args)
        .output()
        .expect("spawn evolmoves");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// The plan's gate, both halves.
#[test]
fn the_same_seed_reproduces_the_same_bytes_and_a_different_seed_does_not() {
    let (c1, a, _) = run(&["simulate", "--newick", TREE, "-s", "42", "-q"]);
    let (c2, b, _) = run(&["simulate", "--newick", TREE, "-s", "42", "-q"]);
    let (c3, c, _) = run(&["simulate", "--newick", TREE, "-s", "7", "-q"]);
    assert_eq!((c1, c2, c3), (0, 0, 0), "all three runs must succeed");
    assert_eq!(a, b, "the same seed must reproduce the same bytes — this is the generator's contract");
    assert_ne!(
        a, c,
        "different seeds must give different histories; if they agree, the seed is not reaching the \
         RNG and every 'reproducible' fixture below is reproducibly WRONG"
    );
    // ⛔ NON-VACUITY: a generator that emitted an empty or header-only Stockholm would satisfy both
    //    assertions above. Require real residue rows.
    let rows = a.lines().filter(|l| !l.starts_with('#') && !l.starts_with("//") && !l.trim().is_empty()).count();
    assert!(rows >= 7, "expected >=7 sequence rows (4 leaves + 3 internals), got {rows}:\n{a}");
    assert!(a.contains("# STOCKHOLM 1.0"), "output must be Stockholm");
}

/// ★ Provenance travels WITH the fixture. A generated file whose seed lives only in someone's shell
/// history is exactly as unprovenanced as the committed blobs this subcommand replaces.
#[test]
fn the_output_carries_the_seed_and_model_that_produced_it() {
    let (code, out, _) = run(&["simulate", "--newick", TREE, "-s", "1234", "-q"]);
    assert_eq!(code, 0);
    for needle in ["#=GF sim.seed 1234", "#=GF sim.lambda", "#=GF sim.mu", "#=GF sim.r", "#=GF sim.newick"] {
        assert!(out.contains(needle), "missing provenance line {needle:?} in:\n{out}");
    }
    assert!(
        out.contains(TREE),
        "the tree that produced the history must be recoverable from the file itself"
    );
}

/// ⚠ **`--max-seq-length` is a REJECTION SAMPLER over the whole history, not a truncation.**
///
/// ✔ MEASURED on the modelless protein defaults: uncapped leaves run ~23 residues, and a cap of 12
/// yields length **2** — not ~12. Pinned because the natural reading of "max length 12" is "sequences
/// up to 12", and a fixture generated on that assumption would be silently degenerate.
#[test]
fn the_cap_is_a_rejection_sampler_so_it_biases_rather_than_truncating() {
    let longest = |sto: &str| -> usize {
        sto.lines()
            .filter(|l| !l.starts_with('#') && !l.starts_with("//") && !l.trim().is_empty())
            .filter_map(|l| l.split_whitespace().nth(1))
            .map(|s| s.chars().filter(|c| *c != '-').count())
            .max()
            .unwrap_or(0)
    };
    let (c0, uncapped, _) = run(&["simulate", "--newick", TREE, "-s", "42", "-q"]);
    let (c1, capped, _) = run(&["simulate", "--newick", TREE, "-s", "42", "-q", "--max-seq-length", "12"]);
    assert_eq!((c0, c1), (0, 0));
    let (lu, lc) = (longest(&uncapped), longest(&capped));
    assert!(lu > 12, "the uncapped draw must EXCEED the cap, else this test proves nothing (got {lu})");
    assert!(lc <= 12, "the cap must be respected (got {lc})");
    assert!(
        lc < 12,
        "MEASURED: the cap biases to an extreme short draw rather than filling to the cap (got {lc}). \
         If this now sits AT the cap, the semantics changed from rejection-sampling to truncation and \
         the help text + module docs must be corrected, not this assertion."
    );
}

/// ⛔ **Exhausting the rejection budget must REFUSE BY NAME, never panic.**
///
/// The library `panic!`s after 1000 redraws. ✔ MEASURED reachable before this wrapper existed: a
/// high-indel model on long branches with `--max-seq-length 1` exited **101** with
/// `panicked at src/analysis/simulator.rs` and a backtrace note. An exit code cannot say WHICH guard
/// fired, which is this binary's standing reason for pinning refusals on the MESSAGE.
#[test]
fn exhausting_the_rejection_budget_refuses_by_name_rather_than_panicking() {
    let dir = std::env::temp_dir().join("evolmoves-simulate-cap-test");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let model = dir.join("hi-indel.json");
    // A model whose equilibrium length is far above the cap ⇒ acceptance fraction ~0.
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../ts/__tests__/__data__/lg.json");
    let Ok(text) = std::fs::read_to_string(&src) else {
        eprintln!("skip: {} not present", src.display());
        return;
    };
    let hi = text
        .replace("\"insrate\": 0.01", "\"insrate\": 0.9")
        .replace("\"delrate\": 0.01", "\"delrate\": 0.95");
    assert!(hi.contains("0.9"), "the indel-rate substitution did not apply — fixture shape changed");
    std::fs::write(&model, hi).expect("write model");

    let (code, _, err) = run(&[
        "simulate", "--newick", "((A:2.0,B:2.0)P:2.0,(C:2.0,D:2.0)Q:2.0)R;",
        "-m", model.to_str().unwrap(), "-s", "42", "-q", "--max-seq-length", "1",
    ]);
    assert_eq!(code, 1, "must be a graceful refusal (exit 1), not a panic (101). stderr:\n{err}");
    assert!(
        !err.contains("panicked"),
        "stderr still carries a Rust panic line — the default hook must be silenced around the \
         catch_unwind, or a reader greps for 'panicked' and diagnoses a crash:\n{err}"
    );
    assert!(err.contains("--max-seq-length"), "the refusal must name the flag responsible:\n{err}");
    assert!(
        err.contains("REJECTION SAMPLER"),
        "the refusal must explain WHY a small cap fails, since that is the non-obvious part:\n{err}"
    );
}

/// A tree with no branches has nothing to simulate along: refuse by name rather than emit an empty file.
#[test]
fn a_branchless_tree_is_refused_by_name() {
    let (code, _, err) = run(&["simulate", "--newick", "A;", "-s", "1", "-q"]);
    assert_eq!(code, 1, "stderr:\n{err}");
    assert!(err.contains("nothing to \nsimulate") || err.contains("nothing to simulate"), "stderr:\n{err}");
}
