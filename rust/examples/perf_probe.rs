//! ★ The DETERMINISTIC perf probe — the subject of the instruction-count regression gate
//! (`scripts/perf/instr-gate.mjs`).
//!
//! ⛔ WHY THIS EXISTS AND THE CRITERION BENCH DOES NOT SUFFICE.  `benches/engine_chain.rs` measures WALL
//! CLOCK, and its own header says it is "NOT a CI gate (shared-runner timing is too noisy for an
//! absolute-threshold gate)" — correct, and it leaves the estate with a measurement TOOL and no GATE.  So
//! an instrumentation channel that cost 5 % per iteration would ship green: every correctness gate here is
//! byte-identity, and a byte-identical chain that takes twice as long is byte-identical.  ✔ MEASURED: a
//! callgrind INSTRUCTION COUNT over this probe is reproducible to ~0.1 % on a LOADED box, where the same
//! chain's wall clock moves by tens of percent — i.e. the counter is ~100× the instrument the clock is, and
//! it needs no CPU isolation, which is what makes it gateable unattended.
//!
//! ⛔ IT PRINTS THE TRAJECTORY DIGEST, and that is load-bearing rather than a convenience: a cost
//! comparison between two chains that did DIFFERENT WORK is not a measurement.  The gate asserts the digest
//! FIRST and reports a mismatch as FIXTURE STALE — the golden tier's discipline (`cli/golden.rs`), for the
//! same reason: re-baselining a cost whose question moved certifies nothing.
//!
//! ⚠ The fixture builders + `run_chain` are `include!`d from `benches/shared/fixtures.rs`, SHARED with the
//! wall-clock bench, so the two instruments measure the same work by construction rather than by a drift
//! test that someone has to keep green.
//!
//! Run (the gate does this for you):
//!   cargo build --release --example perf_probe
//!   valgrind --tool=callgrind --callgrind-out-file=cg.out ./rust/target/release/examples/perf_probe

use evolmoves::engine::{engine_move_chain, HistoryData, PairwiseData, SubModel, ObsTable};

include!("../benches/shared/fixtures.rs");

/// The probe CONFIGS.  Each is one fixed chain: a name, and a closure-free builder dispatched by tag
/// (the no-closures rule — config is data, behaviour is a `match`).
/// ⚠ Adding one is a baseline ADDITION, not a re-baseline: the gate reports an unknown config as
/// UNBASELINED rather than passing it silently.
const CONFIGS: &[&str] = &["protein8_len24_n100", "dna4_len20_n100"];

fn run_config(name: &str) -> evolmoves::engine::MoveChainOut {
    match name {
        // The realistic one: protein dominates the P2 cost profile, and A=20 is where the Felsenstein
        // peel + carried-CLV attach actually bite.
        "protein8_len24_n100" => {
            let (q, pi) = lg_protein();
            let (d, q, pi) = balanced_history(8, 24, 20, q, pi);
            run_chain(&d, &q, &pi, 20, 909, 100)
        }
        // The cheap one (~6x faster under callgrind): a smoke config that still crosses every move arm,
        // so a gross regression is caught without paying the protein probe's runtime.
        "dna4_len20_n100" => {
            let (q, pi) = jc_dna();
            let (d, q, pi) = balanced_history(4, 20, 4, q, pi);
            run_chain(&d, &q, &pi, 4, 7, 100)
        }
        other => {
            eprintln!("perf_probe: unknown config {other:?}; known: {CONFIGS:?}");
            std::process::exit(2);
        }
    }
}

fn main() {
    // ⛔ ExecMode stays at its library DEFAULT (Audit).  The native CLI flips to Throughput, but a gate
    //    must measure the BIT-IDENTICAL engine: the Throughput kernels are selected at run time, so a
    //    probe that measured them would conflate a numerics-tier switch with a cost regression.
    let name = std::env::args().nth(1).unwrap_or_else(|| CONFIGS[0].to_string());
    if name == "--list" {
        for c in CONFIGS {
            println!("{c}");
        }
        return;
    }
    let out = run_config(&name);
    // The digest pins WHICH chain was costed.  Printing it is also what keeps the work live: the
    // optimiser cannot drop a chain whose result reaches stdout.
    println!("config={name}");
    println!("digest={}", evolmoves::engine::trajectory_fnv1a(&out));
    println!("iterations={}", out.iterations);
}
