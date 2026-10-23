//! Minimal single-run driver for callgrind intra-move profiling (no perf needed on this box).
//! Reads the dumped (history, q, pi, config) from EVM_PROFILE_DIR (e.g. the C-reattach prof config)
//! and runs run_mcmc_native ONCE with a small N (EVM_PROFILE_N), so `valgrind --tool=callgrind` can
//! attribute instructions per engine function — the definitive intra-reattach-move cost breakdown that
//! op-counting can't give.  Build: `cargo build --release --example reattach_profile`.
use evolmoves::engine::{run_mcmc_native, HistoryData, NativeRunConfig};
use std::fs;

fn main() {
    let dir = std::env::var("EVM_PROFILE_DIR").expect("set EVM_PROFILE_DIR=<dir with history/q/pi/config.json>");
    let d: HistoryData =
        serde_json::from_str(&fs::read_to_string(format!("{dir}/history.json")).unwrap()).unwrap();
    let q: Vec<f64> =
        serde_json::from_str(&fs::read_to_string(format!("{dir}/q.json")).unwrap()).unwrap();
    let pi: Vec<f64> =
        serde_json::from_str(&fs::read_to_string(format!("{dir}/pi.json")).unwrap()).unwrap();
    let mut cfg: NativeRunConfig =
        serde_json::from_str(&fs::read_to_string(format!("{dir}/config.json")).unwrap()).unwrap();
    if let Ok(nn) = std::env::var("EVM_PROFILE_N") {
        cfg.n = nn.parse().unwrap();
    }
    // INC-O3c perf A/B: EVM_PREFILL_MODE=1 forces the parallel edge-peel up-down sweeps, =2 forces sequential
    // (default 0 = auto threshold).  Both paths are bit-identical, so this toggle only moves wall-clock.
    if let Ok(m) = std::env::var("EVM_PREFILL_MODE") {
        evolmoves::engine::set_edge_peel_par_mode(m.parse().unwrap());
    }
    let out = run_mcmc_native(&d, &q, &pi, cfg);
    println!("trace_len={}", out.trace.len());
}
