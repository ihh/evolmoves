//! Native `evolmoves` CLI binary — N3 M0 slice (native-CLI foundation, `--features cli`).
//!
//! Layout: `args.rs` (clap), `model.rs`, `util.rs`, `snapshot.rs`, `replica.rs`, and `commands/<subcommand>.rs`
//! (each `run(cmd: Cmd)`); `dispatch` below routes each `Cmd` variant to its module.
//!
//! Reads a Stockholm alignment+tree, runs a base-TKF92 / Mode-1 / JC69-DNA move chain entirely in the
//! Rust engine (`run_mcmc_minimal`), and writes the final history as Stockholm (`history_to_stockholm`).
//! This is the first demonstrable "native binary runs a real chain" result; the full options-spec /
//! `validateComposition` / `buildAnalysisConfig` / model-selection port (N4–N8) extends it.  The crate
//! stays library-only by default — this binary + clap are gated behind the `cli` feature, so the WASM
//! build (and `wasm_api`/`wasm-bindgen`, themselves `wasm`-feature-gated) are untouched.

use clap::{Parser, Subcommand};
use evolmoves::kernels::block_gibbs::gtr_params_from_rate_matrix;
use evolmoves::engine::{branch_omega_foreground_set, derive_mode2_wire_from_data, history_to_stockholm, partition_labels, run_mcmc_native, tree_prior_overlay, BranchOmegaWire, BranchSiteOmegaWire, CatWire, CMixtureWire, GtrModelWire, Gy94ModelWire, MixFragSampleCfg, MixFragWire, MutSelModelWire, MutSelSitesWire, NativeRunConfig, PartitionWire, RaserModelWire, SiteNuWire, SiteOmegaWire, TreePriorCliParams};
use evolmoves::models::mixdom_d3f1::{mixdom_d3f1_term_wire, MIXDOM_D3F1_ALPHABET};
use evolmoves::engine::HistoryData;
use evolmoves::io::{parse_stockholm_min, parse_tree_and_msa, parse_tree_and_msa_fixed_gaps_as_missing, ParsedTreeMsa};
use std::fs;
use std::process::exit;

// ---- modules (split out of the former 4.9k-line main.rs; pure code motion) ----
// Every module does `use crate::*;`, so the imports above and every sibling item are in scope.
mod snapshot;
mod args;
mod model;
mod util;
mod replica;
mod commands;

use self::snapshot::*;
use self::args::*;
use self::model::*;
use self::util::*;
use self::replica::*;

fn main() {
    dispatch(Cli::parse());
}

/// Dispatch a parsed CLI.  Factored out of `main` so `launch` can re-enter with a synthetic mcmc
/// argv (recursion) — reusing the ENTIRE clap→config→run path, so a replayed manifest is bit-identical
/// to a direct `mcmc` run with the same flags.
fn dispatch(cli: Cli) {
    // ExecMode (INC-O2* Phase-2): the native CLI is FAST (ExecMode::Throughput) BY DEFAULT — the
    // reassociated/SIMD hot kernels (up-down sweep, matmul); DB-correct + deterministic per-binary, but NOT
    // cross-tier bit-identical.  `--reproducible`/`--ledger` opts into the bit-identical,
    // native⇔wasm-reproducible, ledger-auditable Audit path.  Set BEFORE any engine run (covers launch
    // re-entry).  The lib DEFAULT stays Audit, so wasm/TS + any non-CLI embedder are unaffected — only the
    // binary flips here.
    if cli.fast && cli.reproducible {
        eprintln!("Error: --fast (now the default) and --reproducible/--ledger are contradictory.");
        exit(1);
    }
    // INC-O6: `--gpu` opts into the GPU-f32 statistical tier (Felsenstein/Forward VALUES on device; the M-H
    // accept / Hastings / RNG stay on the deterministic CPU engine).  It is a ~1e-3-perturbed, DB-correct but
    // NOT bit-identical posterior ⇒ NEVER audit/ledger-eligible ⇒ contradictory with --reproducible/--ledger.
    // Default `neither` ⇒ the policy is Neither ⇒ no engine kernel reads the GPU ⇒ byte-identical to today.
    use evolmoves::numerics::exec_mode::{
        gpu_compiled_in, set_gpu_policy, set_mode, ExecMode, GpuPolicy,
    };
    let gpu = GpuPolicy::parse(&cli.gpu).unwrap_or_else(|| {
        eprintln!("Error: --gpu must be one of neither|felsenstein|both (got '{}').", cli.gpu);
        exit(1);
    });
    let mut gpu_on = gpu != GpuPolicy::Neither;
    if gpu_on && cli.reproducible {
        eprintln!("Error: --gpu (the GPU-f32 statistical tier) and --reproducible/--ledger (the bit-identical audit tier) are contradictory — the GPU tier is never audit/ledger-eligible.");
        exit(1);
    }
    // ⛔ **A `--gpu` REQUEST THIS BINARY CANNOT HONOUR MUST SAY SO (W6.A-3).**
    //
    // Every GPU consumer is `#[cfg(feature = "gpu")]`, so on the canonical `--features cli` build
    // `--gpu felsenstein|both` used to set a policy and an ExecMode that NOTHING READS — ✔ MEASURED:
    // byte-identical `-o` to a run with no flag at all, exit 0, **stderr 0 bytes**.  That is the
    // silent fallback this project forbids, and here it is worse than slow: a GPU measurement taken
    // with the canonical binary is a guaranteed FALSE NULL that looks like a successful run.
    //
    // ⚠ WARN-AND-CONTINUE rather than refuse, deliberately.  The reference CLI's own `--gpu` help
    // says it *"falls back to CPU/WASM per-op if none is available"*, so a run must still happen —
    // refusing would narrow a capability the reference offers (D-C).  What changes is that the
    // fallback is now ANNOUNCED, and that the run lands in the ordinary Throughput tier instead of a
    // `GpuF32` mode with no GPU behind it (which also meant `set_reproducible` was never called at
    // all on that branch).
    if gpu_on && !gpu_compiled_in() {
        eprintln!(
            "WARN: --gpu {} was requested, but this binary was built WITHOUT the GPU host \
             (`--features gpu`), so every device kernel is compiled out.  Falling back to the CPU \
             Throughput tier — the run proceeds and its numbers are the ordinary CPU ones.  ⚠ Do NOT \
             read this run as a GPU measurement: it would be a false null that looks like a success. \
             Rebuild with `cargo build --release --features 'cli gpu'` to actually offload.",
            cli.gpu
        );
        gpu_on = false;
    }
    set_gpu_policy(if gpu_on { gpu } else { GpuPolicy::Neither });
    if gpu_on {
        set_mode(ExecMode::GpuF32); // the statistical GPU tier (non-reproducible, never audit)
    } else {
        evolmoves::numerics::detgemm::set_reproducible(cli.reproducible); // --reproducible ⇒ Audit; else ⇒ Throughput (fast default)
    }
    // ★ **REPORT WHAT THE GPU ACTUALLY DID (W6.A-3 part 2).**  Fixing "the binary cannot offload" left
    // the sibling untouched: on a build that CAN, `--gpu` still declined silently.  ✔ MEASURED on 2×
    // RTX 2080 Ti — output BYTE-IDENTICAL to a plain run at 10 columns AND at 600, exit 0, stderr 0
    // bytes, with the device demonstrably up.  Four preconditions can decline and the user was told
    // about none.  The engine records the first outcome; this prints it ONCE, after the run.
    //
    // ⚠ Registered BEFORE the subcommand so it also fires on the `exit()` paths the handlers take.
    if gpu_on {
        let _report = GpuReport;
        struct GpuReport;
        impl Drop for GpuReport {
            fn drop(&mut self) {
                use evolmoves::numerics::exec_mode::{gpu_offload_note, GPU_FELS_MIN_COLS_DEFAULT};
                match gpu_offload_note() {
                    Some(note) => eprintln!("GPU: {note}."),
                    // The gate was never reached: this subcommand runs no Felsenstein peel at all, so
                    // `--gpu` could not have applied.  Saying so beats silence — the alternative is a
                    // user believing a GPU number came out of `consensus-tree`.
                    None => eprintln!(
                        "GPU: --gpu was requested but no Felsenstein peel ran, so it had no effect on \
                         this subcommand."
                    ),
                }
                let _ = GPU_FELS_MIN_COLS_DEFAULT;
            }
        }
        return dispatch_cmd(cli.cmd);
    }
    dispatch_cmd(cli.cmd)
}

fn dispatch_cmd(cmd: Cmd) {
    match cmd {
        cmd @ Cmd::Launch { .. } => commands::launch::run(cmd),
        cmd @ Cmd::Import { .. } => commands::import::run(cmd),
        cmd @ Cmd::Mcmc { .. } => commands::mcmc::run(cmd),
        cmd @ Cmd::ScoreMsa { .. } => commands::score_msa::run(cmd),
        cmd @ Cmd::PosteriorPredictive { .. } => commands::posterior_predictive::run(cmd),
        cmd @ Cmd::MarginalLikelihood { .. } => commands::marginal_likelihood::run(cmd),
        cmd @ Cmd::ConsensusTree { .. } => commands::consensus_tree::run(cmd),
        cmd @ Cmd::ConsensusAlignment { .. } => commands::consensus_alignment::run(cmd),
        cmd @ Cmd::ModelFinder { .. } => commands::model_finder::run(cmd),
        cmd @ Cmd::Init { .. } => commands::init::run(cmd),
        cmd @ Cmd::CalibrateWeights { .. } => commands::calibrate_weights::run(cmd),
        cmd @ Cmd::ParseOptions { .. } => commands::parse_options::run(cmd),
        cmd @ Cmd::BuildManifest { .. } => commands::build_manifest::run(cmd),
        cmd @ Cmd::BuildInfo { .. } => commands::build_info::run(cmd),
        cmd @ Cmd::Golden { .. } => commands::golden::run(cmd),
    }
}
