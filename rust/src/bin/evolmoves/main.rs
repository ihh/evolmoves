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
use evolmoves::numerics::exec_mode::GpuPolicy;
use std::process::exit;

// ---- modules (split out of the former 4.9k-line main.rs; pure code motion) ----
// Every module does `use crate::*;`, so the imports above and every sibling item are in scope.
mod snapshot;
mod args;
mod model;
mod util;
mod families;
mod sharedtree;
mod replica;
mod commands;
mod mcmc_manifest;
// ⛔ THE D11 REFUSAL REGISTER MOVED OUT OF THIS CRATE on 2026-12-28 — it is now
//    `rust/tests/refusal_register.rs`, an integration test.  It never had a production consumer (its
//    job is to prove no refusal is undispositioned) and it had ZERO `crate::` references, so it was
//    paying the whole bin crate's compile for nothing: ✔ MEASURED, a one-line edit to one of its
//    `why` strings cost 161.70 s of release rebuild to run 50 tests that execute in 0.31 s.  As its
//    own test target the same edit costs 0.82 s.
//    ★ Run it with:  cargo test --features cli --test refusal_register
//    ⚠ It still SCANS this directory (`env!("CARGO_MANIFEST_DIR")/src/bin/evolmoves`), so a refusal
//      added here is still caught — the register moved, its population did not.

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
/// Apply the top-level GLOBAL flags (`--fast`, `--reproducible`/`--ledger`, `--gpu`) to the process
/// state, and return whether the GPU tier is actually engaged.
///
/// ⛔ **Factored out for `launch` (W6.A-18), and the bug it fixes is a SILENT ONE.** `launch` builds a
/// synthetic `["evolmoves","mcmc", …]` argv and re-enters the dispatcher; that argv carries no globals,
/// so re-running this block with it RESET the process state the OUTER invocation had set —
/// `set_reproducible(false)` over an Audit run.  ✔ MEASURED: `--reproducible launch <m>` produced a
/// trace BYTE-IDENTICAL to a plain fast `mcmc` and DIFFERENT from `--reproducible mcmc` (first at
/// iteration 27, ~1 ULP), i.e. **the audit/ledger tier was unreachable through the replay path** — the
/// one path whose whole purpose is reproducible replay.  ⇒ the replay now MERGES: the outer decision
/// stands unless the manifest's own options ask for more.
///
/// ⚠ `prior_reproducible` / `prior_gpu` are what the caller already established (`false` / `Neither`
/// for a fresh process); on the replay re-entry they are the outer invocation's, so a manifest that
/// says nothing cannot UNDO a command-line `--reproducible`.
fn apply_globals(cli: &Cli, prior_reproducible: bool, prior_gpu: GpuPolicy) -> bool {
    // ExecMode (INC-O2* Phase-2): the native CLI is FAST (ExecMode::Throughput) BY DEFAULT — the
    // reassociated/SIMD hot kernels (up-down sweep, matmul); DB-correct + deterministic per-binary, but NOT
    // cross-tier bit-identical.  `--reproducible`/`--ledger` opts into the bit-identical,
    // native⇔wasm-reproducible, ledger-auditable Audit path.  Set BEFORE any engine run (covers launch
    // re-entry).  The lib DEFAULT stays Audit, so wasm/TS + any non-CLI embedder are unaffected — only the
    // binary flips here.
    let reproducible = cli.reproducible || prior_reproducible;
    if cli.fast && reproducible {
        eprintln!("Error: --fast (now the default) and --reproducible/--ledger are contradictory.");
        exit(1);
    }
    // INC-O6: `--gpu` opts into the GPU-f32 statistical tier (Felsenstein/Forward VALUES on device; the M-H
    // accept / Hastings / RNG stay on the deterministic CPU engine).  It is a ~1e-3-perturbed, DB-correct but
    // NOT bit-identical posterior ⇒ NEVER audit/ledger-eligible ⇒ contradictory with --reproducible/--ledger.
    // Default `neither` ⇒ the policy is Neither ⇒ no engine kernel reads the GPU ⇒ byte-identical to today.
    use evolmoves::numerics::exec_mode::{gpu_compiled_in, set_gpu_policy, set_mode, ExecMode};
    let parsed_gpu = GpuPolicy::parse(&cli.gpu).unwrap_or_else(|| {
        eprintln!("Error: --gpu must be one of neither|felsenstein|both (got '{}').", cli.gpu);
        exit(1);
    });
    // A policy this invocation did not state falls back to the caller's.
    let gpu = if parsed_gpu == GpuPolicy::Neither { prior_gpu } else { parsed_gpu };
    let mut gpu_on = gpu != GpuPolicy::Neither;
    if gpu_on && reproducible {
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
        evolmoves::numerics::detgemm::set_reproducible(reproducible); // --reproducible ⇒ Audit; else ⇒ Throughput (fast default)
    }
    // ★ **REPORT WHAT THE GPU ACTUALLY DID (W6.A-3 part 2).**  Fixing "the binary cannot offload" left
    // the sibling untouched: on a build that CAN, `--gpu` still declined silently.  ✔ MEASURED on 2×
    // RTX 2080 Ti — output BYTE-IDENTICAL to a plain run at 10 columns AND at 600, exit 0, stderr 0
    // bytes, with the device demonstrably up.  Four preconditions can decline and the user was told
    // about none.  The engine records the first outcome; this prints it ONCE, after the run.
    //
    // ⚠ Registered BEFORE the subcommand so it also fires on the `exit()` paths the handlers take.
    gpu_on
}

/// Prints the GPU gate's first outcome once, on drop, so it fires on the `exit()` paths too.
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

fn dispatch(cli: Cli) {
    let gpu_on = apply_globals(&cli, false, GpuPolicy::Neither);
    if gpu_on {
        let _report = GpuReport;
        return dispatch_cmd(cli.cmd);
    }
    dispatch_cmd(cli.cmd)
}

/// ★ W6.A-18 — the `launch` RE-ENTRY: apply the replay's globals MERGED with the outer invocation's,
/// then run the command.  Never `dispatch`, which would start from `false`/`Neither` and discard them.
pub(crate) fn dispatch_replay(cli: Cli) {
    let prior_reproducible = evolmoves::numerics::detgemm::is_reproducible();
    let prior_gpu = evolmoves::numerics::exec_mode::gpu_policy();
    let gpu_on = apply_globals(&cli, prior_reproducible, prior_gpu);
    if gpu_on {
        let _report = GpuReport;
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
        cmd @ Cmd::Simulate { .. } => commands::simulate::run(cmd),
        cmd @ Cmd::Capabilities { .. } => commands::capabilities::run(cmd),
        cmd @ Cmd::Registry { .. } => commands::registry::run(cmd),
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
