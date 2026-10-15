//! Native `evolmoves` CLI binary — N3 M0 slice (native-CLI foundation, `--features cli`).
//!
//! Reads a Stockholm alignment+tree, runs a base-TKF92 / Mode-1 / JC69-DNA move chain entirely in the
//! Rust engine (`run_mcmc_minimal`), and writes the final history as Stockholm (`history_to_stockholm`).
//! This is the first demonstrable "native binary runs a real chain" result; the full options-spec /
//! `validateComposition` / `buildAnalysisConfig` / model-selection port (N4–N8) extends it.  The crate
//! stays library-only by default — this binary + clap are gated behind the `cli` feature, so the WASM
//! build (and `wasm_api`/`wasm-bindgen`, themselves `wasm`-feature-gated) are untouched.

use clap::{Parser, Subcommand};
use evolmoves::engine::{history_to_stockholm, run_mcmc_minimal, run_mcmc_minimal_mix};
use evolmoves::io::{parse_stockholm_min, parse_tree_and_msa};
use std::fs;
use std::process::exit;

#[derive(Parser)]
#[command(name = "evolmoves", version, about = "EvolMoves native MCMC (native-CLI M0 slice)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run an MCMC chain over a Stockholm alignment+tree (base TKF92, Mode-1, JC69 DNA).
    Mcmc {
        /// Input Stockholm file (with a `#=GF NH <newick>` tree line).
        #[arg(short, long)]
        input: String,
        /// Output Stockholm file (the final history).
        #[arg(short = 'o', long)]
        output: String,
        /// Number of MCMC iterations.
        #[arg(short = 'n', long, default_value_t = 100)]
        iterations: usize,
        /// RNG seed.
        #[arg(short, long, default_value_t = 42)]
        seed: u32,
        /// Substitution model: jc69 (DNA, default) | lg | wag | jtt | dayhoff (protein).
        #[arg(short = 'm', long, default_value = "jc69")]
        model: String,
        // Move weights (TS options-spec names + defaults): tree-scale, branch-slide, alignBranch,
        // alignNode, alignSubtree, pruneGraft (frozen SPR), reattachMtm.  N5 slice — the full options-spec
        // (375 flags) + the remaining move/plugin flags are later N5/N7 increments.
        #[arg(long = "weight-scale", default_value_t = 2.0)]
        weight_scale: f64,
        #[arg(long = "weight-slide", default_value_t = 3.0)]
        weight_slide: f64,
        #[arg(long = "weight-branch", default_value_t = 3.0)]
        weight_branch: f64,
        #[arg(long = "weight-node", default_value_t = 3.0)]
        weight_node: f64,
        #[arg(long = "weight-align", default_value_t = 5.0)]
        weight_align: f64,
        #[arg(long = "weight-spr", default_value_t = 0.0)]
        weight_spr: f64,
        #[arg(long = "weight-spra-pendant-mtm", default_value_t = 4.0)]
        weight_spra_pendant_mtm: f64,
        /// Resample the TKF92 indel parameters (λ, μ, r) under their priors (three Metropolis moves).
        #[arg(long = "sample-indel", default_value_t = false)]
        sample_indel: bool,
        /// Selection weight of the indel ratio (κ=λ/μ) move (with --sample-indel).
        #[arg(long = "weight-indel-kappa", default_value_t = 1.0)]
        weight_indel_kappa: f64,
        /// Selection weight of the indel overall-rate (joint λ,μ scale) move (with --sample-indel).
        #[arg(long = "weight-indel-rate", default_value_t = 1.0)]
        weight_indel_rate: f64,
        /// Selection weight of the indel fragment-extension (r) move (with --sample-indel).
        #[arg(long = "weight-indel-r", default_value_t = 1.0)]
        weight_indel_r: f64,
        /// Mean of the Exp prior on λ for --sample-indel (prior rate h = 1/mean).  Default = the model's λ.
        #[arg(long = "indel-rate-prior-mean")]
        indel_rate_prior_mean: Option<f64>,
        /// iid Exp(rate) per-branch length prior folded into the accept (0 = off).
        #[arg(long = "bl-prior-rate", default_value_t = 0.0)]
        bl_prior_rate: f64,
        /// Discretised-Γ rate-mixture category count (≥2 enables +Γ; 0/1 = off).  The shape α is drawn
        /// from its Exp(1) prior in a sampleInitial phase and resampled by the alphaSlide move.
        #[arg(long = "gamma", default_value_t = 0)]
        gamma: usize,
        /// Selection weight of the +Γ shape-α slide (with --gamma).
        #[arg(long = "weight-gamma-alpha", default_value_t = 1.0)]
        weight_gamma_alpha: f64,
        /// Enable the +I invariant-sites class: p_inv is drawn from its Beta(1,1) prior in a sampleInitial
        /// phase and resampled by the pInvSlide move.  Composes with --gamma (+I+Γ).
        #[arg(long = "invariable", default_value_t = false)]
        invariable: bool,
        /// Selection weight of the +I invariant-fraction (p_inv) slide (with --invariable).
        #[arg(long = "weight-pinv", default_value_t = 1.0)]
        weight_pinv: f64,
    },
}

/// Resolve a model name → (alphabet in the generator's index order, q_row_major, pi).  N9 slice:
/// JC69 DNA + the four empirical protein built-ins (PAML amino-acid order).  DNA HKY/GTR presets, codon,
/// and JSON model files are later increments (part of the full N7 model-config port).
fn model_spec(name: &str) -> Result<(Vec<String>, Vec<f64>, Vec<f64>), String> {
    match name.to_ascii_lowercase().as_str() {
        "jc69" | "jc" => {
            let (q, pi) = jc69_dna();
            Ok((["A", "C", "G", "T"].iter().map(|s| s.to_string()).collect(), q, pi))
        }
        "lg" | "wag" | "jtt" | "dayhoff" => {
            let (q, pi) = evolmoves::protein_matrices::built_in_matrix(name)?;
            let alphabet: Vec<String> =
                evolmoves::protein_matrices::PAML_ORDER.iter().map(|c| c.to_string()).collect();
            Ok((alphabet, q, pi))
        }
        _ => Err(format!("unknown model '{name}' (jc69 | lg | wag | jtt | dayhoff)")),
    }
}

/// Unit-rate-normalised JC69 (DNA): off-diagonal 1/3, diagonal −1 (rows sum to 0; mean rate 1 under
/// uniform π); π = uniform 0.25.
fn jc69_dna() -> (Vec<f64>, Vec<f64>) {
    let a = 4usize;
    let mut q = vec![0.0f64; a * a];
    for i in 0..a {
        for j in 0..a {
            q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
        }
    }
    (q, vec![0.25f64; a])
}

fn die(msg: String) -> ! {
    eprintln!("evolmoves: {msg}");
    exit(1);
}

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Mcmc {
            input, output, iterations, seed, model,
            weight_scale, weight_slide, weight_branch, weight_node, weight_align, weight_spr, weight_spra_pendant_mtm,
            sample_indel, weight_indel_kappa, weight_indel_rate, weight_indel_r, indel_rate_prior_mean,
            bl_prior_rate, gamma, weight_gamma_alpha, invariable, weight_pinv,
        } => {
            let text = fs::read_to_string(&input).unwrap_or_else(|e| die(format!("read {input}: {e}")));
            let (newick, rows) = parse_stockholm_min(&text).unwrap_or_else(|e| die(e));
            let (alphabet, q, pi) = model_spec(&model).unwrap_or_else(|e| die(e));
            let parsed = parse_tree_and_msa(&newick, &rows, &alphabet, '-').unwrap_or_else(|e| die(e));
            // Move weights from the CLI (TS defaults: scale 2 / slide 3 / branch 3 / node 3 / align 5 /
            // spr 0 / reattachMtm 4).  TKF92 indel λ=0.05, μ=0.06, r=0.4 (the exact TS default indel rates
            // for a built-in model are reconciled in the full N7 config port).
            const LAMBDA: f64 = 0.05;
            // --sample-indel: prior rate h = 1/mean (default mean = λ); 0 ⇒ the indel move is OFF.
            let indel_h = if sample_indel { 1.0 / indel_rate_prior_mean.unwrap_or(LAMBDA) } else { 0.0 };
            // Folded rate mixture: +Γ (--gamma K, K≥2; α ~ Exp(1), slide σ 0.3) and/or +I (--invariable;
            // p_inv ~ Beta(1,1), slide σ 0.5) — both drawn in a sampleInitial phase, in CLI registration
            // order (gamma BEFORE invariable).  Per-flag α-prior/σ/Beta overrides are a later N5 slice.
            let has_gamma = gamma >= 2;
            let out = if has_gamma || invariable {
                run_mcmc_minimal_mix(
                    &parsed.history, &q, &pi, LAMBDA, 0.06, 0.4, seed, iterations,
                    weight_scale, weight_slide, weight_branch, weight_node, weight_align, weight_spr, weight_spra_pendant_mtm,
                    indel_h, weight_indel_kappa, weight_indel_rate, weight_indel_r, bl_prior_rate,
                    has_gamma, gamma, weight_gamma_alpha, 0.3, 1.0,
                    invariable, weight_pinv, 0.5, 1.0, 1.0,
                )
            } else {
                run_mcmc_minimal(
                    &parsed.history, &q, &pi, LAMBDA, 0.06, 0.4, seed, iterations,
                    weight_scale, weight_slide, weight_branch, weight_node, weight_align, weight_spr, weight_spra_pendant_mtm,
                    indel_h, weight_indel_kappa, weight_indel_rate, weight_indel_r, bl_prior_rate,
                )
            };
            let final_data = out.final_history.to_history_data();
            let sto = history_to_stockholm(&final_data, &alphabet, &parsed.node_names, '-', '*', &[]);
            fs::write(&output, sto).unwrap_or_else(|e| die(format!("write {output}: {e}")));
        }
    }
}
