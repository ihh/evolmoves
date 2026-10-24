//! Native `evolmoves` CLI binary — N3 M0 slice (native-CLI foundation, `--features cli`).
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

/// §I3 — a resumable native checkpoint (base TKF92, native→native).  Mirrors the fields of TS
/// `MCMCSnapshot` (ts/mcmc-runner.ts) that a non-adapting single-chain resume needs: the absolute iteration,
/// the evolved History (node-pair `HistoryData` JSON, canonical), the id→name table (for the output writer),
/// the exact MT stream position (hex), a run-identity fingerprint (refuse resume on mismatch), + the alphabet/
/// model (for a self-contained reload).  `indel` carries the `--sample-indel` run-state (I3b — the drifted
/// λ/μ/r + the 3 slides' adaptation σ/window); `sub_mix` carries the `--gamma`/`--invariable` folded
/// rate-mixture `[p_inv, gamma_alpha]` (its slides are non-adapting ⇒ no σ/window); `gtr` carries the `--gtr`
/// run-state (drifted exch/freq + the K/S block-Gibbs adaptation); `gy94` carries the `--sample-gy-omega`
/// codon `(ω, κ)` (non-adapting ⇒ just the two scalars); `cat` carries the `--sample-cat` DP run-state
/// (growable profiles + z_map + α [+ ρ]); `raser`/`mutsel` carry the `--sample-raser` `(ν,α)` /
/// `--sample-mutsel` `(fitness,κ)` (folded derived-q owners); `site_omega`/`branch_omega`/`branch_site_omega`/
/// `mutsel_sites` carry the per-column OWNER drifted state (z_map/weights/ω's/profiles, bare tuples mirroring
/// the `final_*` read-outs); `mixdom` carries the `--mixdom`/`--sample-mixdom` run-state (per-domain params +
/// ψ + K/S adaptation); `mode2` carries the `--time-tree` dated DRIFTED state (node ages + clock rates + root +
/// FBD sampled-ancestor set + the SIMPLE tree priors' sampled scalars/vectors) — a bespoke `Mode2ResumeState`,
/// NOT the whole `Mode2State` (whose Inf config fields serde_json renders as unreadable `null`); the config is
/// rebuilt by `EngineState::new` on resume (BDMM/MASCO/SEIR are refused upstream).  The OTHER sampled-param
/// extra-slots + per-op moveState codecs stay I3b-deferred.
#[derive(serde::Serialize, serde::Deserialize)]
struct Snapshot {
    iter: usize,
    num_iterations: usize,
    history: HistoryData,
    node_names: Vec<String>,
    rng_hex: String,
    fingerprint: String,
    alphabet: Vec<String>,
    model: String,
    /// §I3b — `--sample-indel` adaptation state (absent for a non-indel / base chain ⇒ back-compatible).
    #[serde(default)]
    indel: Option<IndelSnapshot>,
    /// §I3b — `--gamma`/`--invariable` folded rate-mixture state `[p_inv, gamma_alpha]` (absent otherwise).
    #[serde(default)]
    sub_mix: Option<[f64; 2]>,
    /// §I3b — `--gtr` run-state (drifted exch/freq + the K/S block-Gibbs adaptation); absent otherwise.
    #[serde(default)]
    gtr: Option<evolmoves::engine::GtrResumeState>,
    /// §I3b — `--sample-gy-omega` codon `(ω, κ)` (non-adapting ⇒ just the two scalars); absent otherwise.
    #[serde(default)]
    gy94: Option<(f64, f64)>,
    /// §I3b — `--sample-cat` DP run-state (growable profiles + z_map + α [+ ρ]); absent otherwise.
    #[serde(default)]
    cat: Option<evolmoves::engine::CatResumeState>,
    /// §I3b — `--sample-raser` drifted `(ν, α)`; absent otherwise.
    #[serde(default)]
    raser: Option<(f64, f64)>,
    /// §I3b — `--sample-mutsel` drifted `(fitness, κ)`; absent otherwise.
    #[serde(default)]
    mutsel: Option<(Vec<f64>, f64)>,
    /// §I3b — per-column OWNER drifted state (bare tuples mirroring the `final_*` read-outs); absent otherwise.
    #[serde(default)]
    site_omega: Option<(Vec<(String, usize)>, Vec<f64>)>,
    #[serde(default)]
    branch_omega: Option<Vec<f64>>,
    #[serde(default)]
    branch_site_omega: Option<(Vec<(String, usize)>, Vec<f64>, [f64; 2])>,
    #[serde(default)]
    mutsel_sites: Option<(Vec<(String, usize)>, Vec<f64>, Vec<f64>)>,
    /// §I3b — `--mixdom`/`--sample-mixdom` run-state (per-domain params + ψ + K/S adaptation); absent otherwise.
    #[serde(default)]
    mixdom: Option<evolmoves::engine::MixDomResumeState>,
    /// §I3b — `--time-tree` dated-tree state (ages + clock rates + root + tree-prior params + adaptation); absent otherwise.
    #[serde(default)]
    mode2: Option<evolmoves::engine::Mode2ResumeState>,
}

/// §I3b — the resumable `--sample-indel` run-state: the CURRENT (drifted) `[λ, μ, r]` + the per-axis slide
/// adaptation (step σ + the (proposed, accepted) window-since-last-adapt).  Restored so a checkpoint→resume
/// continues BYTE-IDENTICALLY — the drifted rates set `cur_ll`, and the full window feeds the iter-99 σ-adapt.
#[derive(serde::Serialize, serde::Deserialize)]
struct IndelSnapshot {
    rates: [f64; 3],
    sigma: [f64; 3],
    window: [(u32, u32); 3],
}

#[derive(Parser)]
#[command(name = "evolmoves", version, about = "EvolMoves native MCMC (native-CLI M0 slice)")]
struct Cli {
    /// DEPRECATED / now a NO-OP: the native CLI is FAST by default (see --reproducible).  Retained so
    /// existing scripts/manifests carrying `--fast` still parse; it only errors if combined with
    /// --reproducible/--ledger (contradictory).
    #[arg(long, global = true)]
    fast: bool,
    /// Opt into the bit-identical, native⇔wasm-reproducible, LEDGER-AUDITABLE "Audit" numeric path (the
    /// reproducible detgemm matmul + the strict-order scalar kernels) instead of the DEFAULT fast path.
    /// The default (fast) reassociates / SIMD-vectorizes the hot kernels — same posterior (DB-correct) and
    /// deterministic on a given binary, but NOT bit-identical across tiers/CPUs, like the GPU tier.  Use
    /// --reproducible / --ledger for ledger submission or cross-tier audit (a niche but always-tested mode).
    #[arg(long, visible_alias = "ledger", global = true)]
    reproducible: bool,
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
        #[arg(short = 'n', long, default_value_t = 1000)]  // TS options-spec mcmc default (a no-`-n` run must match)
        iterations: usize,
        /// C2b: replica exchange (MC³) — run `--rungs` tempered chains + swap, output the cold (T=1) rung.
        #[arg(long = "replica", default_value_t = false)]
        replica: bool,
        /// Replica: number of ladder rungs (geometric 1 … hot).
        #[arg(long = "rungs", default_value_t = 4)]
        rungs: usize,
        /// Replica: hottest-rung temperature (ladder `hot^(c/(K-1))`).
        #[arg(long = "hot-temp", default_value_t = 4.0)]
        hot_temp: f64,
        /// Replica: iterations between swap attempts.
        #[arg(long = "swap-interval", default_value_t = 10)]
        swap_interval: usize,
        /// Replica: #76 moderate indel tempering — `T_indel = 1 + (T_sub-1)·f` (f=1 ⇒ T_indel=T_sub).
        #[arg(long = "indel-temper-fraction", default_value_t = 1.0)]
        indel_temper_fraction: f64,
        /// RNG seed.
        #[arg(short, long, default_value_t = 42)]
        seed: u32,
        /// Write per-iteration (thinned, post-burn-in) trace to a TSV file (iteration, log_likelihood,
        /// tree_height, total_tree_length, alignment_length, tree_distance, alignment_distance, wall_clock_ms).
        #[arg(long = "trace")]
        trace: Option<String>,
        /// Record a thinned trace sample every N iterations (TS `--thinning`, default 10).
        #[arg(short = 't', long = "thinning", default_value_t = 10)]
        thinning: usize,
        /// Discard the first N iterations' thinned records as burn-in (TS `--burn-in`, default 0).
        #[arg(short = 'b', long = "burn-in", default_value_t = 0)]
        burn_in: usize,
        /// §I3 checkpoint/resume (native→native).  `--checkpoint <file>` writes a resumable snapshot (at the
        /// end of the run); `--resume <file>` reloads it and continues for `--iterations` MORE (numIterations
        /// = startIter + iterations), BYTE-IDENTICAL to a straight run.  Supports base TKF92, --sample-indel
        /// (drifted λ/μ/r + slide σ/window), --gamma/--invariable (the folded [p_inv, gamma_alpha]), --gtr
        /// (exch/freq + K/S adaptation), --sample-gy-omega (codon ω/κ), --sample-cat (DP profile mixture),
        /// --sample-raser (ν/α), --sample-mutsel (fitness/κ), the per-column mixtures (--sample-site-omega /
        /// --branch-omega / --branch-site-omega / --sample-mutsel-sites), --mixdom/--sample-mixdom (per-domain
        /// params + ψ) AND --time-tree (the whole dated Mode-2 state), I3b; --partition / C-mixture / MixFrag /
        /// trait / electric-monk chains are refused (I3b, DEFERRED-BY-NAME).
        #[arg(long = "checkpoint")]
        checkpoint: Option<String>,
        #[arg(long = "resume")]
        resume: Option<String>,
        /// With `--checkpoint`: write a snapshot every N iterations (0 = only at end).
        #[arg(long = "snapshot-interval", default_value_t = 0)]
        snapshot_interval: usize,
        /// INC-O0b (Phase-2 gate): write a deterministic FNV-1a digest of the per-move trajectory
        /// (each move's move_type || log_hr bits || accepted, folded in order, + the final MT stream
        /// position) to this file.  The cross-engine gate diffs it against the wasm
        /// engine_run_mcmc_native_trajectory_hash digest to PROVE native == wasm per-move (today
        /// bit-identical by construction — same engine_move_chain_inner + detm/libm — but never tested).
        /// Single-chain only; default-off ⇒ byte-neutral for every other run.
        #[arg(long = "trajectory-hash")]
        trajectory_hash: Option<String>,
        /// INC-O0d-3 (Phase-2 DB re-proof): write EVERY thinned post-burn-in sampled History as a
        /// multi-record Stockholm (one `# STOCKHOLM 1.0 … //` block per draw) to this file — the
        /// sampled-state STREAM a detailed-balance flux harness lumps to (topology ⊕ alignment) to
        /// re-prove DB directly against the Rust engine's own move loop (independent of the TS
        /// runMCMC DB proofs; the teeth are the THROUGHPUT build, where numerics leave bit-identity).
        /// Forces trace recording on; default-off ⇒ byte-neutral for every other run.
        #[arg(long = "sample-histories")]
        sample_histories: Option<String>,
        /// Substitution model: jc69 (DNA, default) | lg | wag | jtt | dayhoff (protein) | a dense model .json
        /// FILE.  A built-in NAME uses the native convenience indel defaults (0.05/0.06/0.4); a dense FILE
        /// carries its own λ/μ/r.  If `--alphabet` is given AND `-m` is not a FILE, the MODELLESS path wins
        /// (built-in auto-picked matrix + modelless indel 0.01/0.011/0.5), matching the TS CLI.
        #[arg(short = 'm', long, default_value = "jc69")]
        model: String,
        /// Modelless path (port of TS `buildModellessParams`): run from a built-in substitution model + the
        /// modelless indel defaults (0.01/0.011/0.5), no model file needed.  A preset (dna | rna | protein)
        /// or a custom single-char set (e.g. ACGT).  The matrix is auto-picked by alphabet kind: dna/rna →
        /// HKY85(κ=2, uniform π), protein → LG08.  Wins over a built-in `-m` NAME (not over a `-m` FILE).
        /// DEFERRED-BY-NAME: `codon`, custom non-standard ('other') alphabets, custom 20-char non-PAML protein,
        /// and `--subst-model`.
        #[arg(long = "alphabet")]
        alphabet_spec: Option<String>,
        /// Hands-free single-chain ESS auto-stop (TS `--target-ess`): stop once the post-burn-in trace ESS
        /// (see --ess-metric) reaches N (bounded by -n).  Default: run the full -n iterations.  (The
        /// multi-chain ASDSF `--auto` default stop is DEFERRED-BY-NAME — the native binary is single-chain.)
        #[arg(long = "target-ess")]
        target_ess: Option<f64>,
        /// Metric for --target-ess: alignment (default) | topology | mixed | logL.
        #[arg(long = "ess-metric", default_value = "alignment")]
        ess_metric: String,
        /// Cadence (recorded samples) of the --target-ess ESS check (TS `--diagnostic-interval`; min 8). Default 50.
        #[arg(long = "diagnostic-interval", default_value_t = 50)]
        diagnostic_interval: usize,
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
        /// reattachMtm attachment-point selection policy: `likelihood` (∝ exp(β·s_sub), the DEFAULT, matches
        /// the TS CLI) or `uniform`.  (`nn` is not ported.)
        #[arg(long = "reattach-attach", default_value = "likelihood")]
        reattach_attach: String,
        /// β for `--reattach-attach likelihood` (attachment logits ∝ β·s_sub).  Default 0.1 (matches TS).
        #[arg(long = "reattach-attach-beta", default_value_t = 0.1)]
        reattach_attach_beta: f64,
        /// Weight for NNI (topology-only) moves. Default 0 — subsumed by reattachMtm.
        #[arg(long = "weight-nni", default_value_t = 0.0)]
        weight_nni: f64,
        /// Weight for NNI-with-realignment (NNIA) moves. Default 0.
        #[arg(long = "weight-nnia", default_value_t = 0.0)]
        weight_nnia: f64,
        /// Weight for subtree-prune-regraft-with-alignment (SPRA, frozen pendant) moves. Default 0 — superseded by reattachMtm.
        #[arg(long = "weight-spra", default_value_t = 0.0)]
        weight_spra: f64,
        /// Weight for SliceBranch moves — Gibbs slice-sample one branch length in log-space. Default 0 (off).
        #[arg(long = "weight-slice-branch", default_value_t = 0.0)]
        weight_slice_branch: f64,
        /// Weight for SlideNode moves — local fixed-MSA prune-graft, single MH. Default 0 (off).
        #[arg(long = "weight-slide-node", default_value_t = 0.0)]
        weight_slide_node: f64,
        /// Weight for SlideNodeAlign moves — local realign prune-graft-align, single MH. Default 0 (off).
        #[arg(long = "weight-slide-node-align", default_value_t = 0.0)]
        weight_slide_node_align: f64,
        /// Subtree expansion probability for SampleSubtree (alignSubtree / SPRA / NNIA). Default 0.5.
        #[arg(long = "expansion-prob", default_value_t = 0.5)]
        expansion_prob: f64,
        /// Cross-class effort share C_class (effective move weight w_i = C_class·m_i; TS run-analysis).
        /// ALIGNMENT moves (alignBranch/Node/Subtree).  Default 1 (applied after the --weights merge).
        /// Option (not default_value_t) so an EXPLICIT flag can be distinguished from absent for --weights.
        #[arg(long = "class-weight-alignment")]
        class_weight_alignment: Option<f64>,
        /// Cross-class effort share for TOPOLOGY moves (reattachMtm/pruneGraft/nni/…).  Default 3
        /// (DEFAULT_CLASS_WEIGHT_TOPOLOGY — the data-driven CLI default; matches the TS CLI).
        #[arg(long = "class-weight-topology")]
        class_weight_topology: Option<f64>,
        /// Cross-class effort share for BRANCH-LENGTH moves (treeScale/branchSlide/sliceBranch).  Default 1.
        #[arg(long = "class-weight-branch-length")]
        class_weight_branch_length: Option<f64>,
        /// Cross-class effort share for model-PARAMETER moves (substitution/indel/phylodynamic scalars). Default 1.
        #[arg(long = "class-weight-param")]
        class_weight_param: Option<f64>,
        /// Load calibrated cross-class weights from a JSON file produced by `calibrate-weights --emit-weights`
        /// ({"classWeights":{"topology":..,"alignment":..,"branchLength":..,"param":..}}).  Sets the class shares;
        /// an explicit --class-weight-* always wins (file fills only the shares you did NOT pass).
        #[arg(long = "weights")]
        weights: Option<String>,
        // CO-5 S37 --adapt-weights: auto-tune the move-mix during the run (the §X4a/b/c diminishing-adaptation
        // controller).  Only moves with a positive weight are adapted; an ergodicity floor keeps each ≥10% of
        // its equal share.  The native CLI DEFAULT is class_weight_topology=3 ⇒ this is the §X4c RAW-m_i/C-class
        // path (the adapt_json carries the per-move raw weight + class weight separately).
        /// Auto-tune the move-mix weights during the run (ESJD / mixed objective, diminishing adaptation).
        #[arg(long = "adapt-weights", default_value_t = false)]
        adapt_weights: bool,
        /// Iterations between move-weight re-tunings (with --adapt-weights).
        #[arg(long = "adapt-weights-interval", default_value_t = 200)]
        adapt_weights_interval: usize,
        /// Initial diminishing-adaptation gain for move-weight re-tuning (with --adapt-weights).
        #[arg(long = "adapt-weights-gain", default_value_t = 0.4)]
        adapt_weights_gain: f64,
        /// With --adapt-weights: "esjd" (largest squared log-target jump) or "mixed" (share-balance
        /// alignment-ESJD and topology RF-jump² so the tree movers keep a fair share).
        #[arg(long = "adapt-objective", default_value = "esjd")]
        adapt_objective: String,
        // CO-5c S39 --rate4site: per-site evolutionary-rate (conservation) readout — a PURE trace-averaged
        // report (no sampler, DB-neutral), writes `<output>.rate4site{,-lo,-hi}.tsv`.  Uses its OWN Γ grid
        // (K, α) independent of the substitution model's +Γ.  The --sample-gamma per-sample-α path is refused
        // native-side (no sampled-extra α is recorded).
        /// Estimate a per-site evolutionary rate (Rate4Site conservation score); writes per-site TSV reports.
        #[arg(long = "rate4site", default_value_t = false)]
        rate4site: bool,
        /// With --rate4site: number of discrete-Γ rate categories K for the per-site rate grid (default 4).
        #[arg(long = "rate4site-classes", default_value_t = 4)]
        rate4site_classes: usize,
        /// With --rate4site: the Γ shape α controlling the rate-category spread (default 1; mean rate is 1).
        #[arg(long = "rate4site-alpha", default_value_t = 1.0)]
        rate4site_alpha: f64,
        // S30 envelopes + forward-memory (TS options-spec defaults).
        /// Band width for alignment envelopes (Infinity = full envelope; TS --band-width).
        #[arg(long = "band-width", default_value_t = f64::INFINITY)]
        band_width: f64,
        /// Windowed local-envelope subtree realign proposal (off by default; TS --local-envelope).
        #[arg(long = "local-envelope", default_value_t = false)]
        local_envelope: bool,
        /// F2.10 minimal-realign-envelope pin (opt-in, off by default; TS --minimal-realign-envelope).
        #[arg(long = "minimal-realign-envelope", default_value_t = false)]
        minimal_realign_envelope: bool,
        /// Disable the SPRA/NNIA realign-only-when-necessary downgrade (default ON; TS --no-realign-only-when-necessary).
        #[arg(long = "no-realign-only-when-necessary", default_value_t = false)]
        no_realign_only_when_necessary: bool,
        /// Cap SMIDE Forward memory in cells (Infinity = full matrix; TS --forward-memory-budget).
        #[arg(long = "forward-memory-budget", default_value_t = f64::INFINITY)]
        forward_memory_budget: f64,
        // S31 move-tuning scalars (TS options-spec defaults).
        /// Max branch length cap (Infinity = none; TS --max-branch-length).
        #[arg(long = "max-branch-length", default_value_t = f64::INFINITY)]
        max_branch_length: f64,
        /// Max internal/leaf sequence-length ratio for proposals (TS --max-internal-seq-len-ratio, default 2).
        #[arg(long = "max-internal-seq-len-ratio", default_value_t = 2.0)]
        max_internal_seq_len_ratio: f64,
        /// Max sequence length cap (Infinity = none; TS --max-seq-length).
        #[arg(long = "max-seq-length", default_value_t = f64::INFINITY)]
        max_seq_length: f64,
        /// Log-scale bound for treeScale/upDown proposals (TS --scale-bound, default 0.1).
        #[arg(long = "scale-bound", default_value_t = 0.1)]
        scale_bound: f64,
        /// reattachMtm log-normal pendant-multiplier σ (0 ⇒ DEFAULT_PENDANT_SIGMA=1.0; TS --pendant-sigma).
        #[arg(long = "pendant-sigma", default_value_t = 0.0)]
        pendant_sigma: f64,
        /// reattachMtm K (number of pendant/age MTM tries; TS --pendant-tries, default 4).
        #[arg(long = "pendant-tries", default_value_t = 4)]
        pendant_tries: usize,
        /// sliceBranch slice-sampler steps (TS --slice-steps, default 10).
        #[arg(long = "slice-steps", default_value_t = 10)]
        slice_steps: usize,
        /// sliceBranch slice-sampler width (TS --slice-width, default 1).
        #[arg(long = "slice-width", default_value_t = 1.0)]
        slice_width: f64,
        /// slideNode decay (TS --slide-decay, default 1).
        #[arg(long = "slide-decay", default_value_t = 1.0)]
        slide_decay: f64,
        /// slideNode reach (Infinity = unbounded; TS --slide-reach).
        #[arg(long = "slide-reach", default_value_t = f64::INFINITY)]
        slide_reach: f64,
        // S35 BMTR (batchReattachMTM, MT=116).  β reuses --reattach-attach-beta.
        /// Selection weight of the batched multiple-try reattachment move (0 ⇒ off; TS --weight-batch-reattach).
        #[arg(long = "weight-batch-reattach", default_value_t = 0.0)]
        weight_batch_reattach: f64,
        /// BMTR candidate count N (TS --bmtr-candidates, default 32).
        #[arg(long = "bmtr-candidates", default_value_t = 32)]
        bmtr_candidates: usize,
        /// BMTR external surrogate: carried | uniform (TS --bmtr-external, default carried).
        #[arg(long = "bmtr-external", default_value = "carried")]
        bmtr_external: String,
        /// BMTR BFS hop-reach (0 ⇒ whole reduced tree; TS --bmtr-reach).
        #[arg(long = "bmtr-reach", default_value_t = 0.0)]
        bmtr_reach: f64,
        /// BMTR non-realigning variant (TS --bmtr-no-realign).
        #[arg(long = "bmtr-no-realign", default_value_t = false)]
        bmtr_no_realign: bool,
        /// BMTR deferred-pendant Rao-Blackwellised variant (TS --bmtr-defer-pendant). DEFERRED-BY-NAME in
        /// the native engine (the deferred-pendant RB numeric is not yet ported) — accepted, then refused.
        #[arg(long = "bmtr-defer-pendant", default_value_t = false)]
        bmtr_defer_pendant: bool,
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
        /// F4.4 betaPower: temper the LIKELIHOOD by β∈[0,1] (the chain targets p(D|θ)^β·p(θ); the PRIOR is
        /// un-tempered).  1 = untempered (default).  For the full stepping-stone marginal likelihood use the
        /// `marginal-likelihood` subcommand (this is the single-rung primitive).
        #[arg(long = "beta-power", default_value_t = 1.0)]
        beta_power: f64,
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
        // S41 flag-name parity: TS options-spec uses --weight-invariable-pinv (key weightInvariablePinv);
        // the native flag must match so a TS manifest/command runs on the native binary.  (var stays weight_pinv.)
        #[arg(long = "weight-invariable-pinv", default_value_t = 1.0)]
        weight_pinv: f64,
        /// Sample the GTR substitution generator (Holmes-Rubin data-informed block-Gibbs on frequencies +
        /// exchangeabilities).  Seeded (fixed init, no rng draw) from the -m model Q.  Composes with --gamma/
        /// --invariable (folded on top); mutually exclusive with the other substitution owners.
        #[arg(long = "gtr", default_value_t = false)]
        gtr: bool,
        /// Selection weight of the GTR exchangeability block-Gibbs move (with --gtr; default 0 = exch frozen).
        #[arg(long = "weight-gtr-exch", default_value_t = 0.0)]
        weight_gtr_exch: f64,
        /// Selection weight of the GTR frequency block-Gibbs move (with --gtr).
        #[arg(long = "weight-gtr-freq", default_value_t = 1.0)]
        weight_gtr_freq: f64,
        /// GTR exchangeability block size K (with --gtr).
        #[arg(long = "gtr-block-size", default_value_t = 8)]
        gtr_block_size: usize,
        /// Disable the GTR unit-rate normalization of Q (matches TS `--no-gtr-normalize`; default normalized).
        #[arg(long = "no-gtr-normalize", default_value_t = false)]
        no_gtr_normalize: bool,
        /// Sample the GY94 codon dN/dS ω (Goldman-Yang M0).  Requires a codon model (`-m <codon.json>`); ω
        /// starts fixed at 0.4 (no rng draw) + is resampled by a log-RW slide.  Mutually exclusive with --gtr.
        #[arg(long = "sample-gy-omega", default_value_t = false)]
        sample_gy_omega: bool,
        /// Also sample the GY94 transition/transversion κ (with --sample-gy-omega; κ starts at 2).
        #[arg(long = "sample-gy-kappa", default_value_t = false)]
        sample_gy_kappa: bool,
        /// Selection weight of the GY94 ω slide (with --sample-gy-omega).
        #[arg(long = "weight-gy-omega", default_value_t = 1.0)]
        weight_gy_omega: f64,
        /// Selection weight of the GY94 κ slide (with --sample-gy-kappa).
        #[arg(long = "weight-gy-kappa", default_value_t = 1.0)]
        weight_gy_kappa: f64,
        /// Sample the RASER covarion/heterotachy switching rate ν (m hidden rate classes, Penn et al. 2008).
        /// DNA/protein; ν starts fixed at 1 (no rng draw) + log-RW slide.  Composes with alignment/topology
        /// (global scalar); mutually exclusive with the other substitution owners and with +Γ/+I.
        #[arg(long = "sample-raser", default_value_t = false)]
        sample_raser: bool,
        /// RASER hidden rate-class count m (with --sample-raser).
        #[arg(long = "raser-classes", default_value_t = 4)]
        raser_classes: usize,
        /// RASER initial Γ shape α for the per-class rate grid (with --sample-raser).
        #[arg(long = "raser-alpha", default_value_t = 1.0)]
        raser_alpha: f64,
        /// Also sample the RASER Γ shape α (with --sample-raser).
        #[arg(long = "sample-raser-alpha", default_value_t = false)]
        sample_raser_alpha: bool,
        /// Selection weight of the RASER ν slide (with --sample-raser).
        #[arg(long = "weight-raser-nu", default_value_t = 1.0)]
        weight_raser_nu: f64,
        /// Selection weight of the RASER α slide (with --sample-raser-alpha).
        #[arg(long = "weight-raser-alpha", default_value_t = 1.0)]
        weight_raser_alpha: f64,
        // S34 RASER per-site ν (--sample-raser-persite): per-column ν-class over a FIXED compound-generator grid
        // (FUBAR pattern) + conjugate Dirichlet weights.  ANY alphabet; FIXED-alignment (reuses --raser-classes [m]
        // + --raser-alpha).  Owns the substitution factor (mutually exclusive with the other sub owners).
        #[arg(long = "sample-raser-persite", default_value_t = false)]
        sample_raser_persite: bool,
        /// Number of ν-grid cells G (ignored if --raser-persite-nu-grid given).  TS --raser-persite-grid, default 4.
        #[arg(long = "raser-persite-grid", default_value_t = 4)]
        raser_persite_grid: usize,
        /// Explicit ν-grid (comma-separated ≥0; cell 0 = ν=0 conventional).  Overrides --raser-persite-grid.
        #[arg(long = "raser-persite-nu-grid")]
        raser_persite_nu_grid: Option<String>,
        /// Dirichlet concentration δ for the ν-class weights (TS --raser-persite-conc, default 1).
        #[arg(long = "raser-persite-conc", default_value_t = 1.0)]
        raser_persite_conc: f64,
        /// Selection weight of the per-site ν reassignment Gibbs (TS --weight-raser-persite-reassign, default 1).
        #[arg(long = "weight-raser-persite-reassign", default_value_t = 1.0)]
        weight_raser_persite_reassign: f64,
        /// Selection weight of the ν-class weight Gibbs (TS --weight-raser-persite-weights, default 1).
        #[arg(long = "weight-raser-persite-weights", default_value_t = 1.0)]
        weight_raser_persite_weights: f64,
        /// Sample the MutSel mutation-selection codon model (Halpern-Bruno).  Requires a codon model
        /// (`-m <codon.json>`); per-AA (or --mutsel-fitness codon) fitness starts fixed at 0 (no rng draw) +
        /// additive-RW slide.  Mutually exclusive with the other substitution owners; FIXED alignment.
        #[arg(long = "sample-mutsel", default_value_t = false)]
        sample_mutsel: bool,
        /// Also sample the MutSel HKY transition/transversion κ (with --sample-mutsel; κ starts at --mutsel-kappa).
        #[arg(long = "sample-mutsel-kappa", default_value_t = false)]
        sample_mutsel_kappa: bool,
        /// MutSel initial HKY κ (with --sample-mutsel).
        #[arg(long = "mutsel-kappa", default_value_t = 2.0)]
        mutsel_kappa: f64,
        /// MutSel fitness N(0,sd) prior standard deviation (with --sample-mutsel).
        #[arg(long = "mutsel-fitness-sd", default_value_t = 2.0)]
        mutsel_fitness_sd: f64,
        /// MutSel nucleotide freqs A,C,G,T (comma-separated; default = derived from the codon model composition).
        #[arg(long = "mutsel-nuc-freqs")]
        mutsel_nuc_freqs: Option<String>,
        /// MutSel fitness granularity: aa (20 per-amino-acid, default) | codon (61 per-codon).
        #[arg(long = "mutsel-fitness", default_value = "aa")]
        mutsel_fitness: String,
        /// Selection weight of the MutSel fitness slide (with --sample-mutsel).
        #[arg(long = "weight-mutsel-fitness", default_value_t = 1.0)]
        weight_mutsel_fitness: f64,
        /// Selection weight of the MutSel κ slide (with --sample-mutsel-kappa).
        #[arg(long = "weight-mutsel-kappa", default_value_t = 1.0)]
        weight_mutsel_kappa: f64,
        /// Detect per-site positive selection: a codon site-ω mixture (FUBAR/M8).  Each column is assigned to
        /// one of a FIXED GY94 ω-grid; the grid weights are a conjugate Dirichlet Gibbs draw.  Requires a
        /// codon model (`-m <codon.json>`); FIXED alignment.  Mutually exclusive with the other owners.
        #[arg(long = "sample-site-omega", default_value_t = false)]
        sample_site_omega: bool,
        /// Number of ω-grid cells G (with --sample-site-omega; G−1 values in (0,1] plus a cell at ω=2).
        #[arg(long = "site-omega-classes", default_value_t = 4)]
        site_omega_classes: usize,
        /// Explicit comma-separated fixed ω-grid (with --sample-site-omega), overriding --site-omega-classes.
        #[arg(long = "site-omega-grid")]
        site_omega_grid: Option<String>,
        /// Symmetric Dirichlet concentration δ on the ω-grid weights (with --sample-site-omega).
        #[arg(long = "site-omega-conc", default_value_t = 1.0)]
        site_omega_conc: f64,
        /// Selection weight of the per-site ω-class reassignment Gibbs sweep (with --sample-site-omega).
        #[arg(long = "weight-site-omega-reassign", default_value_t = 1.0)]
        weight_site_omega_reassign: f64,
        /// Selection weight of the conjugate grid-weight Gibbs draw (with --sample-site-omega).
        #[arg(long = "weight-site-omega-weights", default_value_t = 1.0)]
        weight_site_omega_weights: f64,
        /// Estimate SITE-HETEROGENEOUS amino-acid fitness profiles (MutSel-CAT): K sampled 20-aa profiles,
        /// a per-column class + conjugate Dirichlet weights + per-class fitness slides.  Requires a codon
        /// model (`-m <codon.json>`); FIXED alignment.  0 = off.  Mutually exclusive with the other owners.
        #[arg(long = "sample-mutsel-sites", default_value_t = 0)]
        sample_mutsel_sites: usize,
        /// MutSel-sites HKY κ (shared across profiles, held fixed; with --sample-mutsel-sites).
        #[arg(long = "mutsel-sites-kappa", default_value_t = 2.0)]
        mutsel_sites_kappa: f64,
        /// MutSel-sites per-free-aa fitness N(0,sd) prior standard deviation (with --sample-mutsel-sites).
        #[arg(long = "mutsel-sites-fitness-sd", default_value_t = 2.0)]
        mutsel_sites_fitness_sd: f64,
        /// MutSel-sites symmetric Dirichlet concentration δ on the profile-class weights (with --sample-mutsel-sites).
        #[arg(long = "mutsel-sites-conc", default_value_t = 1.0)]
        mutsel_sites_conc: f64,
        /// MutSel-sites nucleotide freqs A,C,G,T (shared; default = derived from the codon model composition).
        #[arg(long = "mutsel-sites-nuc-freqs")]
        mutsel_sites_nuc_freqs: Option<String>,
        /// Selection weight of the MutSel-sites per-class fitness slide (with --sample-mutsel-sites).
        #[arg(long = "weight-mutsel-sites-fitness", default_value_t = 1.0)]
        weight_mutsel_sites_fitness: f64,
        /// Selection weight of the MutSel-sites per-site reassignment Gibbs sweep (with --sample-mutsel-sites).
        #[arg(long = "weight-mutsel-sites-reassign", default_value_t = 1.0)]
        weight_mutsel_sites_reassign: f64,
        /// Selection weight of the MutSel-sites conjugate profile-weight Gibbs draw (with --sample-mutsel-sites).
        #[arg(long = "weight-mutsel-sites-weights", default_value_t = 1.0)]
        weight_mutsel_sites_weights: f64,
        /// Detect lineage-specific selection (PAML two-ratio branch model): a comma-separated set of
        /// FOREGROUND taxon names (their clade carries its own dN/dS ω; the rest is background).  Requires a
        /// codon model (`-m <codon.json>`).  FIXED topology (topology moves are forced off; alignment +
        /// branch-length moves stay).  Mutually exclusive with the other substitution owners.
        #[arg(long = "branch-omega")]
        branch_omega: Option<String>,
        /// branch-ω foreground scope: 'stem' (default, only the edge into the clade) | 'clade' (stem + the
        /// whole subtree).  With --branch-omega.
        #[arg(long = "branch-omega-mode", default_value = "stem")]
        branch_omega_mode: String,
        /// branch-ω transition/transversion ratio κ (held fixed; with --branch-omega).
        #[arg(long = "branch-omega-kappa", default_value_t = 2.0)]
        branch_omega_kappa: f64,
        /// Selection weight of the branch-ω per-class ω slides (with --branch-omega).
        #[arg(long = "weight-branch-omega", default_value_t = 1.0)]
        weight_branch_omega: f64,
        /// Detect positive selection at SPECIFIC SITES on a LINEAGE (Yang-Nielsen branch-site model A): a
        /// comma-separated FOREGROUND clade; a 4-class site×branch ω mixture (ω0/1/ω2≥1).  Requires a codon
        /// model (`-m <codon.json>`).  FIXED alignment + FIXED topology (both move families forced off; the
        /// moving-alignment variant is deferred).  Mutually exclusive with the other substitution owners.
        #[arg(long = "branch-site-omega")]
        branch_site_omega: Option<String>,
        /// branch-site-ω foreground scope: 'stem' (default) | 'clade'.  With --branch-site-omega.
        #[arg(long = "branch-site-omega-mode", default_value = "stem")]
        branch_site_omega_mode: String,
        /// branch-site-ω transition/transversion ratio κ (held fixed; with --branch-site-omega).
        #[arg(long = "branch-site-omega-kappa", default_value_t = 2.0)]
        branch_site_omega_kappa: f64,
        /// Selection weight of each branch-site-ω slide (ω0 and ω2; with --branch-site-omega).
        #[arg(long = "weight-branch-site-omega", default_value_t = 1.0)]
        weight_branch_site_omega: f64,
        /// With --branch-site-omega: also CO-SAMPLE THE ALIGNMENT (default off ⇒ fixed alignment).  Enables
        /// alignBranch + alignNode realignment, re-seating born columns into a site-class from the class-weight
        /// prior (the born-only column repair).  The topology stays fixed (the foreground clade stays monophyletic).
        #[arg(long = "branch-site-omega-moving", default_value_t = false)]
        branch_site_omega_moving: bool,
        /// PARTITIONED analysis: a GIVEN per-column category, each with its own relative rate (mean 1) over
        /// the shared base model.  SPEC = 'codon' (columns 0,1,2 mod 3 → three categories) OR 1-based
        /// inclusive ranges 'lo-hi:name,...' (uncovered columns → a trailing 'rest').  Any alphabet.  FIXED
        /// alignment (alignment + topology moves off).  Mutually exclusive with the other substitution owners.
        #[arg(long = "partition")]
        partition: Option<String>,
        /// Partition substitution model: 'linked-rate' (default, shared base Q × per-category rate) |
        /// 'unlinked-gtr' (each category ALSO gets its OWN GTR, sampled).  With --partition.
        #[arg(long = "partition-model", default_value = "linked-rate")]
        partition_model: String,
        /// Symmetric Dirichlet concentration δ on the per-category rate-mass simplex (with --partition).
        #[arg(long = "partition-conc", default_value_t = 1.0)]
        partition_conc: f64,
        /// --partition-model unlinked-gtr: Dirichlet concentration on each category's equilibrium frequencies.
        #[arg(long = "partition-freq-conc", default_value_t = 1.0)]
        partition_freq_conc: f64,
        /// --partition-model unlinked-gtr: Dirichlet concentration on each category's exchangeabilities.
        #[arg(long = "partition-exch-conc", default_value_t = 1.0)]
        partition_exch_conc: f64,
        /// Selection weight of the per-category relative-rate Dirichlet-RW move (with --partition).
        #[arg(long = "weight-partition-rate", default_value_t = 1.0)]
        weight_partition_rate: f64,
        /// --partition-model unlinked-gtr: selection weight of the per-category frequency RW move.
        #[arg(long = "weight-partition-freq", default_value_t = 1.0)]
        weight_partition_freq: f64,
        /// --partition-model unlinked-gtr: selection weight of the per-category exchangeability RW move.
        #[arg(long = "weight-partition-exch", default_value_t = 1.0)]
        weight_partition_exch: f64,
        /// CAT model (PhyloBayes DP site-profile mixture): each column → a latent class with its own
        /// equilibrium (F81/Poisson exchangeabilities); the class count is inferred (Neal Alg-8).  Any
        /// alphabet.  Co-samples the alignment; topology co-sampling is opt-in (topology movers forced off).
        /// Mutually exclusive with the other substitution owners.
        #[arg(long = "sample-cat", default_value_t = false)]
        sample_cat: bool,
        /// With --sample-cat: initial DP concentration α (larger ⇒ more classes; resampled by default).
        #[arg(long = "cat-alpha", default_value_t = 1.0)]
        cat_alpha: f64,
        /// With --sample-cat: number of Neal Algorithm-8 auxiliary classes m in the reassignment sweep.
        #[arg(long = "cat-aux-classes", default_value_t = 3)]
        cat_aux_classes: usize,
        /// With --sample-cat: run CAT-GTR (every class shares one sampled set of GTR exchangeabilities)
        /// instead of CAT-Poisson (uniform exchangeabilities).
        #[arg(long = "cat-gtr", default_value_t = false)]
        cat_gtr: bool,
        /// With --sample-cat: selection weight of the per-column class-reassignment Gibbs sweep.
        #[arg(long = "weight-cat-reassign", default_value_t = 1.0)]
        weight_cat_reassign: f64,
        /// With --sample-cat: selection weight of the per-class equilibrium (profile) resampling move.
        #[arg(long = "weight-cat-profile", default_value_t = 1.0)]
        weight_cat_profile: f64,
        /// With --sample-cat: selection weight of the DP concentration α slice move (0 = hold α fixed).
        #[arg(long = "weight-cat-alpha", default_value_t = 1.0)]
        weight_cat_alpha: f64,
        /// With --sample-cat --cat-gtr: selection weight of the shared-exchangeabilities resampling move.
        #[arg(long = "weight-cat-rho", default_value_t = 1.0)]
        weight_cat_rho: f64,
        /// With --sample-cat: selection weight of the CAT TOPOLOGY co-sampling move (the tkfdpTopology move).
        /// DEFERRED-BY-NAME in the native engine (the tkfdpTopology move — symmetric NNI + decoupled realign
        /// through the born-only column-changing repair — is not yet ported) — accepted, then refused if > 0.
        #[arg(long = "weight-cat-topology", default_value_t = 0.0)]
        weight_cat_topology: f64,
        /// Resample a site-class profile MIXTURE (LG+C-style) via Holmes-Rubin block-Gibbs (weights +
        /// per-class profiles + shared exchangeabilities).  Requires a profile-mixture model (`-m lg-c10.json`
        /// etc.).  FIXED alignment.  Mutually exclusive with the other substitution owners / +Γ / +I.
        #[arg(long = "sample-cmixture", default_value_t = false)]
        sample_cmixture: bool,
        /// With --sample-cmixture: selection weight of the mixing-weight (Dirichlet) block-Gibbs move.
        #[arg(long = "weight-cmixture-weights", default_value_t = 1.0)]
        weight_cmixture_weights: f64,
        /// With --sample-cmixture: selection weight of the per-class profile block-Gibbs move.
        #[arg(long = "weight-cmixture-profiles", default_value_t = 1.0)]
        weight_cmixture_profiles: f64,
        /// With --sample-cmixture: selection weight of the shared-exchangeability block-Gibbs move (default 0 = exch fixed).
        #[arg(long = "weight-cmixture-exch", default_value_t = 0.0)]
        weight_cmixture_exch: f64,
        /// With --sample-cmixture: DISABLE per-class unit-rate Q normalization (normalization is on by default).
        #[arg(long = "no-cmixture-normalize", default_value_t = false)]
        no_cmixture_normalize: bool,

        // ── cap-2 TKF-DP coevolution (--sample-tkfdp): pairwise column coupling over a C-mixture base ──
        /// Sample a cap-2 TKF-DP column-coevolution model (pairwise two-site couplings; \secref{tkfdp}): a shared
        /// Potts matrix H + a CRP column-partition + concentration α_z, over a C-mixture base.  Requires a
        /// profile-mixture model (`-m lg-c10.json` etc.).  FIXED alignment + topology (keeps treeScale/branchSlide
        /// + the TKF-DP Gibbs ops).  Owns the substitution factor.  (cap>2 dynfield is a separate, unported model.)
        #[arg(long = "sample-tkfdp", default_value_t = false)]
        sample_tkfdp: bool,
        /// With --sample-tkfdp: selection weight of the column-reassignment Gibbs sweep.
        #[arg(long = "weight-tkfdp-reassign", default_value_t = 1.0)]
        weight_tkfdp_reassign: f64,
        /// With --sample-tkfdp: selection weight of the Potts-entry slide.
        #[arg(long = "weight-tkfdp-potts", default_value_t = 1.0)]
        weight_tkfdp_potts: f64,
        /// With --sample-tkfdp: standard deviation σ_H of the iid N(0,σ_H²) prior on the Potts entries.
        #[arg(long = "tkfdp-sigma-h", default_value_t = 1.0)]
        tkfdp_sigma_h: f64,
        /// With --sample-tkfdp: fraction of unflagged columns swept per reassign Gibbs call.
        #[arg(long = "tkfdp-reassign-subsample", default_value_t = 0.01)]
        tkfdp_reassign_subsample: f64,
        /// With --sample-tkfdp: initial CRP concentration α_z.
        #[arg(long = "tkfdp-alphaz", default_value_t = 1.0)]
        tkfdp_alphaz: f64,
        /// With --sample-tkfdp: ALSO sample the CRP concentration α_z (a log-α_z slice under a Gamma(1,1) prior).
        #[arg(long = "sample-tkfdp-alphaz", default_value_t = false)]
        sample_tkfdp_alphaz: bool,
        /// With --sample-tkfdp-alphaz: selection weight of the α_z concentration slice.
        #[arg(long = "weight-tkfdp-alphaz", default_value_t = 1.0)]
        weight_tkfdp_alphaz: f64,
        /// With --sample-tkfdp: live-entry ceiling of the per-class-pair pPmarg memo (RAM-only, correctness-neutral).
        #[arg(long = "tkfdp-pair-cache-max", default_value_t = 1000000.0)]
        tkfdp_pair_cache_max: f64,
        /// With --sample-tkfdp: DP-6b annealed column-changing repair rungs (EXPERIMENTAL; not ported — refused if >0).
        #[arg(long = "tkfdp-anneal-rungs", default_value_t = 0)]
        tkfdp_anneal_rungs: i64,
        /// With --sample-tkfdp: S-1 pinned-pair realign co-sampling (not ported — refused).
        #[arg(long = "tkfdp-realign", default_value_t = false)]
        tkfdp_realign: bool,
        /// With --sample-tkfdp: TKF-DP topology co-sampling weight (not ported — refused if >0).
        #[arg(long = "weight-tkfdp-topology", default_value_t = 0.0)]
        weight_tkfdp_topology: f64,
        /// Electric Monk / fixed-alignment mode: turn the indel model OFF (logIndel ≡ 0, gaps = missing data),
        /// pure Felsenstein substitution over the fixed columns.  Disables the realigning moves
        /// (alignBranch/Node/Subtree + reattachMtm); KEEPS pruneGraft (non-realigning SPR) + branch-length +
        /// substitution moves.  Composes with any substitution model.  Owns the indel factor.
        #[arg(long = "electric-monk", default_value_t = false)]
        electric_monk: bool,

        // ── MixFrag fragment-mixture indel model (--mixfrag fixed / --sample-mixfrag resampled) ──
        /// Use the MixFrag fragment-mixture indel model as the indel TARGET factor (instead of TKF92), with the
        /// mixture held FIXED.  No value ⇒ the bundled trained F=2 Pfam mixture; a JSON file
        /// {"exts":[...],"weights":[...]} ⇒ that mixture.  λ/μ are the model's TKF92 rates (held fixed unless
        /// --sample-indel; the r-slide is auto-disabled since MixFrag owns r).  Keeps the realigning moves.
        #[arg(long = "mixfrag", num_args = 0..=1, default_missing_value = "")]
        mixfrag: Option<String>,
        /// Use MixFrag AND RESAMPLE its fragtype mixture {(r_f,w_f)} (per-fragtype r_f ~ U(0,1), weights ~ Dir(1),
        /// via scalar Metropolis logit-slides).  No value ⇒ start from the F=2 Pfam mixture; a JSON file ⇒ start
        /// there.  Mutually exclusive with --mixfrag.
        #[arg(long = "sample-mixfrag", num_args = 0..=1, default_missing_value = "")]
        sample_mixfrag: Option<String>,
        /// Alias for --electric-monk (backward-compat): a fixed-alignment, gaps-as-missing, indel-off run.
        #[arg(long = "beast-mode", default_value_t = false)]
        beast_mode: bool,
        /// High-level indel-model front-door (explicit flags still win): tkf92 (default; no-op) | mixfrag
        /// (==--mixfrag) | sample-mixfrag (==--sample-mixfrag) | off / none / electric-monk (==--electric-monk).
        #[arg(long = "indel-model", default_value = "")]
        indel_model: String,
        /// Print acceptance rates / diagnostics after the run (stderr only; does NOT affect -o) — accepted for
        /// CLI-surface parity with the TS CLI.
        #[arg(short = 'v', long = "verbose", default_value_t = false)]
        verbose: bool,
        /// Sample the summed-out-MSA target π(H,anc) ∝ P_seq(seqs)·P(align|seqs): a full-sequence model P_seq
        /// (the MSA summed OUT of each per-branch marginal) + the explicit alignment as a NORMALISED nuisance
        /// (Service-A).  Ancestral residues are a sampled latent, co-sampled on the alignment moves.  OWNS both
        /// likelihood factors ⇒ mutually exclusive with --mixfrag / --sample-mixfrag / --mixdom / --sample-mixdom
        /// / --electric-monk; disables TOPOLOGY moves (alignment + branch-length + ancestral moves remain).
        #[arg(long = "summed-out-msa", default_value_t = false)]
        summed_out_msa: bool,
        /// With --summed-out-msa: the summed-out sequence model P_seq — 'fixed-pairhmm' (default; a fixed
        /// time-independent pair HMM demonstrator) or 'tkf92-identity' (the TKF92 summed-out marginal; a
        /// sanity/reference mode that reproduces the base-TKF92 chain).
        #[arg(long = "summed-out-model", default_value = "fixed-pairhmm")]
        summed_out_model: String,
        /// With --summed-out-msa: the Service-A alignment-auxiliary P(align|seqs) model.  'tkf92' (default).
        /// ('uniform' is not ported to the native engine — deferred-by-name.)
        #[arg(long = "align-aux", default_value = "tkf92")]
        align_aux: String,

        // ── MixDom generalised Phylo-HMM (--mixdom ordered / --sample-mixdom train) ──
        /// Use the MixDom generalised Phylo-HMM as the JOINT substitution+indel target (the bundled d3f1 model:
        /// 3 contiguous-domain classes, each its own TKF92 indel + profile).  Within-gap ordering ψ is
        /// co-sampled (resampleOrdering).  Requires the 20-aa PAML residue order (-m lg/wag/jtt/dayhoff);
        /// FIXED-topology (keeps the realigning + branch-length moves).  Owns BOTH likelihood factors.
        #[arg(long = "mixdom", default_value_t = false)]
        mixdom: bool,
        /// Use MixDom (as --mixdom) AND RESAMPLE its per-domain parameters (π/exch Holmes-Rubin block-Gibbs,
        /// λ/μ slides, ν Dirichlet, κ_main Beta).  Mutually exclusive with --mixdom.
        #[arg(long = "sample-mixdom", default_value_t = false)]
        sample_mixdom: bool,

        // ── §A5 trait-CTMC (Lemey discrete-trait phylogeography) — a THIRD additive likelihood factor ──
        /// Lemey discrete-trait phylogeography CTMC as an ADDITIVE tempered likelihood factor: a comma-separated
        /// list of trait STATES in index order (e.g. "us,uk,china"), scored by Felsenstein pruning over a
        /// one-column trait alignment.  Requires --trait-data.  Composes with any substitution/indel model.
        #[arg(long = "trait-ctmc")]
        trait_ctmc: Option<String>,
        /// With --trait-ctmc: a TSV mapping each leaf NAME to its trait state (name<TAB>state; #/blank lines
        /// skipped).  Leaves absent from the file are treated as missing (full wildcard).
        #[arg(long = "trait-data")]
        trait_data: Option<String>,
        /// With --trait-ctmc: enable BSSVS sparse-route indicators + the bit-flip move.
        #[arg(long = "trait-bssvs", default_value_t = false)]
        trait_bssvs: bool,
        /// Selection weight of the trait exchangeability Dirichlet move (with --trait-ctmc).
        #[arg(long = "weight-trait-exch", default_value_t = 1.0)]
        weight_trait_exch: f64,
        /// Selection weight of the trait frequency Dirichlet move (with --trait-ctmc).
        #[arg(long = "weight-trait-freq", default_value_t = 1.0)]
        weight_trait_freq: f64,
        /// Selection weight of the trait clock-rate slide (with --trait-ctmc).
        #[arg(long = "weight-trait-rate", default_value_t = 1.0)]
        weight_trait_rate: f64,
        /// Selection weight of the BSSVS indicator bit-flip (with --trait-ctmc --trait-bssvs).
        #[arg(long = "weight-trait-bssvs", default_value_t = 1.0)]
        weight_trait_bssvs: f64,

        // ── Mode-2 (dated time-tree) foundation: constant coalescent + clock (UCLN default / --strict-clock) ──
        /// Dated time-tree mode: reparameterize branch lengths as (node age × per-edge clock rate).  Samples
        /// node ages + clock rates with the dated moves instead of the Mode-1 branch-length / topology moves.
        /// v1 foundation: constant-size coalescent (fixed Ne = the warm-start MLE) + the relaxed UCLN clock
        /// (default) or --strict-clock.  (--dates tip-dating + the tree-prior selectors are later increments.)
        #[arg(long = "time-tree", default_value_t = false)]
        time_tree: bool,
        /// With --time-tree: a STRICT (single shared rate) molecular clock instead of the default UCLN relaxed clock.
        #[arg(long = "strict-clock", default_value_t = false)]
        strict_clock: bool,
        /// With --time-tree: fix the coalescent effective size Ne (default = the warm-start MLE S/(N−1)).
        #[arg(long = "coalescent-ne")]
        coalescent_ne: Option<f64>,
        /// With --time-tree: the clock-rate log-normal prior log-mean M (default = fit to the warm-start rates).
        #[arg(long = "clock-mean")]
        clock_mean: Option<f64>,
        /// With --time-tree: the clock-rate log-normal prior log-sd σ (default = max(0.25, fitted sd)).
        #[arg(long = "clock-sd")]
        clock_sd: Option<f64>,
        /// With --time-tree: a TSV of per-leaf sampling dates (name<TAB>date; date = a decimal year e.g.
        /// 2003.5, or a YYYY[-MM[-DD]] calendar string).  Serial (dated) tips make the heterochronous
        /// coalescent / fossilised-birth-death / epi priors.  Absent ⇒ all tips contemporaneous (age 0).
        #[arg(long = "dates")]
        dates: Option<String>,
        /// With --time-tree: monophyly constraint(s) — pipe-separated clades of comma-separated taxa, e.g.
        /// "A,B,C|D,E".  Each clade is bound monophyletic (the Extension-I candidate filter + a −∞-or-0 root
        /// indicator).  The initial tree must already satisfy them.  TS --constraint.
        #[arg(long = "constraint")]
        constraint: Option<String>,
        /// With --time-tree: node-age calibration(s) — pipe-separated "TAXA:family:params[:offset]", e.g.
        /// "A,B:lognormal:0.5,0.3:0.1|C,D:exponential:1".  family ∈ lognormal(logMean,logSd) | exponential(mean) |
        /// gamma(shape,rate) | uniform(width) | normal(mean,sd).  Binds the clade monophyletic + scores t_MRCA.  TS --calibrate.
        #[arg(long = "calibrate")]
        calibrate: Option<String>,
        /// Heled-Drummond calibration correction (condition the tree prior on the calibrated age).  DEFERRED in
        /// the native binary (the coalescent marginal is function-valued) — refused if set.
        #[arg(long = "calibrate-correction", default_value_t = false)]
        calibrate_correction: bool,
        /// With --time-tree + --dates: sampled tip-date uncertainty — pipe-separated "name:family:params", e.g.
        /// "T1:uniform:0.5|T2:normal:0.3".  uniform(half-width w>0) OR uniform(lo,hi date bounds); normal(sd>0).
        /// Adds a leaf-age prior + a bounded slide move.  TS --date-uncertainty.
        #[arg(long = "date-uncertainty")]
        date_uncertainty: Option<String>,
        /// Tip-date slide proposal window scale (TS --tip-date-window, default 1).
        #[arg(long = "tip-date-window", default_value_t = 1.0)]
        tip_date_window: f64,
        /// Selection weight of the tip-date slide (TS --weight-tip-date, default 1).
        #[arg(long = "weight-tip-date", default_value_t = 1.0)]
        weight_tip_date: f64,
        /// Time-tree prior: the Yule pure-birth process (a diversification prior) instead of the coalescent —
        /// every lineage splits at a constant birth rate λ (no extinction), λ inferred by a conjugate-Gamma
        /// resample, with a default Exponential root-age prior fixing the time scale.  IMPLIES --time-tree.
        #[arg(long = "yule", default_value_t = false)]
        yule: bool,
        /// With --yule: rate of the Exponential prior on the birth rate λ.
        #[arg(long = "yule-lambda-prior", default_value_t = 1.0)]
        yule_lambda_prior: f64,
        /// With --yule: rate of the Exponential prior on the root age (sets the time scale).
        #[arg(long = "yule-root-prior", default_value_t = 1.0)]
        yule_root_prior: f64,
        /// With --yule: selection weight of the birth-rate λ Gibbs move.
        #[arg(long = "weight-yule-lambda", default_value_t = 1.0)]
        weight_yule_lambda: f64,
        /// Time-tree prior: the constant-rate birth-death process (the death-augmented Yule) instead of the
        /// coalescent — lineages split at birth rate λ and die at rate μ (0≤μ<λ), present-day sampling ρ.  The
        /// identifiable net diversification d=λ−μ and turnover ε=μ/λ are inferred by Metropolis slides, with a
        /// default Exponential root-age prior fixing the time scale.  IMPLIES --time-tree.
        #[arg(long = "birth-death", default_value_t = false)]
        birth_death: bool,
        /// With --birth-death: rate of the Exponential prior on net diversification d=λ−μ.
        #[arg(long = "bd-diversification-prior", default_value_t = 1.0)]
        bd_diversification_prior: f64,
        /// With --birth-death: present-day sampling fraction ρ∈(0,1] (1 = complete sampling).
        #[arg(long = "bd-sampling-fraction", default_value_t = 1.0)]
        bd_sampling_fraction: f64,
        /// With --birth-death: rate of the Exponential prior on the root age (sets the time scale).
        #[arg(long = "bd-root-prior", default_value_t = 1.0)]
        bd_root_prior: f64,
        /// With --birth-death: move weight of the net-diversification (d) slide.
        #[arg(long = "weight-bd-diversification", default_value_t = 1.0)]
        weight_bd_diversification: f64,
        /// With --birth-death: move weight of the turnover (ε) slide.
        #[arg(long = "weight-bd-turnover", default_value_t = 1.0)]
        weight_bd_turnover: f64,
        /// Time-tree prior: an EXPONENTIAL-growth coalescent, Ne(t)=Ne0·exp(−g·t) back from the present —
        /// estimates the growth rate g (>0 growing, <0 declining) and present size Ne0.  Reduces to the
        /// constant-Ne coalescent at g=0.  IMPLIES --time-tree.
        #[arg(long = "growth-coalescent-exp", default_value_t = false)]
        growth_coalescent_exp: bool,
        /// With --growth-coalescent-exp: rate of the Exponential prior on 1/Ne0 (the present size).
        #[arg(long = "growth-exp-ne-prior", default_value_t = 1.0)]
        growth_exp_ne_prior: f64,
        /// With --growth-coalescent-exp: SD of the Normal(0, sd) prior on the (signed) growth rate g.
        #[arg(long = "growth-exp-rate-sd", default_value_t = 1.0)]
        growth_exp_rate_sd: f64,
        /// With --growth-coalescent-exp: move weight of the Ne0 conjugate-Gibbs draw.
        #[arg(long = "weight-growth-exp-ne", default_value_t = 1.0)]
        weight_growth_exp_ne: f64,
        /// With --growth-coalescent-exp: move weight of the growth-rate g slide.
        #[arg(long = "weight-growth-exp-rate", default_value_t = 1.0)]
        weight_growth_exp_rate: f64,
        /// Time-tree prior: a LOGISTIC-growth coalescent, Ne(t)=K/(1+q·exp(−g·t)) with q=(K−N0)/N0 — a growing
        /// population that saturates at carrying capacity K (present size N0, growth rate g).  Reduces to the
        /// constant-N0 coalescent at g=0.  IMPLIES --time-tree.
        #[arg(long = "growth-coalescent-logistic", default_value_t = false)]
        growth_coalescent_logistic: bool,
        /// With --growth-coalescent-logistic: rate of the Exponential prior on 1/N0 (present size).
        #[arg(long = "growth-logistic-n0-prior", default_value_t = 1.0)]
        growth_logistic_n0_prior: f64,
        /// With --growth-coalescent-logistic: rate of the Exponential prior on 1/K (carrying capacity).
        #[arg(long = "growth-logistic-k-prior", default_value_t = 1.0)]
        growth_logistic_k_prior: f64,
        /// With --growth-coalescent-logistic: SD of the Normal(0, sd) prior on the (signed) growth rate g.
        #[arg(long = "growth-logistic-rate-sd", default_value_t = 1.0)]
        growth_logistic_rate_sd: f64,
        /// With --growth-coalescent-logistic: move weight of the N0 slide.
        #[arg(long = "weight-growth-logistic-n0", default_value_t = 1.0)]
        weight_growth_logistic_n0: f64,
        /// With --growth-coalescent-logistic: move weight of the K slide.
        #[arg(long = "weight-growth-logistic-k", default_value_t = 1.0)]
        weight_growth_logistic_k: f64,
        /// With --growth-coalescent-logistic: move weight of the growth-rate g slide.
        #[arg(long = "weight-growth-logistic-rate", default_value_t = 1.0)]
        weight_growth_logistic_rate: f64,
        /// Time-tree prior: the serially-sampled fossilised birth-death — like --birth-death but with sampling
        /// THROUGH TIME at Poisson rate ψ (dated tips via --dates).  Infers net diversification d=λ−μ, turnover
        /// ε=μ/λ, and the serial sampling rate ψ.  IMPLIES --time-tree.
        #[arg(long = "fbd", default_value_t = false)]
        fbd: bool,
        /// With --fbd: rate of the Exponential prior on net diversification d=λ−μ.
        #[arg(long = "fbd-diversification-prior", default_value_t = 1.0)]
        fbd_diversification_prior: f64,
        /// With --fbd: rate of the Exponential prior on the serial (through-time) sampling rate ψ.
        #[arg(long = "fbd-serial-rate-prior", default_value_t = 1.0)]
        fbd_serial_rate_prior: f64,
        /// With --fbd: present-day sampling fraction ρ∈(0,1].
        #[arg(long = "fbd-sampling-fraction", default_value_t = 1.0)]
        fbd_sampling_fraction: f64,
        /// With --fbd: rate of the Exponential prior on the root age (sets the time scale).
        #[arg(long = "fbd-root-prior", default_value_t = 1.0)]
        fbd_root_prior: f64,
        /// With --fbd: removal probability r∈[0,1] on sampling (1 = every sample is a terminal tip; r<1 admits
        /// sampled ancestors — the SA toggle, --weight-fbd-sa).
        #[arg(long = "fbd-removal-prob", default_value_t = 1.0)]
        fbd_removal_prob: f64,
        /// With --fbd: move weight of the net-diversification (d) slide.
        #[arg(long = "weight-fbd-diversification", default_value_t = 1.0)]
        weight_fbd_diversification: f64,
        /// With --fbd: move weight of the turnover (ε) slide.
        #[arg(long = "weight-fbd-turnover", default_value_t = 1.0)]
        weight_fbd_turnover: f64,
        /// With --fbd: move weight of the serial-sampling-rate (ψ) slide.
        #[arg(long = "weight-fbd-serial-rate", default_value_t = 1.0)]
        weight_fbd_serial_rate: f64,
        /// With --fbd and --fbd-removal-prob below 1: move weight of the add/remove-sampled-ancestor toggle.
        #[arg(long = "weight-fbd-sa", default_value_t = 0.0)]
        weight_fbd_sa: f64,
        /// Time-tree prior: birth-death skyline (BDSKY) — the piecewise-constant R_e(t) estimator.  Backward time
        /// is split into L equal intervals; per-interval R_e + shared becoming-uninfectious rate δ=μ+ψ + sampling
        /// proportion s=ψ/δ are inferred.  Dated tips via --dates (default ρ=0 serial epidemic).  IMPLIES --time-tree.
        #[arg(long = "bdsky", default_value_t = false)]
        bdsky: bool,
        /// With --bdsky: number of equidistant skyline intervals L.
        #[arg(long = "bdsky-intervals", default_value_t = 5)]
        bdsky_intervals: usize,
        /// With --bdsky: explicit absolute interval change-times (ascending, comma-separated; L−1 values).
        #[arg(long = "bdsky-change-times")]
        bdsky_change_times: Option<String>,
        /// With --bdsky: present-day sampling fraction ρ∈[0,1] (0 = ongoing serial epidemic).
        #[arg(long = "bdsky-rho", default_value_t = 0.0)]
        bdsky_rho: f64,
        /// With --bdsky: log-sd of the LogNormal prior on each per-interval R_e (log-mean 0 ⇒ median 1).
        #[arg(long = "bdsky-re-sd", default_value_t = 1.0)]
        bdsky_re_sd: f64,
        /// With --bdsky: rate of the Exponential prior on the shared becoming-uninfectious rate δ.
        #[arg(long = "bdsky-delta-prior", default_value_t = 1.0)]
        bdsky_delta_prior: f64,
        /// With --bdsky: rate of the Exponential prior on the root age (sets the time scale).
        #[arg(long = "bdsky-root-prior", default_value_t = 1.0)]
        bdsky_root_prior: f64,
        /// With --bdsky: move weight of the per-interval R_e slide.
        #[arg(long = "weight-bdsky-re", default_value_t = 1.0)]
        weight_bdsky_re: f64,
        /// With --bdsky: move weight of the becoming-uninfectious-rate (δ) slide.
        #[arg(long = "weight-bdsky-delta", default_value_t = 1.0)]
        weight_bdsky_delta: f64,
        /// With --bdsky: move weight of the sampling-proportion (s) slide.
        #[arg(long = "weight-bdsky-sampling-proportion", default_value_t = 1.0)]
        weight_bdsky_sampling_proportion: f64,
        /// Time-tree prior: birth-death SIR (BDSIR) — the skyline with per-interval R_e driven by a deterministic
        /// SIR solve, so R_e(t)=R_0·S(t)/N declines as susceptibles deplete.  Infers R_0, δ, s (population N fixed
        /// by default, or sampled with --bdsir-sample-n).  Dated tips via --dates.  IMPLIES --time-tree.
        #[arg(long = "bdsir", default_value_t = false)]
        bdsir: bool,
        /// With --bdsir: number of equidistant intervals discretising the SIR-driven R_e(t) curve.
        #[arg(long = "bdsir-intervals", default_value_t = 10)]
        bdsir_intervals: usize,
        /// With --bdsir: total population size N (susceptible + infected); fixed unless --bdsir-sample-n.
        #[arg(long = "bdsir-population", default_value_t = 1000.0)]
        bdsir_population: f64,
        /// With --bdsir: also sample the population size N (opt-in; LogNormal prior centred on --bdsir-population).
        #[arg(long = "bdsir-sample-n", default_value_t = false)]
        bdsir_sample_n: bool,
        /// With --bdsir: log-mean of the LogNormal prior on R_0 (default log 2 ⇒ median 2).
        #[arg(long = "bdsir-r0-mean", default_value_t = std::f64::consts::LN_2)]
        bdsir_r0_mean: f64,
        /// With --bdsir: log-sd of the LogNormal prior on R_0.
        #[arg(long = "bdsir-r0-sd", default_value_t = 0.5)]
        bdsir_r0_sd: f64,
        /// With --bdsir: rate of the Exponential prior on the becoming-uninfectious rate δ.
        #[arg(long = "bdsir-delta-prior", default_value_t = 1.0)]
        bdsir_delta_prior: f64,
        /// With --bdsir: present-day sampling fraction ρ∈[0,1] (0 = ongoing serial epidemic).
        #[arg(long = "bdsir-rho", default_value_t = 0.0)]
        bdsir_rho: f64,
        /// With --bdsir: rate of the Exponential prior on the root age (= epidemic origin).
        #[arg(long = "bdsir-root-prior", default_value_t = 1.0)]
        bdsir_root_prior: f64,
        /// With --bdsir: move weight of the R_0 slide.
        #[arg(long = "weight-bdsir-r0", default_value_t = 1.0)]
        weight_bdsir_r0: f64,
        /// With --bdsir: move weight of the δ slide.
        #[arg(long = "weight-bdsir-delta", default_value_t = 1.0)]
        weight_bdsir_delta: f64,
        /// With --bdsir: move weight of the sampling-proportion (s) slide.
        #[arg(long = "weight-bdsir-sampling-proportion", default_value_t = 1.0)]
        weight_bdsir_sampling_proportion: f64,
        /// With --bdsir --bdsir-sample-n: move weight of the population-size (N) slide.
        #[arg(long = "weight-bdsir-n", default_value_t = 1.0)]
        weight_bdsir_n: f64,
        /// Time-tree prior: PhyDyn — the SIR COALESCENT (Volz), a deterministic SIR pinning the coalescent Ne(t)
        /// with pure-recovery γ (no sampling) and a SAMPLED origin above the root.  Delivers R_0, γ, prevalence
        /// I(t).  Dated tips via --dates.  IMPLIES --time-tree.
        #[arg(long = "phydyn", default_value_t = false)]
        phydyn: bool,
        /// With --phydyn: total population size N (fixed unless --phydyn-sample-n).
        #[arg(long = "phydyn-population", default_value_t = 1000.0)]
        phydyn_population: f64,
        /// With --phydyn: also sample the population size N (opt-in; LogNormal prior centred on --phydyn-population).
        #[arg(long = "phydyn-sample-n", default_value_t = false)]
        phydyn_sample_n: bool,
        /// With --phydyn: log-mean of the LogNormal prior on R_0 (default log 2 ⇒ median 2).
        #[arg(long = "phydyn-r0-mean", default_value_t = std::f64::consts::LN_2)]
        phydyn_r0_mean: f64,
        /// With --phydyn: log-sd of the LogNormal prior on R_0.
        #[arg(long = "phydyn-r0-sd", default_value_t = 0.5)]
        phydyn_r0_sd: f64,
        /// With --phydyn: rate of the Exponential prior on the recovery rate γ.
        #[arg(long = "phydyn-gamma-prior", default_value_t = 1.0)]
        phydyn_gamma_prior: f64,
        /// With --phydyn: rate of the Exponential prior on the (above-root) epidemic origin time.
        #[arg(long = "phydyn-origin-prior", default_value_t = 1.0)]
        phydyn_origin_prior: f64,
        /// With --phydyn: number of RK4 sub-steps for the SIR solve (omit ⇒ adaptive phydyn_substeps_for).
        #[arg(long = "phydyn-substeps")]
        phydyn_substeps: Option<i64>,
        /// With --phydyn: move weight of the R_0 slide.
        #[arg(long = "weight-phydyn-r0", default_value_t = 1.0)]
        weight_phydyn_r0: f64,
        /// With --phydyn: move weight of the recovery-rate (γ) slide.
        #[arg(long = "weight-phydyn-gamma", default_value_t = 1.0)]
        weight_phydyn_gamma: f64,
        /// With --phydyn: move weight of the origin slide.
        #[arg(long = "weight-phydyn-origin", default_value_t = 1.0)]
        weight_phydyn_origin: f64,
        /// With --phydyn --phydyn-sample-n: move weight of the population-size (N) slide.
        #[arg(long = "weight-phydyn-n", default_value_t = 1.0)]
        weight_phydyn_n: f64,
        /// Time-tree prior: EpiInf — the EXACT stochastic-epidemic tree density (Vaughan et al. 2019), v1 linear
        /// birth-death-sampling limit (R_e=λ/δ, δ, s).  Dated tips via --dates.  IMPLIES --time-tree.
        #[arg(long = "epiinf", default_value_t = false)]
        epiinf: bool,
        /// With --epiinf: present-day sampling fraction ρ∈[0,1] (0 = ongoing serial epidemic).
        #[arg(long = "epiinf-rho", default_value_t = 0.0)]
        epiinf_rho: f64,
        /// With --epiinf: number of RK4 sub-steps integrating the master-equation carriers E(τ), logQ(τ).
        #[arg(long = "epiinf-substeps", default_value_t = 100)]
        epiinf_substeps: i64,
        /// With --epiinf: log-mean of the LogNormal prior on R_e (default log 2 ⇒ median 2).
        #[arg(long = "epiinf-re-mean", default_value_t = std::f64::consts::LN_2)]
        epiinf_re_mean: f64,
        /// With --epiinf: log-sd of the LogNormal prior on R_e.
        #[arg(long = "epiinf-re-sd", default_value_t = 0.5)]
        epiinf_re_sd: f64,
        /// With --epiinf: rate of the Exponential prior on the becoming-uninfectious rate δ.
        #[arg(long = "epiinf-delta-prior", default_value_t = 1.0)]
        epiinf_delta_prior: f64,
        /// With --epiinf: rate of the Exponential prior on the root age (sets the time scale).
        #[arg(long = "epiinf-root-prior", default_value_t = 1.0)]
        epiinf_root_prior: f64,
        /// With --epiinf: move weight of the R_e slide.
        #[arg(long = "weight-epiinf-re", default_value_t = 1.0)]
        weight_epiinf_re: f64,
        /// With --epiinf: move weight of the δ slide.
        #[arg(long = "weight-epiinf-delta", default_value_t = 1.0)]
        weight_epiinf_delta: f64,
        /// With --epiinf: move weight of the sampling-proportion (s) slide.
        #[arg(long = "weight-epiinf-sampling-proportion", default_value_t = 1.0)]
        weight_epiinf_sampling_proportion: f64,
        /// Time-tree prior: BDMM — multi-type birth-death-migration (structured epidemics; per-type R_e(t) +
        /// forward migration).  Needs per-leaf TYPES via --bdmm-deme-data.  IMPLIES --time-tree.
        #[arg(long = "bdmm", default_value_t = false)]
        bdmm: bool,
        /// With --bdmm: per-leaf type TSV (name<TAB>type), REQUIRED.  The type set = --bdmm-types or sorted-unique observed.
        #[arg(long = "bdmm-deme-data")]
        bdmm_deme_data: Option<String>,
        /// With --bdmm: ordered comma-separated type labels (default: sorted-unique observed in the TSV).
        #[arg(long = "bdmm-types")]
        bdmm_types: Option<String>,
        /// With --bdmm: number of R_e time-skyline intervals L (default 1 = constant per type).
        #[arg(long = "bdmm-intervals", default_value_t = 1)]
        bdmm_intervals: usize,
        /// With --bdmm: explicit skyline change-times "t1,t2,..." (empty ⇒ equidistant over L).
        #[arg(long = "bdmm-change-times")]
        bdmm_change_times: Option<String>,
        /// With --bdmm: present-day per-type sampling fraction ρ∈[0,1] (default 0 = ongoing serial epidemic).
        #[arg(long = "bdmm-rho", default_value_t = 0.0)]
        bdmm_rho: f64,
        /// With --bdmm: log-sd of the LogNormal prior on per-type R_e.
        #[arg(long = "bdmm-re-sd", default_value_t = 1.0)]
        bdmm_re_sd: f64,
        /// With --bdmm: rate of the Exponential prior on the becoming-uninfectious rate δ.
        #[arg(long = "bdmm-delta-prior", default_value_t = 1.0)]
        bdmm_delta_prior: f64,
        /// With --bdmm: rate of the Exponential prior on each forward migration rate m_ij.
        #[arg(long = "bdmm-mig-prior", default_value_t = 1.0)]
        bdmm_mig_prior: f64,
        /// With --bdmm: rate of the Exponential prior on the root age.
        #[arg(long = "bdmm-root-prior", default_value_t = 1.0)]
        bdmm_root_prior: f64,
        /// With --bdmm: make the becoming-uninfectious rate δ piecewise-constant per interval.
        #[arg(long = "bdmm-skyline-delta", default_value_t = false)]
        bdmm_skyline_delta: bool,
        /// With --bdmm: make the sampling proportion s piecewise-constant per interval.
        #[arg(long = "bdmm-skyline-s", default_value_t = false)]
        bdmm_skyline_s: bool,
        /// With --bdmm: make the forward migration matrix piecewise-constant per interval.
        #[arg(long = "bdmm-skyline-mig", default_value_t = false)]
        bdmm_skyline_mig: bool,
        /// With --bdmm: sample the origin type-frequency vector π ~ Dirichlet(α) (opt-in; default uniform 1/K).
        #[arg(long = "bdmm-origin-freq", default_value_t = false)]
        bdmm_origin_freq: bool,
        /// With --bdmm --bdmm-origin-freq: concentration α of the Dirichlet prior on π.
        #[arg(long = "bdmm-origin-freq-alpha", default_value_t = 1.0)]
        bdmm_origin_freq_alpha: f64,
        /// With --bdmm: move weight of the per-type R_e slide.
        #[arg(long = "weight-bdmm-re", default_value_t = 1.0)]
        weight_bdmm_re: f64,
        /// With --bdmm: move weight of the δ slide.
        #[arg(long = "weight-bdmm-delta", default_value_t = 1.0)]
        weight_bdmm_delta: f64,
        /// With --bdmm: move weight of the sampling-proportion (s) slide.
        #[arg(long = "weight-bdmm-sampling-proportion", default_value_t = 1.0)]
        weight_bdmm_sampling_proportion: f64,
        /// With --bdmm: move weight of the migration slide.
        #[arg(long = "weight-bdmm-migration", default_value_t = 1.0)]
        weight_bdmm_migration: f64,
        /// With --bdmm --bdmm-origin-freq: move weight of the origin-frequency (π) slide.
        #[arg(long = "weight-bdmm-origin-freq", default_value_t = 1.0)]
        weight_bdmm_origin_freq: f64,
        /// Time-tree prior: MASCO — structured (multi-deme) coalescent with migration (Müller et al.).  Needs
        /// per-leaf DEMES via --masco-deme-data.  IMPLIES --time-tree.
        #[arg(long = "masco", default_value_t = false)]
        masco: bool,
        /// With --masco: per-leaf deme TSV (name<TAB>deme), REQUIRED.
        #[arg(long = "masco-deme-data")]
        masco_deme_data: Option<String>,
        /// With --masco: ordered comma-separated deme labels (default: sorted-unique observed in the TSV).
        #[arg(long = "masco-demes")]
        masco_demes: Option<String>,
        /// With --masco: initial per-deme Ne "n1,n2,..." (K per-deme or L·K per-interval-per-deme; default all 1).
        #[arg(long = "masco-ne")]
        masco_ne: Option<String>,
        /// With --masco: initial backward migration "m01,m02,..." (K(K−1) off-diagonal, row-major; default all 0.1).
        #[arg(long = "masco-migration")]
        masco_migration: Option<String>,
        /// With --masco: rate of the Exponential prior on 1/Ne_k.
        #[arg(long = "masco-ne-prior", default_value_t = 1.0)]
        masco_ne_prior: f64,
        /// With --masco: rate of the Exponential prior on each migration rate.
        #[arg(long = "masco-mig-prior", default_value_t = 1.0)]
        masco_mig_prior: f64,
        /// With --masco: number of Ne(t) skyline intervals L (default 1 = constant Ne).
        #[arg(long = "masco-ne-intervals", default_value_t = 1)]
        masco_ne_intervals: usize,
        /// With --masco: explicit Ne(t) skyline change-times "t1,t2,..." (ascending; empty ⇒ equidistant over L).
        #[arg(long = "masco-ne-change-times")]
        masco_ne_change_times: Option<String>,
        /// With --masco: move weight of the Ne slide.
        #[arg(long = "weight-masco-ne", default_value_t = 1.0)]
        weight_masco_ne: f64,
        /// With --masco: move weight of the migration slide.
        #[arg(long = "weight-masco-migration", default_value_t = 1.0)]
        weight_masco_migration: f64,
        /// Time-tree prior: SEIR-PhyDyn — structured (multi-deme) SIR coalescent; per-deme SIR-pinned Ne +
        /// backward migration; delivers per-deme R_0, recovery γ.  Needs per-leaf DEMES via
        /// --seir-phydyn-deme-data.  IMPLIES --time-tree.
        #[arg(long = "seir-phydyn", default_value_t = false)]
        seir_phydyn: bool,
        /// With --seir-phydyn: per-leaf deme TSV (name<TAB>deme), REQUIRED.
        #[arg(long = "seir-phydyn-deme-data")]
        seir_phydyn_deme_data: Option<String>,
        /// With --seir-phydyn: ordered comma-separated deme labels (default: sorted-unique observed in the TSV).
        #[arg(long = "seir-phydyn-demes")]
        seir_phydyn_demes: Option<String>,
        /// With --seir-phydyn: per-deme population "N1,N2,..." (exactly K values; default 1000 each).
        #[arg(long = "seir-phydyn-population")]
        seir_phydyn_population: Option<String>,
        /// With --seir-phydyn: also sample the per-deme population N (opt-in; LogNormal prior centred on ln(N_i)).
        #[arg(long = "seir-phydyn-sample-n", default_value_t = false)]
        seir_phydyn_sample_n: bool,
        /// With --seir-phydyn: log-mean of the LogNormal prior on per-deme R_0 (default log 2 ⇒ median 2).
        #[arg(long = "seir-phydyn-r0-mean", default_value_t = std::f64::consts::LN_2)]
        seir_phydyn_r0_mean: f64,
        /// With --seir-phydyn: log-sd of the LogNormal prior on R_0.
        #[arg(long = "seir-phydyn-r0-sd", default_value_t = 0.5)]
        seir_phydyn_r0_sd: f64,
        /// With --seir-phydyn: rate of the Exponential prior on the recovery rate γ.
        #[arg(long = "seir-phydyn-gamma-prior", default_value_t = 1.0)]
        seir_phydyn_gamma_prior: f64,
        /// With --seir-phydyn: rate of the Exponential prior on the (above-root) epidemic origin.
        #[arg(long = "seir-phydyn-origin-prior", default_value_t = 1.0)]
        seir_phydyn_origin_prior: f64,
        /// With --seir-phydyn: rate of the Exponential prior on each backward migration rate.
        #[arg(long = "seir-phydyn-mig-prior", default_value_t = 1.0)]
        seir_phydyn_mig_prior: f64,
        /// With --seir-phydyn: per-deme SIR RK4 sub-steps (omit ⇒ adaptive seir_sir_substeps).
        #[arg(long = "seir-phydyn-substeps")]
        seir_phydyn_substeps: Option<i64>,
        /// With --seir-phydyn: move weight of the per-deme R_0 slide.
        #[arg(long = "weight-seir-phydyn-r0", default_value_t = 1.0)]
        weight_seir_phydyn_r0: f64,
        /// With --seir-phydyn: move weight of the recovery-rate (γ) slide.
        #[arg(long = "weight-seir-phydyn-gamma", default_value_t = 1.0)]
        weight_seir_phydyn_gamma: f64,
        /// With --seir-phydyn: move weight of the origin slide.
        #[arg(long = "weight-seir-phydyn-origin", default_value_t = 1.0)]
        weight_seir_phydyn_origin: f64,
        /// With --seir-phydyn: move weight of the migration slide.
        #[arg(long = "weight-seir-phydyn-mig", default_value_t = 1.0)]
        weight_seir_phydyn_mig: f64,
        /// With --seir-phydyn --seir-phydyn-sample-n: move weight of the population-size (N) slide.
        #[arg(long = "weight-seir-phydyn-n", default_value_t = 1.0)]
        weight_seir_phydyn_n: f64,
    },
    /// Score a test alignment against a reference: SPS (sum-of-pairs recall), precision, and TCS
    /// (total-column score).  Accepts FASTA or Stockholm.  (Port of the TS `score-msa` subcommand.)
    ScoreMsa {
        /// Test alignment (FASTA or Stockholm).
        #[arg(short = 't', long = "test")]
        test: String,
        /// Reference alignment (FASTA or Stockholm).
        #[arg(short = 'r', long = "reference")]
        reference: String,
        /// Emit a single tab-separated line (sps, precision, tcs, refPairs, testPairs, sharedPairs,
        /// refCols, matchedCols, nCommon) instead of the human-readable report.
        #[arg(long = "tsv", default_value_t = false)]
        tsv: bool,
        /// Restrict scoring to BAliBASE core blocks: only reference residues whose character is
        /// upper-case (the reliable columns) are counted.
        #[arg(long = "core-blocks", default_value_t = false)]
        core_blocks: bool,
        /// Suppress the taxon-overlap warnings.
        #[arg(short = 'q', long = "quiet", default_value_t = false)]
        quiet: bool,
    },
    /// Posterior-predictive check (F4.3): simulate forward from posterior samples, compare summary
    /// statistics against the observed data, and report two-sided Bayesian p-values + posterior
    /// median + 95% CI per statistic.  (Port of the TS `posterior-predictive` subcommand.)
    PosteriorPredictive {
        /// Observed (truth) history in Stockholm format (with a `#=GF NH` tree line).
        #[arg(long = "observed")]
        observed: String,
        /// Posterior trace: a multi-record Stockholm file (`//`-separated), each record carrying a
        /// `#=GF NH` Newick tree (the posterior-sampled topology + branch lengths).
        #[arg(long = "posterior")]
        posterior: String,
        /// Dense model JSON for the simulator (TKF92 indel rates + substitution rate matrix).
        #[arg(short = 'm', long = "model")]
        model: String,
        /// Output prefix (writes `<prefix>.tsv` + `<prefix>.html`); default: stdout TSV only.
        #[arg(short = 'o', long = "output")]
        output: Option<String>,
        /// Number of posterior samples to use (default: all).
        #[arg(short = 'K', long = "num-samples", default_value_t = 0)]
        num_samples: usize,
        /// RNG seed for the simulator.
        #[arg(short = 's', long = "seed", default_value_t = 42)]
        seed: u32,
        /// Reject-resample if any simulated leaf exceeds this length.
        #[arg(long = "max-leaf-length", default_value_t = 500)]
        max_leaf_length: usize,
        /// Suppress progress output.
        #[arg(short = 'q', long = "quiet", default_value_t = false)]
        quiet: bool,
    },
    /// Stepping-stone marginal-likelihood estimate (F4.4): run a K+1-rung power-posterior ladder
    /// (βchain targets p(D|θ)^β·p(θ)) and compute log p(D) + bootstrap SE.  (Port of the TS
    /// `runSteppingStone` driver.)  v1 chain = treeScale+branchSlide (+ optional `--sample-indel` /
    /// `--gamma` / `--invariable`) with a required bl-prior; advanced models (GTR/codon/CAT/Mode-2)
    /// are deferred-by-name.
    MarginalLikelihood {
        /// Input Stockholm alignment with a `#=GF NH` tree line.
        #[arg(short = 'i', long = "input")]
        input: String,
        /// Substitution model: jc69 | lg | wag | jtt | dayhoff.
        #[arg(short = 'm', long = "model", default_value = "jc69")]
        model: String,
        /// Number of ladder increments K (K+1 rungs; betas = betaLadder(K, alpha)).
        #[arg(short = 'K', long = "mcmc-k", default_value_t = 50)]
        mcmc_k: usize,
        /// β-ladder shape α (Xie 2011 default 0.3).
        #[arg(long = "mcmc-alpha", default_value_t = 0.3)]
        mcmc_alpha: f64,
        /// MCMC iterations per rung (after the per-rung burn-in).
        #[arg(long = "iters-per-rung", default_value_t = 1000)]
        iters_per_rung: usize,
        /// Burn-in iterations per rung (discarded before the sample window).
        #[arg(long = "burnin-per-rung", default_value_t = 200)]
        burnin_per_rung: usize,
        /// Sample thinning factor.
        #[arg(long = "thinning", default_value_t = 1)]
        thinning: usize,
        /// Per-rung seed basis (rung k seed = seed + k·1000003).
        #[arg(short = 's', long = "seed", default_value_t = 20260610)]
        seed: u32,
        /// Bootstrap replicates for the SE (< 2 ⇒ skip, SE = NaN).
        #[arg(long = "bootstrap", default_value_t = 200)]
        bootstrap: usize,
        /// Bootstrap RNG seed (default: seed + 0x12345).
        #[arg(long = "bootstrap-seed")]
        bootstrap_seed: Option<u32>,
        /// Per-branch Exp(rate) length prior (REQUIRED for a proper β=0 chain; > 0).
        #[arg(long = "bl-prior-rate", default_value_t = 1.0)]
        bl_prior_rate: f64,
        /// treeScale / branchSlide selection weights.
        #[arg(long = "weight-scale", default_value_t = 1.0)]
        weight_scale: f64,
        #[arg(long = "weight-branch", default_value_t = 1.0)]
        weight_branch: f64,
        /// Also sample the TKF92 indel rates (treats [λ,μ,r] as free; β=0 re-eval uses the BASE rates,
        /// matching TS runSteppingStone's `makeTKFLogLikelihood(baseConfig.params)` convention).
        #[arg(long = "sample-indel", default_value_t = false)]
        sample_indel: bool,
        /// +Γ discretised-Γ rate categories (0 ⇒ off).
        #[arg(long = "gamma", default_value_t = 0)]
        gamma: usize,
        /// +I invariant-sites class.
        #[arg(long = "invariable", default_value_t = false)]
        invariable: bool,
        /// Suppress the per-rung progress + human summary (stderr); stdout stays the JSON result.
        #[arg(short = 'q', long = "quiet", default_value_t = false)]
        quiet: bool,
    },
    /// Maximum-clade-credibility (MCC) tree with per-branch posterior support, from a multi-record
    /// Stockholm posterior trace of histories.  (Port of the TS `consensus-tree` subcommand.)
    ConsensusTree {
        /// Multi-record Stockholm trace file (each record carries a `#=GF NH` tree).
        #[arg(short = 'i', long = "input")]
        input: String,
        /// Model JSON (for alphabet).
        #[arg(short = 'm', long = "model")]
        model: String,
        /// Output prefix (writes `<prefix>.nex` + `<prefix>.nwk` + `<prefix>.clades.tsv`); default:
        /// MCC Newick to stdout + per-clade support TSV to stderr.
        #[arg(short = 'o', long = "output")]
        output: Option<String>,
        /// Suppress progress output.
        #[arg(short = 'q', long = "quiet", default_value_t = false)]
        quiet: bool,
    },
    /// Build a consensus alignment from a posterior trace of histories (Herman et al. 2015 column-DAG
    /// MEA decoder, or FSA sequence-annealing on trace marginals).  Port of the TS `consensus-alignment`.
    ConsensusAlignment {
        /// Multi-record Stockholm trace file.
        #[arg(short = 'i', long = "input")]
        input: String,
        /// Model JSON (for alphabet).
        #[arg(short = 'm', long = "model")]
        model: String,
        /// Output prefix (writes `<prefix>.fasta` + `<prefix>.reliabilities.tsv`); default: FASTA to
        /// stdout + reliabilities TSV to stderr.
        #[arg(short = 'o', long = "output")]
        output: Option<String>,
        /// MEA objective: "tcs" (default) or "sps".
        #[arg(long = "objective", default_value = "tcs")]
        objective: String,
        /// Consensus method: "mea" (default) or "fsa".
        #[arg(long = "method", default_value = "mea")]
        method: String,
        /// FSA method only: AMAP gap/TGF factor (default 1.0).
        #[arg(long = "gap-factor")]
        gap_factor: Option<f64>,
        /// FSA method only: minimum trace marginal for a residue-pair merge candidate (default 0.01).
        #[arg(long = "match-prob-threshold")]
        match_prob_threshold: Option<f64>,
        /// Suppress progress output.
        #[arg(short = 'q', long = "quiet", default_value_t = false)]
        quiet: bool,
    },
    /// Rank a menu of substitution models + rate schemes for a FIXED alignment by AIC/AICc/BIC (F2.7).
    ModelFinder {
        /// Input alignment (FASTA or Stockholm); treated as fixed.
        #[arg(short = 'i', long = "input")]
        input: String,
        /// Information criterion: aic | aicc | bic (default bic).
        #[arg(long = "ic", default_value = "bic")]
        ic: String,
        /// Comma-separated base-model menu (nucleotide: JC69,K80,HKY85,GTR; amino-acid: LG,WAG,JTT,Dayhoff).
        #[arg(long = "models")]
        models: Option<String>,
        /// Comma-separated rate schemes: base (no suffix), +G, +I, +I+G.
        #[arg(long = "schemes")]
        schemes: Option<String>,
        /// Force the alphabet class: nucleotide | amino-acid (default: auto-detect).
        #[arg(long = "seq-type")]
        seq_type: Option<String>,
        /// Discretised-gamma rate categories for +G schemes.
        #[arg(long = "gamma-categories", default_value_t = 4)]
        gamma_categories: usize,
        /// Select a best model+scheme PER partition ('codon' or '1-500:a,501-900:b').
        #[arg(long = "partition")]
        partition: Option<String>,
        /// Write the winning model as a JSON hint to this file.
        #[arg(long = "emit-model")]
        emit_model: Option<String>,
        /// Emit the ranked table as TSV instead of the formatted report.
        #[arg(long = "tsv", default_value_t = false)]
        tsv: bool,
        /// Suppress progress output.
        #[arg(short = 'q', long = "quiet", default_value_t = false)]
        quiet: bool,
    },
    /// Build an initial History from unaligned (or pre-aligned) sequences via the warm-start
    /// pipeline (FSA/viterbi-sl aligner → BioNJ → Fitch → Stockholm).
    Init {
        /// Input FASTA (unaligned or pre-aligned; gaps detected automatically).
        #[arg(short = 'i', long = "input")]
        input: String,
        /// Model parameters JSON (alphabet + TKF92 + dense sub matrix).
        #[arg(short = 'm', long = "model")]
        model: String,
        /// Output Stockholm with #=GF NH tree (default: stdout).
        #[arg(short = 'o', long = "output")]
        output: Option<String>,
        /// Optional Newick tree; if given, skip BioNJ (steps B→C).
        #[arg(long = "newick")]
        newick: Option<String>,
        /// Random seed for AMAP pair selection.
        #[arg(short = 's', long = "seed", default_value_t = 42)]
        seed: u32,
        /// Initial τ for per-pair Newton-Raphson distance fit.
        #[arg(long = "tau-init", default_value_t = 1.0)]
        tau_init: f64,
        /// Sparse-match-posterior reporting threshold (fsa aligner).
        #[arg(long = "posterior-threshold", default_value_t = 0.01)]
        posterior_threshold: f64,
        /// Gap factor for sequence annealing (fsa aligner).
        #[arg(long = "gap-factor", default_value_t = 1.0)]
        gap_factor: f64,
        /// Number of Newton-Raphson iterations per pair.
        #[arg(long = "newton-iters", default_value_t = 5)]
        newton_iters: usize,
        /// Pair selection strategy: full | erdos_renyi | auto.
        #[arg(long = "pair-strategy", default_value = "auto")]
        pair_strategy: String,
        /// Warm-start aligner: viterbi-sl (default) | fsa | profile-nj.
        #[arg(long = "aligner", default_value = "viterbi-sl")]
        aligner: String,
        /// Keep top ceil(k·L·lnL) match posteriors per pair instead of a fixed threshold (fsa aligner).
        #[arg(long = "top-k-factor")]
        top_k_factor: Option<f64>,
        /// Min match posterior for an annealer merge candidate (fsa aligner; default 0.01).
        #[arg(long = "match-prob-threshold")]
        match_prob_threshold: Option<f64>,
        /// Suppress progress output.
        #[arg(short = 'q', long = "quiet", default_value_t = false)]
        quiet: bool,
    },
    /// Tune a fixed move-class weighting by topology mixing (topology trace-ESS) over a grid of pilot
    /// chains, from reference alignments and/or model simulation (I7 calibrate-weights).
    CalibrateWeights {
        /// Model parameters JSON (alphabet + TKF92 + dense sub matrix).  REQUIRED (the modelless
        /// `--alphabet` default is DEFERRED-BY-NAME).
        #[arg(short = 'm', long = "model")]
        model: String,
        /// Comma-separated reference alignment(s) (FASTA/Stockholm, gapped); each ≥3 sequences.
        #[arg(short = 'i', long = "input")]
        input: Option<String>,
        /// Also build forward-simulated fixtures from the model.
        #[arg(long = "simulate", default_value_t = false)]
        simulate: bool,
        /// Simulated-fixture leaf counts (comma-separated; default 8,12).
        #[arg(long = "sim-leaves", default_value = "8,12")]
        sim_leaves: String,
        /// Simulated fixtures per leaf count (default 1).
        #[arg(long = "sim-fixtures", default_value_t = 1usize)]
        sim_fixtures: usize,
        /// Branch-length scale for simulated trees (default 0.4).
        #[arg(long = "sim-branch-scale", default_value_t = 0.4)]
        sim_branch_scale: f64,
        /// Cross-class topology-weight grid (comma-separated; default 1,1.5,2,3,4,6).
        #[arg(long = "grid", default_value = "1,1.5,2,3,4,6")]
        grid: String,
        /// Pilot chain length (default 20000).
        #[arg(long = "iterations", default_value_t = 20000usize)]
        iterations: usize,
        /// Paired-seed replicate chains per fixture (default 3).
        #[arg(long = "reps", default_value_t = 3usize)]
        reps: usize,
        /// Base seed, paired across grid points (default 20260712).
        #[arg(short = 's', long = "seed", default_value_t = 20260712u32)]
        seed: u32,
        /// Write the calibrated weights as a JSON artifact to this file.
        #[arg(long = "emit-weights")]
        emit_weights: Option<String>,
        /// Suppress progress output.
        #[arg(short = 'q', long = "quiet", default_value_t = false)]
        quiet: bool,
    },
    /// Hidden debug (N5 gate harness): coerce a raw-opts JSON through the ported options-spec
    /// (parse_options) and print the optionValues JSON — matches TS `parseOptions` value-for-value.
    #[command(name = "__parse-options", hide = true)]
    ParseOptions {
        /// Path to a JSON file holding the raw commander opts object.
        raw: String,
        /// The command whose spec to coerce against (default mcmc).
        #[arg(default_value = "mcmc")]
        command: String,
    },
    /// import-B2 gate harness: build a RunManifest from a BuilderConfig JSON + print it.
    #[command(name = "__build-manifest", hide = true)]
    BuildManifest {
        /// Path to a JSON file holding a BuilderConfig.
        config: String,
    },
    /// Re-run a prior `evolmoves mcmc` from its run-manifest JSON (bit-identical to the original run).
    Launch {
        /// Path to the manifest.json written by `evolmoves mcmc --manifest`.
        manifest: String,
    },
    /// Import a BEAST2 XML analysis → EvolMoves sidecars (import-A: input.sto + dates.tsv +
    /// trait.tsv byte-for-byte vs the TS CLI; the timestamped manifest.json is import-B, deferred).
    Import {
        /// Path to the BEAST XML file to import.
        xml: String,
        /// Output directory for the sidecars (default: <xml-basename>.evolmoves).
        #[arg(short = 'o', long)]
        out: Option<String>,
        /// Suppress the stderr notes.
        #[arg(short = 'q', long)]
        quiet: bool,
    },
}

/// Port of TS `defaultOmegaGrid(G)` (codon-site-omega.ts): G−1 evenly-spaced cells in (0,1] (0.1 +
/// 0.9·i/(G−1)) plus a positive-selection cell ω=2.  G≤1 ⇒ [1.0].  Pure f64 arithmetic ⇒ IEEE-identical.
fn default_omega_grid(g: usize) -> Vec<f64> {
    if g <= 1 {
        return vec![1.0];
    }
    let mut grid: Vec<f64> = (0..g - 1).map(|i| 0.1 + (0.9 * i as f64) / (g - 1) as f64).collect();
    grid.push(2.0);
    grid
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
            let (q, pi) = evolmoves::models::protein_matrices::built_in_matrix(name)?;
            let alphabet: Vec<String> =
                evolmoves::models::protein_matrices::PAML_ORDER.iter().map(|c| c.to_string()).collect();
            Ok((alphabet, q, pi))
        }
        // A model FILE: either a C-mixture profile model (has a `mixture` array, e.g. lg-c10.json — for
        // --sample-cmixture) or a codon model JSON (rootprob only, for GY94).  For a C-mixture we return its
        // single-char alphabet + a DUMMY q (unused under the CMixture override) + class-0 rootprob as π.
        _ if std::path::Path::new(name).is_file() => {
            let text = fs::read_to_string(name).map_err(|e| format!("read model {name}: {e}"))?;
            let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("parse model {name}: {e}"))?;
            if v.get("mixture").is_some() {
                let m = load_cmixture_model_file(name)?;
                Ok((m.alphabet, vec![0.0; m.a * m.a], m.frequencies[0].clone()))
            } else {
                // codon model JSON for GY94: alphabet + equilibrium freqs (rootprob); the Q is NOT built here
                // (GY94 derives its own Q from ω/κ/freqs), so it is ONLY usable with a codon factor.
                load_codon_model_file(name)
            }
        }
        _ => Err(format!("unknown model '{name}' (jc69 | lg | wag | jtt | dayhoff | a codon .json | a C-mixture .json file)")),
    }
}

/// Resolve a model for a RUN: like `model_spec`, but a dense single-matrix model FILE (one carrying
/// `subrate`/`submat`, not a `mixture`) is loaded via `load_model_dense_json` — the port of TS
/// `build-run.ts loadModel` — so its OWN indel rates (`insrate`/`delrate`/`insextprob`) + the #163
/// unit-rate rescale are honoured.  Returns `Some((λ,μ,r))` for such a file (the chain's TKF92 indel
/// params), `None` for a built-in name / codon / C-mixture file (which carry no dense indel rates ⇒ the
/// caller's default λ/μ/r hold — unchanged for the built-in `-m jc69/lg` path).
fn resolve_model_with_rates(name: &str) -> Result<(Vec<String>, Vec<f64>, Vec<f64>, Option<(f64, f64, f64)>), String> {
    if std::path::Path::new(name).is_file() {
        if let Ok(text) = fs::read_to_string(name) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                // A DENSE single-matrix model with a SINGLE-CHAR alphabet (DNA/protein): `alphabet` is a JSON
                // STRING + has `subrate`/`submat` + no `mixture`.  A CODON model (array alphabet, e.g.
                // ecm-rest.json) or a C-mixture stays on the model_spec codon/cmixture path (its own loaders +
                // the handler's default rates — codon-file-rates-via-loadModel is a named deferral).
                let single_char_alphabet = v.get("alphabet").map(|a| a.is_string()).unwrap_or(false);
                if single_char_alphabet && v.get("mixture").is_none() && (v.get("subrate").is_some() || v.get("submat").is_some()) {
                    let (a, q, pi, l, m, r) = evolmoves::io::load_model_dense_json(&text)?;
                    return Ok((a, q, pi, Some((l, m, r))));
                }
                // A C-MIXTURE model file (has a `mixture` array) ALSO carries its own TKF92 indel rates
                // (`insrate`/`delrate`/`insextprob`/`delextprob`) — TS `build-run.ts loadModel` reads them for
                // EVERY model file, including profile mixtures.  Mirror that EXACTLY (λ=insrate??0.01,
                // μ=delrate??λ·1.1 with the λ≥μ→μ=λ·1.1 guard, r=insextprob??delextprob??0.5) so a
                // `--sample-tkfdp`/`--sample-cmixture`/plain `-m <C-mixture>` run uses the model's indel rates,
                // not the modelless default (the lg-c10 default-vs-model gap was a ~0.95-nat logIndel divergence).
                if v.get("mixture").map(|m| m.is_array()).unwrap_or(false) {
                    let (a, q, pi) = model_spec(name)?;
                    return Ok((a, q, pi, Some(read_model_indel_fields(&v))));
                }
            }
        }
    }
    let (a, q, pi) = model_spec(name)?;
    Ok((a, q, pi, None))
}

/// Port of TS `build-run.ts loadModel`'s indel-rate parse (lines 179–192): `λ=insrate??0.01`,
/// `μ=delrate??λ·1.1`, `r=insextprob??delextprob??0.5`, then the strict-`λ<μ` guard (`λ≥μ ⇒ μ=λ·1.1`).
fn read_model_indel_fields(v: &serde_json::Value) -> (f64, f64, f64) {
    let lambda = v.get("insrate").and_then(|x| x.as_f64()).unwrap_or(0.01);
    let mut mu = v.get("delrate").and_then(|x| x.as_f64()).unwrap_or(lambda * 1.1);
    let r = v.get("insextprob").and_then(|x| x.as_f64())
        .or_else(|| v.get("delextprob").and_then(|x| x.as_f64()))
        .unwrap_or(0.5);
    if lambda >= mu {
        mu = lambda * 1.1;
    }
    (lambda, mu, r)
}

// ─── A3: the modelless `--alphabet` path (port of TS `buildModellessParams`, build-run.ts:225) ──────────
// Synthesize a proposal (alphabet, Q, π) + the modelless TKF92 indel defaults {0.01,0.011,0.5} from an
// alphabet spec, with UNIFORM observed freqs (v1 does not re-fit equilibrium from data).  Auto-picks the
// substitution matrix by alphabet kind, matching TS `autoPickProposalModel`: dna/rna → HKY85(κ=2,uniform π),
// protein → LG08.  Codon / custom-'other' / custom-non-PAML-protein are DEFERRED-BY-NAME (clean error).

#[derive(PartialEq)]
enum AlphKind { Dna, Rna, Protein, Codon, Other }

/// Port of TS `alphabetKind` (proposal-models.ts:30): classify by SHAPE.  Single-char & len 4 with {A,C,G,T}
/// (uppercased) → Dna; with {A,C,G,U} → Rna; single-char & len 20 → Protein (LENGTH ONLY — a custom 20-char
/// single-char set is classified Protein, the intentional TS quirk); any multi-char token → Codon; else Other.
fn alphabet_kind(alph: &[String]) -> AlphKind {
    let single = alph.iter().all(|t| t.chars().count() == 1);
    if single && alph.len() == 4 {
        let set: std::collections::HashSet<char> =
            alph.iter().map(|t| t.chars().next().unwrap().to_ascii_uppercase()).collect();
        if ['A', 'C', 'G', 'T'].iter().all(|c| set.contains(c)) { return AlphKind::Dna; }
        if ['A', 'C', 'G', 'U'].iter().all(|c| set.contains(c)) { return AlphKind::Rna; }
    }
    if single && alph.len() == 20 { return AlphKind::Protein; }
    if alph.iter().any(|t| t.chars().count() > 1) { return AlphKind::Codon; }
    AlphKind::Other
}

/// Port of TS `parseAlphabet` (sequence.ts:172): an UNESCAPED comma makes a comma-separated TOKEN list
/// (`\,` is a literal comma inside a token; tokens trimmed, empties dropped); else one Unicode code-point per
/// token (Rust `chars()` == `Array.from`).  Enforces a prefix code + rejects empty.
fn parse_alphabet(input: &str) -> Result<Vec<String>, String> {
    let chars: Vec<char> = input.chars().collect();
    let has_unescaped_comma = chars.iter().enumerate()
        .any(|(i, &c)| c == ',' && (i == 0 || chars[i - 1] != '\\'));
    let tokens: Vec<String> = if has_unescaped_comma {
        let mut toks: Vec<String> = Vec::new();
        let mut cur = String::new();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if c == '\\' && i + 1 < chars.len() && chars[i + 1] == ',' { cur.push(','); i += 2; continue; }
            if c == ',' { toks.push(std::mem::take(&mut cur)); i += 1; continue; }
            cur.push(c); i += 1;
        }
        toks.push(cur);
        toks.into_iter().map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect()
    } else {
        chars.iter().map(|c| c.to_string()).collect()
    };
    if tokens.is_empty() { return Err("parseAlphabet: empty alphabet".into()); }
    // Prefix-code validation (no token may be a prefix of another).
    for (i, a) in tokens.iter().enumerate() {
        for (j, b) in tokens.iter().enumerate() {
            if i != j && b.starts_with(a.as_str()) {
                return Err(format!("parseAlphabet: token '{a}' is a prefix of token '{b}' (not a valid prefix code)"));
            }
        }
    }
    Ok(tokens)
}

/// Port of TS `resolveAlphabet` (build-run.ts:198, the modelless/CLI variant): trim+lowercase for preset
/// lookup; 'codon'/'codons' → the 61-codon alphabet (DEFERRED here); dna/rna/protein → the preset string;
/// else parse the ORIGINAL (untrimmed/original-case) spec as a custom alphabet.
fn resolve_alphabet(spec: &str) -> Result<Vec<String>, String> {
    let s = spec.trim().to_ascii_lowercase();
    match s.as_str() {
        "codon" | "codons" =>
            Err("--alphabet codon: modelless codon init (GY94 + width-3 parse) is not ported — use `-m <codon.json>` (DEFERRED-BY-NAME)".into()),
        "dna" => parse_alphabet("ACGT"),
        "rna" => parse_alphabet("ACGU"),
        "protein" => parse_alphabet("ARNDCQEGHILKMFPSTWYV"),
        _ => parse_alphabet(spec), // custom: the ORIGINAL spec (TS passes the untrimmed/original-case string)
    }
}

/// Port of TS `buildNucleotideRateMatrix` (nucleotide.ts:45) specialised to UNIFORM freqs: HKY85 with
/// `Q_ij = π_j·(transition?κ:1)`, unit-rate normalised, negative diagonal.  π = uniform 1/4.  ts/tv per TS
/// `isNucleotideTransition` (both-purine {A,G} or both-pyrimidine {C,T,U}).  Float op-order mirrors TS
/// (meanRate = Σ_i Σ_{j≠i} π_i·(π_j·sOf); off-diag = (π_j·sOf)·inv; diag = −Σ_{j≠i}).  Returns (q_row_major, π).
fn build_nucleotide_q(kappa: f64, alph: &[String]) -> (Vec<f64>, Vec<f64>) {
    let n = alph.len();
    let pi = vec![1.0 / (n as f64); n];
    let letters: Vec<char> = alph.iter().map(|t| t.chars().next().unwrap()).collect();
    let is_ts = |i: usize, j: usize| -> bool {
        let pur = |c: char| c == 'A' || c == 'G';
        let pyr = |c: char| c == 'C' || c == 'T' || c == 'U';
        (pur(letters[i]) && pur(letters[j])) || (pyr(letters[i]) && pyr(letters[j]))
    };
    let mut mean = 0.0f64;
    for i in 0..n { for j in 0..n { if i != j {
        let rate = pi[j] * if is_ts(i, j) { kappa } else { 1.0 };
        mean += pi[i] * rate;
    }}}
    let inv = if mean > 0.0 { 1.0 / mean } else { 1.0 };
    let mut q = vec![0.0f64; n * n];
    for i in 0..n {
        let mut rowsum = 0.0f64;
        for j in 0..n { if i != j {
            let r = pi[j] * (if is_ts(i, j) { kappa } else { 1.0 }) * inv;
            q[i * n + j] = r;
            rowsum += r;
        }}
        q[i * n + i] = -rowsum;
    }
    (q, pi)
}

/// A3 modelless builder: (alphabet, Q, π, modelless-indel λ/μ/r).  `substModel` + codon/'other'/custom-non-PAML
/// protein are DEFERRED-BY-NAME.
fn build_modelless_params(alphabet_spec: &str) -> Result<(Vec<String>, Vec<f64>, Vec<f64>, (f64, f64, f64)), String> {
    let alphabet = resolve_alphabet(alphabet_spec)?;
    let (q, pi) = match alphabet_kind(&alphabet) {
        AlphKind::Dna | AlphKind::Rna => build_nucleotide_q(2.0, &alphabet), // HKY85, κ=2 default, uniform π
        AlphKind::Protein => {
            let paml: Vec<String> = evolmoves::models::protein_matrices::PAML_ORDER.iter().map(|c| c.to_string()).collect();
            if alphabet != paml {
                return Err("--alphabet modelless protein init is ported only for the PAML-order 20-aa preset (`--alphabet protein`); a custom non-PAML 20-char alphabet is DEFERRED-BY-NAME".into());
            }
            evolmoves::models::protein_matrices::built_in_matrix("lg")? // LG08, PAML order
        }
        AlphKind::Codon =>
            return Err("--alphabet codon modelless init is not ported — use `-m <codon.json>` (DEFERRED-BY-NAME)".into()),
        AlphKind::Other =>
            return Err(format!("--alphabet modelless init for a custom non-standard ('other') alphabet [{} tokens] is DEFERRED-BY-NAME (dna/rna/protein only)", alphabet.len())),
    };
    Ok((alphabet, q, pi, (0.01, 0.011, 0.5)))
}

/// B1 — the native `mcmc` TREE-LESS path (port of TS `historyFromTreelessInput` →
/// `bionjHistoryFromAlignedMSA`).  ALIGNED input rows (rectangular, incl. gaps) → encode → BioNJ warm-start
/// (distances τ0=1.0 / 5 Newton iters / subs-only → BioNJ → Fitch presence) seeded with THIS run's model,
/// wrapped as the initial [`ParsedTreeMsa`].  Reuses `initial_alignment_pipeline` with a presupplied aligned
/// MSA + NO presupplied tree — its aligned branch is exactly `mf_build_guide`/`calib_bionj_history_data` (=
/// TS `bionjHistoryFromAlignedMSA`) PLUS the BioNJ node_names (which `calib_bionj` drops).  UNALIGNED input ⇒
/// the TS `{needs:'tree'}` error.  The flat A×A `q` is the run's substitution generator (= TS
/// `params.sub.getRepresentativeDense()` for a single-class model); `model_indel` is the run's λ/μ/r (Some
/// for a dense FILE / modelless `--alphabet`), else the built-in TKF92 defaults.
fn build_treeless_bionj_parsed(
    rows: &[(String, String)],
    alphabet: &[String],
    q: &[f64],
    pi: &[f64],
    model_indel: Option<(f64, f64, f64)>,
    seed: u32,
) -> evolmoves::io::ParsedTreeMsa {
    use evolmoves::fsa::pair_selection::Strategy;
    use evolmoves::fsa::pipeline::{
        encode_with_gaps, initial_alignment_pipeline, Aligner, FsaModelParams, PipelineInput,
    };
    if rows.is_empty() {
        die("tree-less input: no sequence rows found".to_string());
    }
    // ALIGNED precondition (TS `alignedInputToMSA` returns null ⇒ `{needs:'tree'}` on ragged input): every
    // row must have the same (gap-inclusive) column count.
    let cols_each: Vec<usize> = rows.iter().map(|(_, s)| s.chars().count()).collect();
    let n_cols = cols_each[0];
    if cols_each.iter().any(|&c| c != n_cols) {
        die("tree-less input is NOT aligned (rows differ in length); run `evolmoves init` first to build an \
             initial alignment + tree, then pass the result (with its `#=GF NH` tree) to `mcmc`"
            .to_string());
    }
    // Encode each aligned row → residues + per-leaf column assignments (the presupplied MSA).
    let mut sequences: Vec<Vec<u32>> = Vec::with_capacity(rows.len());
    let mut col_assignments: Vec<Vec<u32>> = Vec::with_capacity(rows.len());
    let names: Vec<String> = rows.iter().map(|(n, _)| n.clone()).collect();
    for (name, s) in rows {
        let (residues, col_map) = encode_with_gaps(s, alphabet)
            .unwrap_or_else(|e| die(format!("tree-less input: encode row {name}: {e}")));
        sequences.push(residues);
        col_assignments.push(col_map);
    }
    // Reshape the flat A×A generator → row-major Vec<Vec<f64>> for the distance step.
    let a = pi.len();
    let qsub: Vec<Vec<f64>> = (0..a).map(|i| q[i * a..(i + 1) * a].to_vec()).collect();
    // Indel rates for the BioNJ distance (TS `warmModel` = `params.indel`): the resolved model's rates for a
    // dense FILE / modelless path, else the built-in TKF92 defaults (λ=0.05, μ=0.06, r=0.4).
    let (lambda, mu, r) = model_indel.unwrap_or((0.05, 0.06, 0.4));
    let input = PipelineInput {
        sequences: &sequences,
        names: &names,
        params: FsaModelParams { lambda, mu, r, qsub, pi: pi.to_vec() },
        presup_msa: Some((col_assignments, n_cols as u32)),
        presup_tree: None,
        // `mf_build_guide` / `bionjHistoryFromAlignedMSA` defaults (the aligned branch reads ONLY these two).
        tau_init: 1.0,
        n_newton_iters: 5,
        // Step A (the aligner) is SKIPPED for a presupplied MSA ⇒ these are inert; harmless defaults.
        posterior_threshold: 0.0,
        pair_strategy: Strategy::Auto,
        aligner: Aligner::ViterbiSl,
        gap_factor: 1.0,
        top_k_factor: None,
        match_prob_threshold: None,
        seed,
    };
    let out = initial_alignment_pipeline(&input);
    evolmoves::io::ParsedTreeMsa { history: out.history, node_names: out.names }
}

/// The seed extracted from a C-mixture profile model file (LG+C-style, e.g. lg-c10.json) for the native
/// `--sample-cmixture` path — the port of TS `mixtureParamsFromRateMatrix` over a loaded BlockyRateMatrix.
struct CMixtureLoaded {
    alphabet: Vec<String>,       // single-char tokens from the top-level `alphabet` string
    a: usize,                    // alphabet size
    weights: Vec<f64>,           // per-class mixture weights (as given; sum ≈ 1)
    frequencies: Vec<Vec<f64>>,  // C × A per-class equilibria = each class's `rootprob` (= gtrParams freq)
    exchangeabilities: Vec<f64>, // SHARED ρ = class-0's extracted exchangeabilities (canonical, TS convention)
}

/// Load a C-mixture model (`{alphabet, mixture: [{weight, rootprob, subrate}]}`) → the CMixture wire seed.
/// Mirrors TS `mixtureParamsFromRateMatrix`: per-class frequency = that class's `rootprob` (what the loaded
/// dense's eqm is, = gtrParamsFromRateMatrix(classDense).frequencies), and the SHARED exchangeabilities =
/// class-0's `gtr_params_from_rate_matrix(Q_0, π_0).0` (off-diagonal-only ⇒ the diagonal convention is
/// irrelevant).  Any-alphabet single-char model (the lg-c10..c60 fixtures use a 20-aa lowercase string).
fn load_cmixture_model_file(path: &str) -> Result<CMixtureLoaded, String> {
    #[derive(serde::Deserialize)]
    struct Comp {
        weight: f64,
        rootprob: std::collections::HashMap<String, f64>,
        subrate: std::collections::HashMap<String, std::collections::HashMap<String, f64>>,
    }
    #[derive(serde::Deserialize)]
    struct MixJson {
        alphabet: String,
        mixture: Vec<Comp>,
    }
    let text = fs::read_to_string(path).map_err(|e| format!("read model {path}: {e}"))?;
    let m: MixJson = serde_json::from_str(&text).map_err(|e| format!("parse C-mixture model {path}: {e}"))?;
    let alph: Vec<String> = m.alphabet.chars().map(|c| c.to_string()).collect();
    let a = alph.len();
    if m.mixture.is_empty() {
        return Err(format!("C-mixture model {path}: empty `mixture`"));
    }
    let get = |h: &std::collections::HashMap<String, f64>, k: &str, what: &str| -> Result<f64, String> {
        h.get(k).copied().ok_or_else(|| format!("C-mixture model {path}: {what} missing symbol '{k}'"))
    };
    let mut weights = Vec::with_capacity(m.mixture.len());
    let mut frequencies: Vec<Vec<f64>> = Vec::with_capacity(m.mixture.len());
    for comp in &m.mixture {
        weights.push(comp.weight);
        let pi_c: Vec<f64> = alph.iter().map(|s| get(&comp.rootprob, s, "rootprob")).collect::<Result<_, _>>()?;
        frequencies.push(pi_c);
    }
    // Shared exchangeabilities from class 0: build Q_0 off-diagonals from `subrate` (row-major A×A; the
    // diagonal is irrelevant to the exch extraction) and run the GTR parameteriser.
    let c0 = &m.mixture[0];
    let mut q0 = vec![0.0f64; a * a];
    for (i, ri) in alph.iter().enumerate() {
        if let Some(row) = c0.subrate.get(ri) {
            for (j, cj) in alph.iter().enumerate() {
                if i != j {
                    q0[i * a + j] = *row.get(cj).unwrap_or(&0.0);
                }
            }
        }
    }
    let (exchangeabilities, _freq0) = gtr_params_from_rate_matrix(&q0, &frequencies[0]);
    Ok(CMixtureLoaded { alphabet: alph, a, weights, frequencies, exchangeabilities })
}

/// Load a codon model JSON (`{alphabet:[61], rootprob:{codon→f64}, ...}`, e.g. ECMrest) → (alphabet,
/// placeholder-Q, equilibrium freqs).  The alphabet must be the 61 sense codons in STANDARD_CODON_ORDER
/// (the native GY94 scope — a reordering codon model would need the freqs re-indexed); the returned Q is a
/// zero placeholder (GY94 overrides the resident Q from ω/κ/freqs, so it is never scored — main.rs refuses a
/// codon model without a codon factor so the placeholder never reaches a real run).
fn load_codon_model_file(path: &str) -> Result<(Vec<String>, Vec<f64>, Vec<f64>), String> {
    #[derive(serde::Deserialize)]
    struct CodonModelJson {
        alphabet: Vec<String>,
        rootprob: std::collections::HashMap<String, f64>,
    }
    let text = fs::read_to_string(path).map_err(|e| format!("read model {path}: {e}"))?;
    let m: CodonModelJson = serde_json::from_str(&text).map_err(|e| format!("parse model {path}: {e}"))?;
    let std_order = evolmoves::models::codon::STANDARD_CODON_ORDER;
    if m.alphabet.len() != std_order.len() {
        return Err(format!("codon model {path}: expected {} codons, got {}", std_order.len(), m.alphabet.len()));
    }
    for (i, c) in m.alphabet.iter().enumerate() {
        if c != std_order[i] {
            return Err(format!(
                "codon model {path}: alphabet[{i}]={c:?} ≠ STANDARD_CODON_ORDER[{i}]={:?} (native GY94 requires the KGH07/ECMrest codon order)",
                std_order[i]
            ));
        }
    }
    let freqs: Vec<f64> = m
        .alphabet
        .iter()
        .map(|c| m.rootprob.get(c).copied().ok_or_else(|| format!("codon model {path}: rootprob missing codon {c}")))
        .collect::<Result<_, _>>()?;
    let a = std_order.len();
    Ok((m.alphabet, vec![0.0f64; a * a], freqs))
}

/// Port of `mutsel.ts nucFreqsFromCodonEqm`: marginalize the 61 codon eqm freqs (STANDARD_CODON_ORDER) to
/// the 4 nucleotide freqs (ACGT = NUC_INDEX {A:0,C:1,G:2,T:3}) by position-counting.  Pure `+,/` ⇒
/// IEEE-identical to TS.  The MutSel default `nuc_freqs` when `--mutsel-nuc-freqs` is absent.
fn nuc_freqs_from_codon_eqm(codon_eqm: &[f64]) -> Vec<f64> {
    let order = evolmoves::models::codon::STANDARD_CODON_ORDER;
    let nuc_idx = |c: u8| -> usize {
        match c {
            b'A' => 0,
            b'C' => 1,
            b'G' => 2,
            _ => 3, // 'T'
        }
    };
    let mut counts = [0.0f64; 4];
    let mut tot = 0.0f64;
    for (i, codon) in order.iter().enumerate() {
        let bytes = codon.as_bytes();
        for &b in bytes.iter().take(3) {
            counts[nuc_idx(b)] += codon_eqm[i];
            tot += codon_eqm[i];
        }
    }
    counts.iter().map(|&c| c / tot).collect()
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

/// Port of `readEvolmovesVersion`: the npm package.json `version` (relative to the crate), else "0.0.0".
fn read_evolmoves_version() -> String {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../package.json");
    if let Ok(text) = fs::read_to_string(path) {
        if let Ok(serde_json::Value::Object(m)) = serde_json::from_str::<serde_json::Value>(&text) {
            if let Some(serde_json::Value::String(v)) = m.get("version") {
                return v.clone();
            }
        }
    }
    "0.0.0".to_string()
}

/// Port of `readGitSha`: `git rev-parse HEAD` in the cwd, validated 40-hex, else None.
fn read_git_sha() -> Option<String> {
    let out = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let sha = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()) {
        Some(sha)
    } else {
        None
    }
}

/// An ISO-8601 UTC timestamp `YYYY-MM-DDTHH:MM:SS.sssZ` (the shape of JS `new Date().toISOString()`),
/// from the system clock via the civil-from-days algorithm (no chrono dependency).  Non-reproducible by
/// nature (wall clock) — NORMALIZED in the import-manifest byte gate, like gitSha/version.
fn iso_timestamp() -> String {
    let dur = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = dur.as_secs() as i64;
    let millis = dur.subsec_millis();
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    let (h, mi, s) = (tod / 3600, (tod % 3600) / 60, tod % 60);
    // Howard Hinnant's civil_from_days (days since 1970-01-01).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{millis:03}Z")
}

/// Split a multi-record Stockholm trace into record bodies — port of the TS
/// `traceText.split(/^\/\/\s*$/m).map(trim).filter(nonEmpty)` (ts/cli/evolmoves.ts posterior-predictive).
/// A `//`-only line (after a leading `//`, all remaining chars whitespace) terminates a record.
fn split_stockholm_records(text: &str) -> Vec<String> {
    let mut records: Vec<String> = Vec::new();
    let mut cur = String::new();
    for line in text.lines() {
        let is_sep = line.starts_with("//") && line[2..].chars().all(|c| c.is_whitespace());
        if is_sep {
            let t = cur.trim();
            if !t.is_empty() {
                records.push(t.to_string());
            }
            cur.clear();
        } else {
            cur.push_str(line);
            cur.push('\n');
        }
    }
    let t = cur.trim();
    if !t.is_empty() {
        records.push(t.to_string());
    }
    records
}

/// Extract the `#=GF NH <newick>` tree from one Stockholm record — mirrors TS `parseStockholm`'s
/// `#=GF\s+NH` scan: the first such line, prefix stripped, trailing `;` ensured.
fn extract_nh_newick(record: &str) -> Option<String> {
    for line in record.lines() {
        let l = line.trim_start();
        if let Some(rest) = l.strip_prefix("#=GF") {
            let rest = rest.trim_start();
            if let Some(nh) = rest.strip_prefix("NH") {
                // require whitespace (or nothing) after NH, matching `^#=GF\s+NH\s+`
                let nwk = nh.trim();
                let nwk = nwk.trim_end_matches(';');
                return Some(format!("{nwk};"));
            }
        }
    }
    None
}

/// C2b replica MC³ serial swap loop (base-TKF92; fixed geometric ladder) — port of the SERIAL path of
/// `ts/replica-mcmc.ts runReplicaMCMC`.  K rungs at `Tsub[c] = hot^(c/(K-1))` (cold rung c=0 ⇒ 1),
/// `Tind[c] = dampIndel(Tsub[c])` (= Tsub[c] when `indel_temper_fraction == 1`).  Each inter-swap block is a
/// FRESH `run_mcmc_native` on the rung's carried history with the POSITIONAL seed `seed + c·1_000_003 +
/// totalIterDone·31` (resets per block, exactly as TS `buildRungSubConfig` — making the schedule
/// completion-order-independent), at the rung's `(T_sub, T_indel)`.  After each block, adjacent pairs swap
/// via `swapRng = MersenneTwister(seed + 0x99999)` (TS `seededRNG = mersenneTwisterRNG`) on the two-axis
/// UNtempered criterion `logHR = (1/Tind[c]−1/Tind[c+1])(fInd[c+1]−fInd[c]) + (1/Tsub[c]−1/Tsub[c+1])
/// (fSub[c+1]−fSub[c])` with `fSub`/`fInd` = the rung's untempered (logSub, logIndel).  The cold rung (c=0)
/// after the last block + swaps is the output.  DEFERRED-BY-NAME (refused upstream): sampled-param rungs
/// (resume-param carry), Mode-2, the per-column OWNER models, adaptive ladder, worker-pool concurrency,
/// targetESS cold-stop, the coupling axis, and the accumulated cold-rung thinned trace (v1 outputs the final
/// cold history only, matching the native single-chain `-o`).
/// CO-7 per-rung FOLDED sampled-param carry — the native analogue of TS `chainExtras[c]` (replica-mcmc.ts:915).
/// Holds a rung's drifted Folded substitution/indel state; captured from `MoveChainOut.final_*` after each
/// block, threaded into the next block's `cfg` (block 0 uses the default-empty carry ⇒ the template's init,
/// matching TS's `resumeExtra: undefined` on the first block), and swapped in lockstep with the history + the
/// swap-energy components on an accepted swap.  Only the FOLDED families that draw NO sampleInitial rng are
/// carried here (indel λ/μ/r + the slide σ/window, GTR exch/freq+adapt, GY94 ω/κ, RASER ν/α, MutSel
/// fitness/κ); +Γ/+I + Mode-2 (which DO draw sampleInitial rng ⇒ need the skip-on-resume guard) stay
/// deferred-by-name in the --replica gate.
#[derive(Clone, Default)]
struct RungCarry {
    indel: Option<([f64; 3], [f64; 3], [(u32, u32); 3])>, // (λ/μ/r, slide σ, slide window) — --sample-indel only
    sub_mix: Option<[f64; 2]>,                            // (p_inv, gamma_alpha) — +Γ/+I (the sampleInitial-skip guard)
    gtr: Option<evolmoves::engine::GtrResumeState>,
    gy94: Option<(f64, f64)>,
    raser: Option<(f64, f64)>,
    mutsel: Option<(Vec<f64>, f64)>,
}

#[allow(clippy::too_many_arguments)]
fn run_replica_native(
    init: &HistoryData, q: &[f64], pi: &[f64], template: &NativeRunConfig,
    k: usize, hot: f64, swap_interval: usize, indel_temper_fraction: f64,
    num_iterations: usize, seed: u32,
) -> HistoryData {
    let carry_indel = template.indel_prior_h != 0.0; // --sample-indel ⇒ the drifted rates must carry
    let carry_sub_mix = template.has_gamma || template.has_invariable; // +Γ/+I ⇒ carry [p_inv, gamma_alpha]
    let tsub: Vec<f64> = (0..k)
        // #133 TRAP 1: DetMath::dpowf (→ libm/fdlibm on BOTH targets), NOT bare f64::powf — native glibc pow
        // vs wasm fdlibm pow differ ~1 ULP, and a ladder-temperature ULP near a swap boundary flips which
        // history lands on the cold rung (the ledger-reproduced output).  Matches TS `Util.pow`→`det_powf`.
        .map(|c| if k == 1 { 1.0 } else { evolmoves::numerics::detm::DetMath::dpowf(hot, c as f64 / (k as f64 - 1.0)) })
        .collect();
    let tind: Vec<f64> = tsub
        .iter()
        .map(|&t| if indel_temper_fraction == 1.0 { t } else { 1.0 + (t - 1.0) * indel_temper_fraction })
        .collect();
    let mut chains: Vec<HistoryData> = (0..k).map(|_| init.clone()).collect();
    // CO-7: per-rung FOLDED sampled-param carry (TS chainExtras[c]).  Empty on block 0 ⇒ template init.
    let mut carries: Vec<RungCarry> = vec![RungCarry::default(); k];
    let mut f_sub = vec![0.0f64; k];
    let mut f_ind = vec![0.0f64; k];
    let mut swap_rng = evolmoves::numerics::rng::MersenneTwister::new(seed.wrapping_add(0x99999));
    let mut total = 0usize;
    while total < num_iterations {
        let block = swap_interval.min(num_iterations - total);
        for c in 0..k {
            let mut cfg = template.clone();
            cfg.seed = seed
                .wrapping_add((c as u32).wrapping_mul(1_000_003))
                .wrapping_add((total as u32).wrapping_mul(31));
            cfg.n = block;
            cfg.temperature_sub = tsub[c];
            cfg.temperature_indel = tind[c];
            // CO-7: thread the rung's carried FOLDED param state (block 0 ⇒ default-empty ⇒ template init,
            // matching TS resumeExtra:undefined on the first block).  No rng/iter resume (fresh cfg.seed +
            // iter 0 per block, exactly as TS buildRungSubConfig) — only the param residents are restored.
            let cc = &carries[c];
            if let Some((rates, sigma, window)) = &cc.indel {
                cfg.lambda = rates[0];
                cfg.mu = rates[1];
                cfg.r = rates[2];
                cfg.resume_indel_sigma = Some(*sigma);
                cfg.resume_indel_window = Some(*window);
            }
            cfg.resume_sub_mix = cc.sub_mix; // +Γ/+I: present ⇒ the sampleInitial α/p_inv draw is skipped (TS parity)
            cfg.resume_gtr = cc.gtr.clone();
            cfg.resume_gy94 = cc.gy94;
            cfg.resume_raser = cc.raser;
            cfg.resume_mutsel = cc.mutsel.clone();
            let out = run_mcmc_native(&chains[c], q, pi, cfg);
            chains[c] = out.final_history.to_history_data();
            f_sub[c] = out.final_log_sub_untempered;
            f_ind[c] = out.final_log_indel_untempered;
            // Capture the drifted FOLDED param state for this rung's NEXT block.
            carries[c] = RungCarry {
                indel: if carry_indel { Some((out.final_indel_rates, out.final_indel_sigma, out.final_indel_window)) } else { None },
                sub_mix: if carry_sub_mix { Some(out.final_sub_mix) } else { None },
                gtr: out.final_gtr_resume.clone(),
                gy94: out.final_gy94,
                raser: out.final_raser,
                mutsel: out.final_mutsel.clone(),
            };
        }
        total += block;
        for c in 0..k.saturating_sub(1) {
            let log_hr = (1.0 / tind[c] - 1.0 / tind[c + 1]) * (f_ind[c + 1] - f_ind[c])
                + (1.0 / tsub[c] - 1.0 / tsub[c + 1]) * (f_sub[c + 1] - f_sub[c]);
            // det-math `dln` (libm/fdlibm), NOT std `f64::ln` (native glibc) — TS `Util.log(swapRng())` binds to
            // the SAME fdlibm; a ULP difference flips a boundary swap (DNA-4 K=4 n=60 caught exactly this).
            if evolmoves::numerics::detm::DetMath::dln(swap_rng.random()) < log_hr {
                chains.swap(c, c + 1);
                carries.swap(c, c + 1); // CO-7: the rung's FOLDED param state rides along on an accepted swap
                f_sub.swap(c, c + 1);
                f_ind.swap(c, c + 1);
            }
        }
    }
    chains.into_iter().next().expect("replica: at least one rung")
}

/// CO-10 re-port of origin/main #38 (ts/fsa/pipeline.ts `relabelTreeToInputOrder`): renumber a parsed Newick
/// so the leaf NAMED `names[i]` becomes node `i` (internal nodes follow after the leaves; the root — the max
/// old id — stays the max new id), mapping input sequences to tree leaves BY NAME, not parse-order position.
/// `parse_newick` numbers nodes in parse order, so a tree that closes an internal node before its last leaf
/// silently put sequences on the wrong taxa; this fixes it.  Rejects duplicate input names, missing/extra leaf
/// names, and unary nodes.  Returns the renumbered (tree, branch_length, node_names[by-new-id]).
fn relabel_tree_to_input_order(
    tree: &evolmoves::tree::Tree,
    branch_lengths: &rustc_hash::FxHashMap<u64, f64>,
    node_names: &[String],
    names: &[String],
) -> Result<(evolmoves::tree::Tree, rustc_hash::FxHashMap<u64, f64>, Vec<String>), String> {
    use evolmoves::tree::{make_branch_key, parse_branch, Node};
    use std::collections::HashSet;
    let mut seen: HashSet<&str> = HashSet::new();
    let mut dup: Vec<String> = Vec::new();
    for nm in names {
        if !seen.insert(nm.as_str()) { dup.push(nm.clone()); }
    }
    if !dup.is_empty() {
        return Err(format!("Duplicate sequence name(s) in input: {}", dup.join(", ")));
    }
    let mut degree: rustc_hash::FxHashMap<Node, usize> = rustc_hash::FxHashMap::default();
    for b in tree.iter() {
        let (i, j) = parse_branch(*b);
        *degree.entry(i).or_insert(0) += 1;
        *degree.entry(j).or_insert(0) += 1;
    }
    let mut old_nodes: Vec<Node> = degree.keys().copied().collect();
    old_nodes.sort_unstable();
    let root = *old_nodes.last().ok_or_else(|| "empty tree".to_string())?;
    let name_of = |n: Node| node_names.get(n as usize).cloned().unwrap_or_default();
    let mut leaf_name: rustc_hash::FxHashMap<Node, String> = rustc_hash::FxHashMap::default();
    for &n in &old_nodes {
        let d = degree[&n];
        if n != root && d == 1 {
            leaf_name.insert(n, name_of(n));
        } else if (n == root && d < 2) || (n != root && d < 3) {
            return Err(format!(
                "Tree node \"{}\" has a single child; the tree must not contain unary nodes (a duplicated leaf name in the Newick produces one).",
                name_of(n)
            ));
        }
    }
    let leaf_names_set: HashSet<&String> = leaf_name.values().collect();
    let missing: Vec<String> = names.iter().filter(|nm| !leaf_names_set.contains(nm)).cloned().collect();
    let extra: Vec<String> = leaf_name.values().filter(|nm| !seen.contains(nm.as_str())).cloned().collect();
    if !missing.is_empty() || !extra.is_empty() {
        let mut parts: Vec<String> = Vec::new();
        if !missing.is_empty() { parts.push(format!("input sequence(s) not tree leaves: {}", missing.join(", "))); }
        if !extra.is_empty() { parts.push(format!("tree leaves with no input sequence: {}", extra.join(", "))); }
        return Err(format!("Tree leaf names do not match the input sequence names ({})", parts.join("; ")));
    }
    let name_index: rustc_hash::FxHashMap<&str, usize> =
        names.iter().enumerate().map(|(i, nm)| (nm.as_str(), i)).collect();
    let mut new_id: rustc_hash::FxHashMap<Node, Node> = rustc_hash::FxHashMap::default();
    let mut next = names.len() as Node;
    for &n in &old_nodes {
        let id = match leaf_name.get(&n) {
            Some(nm) => name_index[nm.as_str()] as Node,
            None => { let id = next; next += 1; id }
        };
        new_id.insert(n, id);
    }
    let mut new_tree: evolmoves::tree::Tree = evolmoves::tree::Tree::default();
    let mut new_bl: rustc_hash::FxHashMap<u64, f64> = rustc_hash::FxHashMap::default();
    for b in tree.iter() {
        let (i, j) = parse_branch(*b);
        let nb = make_branch_key(new_id[&i], new_id[&j]);
        new_tree.insert(nb);
        if let Some(len) = branch_lengths.get(b) { new_bl.insert(nb, *len); }
    }
    let max_new = new_id.values().copied().max().unwrap_or(0);
    let mut new_names = vec![String::new(); (max_new as usize) + 1];
    for &n in &old_nodes {
        new_names[new_id[&n] as usize] = name_of(n);
    }
    Ok((new_tree, new_bl, new_names))
}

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
    evolmoves::numerics::detgemm::set_reproducible(cli.reproducible); // --reproducible ⇒ Audit; else ⇒ Throughput (fast default)
    match cli.cmd {
        Cmd::Launch { manifest } => {
            // Build the native mcmc flag set from clap, then reconstruct + replay the mcmc invocation.
            use clap::CommandFactory;
            let cmd = Cli::command();
            let mcmc = cmd.find_subcommand("mcmc").expect("mcmc subcommand must exist");
            let native_flags: std::collections::HashSet<String> = mcmc
                .get_arguments()
                .filter_map(|a| a.get_long().map(|s| s.to_string()))
                .collect();
            let argv = evolmoves::cli::launch::build_mcmc_argv(&manifest, &native_flags)
                .unwrap_or_else(|e| die(e));
            dispatch(Cli::parse_from(argv));
        }
        Cmd::Import { xml, out, quiet } => {
            // import-A + B3: BEAST XML → sidecars (input.sto + dates.tsv + trait.tsv) AND the
            // runnable manifest.json, via beast_to_builder_config → validate_composition →
            // build_run_manifest.  Mirrors the TS `evolmoves import` CLI (ts/cli/evolmoves.ts) step for
            // step; manifest.json is byte-identical modulo the normalized version/gitSha/timestamp.
            if !std::path::Path::new(&xml).exists() {
                die(format!("BEAST XML not found: {xml}"));
            }
            let text = fs::read_to_string(&xml).unwrap_or_else(|e| die(format!("read {xml}: {e}")));
            let parsed = evolmoves::io::beast_xml::parse_beast_xml(&text);
            if parsed.root.is_none() {
                die("failed to parse the BEAST XML: no root element".to_string());
            }
            let conv = evolmoves::cli::beast_import::beast_to_builder_config(&parsed);
            let plugins = evolmoves::cli::plugin_descriptors::all_plugins();

            // Refuse cleanly (no files written) if the imported config does not compose legally.
            match evolmoves::cli::manifest_builder::validate_composition(&conv.config, &plugins) {
                Err(e) => die(e), // unknown plugin name etc.
                Ok(violations) if !violations.is_empty() => {
                    eprintln!("Error: the imported BEAST analysis does not compose into a legal EvolMoves run:");
                    for (code, msg) in &violations {
                        eprintln!("  - [{code}] {msg}");
                    }
                    for u in &conv.unsupported {
                        eprintln!("  unsupported: {} — {}", u.construct, u.reason);
                    }
                    exit(1);
                }
                Ok(_) => {}
            }

            // Out dir (default <xml-basename>.evolmoves; TS path.basename + /\.xml$/i strip),
            // resolved ABSOLUTE against the cwd (TS `path.resolve(process.cwd(), …)`).
            let base = std::path::Path::new(&xml).file_name().and_then(|s| s.to_str()).unwrap_or("out");
            let base = if base.to_ascii_lowercase().ends_with(".xml") { &base[..base.len() - 4] } else { base };
            let out_arg = out.unwrap_or_else(|| format!("{base}.evolmoves"));
            let cwd = std::env::current_dir().unwrap_or_else(|e| die(format!("cwd: {e}")));
            let dir = cwd.join(&out_arg); // PathBuf::join treats an absolute out_arg as a replacement.
            std::fs::create_dir_all(&dir).unwrap_or_else(|e| die(format!("mkdir {}: {e}", dir.display())));

            let mut config = conv.config;
            let mut written: Vec<String> = Vec::new();
            let abs = |p: &std::path::Path| p.to_string_lossy().to_string();

            // (1) Alignment sidecar (config.inputData already IS Stockholm); reference it by PATH.
            if let Some(input_data) = config.input_data.take() {
                let p = dir.join("input.sto");
                std::fs::write(&p, &input_data).unwrap_or_else(|e| die(format!("write input.sto: {e}")));
                written.push(abs(&p));
                config.input_path = Some(abs(&p));
            } else {
                eprintln!("Warning: the XML had no alignment rows — the manifest carries no input sequences.");
            }

            // (2) Tip-date + discrete-trait sidecars, with the manifest option values repointed at them.
            if let Some(d) = &conv.dates_tsv {
                let p = dir.join("dates.tsv");
                std::fs::write(&p, d).unwrap_or_else(|e| die(format!("write dates.tsv: {e}")));
                written.push(abs(&p));
                if config.option_values.contains_key("dates") {
                    config.option_values.insert("dates".into(), serde_json::Value::String(abs(&p)));
                }
            }
            if let Some(t) = &conv.trait_tsv {
                let p = dir.join("trait.tsv");
                std::fs::write(&p, t).unwrap_or_else(|e| die(format!("write trait.tsv: {e}")));
                written.push(abs(&p));
                for k in ["mascoDemeData", "traitData", "bdmmDemeData"] {
                    if config.option_values.contains_key(k) {
                        config.option_values.insert(k.into(), serde_json::Value::String(abs(&p)));
                    }
                }
            }

            // (3) Stamp provenance + build + write the manifest (pretty, trailing newline — like TS).
            config.evolmoves_version = Some(read_evolmoves_version());
            config.git_sha = Some(read_git_sha().map(serde_json::Value::String).unwrap_or(serde_json::Value::Null));
            config.timestamp = Some(iso_timestamp());
            let manifest = evolmoves::cli::manifest_builder::build_run_manifest(&config, &plugins)
                .unwrap_or_else(|e| die(format!("failed to build the run manifest: {e}")));
            let manifest_path = dir.join("manifest.json");
            let body = serde_json::to_string_pretty(&manifest).unwrap() + "\n";
            std::fs::write(&manifest_path, &body).unwrap_or_else(|e| die(format!("write manifest.json: {e}")));
            written.push(abs(&manifest_path));

            // (4) Report: warnings + unsupported (never silently dropped), then what was written.
            if !quiet {
                for w in &conv.warnings {
                    eprintln!("WARN: {w}");
                }
                for u in &conv.unsupported {
                    eprintln!("UNSUPPORTED: {} — {}", u.construct, u.reason);
                }
                eprintln!("\nWrote {} file(s) to {}:", written.len(), dir.display());
                for p in &written {
                    eprintln!("  {p}");
                }
                eprintln!("\nRun it with:\n  evolmoves launch {}", manifest_path.display());
            }
            // stdout carries the manifest path only — machine-consumable.
            println!("{}", manifest_path.display());
        }
        Cmd::Mcmc {
            input, output, iterations, replica, rungs, hot_temp, swap_interval, indel_temper_fraction,
            seed, model, alphabet_spec, target_ess, ess_metric, diagnostic_interval,
            trace, thinning, burn_in,
            checkpoint, resume, snapshot_interval, trajectory_hash, sample_histories,
            weight_scale, weight_slide, weight_branch, weight_node, weight_align, weight_spr, weight_spra_pendant_mtm,
            reattach_attach, reattach_attach_beta,
            weight_nni, weight_nnia, weight_spra, weight_slice_branch, weight_slide_node, weight_slide_node_align, expansion_prob,
            class_weight_alignment, class_weight_topology, class_weight_branch_length, class_weight_param, weights,
            adapt_weights, adapt_weights_interval, adapt_weights_gain, adapt_objective,
            rate4site, rate4site_classes, rate4site_alpha,
            band_width, local_envelope, minimal_realign_envelope, no_realign_only_when_necessary, forward_memory_budget,
            max_branch_length, max_internal_seq_len_ratio, max_seq_length, scale_bound, pendant_sigma, pendant_tries,
            slice_steps, slice_width, slide_decay, slide_reach,
            weight_batch_reattach, bmtr_candidates, bmtr_external, bmtr_reach, bmtr_no_realign, bmtr_defer_pendant,
            sample_indel, weight_indel_kappa, weight_indel_rate, weight_indel_r, indel_rate_prior_mean,
            bl_prior_rate, beta_power, gamma, weight_gamma_alpha, invariable, weight_pinv,
            gtr, weight_gtr_exch, weight_gtr_freq, gtr_block_size, no_gtr_normalize,
            sample_gy_omega, sample_gy_kappa, weight_gy_omega, weight_gy_kappa,
            sample_raser, raser_classes, raser_alpha, sample_raser_alpha, weight_raser_nu, weight_raser_alpha,
            sample_raser_persite, raser_persite_grid, raser_persite_nu_grid, raser_persite_conc,
            weight_raser_persite_reassign, weight_raser_persite_weights,
            sample_mutsel, sample_mutsel_kappa, mutsel_kappa, mutsel_fitness_sd, mutsel_nuc_freqs, mutsel_fitness,
            weight_mutsel_fitness, weight_mutsel_kappa,
            sample_site_omega, site_omega_classes, site_omega_grid, site_omega_conc,
            weight_site_omega_reassign, weight_site_omega_weights,
            sample_mutsel_sites, mutsel_sites_kappa, mutsel_sites_fitness_sd, mutsel_sites_conc,
            mutsel_sites_nuc_freqs, weight_mutsel_sites_fitness, weight_mutsel_sites_reassign, weight_mutsel_sites_weights,
            branch_omega, branch_omega_mode, branch_omega_kappa, weight_branch_omega,
            branch_site_omega, branch_site_omega_mode, branch_site_omega_kappa, weight_branch_site_omega, branch_site_omega_moving,
            partition, partition_model, partition_conc, partition_freq_conc, partition_exch_conc,
            weight_partition_rate, weight_partition_freq, weight_partition_exch,
            sample_cat, cat_alpha, cat_aux_classes, cat_gtr, weight_cat_reassign, weight_cat_profile, weight_cat_alpha, weight_cat_rho, weight_cat_topology,
            sample_cmixture, weight_cmixture_weights, weight_cmixture_profiles, weight_cmixture_exch, no_cmixture_normalize,
            sample_tkfdp, weight_tkfdp_reassign, weight_tkfdp_potts, tkfdp_sigma_h, tkfdp_reassign_subsample,
            tkfdp_alphaz, sample_tkfdp_alphaz, weight_tkfdp_alphaz, tkfdp_pair_cache_max, tkfdp_anneal_rungs,
            tkfdp_realign, weight_tkfdp_topology,
            electric_monk,
            mixfrag, sample_mixfrag, beast_mode, indel_model, verbose: _verbose, summed_out_msa, summed_out_model, align_aux,
            mixdom, sample_mixdom,
            trait_ctmc, trait_data, trait_bssvs, weight_trait_exch, weight_trait_freq, weight_trait_rate, weight_trait_bssvs,
            time_tree, strict_clock, coalescent_ne, clock_mean, clock_sd, dates, constraint, calibrate, calibrate_correction,
            date_uncertainty, tip_date_window, weight_tip_date,
            yule, yule_lambda_prior, yule_root_prior, weight_yule_lambda,
            birth_death, bd_diversification_prior, bd_sampling_fraction, bd_root_prior, weight_bd_diversification, weight_bd_turnover,
            growth_coalescent_exp, growth_exp_ne_prior, growth_exp_rate_sd, weight_growth_exp_ne, weight_growth_exp_rate,
            growth_coalescent_logistic, growth_logistic_n0_prior, growth_logistic_k_prior, growth_logistic_rate_sd,
            weight_growth_logistic_n0, weight_growth_logistic_k, weight_growth_logistic_rate,
            fbd, fbd_diversification_prior, fbd_serial_rate_prior, fbd_sampling_fraction, fbd_root_prior,
            fbd_removal_prob, weight_fbd_diversification, weight_fbd_turnover, weight_fbd_serial_rate, weight_fbd_sa,
            bdsky, bdsky_intervals, bdsky_change_times, bdsky_rho, bdsky_re_sd, bdsky_delta_prior, bdsky_root_prior,
            weight_bdsky_re, weight_bdsky_delta, weight_bdsky_sampling_proportion,
            bdsir, bdsir_intervals, bdsir_population, bdsir_sample_n, bdsir_r0_mean, bdsir_r0_sd, bdsir_delta_prior,
            bdsir_rho, bdsir_root_prior, weight_bdsir_r0, weight_bdsir_delta, weight_bdsir_sampling_proportion, weight_bdsir_n,
            phydyn, phydyn_population, phydyn_sample_n, phydyn_r0_mean, phydyn_r0_sd, phydyn_gamma_prior,
            phydyn_origin_prior, phydyn_substeps, weight_phydyn_r0, weight_phydyn_gamma, weight_phydyn_origin, weight_phydyn_n,
            epiinf, epiinf_rho, epiinf_substeps, epiinf_re_mean, epiinf_re_sd, epiinf_delta_prior, epiinf_root_prior,
            weight_epiinf_re, weight_epiinf_delta, weight_epiinf_sampling_proportion,
            bdmm, bdmm_deme_data, bdmm_types, bdmm_intervals, bdmm_change_times, bdmm_rho, bdmm_re_sd,
            bdmm_delta_prior, bdmm_mig_prior, bdmm_root_prior, bdmm_skyline_delta, bdmm_skyline_s, bdmm_skyline_mig,
            bdmm_origin_freq, bdmm_origin_freq_alpha, weight_bdmm_re, weight_bdmm_delta, weight_bdmm_sampling_proportion,
            weight_bdmm_migration, weight_bdmm_origin_freq,
            masco, masco_deme_data, masco_demes, masco_ne, masco_migration, masco_ne_prior, masco_mig_prior,
            masco_ne_intervals, masco_ne_change_times, weight_masco_ne, weight_masco_migration,
            seir_phydyn, seir_phydyn_deme_data, seir_phydyn_demes, seir_phydyn_population, seir_phydyn_sample_n,
            seir_phydyn_r0_mean, seir_phydyn_r0_sd, seir_phydyn_gamma_prior, seir_phydyn_origin_prior,
            seir_phydyn_mig_prior, seir_phydyn_substeps, weight_seir_phydyn_r0, weight_seir_phydyn_gamma,
            weight_seir_phydyn_origin, weight_seir_phydyn_mig, weight_seir_phydyn_n,
        } => {
            use evolmoves::numerics::detm::DetMath; // ln(N) for the BDSIR/PhyDyn nLogMean, bit-identical to TS Util.log
            // S41 model front-door (TS model-selectors.ts applyModelSelectors + normalizeElectricMonkAlias):
            // --beast-mode aliases --electric-monk; --indel-model <name> sets the concrete indel flags, and an
            // EXPLICIT flag always wins (set only where the target is not already present), so shadow the
            // destructured bindings here before any downstream use.  tkf92/tkf ⇒ no-op.
            let indel_sel = indel_model.trim().to_lowercase();
            if !indel_sel.is_empty()
                && !matches!(indel_sel.as_str(), "tkf92" | "tkf" | "mixfrag" | "sample-mixfrag" | "off" | "none" | "electric-monk" | "electricmonk" | "beast")
            {
                die(format!("--indel-model '{indel_model}' is not a known indel model. Choices: tkf92, mixfrag, sample-mixfrag, off, electric-monk."));
            }
            let electric_monk = electric_monk || beast_mode
                || matches!(indel_sel.as_str(), "off" | "none" | "electric-monk" | "electricmonk" | "beast");
            let mixfrag = if mixfrag.is_some() { mixfrag } else if indel_sel == "mixfrag" { Some(String::new()) } else { None };
            let sample_mixfrag = if sample_mixfrag.is_some() { sample_mixfrag } else if indel_sel == "sample-mixfrag" { Some(String::new()) } else { None };
            // S40 --weights: load calibrated cross-class shares from a `calibrate-weights --emit-weights` JSON
            // ({"classWeights":{topology,alignment,branchLength,param}}), then resolve each class share as
            // EXPLICIT flag > file > default (TS cli/evolmoves.ts:640-657 — file fills only shares you did NOT
            // pass).  The 4 class_weight_* were Option<f64> (absent ⇒ no explicit flag); shadow to the effective
            // f64 here so the manifest fingerprint + config see the same type as before (default topology 3, else 1).
            let (mut file_cwa, mut file_cwt, mut file_cwb, mut file_cwp): (Option<f64>, Option<f64>, Option<f64>, Option<f64>) = (None, None, None, None);
            if let Some(ref wpath) = weights {
                let raw = std::fs::read_to_string(wpath)
                    .unwrap_or_else(|e| die(format!("cannot read --weights file {wpath}: {e}")));
                let v: serde_json::Value = serde_json::from_str(&raw)
                    .unwrap_or_else(|e| die(format!("--weights file {wpath} is not valid JSON: {e}")));
                let cw = v.get("classWeights");
                let getf = |k: &str| cw.and_then(|c| c.get(k)).and_then(|x| x.as_f64());
                file_cwa = getf("alignment"); file_cwt = getf("topology"); file_cwb = getf("branchLength"); file_cwp = getf("param");
            }
            let class_weight_alignment: f64 = class_weight_alignment.or(file_cwa).unwrap_or(1.0);
            let class_weight_topology: f64 = class_weight_topology.or(file_cwt).unwrap_or(3.0);
            let class_weight_branch_length: f64 = class_weight_branch_length.or(file_cwb).unwrap_or(1.0);
            let class_weight_param: f64 = class_weight_param.or(file_cwp).unwrap_or(1.0);
            // CO-5 S40 --summed-out-msa setup (TS run-analysis.ts:486-541): resolve the P_seq model code
            // (0 fixed-pairhmm / 1 tkf92-identity), validate the Service-A alignAux, and enforce the
            // owns-BOTH-factors single-ownership (mutually exclusive with the other indel-factor owners —
            // the native analogue of checkFactorExclusivity's 'indel-factor' group).  Topology is disabled
            // below (fixed_topology += summed_out_msa); alignment + branch-length + resampleAncestral stay on.
            let summed_out_model_code: Option<u8> = if summed_out_msa {
                if mixfrag.is_some() || sample_mixfrag.is_some() || mixdom || sample_mixdom || electric_monk {
                    die("--summed-out-msa OWNS the indel likelihood factor, so it is mutually exclusive with --mixfrag / --sample-mixfrag / --mixdom / --sample-mixdom / --electric-monk (and the --indel-model selectors that set them)".into());
                }
                match align_aux.as_str() {
                    "tkf92" => {}
                    "uniform" => die("--summed-out-msa --align-aux uniform is not ported to the native engine (deferred-by-name); use the default --align-aux tkf92".into()),
                    other => die(format!("--align-aux must be 'tkf92' or 'uniform', got '{other}'")),
                }
                match summed_out_model.as_str() {
                    "fixed-pairhmm" => Some(0u8),
                    "tkf92-identity" => Some(1u8),
                    other => die(format!("--summed-out-model must be 'fixed-pairhmm' or 'tkf92-identity', got '{other}'")),
                }
            } else { None };
            // A tree-prior selector (--yule / --birth-death / --growth-coalescent-exp|logistic / --fbd / --bdsky /
            // --bdsir / --phydyn / …) implies --time-tree (it scores node times).  Rebind time_tree so the Mode-2
            // derivation + move-forcing fire; the overlay switches the engine arm.
            // F4.4 betaPower validation (TS runMCMC mcmc-runner.ts:3789): β∈[0,1], finite.  (The TS
            // `β≠1 × temperatureSub/Indel` reject is a replica-only concern — the native single-chain mcmc has
            // no temperature flags — so only the range check applies here.)
            if !(beta_power >= 0.0 && beta_power <= 1.0 && beta_power.is_finite()) {
                die(format!("--beta-power must be in [0, 1], got {beta_power}"));
            }
            // FBD sampled-ancestor toggle (TS fbdSampledAncestorUnsupportedReason, tree-prior-registry.ts):
            // --weight-fbd-sa > 0 under --fbd is REFUSED from the CLI — in a dated time-tree run the move
            // does not yet handle clock rates / the removed-node alignment exactly, so it can't sample the
            // posterior correctly.  --fbd-removal-prob < 1 is still accepted (no sampled ancestors proposed).
            if fbd && weight_fbd_sa > 0.0 {
                die("Error: --weight-fbd-sa (the add/remove-sampled-ancestor move) is not yet supported from the CLI: \
in a dated time-tree run the move does not yet handle the clock rates or the alignment of the node \
it removes/reinserts exactly, so it cannot sample the posterior correctly. Leave --weight-fbd-sa at 0 \
(--fbd-removal-prob below 1 is still accepted; sampled ancestors are then not proposed).".to_string());
            }
            // reattachMtm attach-selection policy (TS run-analysis.ts:1591 — default `likelihood`, β 0.1).
            // The engine's `attach_likelihood: Option<f64>` encodes it: `uniform ⇒ 0.0 (→ None)`, else β>0.
            let eff_attach_beta: f64 = match reattach_attach.as_str() {
                "likelihood" => reattach_attach_beta,
                "uniform" => 0.0,
                "nn" => die("--reattach-attach nn is not ported (use likelihood or uniform)".into()),
                other => die(format!("--reattach-attach must be likelihood|uniform, got {other}")),
            };
            // A2 `--target-ess`: validate the metric + compute the effective check cadence (TS
            // `essCheckIntervalSamples = max(8, diagnosticInterval||50)`; `essMinSamples ?? 50`).
            if target_ess.is_some() && !matches!(ess_metric.as_str(), "alignment" | "topology" | "mixed" | "logL") {
                die(format!("--ess-metric must be alignment|topology|mixed|logL, got {ess_metric}"));
            }
            let eff_ess_check_interval = diagnostic_interval.max(8);
            let time_tree = time_tree || yule || birth_death || growth_coalescent_exp || growth_coalescent_logistic || fbd || bdsky || bdsir || phydyn || epiinf || bdmm || masco || seir_phydyn;
            let text = fs::read_to_string(&input).unwrap_or_else(|e| die(format!("read {input}: {e}")));
            // B1: tree-TOLERANT parse — a Stockholm with NO `#=GF NH` tree line is a TREE-LESS input (the
            // native `mcmc` BioNJ-warm-starts a tree from the aligned rows, port of TS historyFromTreelessInput).
            let (newick_opt, rows) = evolmoves::io::parse_stockholm_min_opt(&text).unwrap_or_else(|e| die(e));
            // loadModel (TS build-run.ts): a dense model FILE carries its own indel rates (λ/μ/r) + a #163
            // unit-rate-rescaled Q; `model_indel` is Some for a dense single-char FILE or a C-mixture FILE
            // (both carry insrate/delrate/insextprob — read via read_model_indel_fields), None for a built-in
            // NAME / codon file (codon-file-rates is a named deferral).
            // A3 modelless path (port of TS buildModellessParams): `--alphabet <spec>` with `-m` NOT an explicit
            // FILE routes to the auto-picked built-in matrix + modelless indel {0.01,0.011,0.5} (TS precedence:
            // a `-m` FILE wins; otherwise `--alphabet` wins over a `-m` built-in NAME).
            let (alphabet, q, pi, model_indel) =
                if alphabet_spec.is_some() && !std::path::Path::new(&model).is_file() {
                    let (a, q, pi, ind) = build_modelless_params(alphabet_spec.as_deref().unwrap()).unwrap_or_else(|e| die(e));
                    (a, q, pi, Some(ind))
                } else {
                    resolve_model_with_rates(&model).unwrap_or_else(|e| die(e))
                };
            // §A2 Electric Monk: a fixed, gaps-as-missing alignment — gaps are a fully-ambiguous (missing-data)
            // residue, every leaf present in every column, rectangular (TS build-run.ts fixedAlignmentHistory +
            // decodeResidue gapsAsMissing).  Else the ordinary gaps-as-absent / statistical-alignment parse.
            // B1 tree-less input (port of TS historyFromTreelessInput → bionjHistoryFromAlignedMSA): with a
            // `#=GF NH` tree, parse it as before; WITHOUT one, BioNJ-warm-start a starting tree from the ALIGNED
            // rows, seeded with THIS run's model (q/π/λ/μ/r) exactly as TS seeds `warmModel`.  Unaligned input ⇒
            // the TS `{needs:'tree'}` error ("run `init` first"); dated/electric-monk tree-less are DEFERRED-BY-NAME.
            let mut parsed = match &newick_opt {
                Some(nwk) => {
                    if electric_monk {
                        parse_tree_and_msa_fixed_gaps_as_missing(nwk, &rows, &alphabet, '-').unwrap_or_else(|e| die(e))
                    } else {
                        parse_tree_and_msa(nwk, &rows, &alphabet, '-').unwrap_or_else(|e| die(e))
                    }
                }
                None => {
                    if electric_monk {
                        die("tree-less --electric-monk input is DEFERRED-BY-NAME in the native port (supply a `#=GF NH` tree)".to_string());
                    }
                    if time_tree {
                        die("tree-less input requires a `#=GF NH` tree for a dated (--time-tree) analysis".to_string());
                    }
                    build_treeless_bionj_parsed(&rows, &alphabet, &q, &pi, model_indel, seed)
                }
            };
            // Mode-1 only: collapse degree-2 nodes (the rooted-binary root) exactly as TS build-run.ts
            // assembleInitialHistory does (suppressDegree2Nodes, BEFORE the multifurcation reject) — so the
            // initial history (hence the whole chain) matches `tsx evolmoves.ts mcmc` byte-for-byte. Mode-2
            // (--time-tree) KEEPS its dated degree-2 root. Node ids preserved ⇒ parsed.node_names stays valid.
            if !time_tree {
                parsed.history = evolmoves::engine::suppress_degree2_nodes(&parsed.history);
            }
            // B6 (Ian 2026-10-17): reject a MULTIFURCATING starting tree (any node degree>3) cleanly at
            // run-ingest — matching TS `build-run.ts assembleInitialHistory` — instead of panicking later
            // in the reattachMtm K-trial.  High-degree hubs are LEGITIMATE in internal/parity contexts
            // (carried-CLV T′ root, BMTR contracted trees, peel fixtures) that call `parse_tree_and_msa`
            // directly, so the reject lives HERE in the handler, not in the shared parser.
            {
                let tree_set: evolmoves::tree::Tree = parsed.history.edges.iter()
                    .map(|e| evolmoves::tree::make_branch_key(e[0], e[1]))
                    .collect();
                evolmoves::io::reject_multifurcating(&tree_set, &parsed.node_names).unwrap_or_else(|e| die(e));
            }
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
            // GTR (--gtr): seed exch/freq (fixed init, NO rng draw) from the -m model Q via
            // gtr_params_from_rate_matrix; the TS-default block-Gibbs config (freq_k=4, freq_s=80, a_pi=1,
            // exch_k=--gtr-block-size, a_rho=b_rho=1).  `--no-gtr-normalize` disables the unit-rate Q normalize.
            let gtr_wire = if gtr {
                let (exch, freq) = gtr_params_from_rate_matrix(&q, &pi);
                Some(GtrModelWire {
                    exch, freq, normalize: !no_gtr_normalize,
                    w_freq: weight_gtr_freq, freq_k: 4, freq_s: 80.0, a_pi: 1.0,
                    w_exch: weight_gtr_exch, exch_k: gtr_block_size, a_rho: 1.0, b_rho: 1.0,
                })
            } else {
                None
            };
            // GY94 (--sample-gy-omega): a codon model (`-m <codon.json>`) with ω/κ fixed init (0.4/2, NO rng
            // draw) + log-RW slides; codon_freqs = the model's eqm (pi, STANDARD_CODON_ORDER).  σ 0.3, priors
            // ω~Gamma(1,1) / κ~Gamma(2,1) (goldman-yang.ts defaults).
            let is_codon = alphabet.first().map_or(false, |t| t.chars().count() == 3);
            let gy94_wire = if sample_gy_omega {
                if !is_codon {
                    die("--sample-gy-omega requires a codon model (-m <codon.json> with 61 sense codons)".into());
                }
                Some(Gy94ModelWire {
                    omega: 0.4, kappa: 2.0, codon_freqs: pi.clone(), normalize: true,
                    w_omega: weight_gy_omega, w_kappa: weight_gy_kappa, sample_kappa: sample_gy_kappa, sigma: 0.3,
                    omega_shape: 1.0, omega_rate: 1.0, kappa_shape: 2.0, kappa_rate: 1.0,
                })
            } else {
                None
            };
            // MutSel (--sample-mutsel): a codon model; per-AA (or per-codon) fitness fixed init all-0 (NO rng
            // draw) + HKY κ.  nuc_freqs = --mutsel-nuc-freqs OR nuc_freqs_from_codon_eqm(codon model eqm).
            // refIdx 0 (reference AA 'A' / codon 0) pinned; σ_fitness 0.5, σ_κ 0.3, N(0,sd) fitness prior,
            // κ~Gamma(2,1) (mutsel.ts defaults).
            let mutsel_wire = if sample_mutsel {
                if !is_codon {
                    die("--sample-mutsel requires a codon model (-m <codon.json> with 61 sense codons)".into());
                }
                let codon_mode = match mutsel_fitness.as_str() {
                    "aa" => false,
                    "codon" => true,
                    other => die(format!("--mutsel-fitness must be 'aa' or 'codon', got '{other}'")),
                };
                let dim = if codon_mode { 61 } else { 20 };
                let nuc_freqs: Vec<f64> = match &mutsel_nuc_freqs {
                    Some(s) => {
                        let v: Vec<f64> = s.split(',').filter_map(|x| x.trim().parse::<f64>().ok()).collect();
                        if v.len() != 4 || v.iter().any(|&f| !(f >= 0.0)) {
                            die(format!("--mutsel-nuc-freqs must be 4 non-negative comma-separated values (A,C,G,T), got '{s}'"));
                        }
                        v
                    }
                    None => nuc_freqs_from_codon_eqm(&pi), // pi = the 61 codon eqm (STANDARD_CODON_ORDER)
                };
                Some(MutSelModelWire {
                    fitness: vec![0.0; dim], free_indices: (1..dim).collect(), kappa: mutsel_kappa,
                    nuc_freqs, codon_mode, sample_kappa: sample_mutsel_kappa, normalize: true,
                    sigma_fitness: 0.5, sigma_kappa: 0.3,
                    w_fitness: weight_mutsel_fitness, w_kappa: if sample_mutsel_kappa { weight_mutsel_kappa } else { 0.0 },
                    fitness_prior_sd: mutsel_fitness_sd, kappa_shape: 2.0, kappa_rate: 1.0,
                })
            } else {
                None
            };
            let mss_on = sample_mutsel_sites >= 1;
            let branch_omega_on = branch_omega.is_some();
            let bso_on = branch_site_omega.is_some();
            let partition_on = partition.is_some();
            // N6 (Ian 2026-10-17): the native mcmc composition reject, descriptor-driven
            // (rust/src/cli/validate_composition.rs), matching the TS mcmc CLI's opts-level checks —
            // selectTreePrior (two-prior) + checkFactorExclusivity (subst/indel single-owner +
            // electric-monk×sample-indel) + findDeclaredOptsConflict (owner × --gamma/--invariable) —
            // with BYTE-IDENTICAL message CONTENT (the Error:/evolmoves: prefix differs by tier).
            // Replaces the earlier ad-hoc per-flag refusals (whose messages diverged from TS).  The
            // full manifest-builder validateComposition (alphabet-mismatch / requiresGroup clock-needs-
            // dated / requiresInput dates) is the launch/import path — DEFERRED-BY-NAME to that port.
            {
                use evolmoves::cli::validate_composition::ActiveComposition;
                let mut c = ActiveComposition::default();
                if gtr { c.sub_owners.push("--gtr"); }
                if sample_cmixture { c.sub_owners.push("--sample-cmixture"); }
                if sample_tkfdp { c.sub_owners.push("--sample-tkfdp"); }
                if sample_gy_omega { c.sub_owners.push("--sample-gy-omega"); }
                if sample_site_omega { c.sub_owners.push("--sample-site-omega"); }
                if sample_raser { c.sub_owners.push("--sample-raser"); }
                if sample_raser_persite { c.sub_owners.push("--sample-raser-persite"); }
                if branch_omega_on { c.sub_owners.push("--branch-omega"); }
                if bso_on { c.sub_owners.push("--branch-site-omega"); }
                if sample_mutsel { c.sub_owners.push("--sample-mutsel"); }
                if mss_on { c.sub_owners.push("--sample-mutsel-sites"); }
                if partition_on { c.sub_owners.push("--partition"); }
                if sample_cat { c.sub_owners.push("--sample-cat"); }
                if mixdom { c.sub_owners.push("--mixdom"); }
                if sample_mixdom { c.sub_owners.push("--sample-mixdom"); }
                if mixdom { c.indel_owners.push("--mixdom"); }
                if sample_mixdom { c.indel_owners.push("--sample-mixdom"); }
                if electric_monk { c.indel_owners.push("--electric-monk"); }
                if mixfrag.is_some() { c.indel_owners.push("--mixfrag"); }
                if sample_mixfrag.is_some() { c.indel_owners.push("--sample-mixfrag"); }
                if yule { c.tree_priors.push("--yule"); }
                if birth_death { c.tree_priors.push("--birth-death"); }
                if growth_coalescent_exp { c.tree_priors.push("--growth-coalescent-exp"); }
                if growth_coalescent_logistic { c.tree_priors.push("--growth-coalescent-logistic"); }
                if fbd { c.tree_priors.push("--fbd"); }
                if bdsky { c.tree_priors.push("--bdsky"); }
                if bdsir { c.tree_priors.push("--bdsir"); }
                if phydyn { c.tree_priors.push("--phydyn"); }
                if epiinf { c.tree_priors.push("--epiinf"); }
                if bdmm { c.tree_priors.push("--bdmm"); }
                if masco { c.tree_priors.push("--masco"); }
                if seir_phydyn { c.tree_priors.push("--seir-phydyn"); }
                c.gamma = has_gamma;
                c.invariable = invariable;
                c.electric_monk = electric_monk;
                c.sample_indel = sample_indel;
                c.check().unwrap_or_else(|e| die(e));
            }
            // CO-5c --rate4site: a per-site evolutionary-rate readout (trace-averaged, DB-neutral) over the
            // thinned sampled-History trace.  Native scope = a PLAIN single-class dense Q (base model, incl.
            // --gtr / --sample-gy-omega / --sample-mutsel — all single dense): the engine's base q_row_major
            // IS the Q TS `rate4SitePosterior` reads (TS uses the INITIAL base Q + its OWN fixed (K,α) grid,
            // NOT the per-sample sampled Q).  A rate MIXTURE (+Γ/+I) OR a per-column/compound/domain mixture
            // substitution owner makes TS read a blocky-params representative Q + a per-sample α off the
            // sampled extra (which the native trace does not carry) ⇒ REFUSE those combos (deferred-by-name).
            if rate4site && (has_gamma || invariable || sample_site_omega || mss_on || bso_on || branch_omega_on
                || sample_raser || sample_raser_persite || sample_cat || sample_cmixture || sample_tkfdp
                || mixdom || sample_mixdom || partition_on) {
                die("--rate4site with a rate mixture (+Γ/+I) or a per-column/compound/domain mixture substitution \
                     owner is deferred-by-name (the native per-site readout uses the base single-class Q; the \
                     mixture-representative-Q + per-sample-α paths need the sampled extra, which the native trace \
                     does not record). Use --rate4site on a plain model (optionally --gtr / --sample-gy-omega / \
                     --sample-mutsel).".into());
            }
            // CO-9 faithfulness: --bmtr-defer-pendant (the Rao-Blackwellised deferred-pendant BMTR variant)
            // and --weight-cat-topology (the CAT tkfdpTopology co-sampling move) are DEFERRED-BY-NAME in the
            // native engine (neither numeric is ported yet).  Refuse with a clear message rather than let a
            // user pass them silently (the flags are now DEFINED so a graceful die() fires, not a clap error).
            if bmtr_defer_pendant {
                die("--bmtr-defer-pendant: the deferred-pendant Rao-Blackwellised BMTR variant is not yet ported to the native engine (deferred-by-name; doc/plans/rust-port-bmtr-port-spec.md Part 4). Drop the flag for the standard sampled-pendant BMTR (--weight-batch-reattach).".into());
            }
            if weight_cat_topology > 0.0 {
                die("--weight-cat-topology: CAT topology co-sampling (the tkfdpTopology move — symmetric NNI + decoupled realign through the born-only column-changing repair) is not yet ported to the native engine (deferred-by-name). CAT moving-ALIGNMENT co-sampling (the default alignBranch/alignNode/alignSubtree) is supported.".into());
            }
            // A codon model needs a codon substitution factor — the native CLI has no fixed-codon-Q path yet.
            // (--partition / --sample-cat / --sample-cmixture are ANY-alphabet owners ⇒ satisfy codon-factor too.)
            if is_codon && gy94_wire.is_none() && mutsel_wire.is_none() && !sample_site_omega && !mss_on && !branch_omega_on && !bso_on && !partition_on && !sample_cat && !sample_cmixture {
                die("a codon model (-m <codon.json>) requires a codon substitution factor (--sample-gy-omega, \
                     --sample-mutsel, --sample-site-omega, --sample-mutsel-sites, --branch-omega, --branch-site-omega, --partition, --sample-cat or --sample-cmixture); the standalone fixed-codon-Q native path is not yet ported".into());
            }
            // §A2 Electric-Monk gaps-as-missing uses a SINGLE-CLASS wildcard obs-table (idx A → {0..A-1},
            // aug_dim=A).  A rate mixture (+Γ/+I) or any multi-class substitution owner needs the C·A
            // expansion (a named follow-up), so refuse the compose rather than silently mis-light the peel.
            // (Base model + --gtr are single-class ⇒ allowed — the common fixed-alignment case.)
            if electric_monk && (has_gamma || invariable || sample_gy_omega || sample_raser || sample_mutsel || sample_site_omega || mss_on || branch_omega_on || bso_on || partition_on || sample_cat || sample_cmixture || sample_tkfdp || mixdom || sample_mixdom) {
                die("--electric-monk gaps-as-missing composes with a SINGLE-CLASS substitution model only (base / --gtr) in the native binary; --gamma / --invariable / the per-column & profile-mixture owners need the C·A wildcard expansion (deferred-by-name).".into());
            }
            // RASER (--sample-raser): compound m·A covarion.  base_q/base_pi = the -m model Q/π; ν=1,
            // α=--raser-alpha (fixed init, no rng draw), σ 0.3, Gamma(1,1)/Gamma(2,1) priors (raser.ts defaults).
            let raser_wire = if sample_raser {
                Some(RaserModelWire {
                    base_q: q.clone(), base_pi: pi.clone(), m: raser_classes,
                    nu: 1.0, alpha: raser_alpha, sample_alpha: sample_raser_alpha, sigma: 0.3,
                    w_nu: weight_raser_nu, w_alpha: if sample_raser_alpha { weight_raser_alpha } else { 0.0 },
                    nu_shape: 1.0, nu_rate: 1.0, alpha_shape: 2.0, alpha_rate: 1.0,
                })
            } else {
                None
            };
            // S34 RASER per-site ν (--sample-raser-persite): per-column ν-class over a FIXED compound-generator
            // grid (m=--raser-classes rate classes, α=--raser-alpha; ν-grid = --raser-persite-nu-grid csv ELSE
            // defaultNuGrid(--raser-persite-grid): cell0=0 + geometric 0.5·2^i) + conjugate Dirichlet(δ) weights +
            // reassign/weight Gibbs.  z-map empty, weights uniform 1/G, leaf_names = parsed node→name (coord-key
            // name-primary canonicalization, matching TS buildClusterContext).  ANY alphabet; FIXED-alignment.
            let site_nu_wire = if sample_raser_persite {
                let nu_grid: Vec<f64> = match &raser_persite_nu_grid {
                    Some(s) => {
                        let v: Vec<f64> = s.split(',').filter_map(|x| x.trim().parse::<f64>().ok()).collect();
                        if v.is_empty() || v.iter().any(|&w| !(w >= 0.0) || !w.is_finite()) {
                            die(format!("--raser-persite-nu-grid must be comma-separated finite ν ≥ 0, got '{s}'"));
                        }
                        v
                    }
                    None => {
                        // TS defaultNuGrid(G): G<=1 ⇒ [0]; else [0, 0.5·2^0, 0.5·2^1, …, 0.5·2^(G-2)] (exact powers of 2).
                        let g = raser_persite_grid;
                        if g <= 1 { vec![0.0] } else {
                            let mut grid = vec![0.0];
                            for i in 0..(g - 1) { grid.push(0.5 * 2.0f64.powi(i as i32)); }
                            grid
                        }
                    }
                };
                let g = nu_grid.len();
                let leaf_names: Vec<(u32, String)> = parsed.node_names.iter().enumerate()
                    .filter(|(_, n)| !n.is_empty()).map(|(i, n)| (i as u32, n.clone())).collect();
                Some(SiteNuWire {
                    base_q: q.clone(), base_pi: pi.clone(), m: raser_classes, alpha: raser_alpha,
                    nu_grid, z_map: Vec::new(), weights: vec![1.0 / g as f64; g], delta: raser_persite_conc,
                    leaf_names, w_reassign: weight_raser_persite_reassign, w_weight: weight_raser_persite_weights,
                    subsample: 1.0,
                })
            } else {
                None
            };
            // codon-site-ω (--sample-site-omega): a per-column ω-class over a FIXED GY94 ω-grid.  grid =
            // --site-omega-grid csv OR default_omega_grid(--site-omega-classes); κ fixed 2 (codonSiteOmegaPrior
            // default, not a CLI flag); codon_freqs = the -m model eqm (pi); δ=--site-omega-conc, both Gibbs
            // weights default 1; z-map empty, weights uniform 1/G.  leaf_names = the parsed node→name map (the
            // coord-key name-primary canonicalization — matches TS buildClusterContext on the same history).
            let site_omega_wire = if sample_site_omega {
                if !is_codon {
                    die("--sample-site-omega requires a codon model (-m <codon.json> with 61 sense codons)".into());
                }
                let grid: Vec<f64> = match &site_omega_grid {
                    Some(s) => {
                        let v: Vec<f64> = s.split(',').filter_map(|x| x.trim().parse::<f64>().ok()).collect();
                        if v.is_empty() || v.iter().any(|&w| !(w >= 0.0) || !w.is_finite()) {
                            die(format!("--site-omega-grid must be comma-separated finite ω ≥ 0, got '{s}'"));
                        }
                        v
                    }
                    None => default_omega_grid(site_omega_classes),
                };
                let g = grid.len();
                let leaf_names: Vec<(u32, String)> = parsed.node_names.iter().enumerate()
                    .filter(|(_, n)| !n.is_empty()).map(|(i, n)| (i as u32, n.clone())).collect();
                Some(SiteOmegaWire {
                    grid_omegas: grid, kappa: 2.0, codon_freqs: pi.clone(), normalize: true,
                    z_map: Vec::new(), weights: vec![1.0 / g as f64; g], delta: site_omega_conc,
                    leaf_names, w_reassign: weight_site_omega_reassign, w_weight: weight_site_omega_weights,
                    subsample: 1.0,
                })
            } else {
                None
            };
            // MutSel-sites (--sample-mutsel-sites K): K sampled 20-aa fitness profiles (fixed init all-0, NO
            // rng draw) + per-column z-map (empty init) + conjugate Dirichlet weights + per-class fitness
            // slides.  free_indices = (1..20) (ref AA 'A' pinned); nuc_freqs = --mutsel-sites-nuc-freqs else
            // nuc_freqs_from_codon_eqm(model eqm); σ_fitness 0.5 (mutSelSitesPrior default), κ shared fixed.
            let mutsel_sites_wire = if mss_on {
                if !is_codon {
                    die("--sample-mutsel-sites requires a codon model (-m <codon.json> with 61 sense codons)".into());
                }
                let k = sample_mutsel_sites;
                let nuc_freqs: Vec<f64> = match &mutsel_sites_nuc_freqs {
                    Some(s) => {
                        let v: Vec<f64> = s.split(',').filter_map(|x| x.trim().parse::<f64>().ok()).collect();
                        if v.len() != 4 || v.iter().any(|&f| !(f >= 0.0)) {
                            die(format!("--mutsel-sites-nuc-freqs must be 4 non-negative comma-separated values (A,C,G,T), got '{s}'"));
                        }
                        v
                    }
                    None => nuc_freqs_from_codon_eqm(&pi),
                };
                let leaf_names: Vec<(u32, String)> = parsed.node_names.iter().enumerate()
                    .filter(|(_, n)| !n.is_empty()).map(|(i, n)| (i as u32, n.clone())).collect();
                Some(MutSelSitesWire {
                    profiles: vec![vec![0.0; 20]; k], free_indices: (1..20).collect(), kappa: mutsel_sites_kappa,
                    nuc_freqs, normalize: true, z_map: Vec::new(), weights: vec![1.0 / k as f64; k],
                    delta: mutsel_sites_conc, fitness_prior_sd: mutsel_sites_fitness_sd, leaf_names,
                    sigma_fitness: 0.5, w_reassign: weight_mutsel_sites_reassign, w_weight: weight_mutsel_sites_weights,
                    w_fitness: weight_mutsel_sites_fitness,
                })
            } else {
                None
            };
            // branch-ω (--branch-omega "A,B"): per-branch GY94 dispatch, C=2 classes [ω_bg=0.4, ω_fg=1.0]
            // (TS hardcodes initialOmegas, NOT configurable), per-class log-RW σ=0.3, ω~Gamma(1,1) prior.  The
            // foreground branch set is resolved NATIVELY (branch_omega_foreground_set — the TS
            // foregroundBranchSet port, resolved against canonical_root, stem/clade) from the taxon names →
            // node ids (invert parsed.node_names, skipping empty internal-node names).
            let branch_omega_wire = if let Some(ref taxa_str) = branch_omega {
                if !is_codon {
                    die("--branch-omega requires a codon model (-m <codon.json> with 61 sense codons)".into());
                }
                let fg_taxa: Vec<&str> = taxa_str.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()).collect();
                if fg_taxa.is_empty() {
                    die("--branch-omega needs at least one foreground taxon name".into());
                }
                let clade_mode = match branch_omega_mode.as_str() {
                    "stem" => false,
                    "clade" => true,
                    other => die(format!("--branch-omega-mode must be 'stem' or 'clade', got '{other}'")),
                };
                // taxon NAME → leaf Node id (parsed.node_names is id→name; skip empty internal names).
                let leaf_ids: Vec<u32> = fg_taxa.iter().map(|&t| {
                    match parsed.node_names.iter().position(|n| n == t) {
                        Some(i) => i as u32,
                        None => die(format!("--branch-omega: foreground taxon '{t}' not found in the tree")),
                    }
                }).collect();
                let fg_set = branch_omega_foreground_set(&parsed.history, &leaf_ids, clade_mode)
                    .unwrap_or_else(|e| die(e));
                Some(BranchOmegaWire {
                    grid_omegas: vec![0.4, 1.0], kappa: branch_omega_kappa, codon_freqs: pi.clone(), normalize: true,
                    fg_set, omega_shape: 1.0, omega_rate: 1.0, sigma: vec![0.3, 0.3], w_omega: weight_branch_omega,
                })
            } else {
                None
            };
            // branch-site-ω (--branch-site-omega "A,B"): the site×branch 4-class mixture.  Reuses the SAME
            // foreground resolver as branch-ω; per-column z-map (empty init) + Dir(δ=1) weights[4] + ω0/ω2
            // (init [0.4,2.0] — TS hardcodes) per-class log-RW σ=0.3, ω0/ω2~Gamma(1,1).  FIXED alignment
            // (moving deferred-by-name) + FIXED topology.  leaf_names for the coord-key canonicalization.
            let branch_site_omega_wire = if let Some(ref taxa_str) = branch_site_omega {
                if !is_codon {
                    die("--branch-site-omega requires a codon model (-m <codon.json> with 61 sense codons)".into());
                }
                let fg_taxa: Vec<&str> = taxa_str.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()).collect();
                if fg_taxa.is_empty() {
                    die("--branch-site-omega needs at least one foreground taxon name".into());
                }
                let clade_mode = match branch_site_omega_mode.as_str() {
                    "stem" => false,
                    "clade" => true,
                    other => die(format!("--branch-site-omega-mode must be 'stem' or 'clade', got '{other}'")),
                };
                let leaf_ids: Vec<u32> = fg_taxa.iter().map(|&t| {
                    match parsed.node_names.iter().position(|n| n == t) {
                        Some(i) => i as u32,
                        None => die(format!("--branch-site-omega: foreground taxon '{t}' not found in the tree")),
                    }
                }).collect();
                let fg_set = branch_omega_foreground_set(&parsed.history, &leaf_ids, clade_mode)
                    .unwrap_or_else(|e| die(e));
                let leaf_names: Vec<(u32, String)> = parsed.node_names.iter().enumerate()
                    .filter(|(_, n)| !n.is_empty()).map(|(i, n)| (i as u32, n.clone())).collect();
                Some(BranchSiteOmegaWire {
                    kappa: branch_site_omega_kappa, codon_freqs: pi.clone(), normalize: true, fg_set,
                    omega0: 0.4, omega2: 2.0, z_map: Vec::new(), weights: vec![0.25; 4], delta: 1.0,
                    omega0_shape: 1.0, omega0_rate: 1.0, omega2_shape: 1.0, omega2_rate: 1.0, leaf_names,
                    sigma0: 0.3, sigma2: 0.3, w_reassign: 1.0, w_weight: 1.0,
                    w_omega0: weight_branch_site_omega, w_omega2: weight_branch_site_omega, subsample: 1.0, moving: branch_site_omega_moving,
                })
            } else {
                None
            };
            // partitioned-model (--partition "codon"|ranges): GIVEN per-column category → per-category
            // relative rate (linked, shared base Q scaled) or own GTR (unlinked).  labels resolved NATIVELY
            // (partition_labels, in build_msa column order); p_k = col-proportion; q init = p (rate 1).  κ's:
            // rate 500 / freq 300 / exch 300 (partitionRatePrior defaults, no CLI flag).  unlinked seeds the
            // per-category freq/exch from the -m model Q via gtr_params_from_rate_matrix.
            let partition_wire = if let Some(ref spec) = partition {
                let (labels, k) = partition_labels(&parsed.history, spec).unwrap_or_else(|e| die(e));
                let n = labels.len() as f64;
                let mut counts = vec![0.0f64; k];
                for &l in &labels { counts[l] += 1.0; }
                let p: Vec<f64> = counts.iter().map(|&c| c / n).collect();
                let unlinked = match partition_model.as_str() {
                    "linked-rate" => false,
                    "unlinked-gtr" => true,
                    other => die(format!("--partition-model must be 'linked-rate' or 'unlinked-gtr', got '{other}'")),
                };
                let (freqs, exch) = if unlinked {
                    let (e, f) = gtr_params_from_rate_matrix(&q, &pi);
                    (vec![f.clone(); k], vec![e.clone(); k])
                } else {
                    (Vec::new(), Vec::new())
                };
                Some(PartitionWire {
                    labels, p: p.clone(), q: p, unlinked, base_q: q.clone(), base_pi: pi.clone(),
                    freqs, exch, delta: partition_conc, a_freq: partition_freq_conc, a_exch: partition_exch_conc,
                    normalize: true, rate_kappa: 500.0, freq_kappa: 300.0, exch_kappa: 300.0,
                    w_rate: weight_partition_rate,
                    w_freq: if unlinked { weight_partition_freq } else { 0.0 },
                    w_exch: if unlinked { weight_partition_exch } else { 0.0 },
                })
            } else {
                None
            };
            // CAT (--sample-cat): PhyloBayes DP site-profile mixture.  Starts from ONE seeded class
            // (profiles=[model eqm], z-map empty ⇒ NO rng draw); Neal Alg-8 reassign + α slice + profile RW
            // (+ ρ RW for --cat-gtr; rho = uniform exchangeabilities of length A(A−1)/2).  leaf_names for the
            // coord-key canonicalization.  κ's 500, slice width 1, Dirichlet/Gamma hyperpriors 1 (cat.ts defaults).
            let cat_wire = if sample_cat {
                let a = pi.len();
                let rho: Vec<f64> = if cat_gtr { vec![1.0; a * (a - 1) / 2] } else { Vec::new() };
                let leaf_names: Vec<(u32, String)> = parsed.node_names.iter().enumerate()
                    .filter(|(_, n)| !n.is_empty()).map(|(i, n)| (i as u32, n.clone())).collect();
                Some(CatWire {
                    z_map: Vec::new(), profiles: vec![pi.clone()], alpha_z: cat_alpha, rho, base_eqm: pi.clone(),
                    a_pi: 1.0, alpha_shape: 1.0, alpha_rate: 1.0, a_rho: 1.0, normalize: true, leaf_names,
                    aux_classes: cat_aux_classes, subsample: 1.0, profile_kappa: 500.0, rho_kappa: 500.0, slice_width: 1.0,
                    w_reassign: weight_cat_reassign, w_alpha: weight_cat_alpha, w_profile: weight_cat_profile,
                    w_rho: if cat_gtr { weight_cat_rho } else { 0.0 },
                })
            } else {
                None
            };
            // C-mixture (--sample-cmixture): seed weights/per-class π^(c)/shared ρ from the `-m <lg-cN.json>`
            // profile-mixture model (load_cmixture_model_file = the mixtureParamsFromRateMatrix port).  κ's
            // profile_k 4 / profile_s 80 / exch_k 8, Dirichlet/Gamma hyperpriors 1 (cMixtureBlockGibbsPrior
            // defaults).  w_exch default 0 (exch fixed).  normalize on unless --no-cmixture-normalize.
            let cmixture_wire = if sample_cmixture {
                let m = load_cmixture_model_file(&model).unwrap_or_else(|e| {
                    die(format!("--sample-cmixture requires a profile-mixture model (-m lg-c10.json etc.): {e}"))
                });
                Some(CMixtureWire {
                    weights: m.weights, frequencies: m.frequencies, exchangeabilities: m.exchangeabilities,
                    normalize: !no_cmixture_normalize, a: m.a, alpha_w: 1.0, a_pi: 1.0, a_rho: 1.0, b_rho: 1.0,
                    w_weight: weight_cmixture_weights, w_profile: weight_cmixture_profiles, w_exch: weight_cmixture_exch,
                    profile_k: 4, profile_s: 80.0, exch_k: 8,
                    class_q: Vec::new(), // --sample-cmixture RESAMPLES freq/exch ⇒ rebuild each Q (both tiers round-trip)
                })
            } else {
                None
            };
            // cap-2 TKF-DP (--sample-tkfdp, \secref{tkfdp}): reuse the C-mixture loader for the base profile
            // vocabulary, serialize it as the `cmixture_json` field with the cmixture MOVE weights ZEROED (no
            // cmixture move runs under TKF-DP; only the column-reassign / Potts-slide / α_z ops do).  Seed the
            // shared Potts H from the bundled trained K_c8 default when the C-mixture alphabet is the 20 amino
            // acids (kDp==20, matching TS run-analysis.ts), else the all-zero factorable-null point.  The initial
            // partition is EMPTY (all singletons, column-crp.ts sampleInitial).  Owns the substitution factor.
            // The realign / topology / anneal co-sampling hooks are NOT ported (cap-2 FIXED-alignment is the
            // scope; the cap>2 dynfield is a separate, deliberately-unported model) ⇒ refuse them by name.
            let _ = tkfdp_pair_cache_max; // RAM-only memo ceiling (correctness-neutral); not an engine field.
            let tkfdp_json: Option<String> = if sample_tkfdp {
                if tkfdp_realign {
                    die("--tkfdp-realign (S-1 pinned-pair realign co-sampling) is not ported to the native binary (deferred-by-name); --sample-tkfdp is cap-2 FIXED-alignment".into());
                }
                if weight_tkfdp_topology > 0.0 {
                    die("--weight-tkfdp-topology (TKF-DP topology co-sampling) is not ported to the native binary (deferred-by-name); --sample-tkfdp is FIXED-topology".into());
                }
                if tkfdp_anneal_rungs > 0 {
                    die("--tkfdp-anneal-rungs (DP-6b annealed column-changing repair) is not ported to the native binary (deferred-by-name)".into());
                }
                let m = load_cmixture_model_file(&model).unwrap_or_else(|e| {
                    die(format!("--sample-tkfdp requires a profile-mixture model (-m lg-c10.json etc.): {e}"))
                });
                let k_dp = m.a;
                // LOADED raw per-class Q (row-major), bit-matching TS's `blockyRateMatrixFromJSON` →
                // `denseRateMatrixFromJSON(subrate)` `getClassDense(c)`.  TS's tkfdp term scores with the LOADED
                // raw Q directly; the extract→`build_gtr_q` round-trip is ~1e-15 off for empirical mixtures
                // (lg-c10), which accumulates to a branch-length accept flip.  Pass the loaded Q so the engine
                // (via `CMixtureResident::class_q_raw`) scores exactly as TS does.
                let class_q_raw: Vec<Vec<f64>> = {
                    let model_text = fs::read_to_string(&model).unwrap_or_else(|e| die(format!("read -m {model}: {e}")));
                    let mv: serde_json::Value = serde_json::from_str(&model_text).unwrap_or_else(|e| die(format!("parse -m {model}: {e}")));
                    let alphabet_field = mv.get("alphabet").cloned().unwrap_or(serde_json::Value::Null);
                    let mixture = mv.get("mixture").and_then(|x| x.as_array()).cloned()
                        .unwrap_or_else(|| die(format!("-m {model}: --sample-tkfdp needs a profile-mixture model with a 'mixture' array")));
                    mixture.iter().map(|comp| {
                        let per_class = serde_json::json!({ "alphabet": alphabet_field, "subrate": comp.get("subrate").cloned(), "rootprob": comp.get("rootprob").cloned() });
                        let (_a, q, _pi, _l, _mu, _r) = evolmoves::io::load_model_dense_json(&per_class.to_string())
                            .unwrap_or_else(|e| die(format!("-m {model} per-class dense: {e}")));
                        q
                    }).collect()
                };
                let cmix_wire = CMixtureWire {
                    weights: m.weights, frequencies: m.frequencies, exchangeabilities: m.exchangeabilities,
                    normalize: true, a: m.a, alpha_w: 1.0, a_pi: 1.0, a_rho: 1.0, b_rho: 1.0,
                    w_weight: 0.0, w_profile: 0.0, w_exch: 0.0, profile_k: 4, profile_s: 80.0, exch_k: 8,
                    class_q: class_q_raw,
                };
                let cmixture_json = serde_json::to_string(&cmix_wire).expect("serialize cmixture wire for tkfdp");
                let potts_slot: Vec<f64> = if k_dp == 20 {
                    evolmoves::engine::potts_to_slot(&evolmoves::engine::POTTS_KC8_H, 20)
                } else {
                    vec![0.0; k_dp * (k_dp + 1) / 2]
                };
                let leaf_names: Vec<(i64, String)> = parsed.node_names.iter().enumerate()
                    .filter(|(_, n)| !n.is_empty()).map(|(i, n)| (i as i64, n.clone())).collect();
                // alphaZWeight = sampleAlphaZ ? weightTkfdpAlphaz : 0 (both the slice SELECTION weight AND the
                // alphaz_weight prior gate — build_tkfdp_resident copies them separately but the TS path = equal).
                let alphaz_w = if sample_tkfdp_alphaz { weight_tkfdp_alphaz } else { 0.0 };
                // cmixture_json rides as a JSON STRING field (serde escapes it); the engine's X5TkfDp parser does
                // parse_cmixture_json on it.  partition=[] (empty = all singletons).
                Some(serde_json::json!({
                    "cmixture_json": cmixture_json,
                    "partition": serde_json::Value::Array(Vec::new()),
                    "potts_slot": potts_slot,
                    "alpha_z": tkfdp_alphaz,
                    "sigma_h": tkfdp_sigma_h,
                    "subsample_fraction": tkfdp_reassign_subsample,
                    "alphaz_weight": alphaz_w,
                    "alphaz_shape": 1.0,
                    "alphaz_rate": 1.0,
                    "leaf_names": leaf_names,
                    "w_reassign": weight_tkfdp_reassign,
                    "w_potts": weight_tkfdp_potts,
                    "w_alphaz": alphaz_w,
                }).to_string())
            } else {
                None
            };
            // MixFrag fragment-mixture indel owner (--mixfrag fixed / --sample-mixfrag resampled).  No value ⇒
            // the bundled trained F=2 Pfam mixture (MIXFRAG_F2_PFAM); a JSON file {"exts","weights"} ⇒ that.
            // --sample-mixfrag additionally sets the sampling cfg (the two MH logit-slides; TS mixfragSamplingTarget
            // defaults: ext_weight/weight_weight 1, ext_sigma/weight_sigma 0.3, weight_conc 1).  Owns the INDEL
            // factor ⇒ mutually exclusive with --mixfrag itself AND with --electric-monk; composes with everything
            // else (keeps the realigning moves + composes with --sample-indel, whose r-slide is auto-zeroed).
            if mixfrag.is_some() && sample_mixfrag.is_some() {
                die("use either --mixfrag (fixed mixture) or --sample-mixfrag (resampled), not both".into());
            }
            if (mixfrag.is_some() || sample_mixfrag.is_some()) && electric_monk {
                die("--electric-monk and --mixfrag/--sample-mixfrag both own the indel factor — set at most one".into());
            }
            let mixfrag_wire = if let Some(spec) = mixfrag.as_ref().or(sample_mixfrag.as_ref()) {
                // Default F=2 Pfam (substmodels/mixfrag.ts MIXFRAG_F2_PFAM); a non-empty value ⇒ a JSON file path.
                let (exts, weights) = if spec.is_empty() {
                    (vec![0.4139631, 0.8603085], vec![0.7008607, 0.2991393])
                } else {
                    let raw = fs::read_to_string(spec).unwrap_or_else(|e| die(format!("read --mixfrag file {spec}: {e}")));
                    let v: serde_json::Value = serde_json::from_str(&raw).unwrap_or_else(|e| die(format!("parse --mixfrag file {spec}: {e}")));
                    let exts = v.get("exts").and_then(|x| x.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_f64()).collect::<Vec<f64>>())
                        .unwrap_or_else(|| die(format!("--mixfrag file {spec} must contain a numeric \"exts\" array")));
                    let weights = v.get("weights").and_then(|x| x.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_f64()).collect::<Vec<f64>>())
                        .unwrap_or_else(|| die(format!("--mixfrag file {spec} must contain a numeric \"weights\" array")));
                    (exts, weights)
                };
                let sample = if sample_mixfrag.is_some() {
                    Some(MixFragSampleCfg { ext_weight: 1.0, weight_weight: 1.0, ext_sigma: 0.3, weight_sigma: 0.3, weight_conc: 1.0 })
                } else {
                    None
                };
                Some(MixFragWire { exts, weights, sample })
            } else {
                None
            };
            // MixDom (--mixdom ordered / --sample-mixdom train): the bundled d3f1 model (3 contiguous-domain
            // classes), owns BOTH the substitution AND indel factors.  Mutually exclusive with each other, the
            // other sub owners (counted above), AND the indel owners.  Requires the 20-aa PAML residue order (the
            // d3f1 arrays' index order); FIXED-topology (keeps the realigning + branch-length moves).  ψ is
            // seeded by a sampleInitial whole-tree SamplePaths inside run_mcmc_native's EngineState::new.
            if mixdom && sample_mixdom {
                die("use either --mixdom (fixed params) or --sample-mixdom (resampled), not both".into());
            }
            if (mixdom || sample_mixdom) && (electric_monk || mixfrag_wire.is_some()) {
                die("--mixdom/--sample-mixdom own BOTH likelihood factors — incompatible with the indel owners (--electric-monk / --mixfrag / --sample-mixfrag)".into());
            }
            let mixdom_wire = if mixdom || sample_mixdom {
                let alph: String = alphabet.iter().map(|t| t.as_str()).collect::<String>().to_uppercase();
                if alph != MIXDOM_D3F1_ALPHABET {
                    die(format!("--mixdom requires the 20-amino-acid PAML residue order '{MIXDOM_D3F1_ALPHABET}' (the bundled d3f1 model's index order); the -m model alphabet is '{alph}' (use -m lg/wag/jtt/dayhoff)"));
                }
                let leaf_names: Vec<(i64, String)> = parsed.node_names.iter().enumerate()
                    .filter(|(_, n)| !n.is_empty()).map(|(i, n)| (i as i64, n.clone())).collect();
                Some(mixdom_d3f1_term_wire(leaf_names, sample_mixdom))
            } else {
                None
            };
            // §A5 trait-CTMC (--trait-ctmc <states> --trait-data <tsv>): a THIRD ADDITIVE likelihood factor
            // (NOT an owner ⇒ no n_sub_owners / no forcing; composes with any substitution/indel model).  Build
            // the TraitCfg-shaped JSON: `d` + the per-leaf (node_id, state_index) `leaf_trait` pairs (name→node
            // via parsed.node_names, state label→index via the --trait-ctmc position) + the 4 move weights +
            // (if --trait-bssvs) all-on indicators + poisson_mean=D-1.  exch/freq/rate/kappas/sigma OMITTED ⇒
            // parse_trait's defaults (flat init, κ=100, σ=0.3) — exactly the TS flat-init CLI path.  "" ⇒ no trait.
            let trait_json: String = if let Some(states_arg) = trait_ctmc.as_ref() {
                let states: Vec<&str> = states_arg.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
                let d = states.len();
                if d < 2 {
                    die("--trait-ctmc requires at least 2 comma-separated trait states (e.g. \"us,uk,china\")".into());
                }
                let tsv_path = trait_data.as_ref().unwrap_or_else(|| die("--trait-ctmc requires --trait-data <tsv> (a leaf-name<TAB>state map)".into()));
                let tsv = fs::read_to_string(tsv_path).unwrap_or_else(|e| die(format!("read --trait-data {tsv_path}: {e}")));
                let mut leaf_trait: Vec<(u32, usize)> = Vec::new();
                for (lineno, line) in tsv.lines().enumerate() {
                    let line = line.trim();
                    if line.is_empty() || line.starts_with('#') { continue; }
                    let cols: Vec<&str> = line.split('\t').collect();
                    if cols.len() != 2 {
                        die(format!("--trait-data {tsv_path} line {}: expected exactly 2 tab-separated columns (name<TAB>state)", lineno + 1));
                    }
                    let (name, label) = (cols[0].trim(), cols[1].trim());
                    let node = parsed.node_names.iter().position(|n| n == name)
                        .unwrap_or_else(|| die(format!("--trait-data {tsv_path}: taxon {name:?} is not a leaf of the input tree")));
                    let idx = states.iter().position(|s| *s == label)
                        .unwrap_or_else(|| die(format!("--trait-data {tsv_path}: state {label:?} (taxon {name:?}) is not in --trait-ctmc {states_arg:?}")));
                    leaf_trait.push((node as u32, idx));
                }
                let n_exch = d * (d - 1) / 2;
                let mut obj = serde_json::json!({
                    "d": d, "leaf_trait": leaf_trait, "poisson_mean": (d - 1) as f64,
                    "w_exch": weight_trait_exch, "w_freq": weight_trait_freq, "w_rate": weight_trait_rate, "w_bssvs": weight_trait_bssvs,
                });
                if trait_bssvs {
                    obj["indicators"] = serde_json::json!(vec![1u8; n_exch]);
                }
                obj.to_string()
            } else {
                if trait_data.is_some() {
                    die("--trait-data requires --trait-ctmc <states>".into());
                }
                String::new()
            };
            // Mode-2 (--time-tree): derive the warm-start Mode2Wire (node ages + per-edge clock rates + root
            // + fixed-Ne coalescent + strict|UCLN clock) from the input tree via the shared
            // derive_mode2_wire_from_data (steps A–G; contemporaneous v1 — --dates tip-dating is a later slice).
            // scale_bound 0.1 = the CLI --scale-bound default (= run_mcmc_native's hardcoded logScaleBound).
            let mode2_json: String = if time_tree {
                // Tree-prior overlay: --yule ⇒ Yule arm, --birth-death ⇒ crBD arm, else the default coalescent.
                // conditionOnSurvival=true / slide σ=0.3 / initial d=1 / initial ε=0.5 are the birthDeathTerm
                // DEFAULTS (not CLI-exposed) — matching the registry build, which passes only priors+weights.
                let tp_kind = if yule { "yule" } else if birth_death { "birth_death" }
                    else if growth_coalescent_exp { "growth_exp" } else if growth_coalescent_logistic { "growth_logistic" }
                    else if fbd { "fbd" } else if bdsky { "bdsky" } else if bdsir { "bdsir" }
                    else if phydyn { "phydyn" } else if epiinf { "epiinf" } else if bdmm { "bdmm" } else if masco { "masco" } else if seir_phydyn { "seir" } else { "coalescent" };
                // --bdsky-change-times "t1,t2,..." → Vec<f64> (empty ⇒ equidistant grid over --bdsky-intervals).
                let bdsky_ct: Vec<f64> = bdsky_change_times.as_ref()
                    .map(|s| s.split(',').map(|x| x.trim().parse::<f64>().unwrap_or_else(|_| die(format!("--bdsky-change-times: bad number {x:?}")))).collect())
                    .unwrap_or_default();
                // growth: initial Ne0/N0=1 / K=2 / g=0 / slide σ=0.3 are the growthCoalescent{Exp,Logistic}Term
                // DEFAULTS (not CLI-exposed; the registry build passes only the hyper-rates/growthRateSd + weights).
                // growth_rate_sd/slide_sigma are SHARED by the two growth arms — set from the active one's flags.
                let (growth_rate_sd, growth_rate_weight) = if growth_coalescent_logistic {
                    (growth_logistic_rate_sd, weight_growth_logistic_rate)
                } else {
                    (growth_exp_rate_sd, weight_growth_exp_rate)
                };
                // --bdmm structured prior: resolve the per-leaf TYPE vector from --bdmm-deme-data (the
                // `--trait-data` loader pattern) + the type ORDERING (explicit --bdmm-types, else sorted-unique
                // observed — TS `[...new Set(byLeaf.values())].sort()`, lexicographic; matches JS .sort() for
                // ASCII labels).  leaf name → node via parsed.node_names; label → index via the type ordering.
                // The vector rides IN tp_params ⇒ the overlay-merge delivers it to the wire's bdmm_leaf_types.
                let (bdmm_leaf_types, bdmm_k): (Vec<(evolmoves::tree::Node, i64)>, usize) = if bdmm {
                    let path = bdmm_deme_data.as_ref().unwrap_or_else(|| die("--bdmm requires --bdmm-deme-data <tsv> (a leaf-name<TAB>type map)".into()));
                    let tsv = fs::read_to_string(path).unwrap_or_else(|e| die(format!("read --bdmm-deme-data {path}: {e}")));
                    let mut pairs: Vec<(usize, String)> = Vec::new();
                    for (lineno, line) in tsv.lines().enumerate() {
                        let line = line.trim();
                        if line.is_empty() || line.starts_with('#') { continue; }
                        let cols: Vec<&str> = line.split('\t').collect();
                        if cols.len() != 2 {
                            die(format!("--bdmm-deme-data {path} line {}: expected exactly 2 tab-separated columns (name<TAB>type)", lineno + 1));
                        }
                        let (name, label) = (cols[0].trim(), cols[1].trim());
                        let node = parsed.node_names.iter().position(|n| n == name)
                            .unwrap_or_else(|| die(format!("--bdmm-deme-data {path}: taxon {name:?} is not a leaf of the input tree")));
                        pairs.push((node, label.to_string()));
                    }
                    let types: Vec<String> = match bdmm_types.as_ref() {
                        Some(s) => s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
                        None => { let mut u: Vec<String> = pairs.iter().map(|(_, l)| l.clone()).collect(); u.sort(); u.dedup(); u }
                    };
                    let leaf_types: Vec<(evolmoves::tree::Node, i64)> = pairs.iter().map(|(node, label)| {
                        let idx = types.iter().position(|t| t == label)
                            .unwrap_or_else(|| die(format!("--bdmm-deme-data {path}: type {label:?} is not in the type set {types:?}")));
                        (*node as evolmoves::tree::Node, idx as i64)
                    }).collect();
                    (leaf_types, types.len())
                } else {
                    (Vec::new(), 0)
                };
                // --masco structured prior: resolve the per-leaf DEME vector (same loader) + the deme ORDERING
                // (explicit --masco-demes, else sorted-unique observed).  MASCO's sampleInitial is DETERMINISTIC,
                // so we ALSO compute ne0 (L·K, tiled from --masco-ne or all 1) + mig0 (nOff, --masco-migration or
                // all 0.1) HERE and pass them pre-tiled (the overlay forwards them verbatim as the resident init).
                let masco_ct: Vec<f64> = masco_ne_change_times.as_ref()
                    .map(|s| s.split(',').map(|x| x.trim().parse::<f64>().unwrap_or_else(|_| die(format!("--masco-ne-change-times: bad number {x:?}")))).collect())
                    .unwrap_or_default();
                let (masco_leaf_demes, masco_k, masco_ne_vec, masco_mig_vec): (Vec<(evolmoves::tree::Node, i64)>, usize, Vec<f64>, Vec<f64>) = if masco {
                    let path = masco_deme_data.as_ref().unwrap_or_else(|| die("--masco requires --masco-deme-data <tsv> (a leaf-name<TAB>deme map)".into()));
                    let tsv = fs::read_to_string(path).unwrap_or_else(|e| die(format!("read --masco-deme-data {path}: {e}")));
                    let mut pairs: Vec<(usize, String)> = Vec::new();
                    for (lineno, line) in tsv.lines().enumerate() {
                        let line = line.trim();
                        if line.is_empty() || line.starts_with('#') { continue; }
                        let cols: Vec<&str> = line.split('\t').collect();
                        if cols.len() != 2 {
                            die(format!("--masco-deme-data {path} line {}: expected exactly 2 tab-separated columns (name<TAB>deme)", lineno + 1));
                        }
                        let (name, label) = (cols[0].trim(), cols[1].trim());
                        let node = parsed.node_names.iter().position(|n| n == name)
                            .unwrap_or_else(|| die(format!("--masco-deme-data {path}: taxon {name:?} is not a leaf of the input tree")));
                        pairs.push((node, label.to_string()));
                    }
                    let demes: Vec<String> = match masco_demes.as_ref() {
                        Some(s) => s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
                        None => { let mut u: Vec<String> = pairs.iter().map(|(_, l)| l.clone()).collect(); u.sort(); u.dedup(); u }
                    };
                    let k = demes.len();
                    let leaf_demes: Vec<(evolmoves::tree::Node, i64)> = pairs.iter().map(|(node, label)| {
                        let idx = demes.iter().position(|d| d == label)
                            .unwrap_or_else(|| die(format!("--masco-deme-data {path}: deme {label:?} is not in the deme set {demes:?}")));
                        (*node as evolmoves::tree::Node, idx as i64)
                    }).collect();
                    let l = if masco_ct.is_empty() { masco_ne_intervals.max(1) } else { masco_ct.len() + 1 };
                    let n_off = k * (k - 1);
                    // ne0 (L·K): --masco-ne as-is (L·K) or TILED (K across L); else all 1.  mig0 (nOff): --masco-migration or all 0.1.
                    let ne0: Vec<f64> = match masco_ne.as_ref() {
                        Some(s) => {
                            let v: Vec<f64> = s.split(',').map(|x| x.trim().parse::<f64>().unwrap_or_else(|_| die(format!("--masco-ne: bad number {x:?}")))).collect();
                            if v.len() == l * k { v }
                            else if v.len() == k { let mut o = Vec::with_capacity(l * k); for _ in 0..l { o.extend_from_slice(&v); } o }
                            else { die(format!("--masco-ne needs {k} (per-deme) or {} (per-interval-per-deme) values, got {}", l * k, v.len())) }
                        }
                        None => vec![1.0; l * k],
                    };
                    let mig0: Vec<f64> = match masco_migration.as_ref() {
                        Some(s) => {
                            let v: Vec<f64> = s.split(',').map(|x| x.trim().parse::<f64>().unwrap_or_else(|_| die(format!("--masco-migration: bad number {x:?}")))).collect();
                            if v.len() == n_off { v } else { die(format!("--masco-migration needs {n_off} values (K(K-1) off-diagonal), got {}", v.len())) }
                        }
                        None => vec![0.1; n_off],
                    };
                    (leaf_demes, k, ne0, mig0)
                } else {
                    (Vec::new(), 0, Vec::new(), Vec::new())
                };
                // --seir-phydyn structured prior: resolve the per-leaf DEME vector (same loader) + the deme
                // ORDERING + the per-deme population N (--seir-phydyn-population = exactly K values, or 1000 each).
                let (seir_leaf_demes, seir_k, seir_n_vec): (Vec<(evolmoves::tree::Node, i64)>, usize, Vec<f64>) = if seir_phydyn {
                    let path = seir_phydyn_deme_data.as_ref().unwrap_or_else(|| die("--seir-phydyn requires --seir-phydyn-deme-data <tsv> (a leaf-name<TAB>deme map)".into()));
                    let tsv = fs::read_to_string(path).unwrap_or_else(|e| die(format!("read --seir-phydyn-deme-data {path}: {e}")));
                    let mut pairs: Vec<(usize, String)> = Vec::new();
                    for (lineno, line) in tsv.lines().enumerate() {
                        let line = line.trim();
                        if line.is_empty() || line.starts_with('#') { continue; }
                        let cols: Vec<&str> = line.split('\t').collect();
                        if cols.len() != 2 {
                            die(format!("--seir-phydyn-deme-data {path} line {}: expected exactly 2 tab-separated columns (name<TAB>deme)", lineno + 1));
                        }
                        let (name, label) = (cols[0].trim(), cols[1].trim());
                        let node = parsed.node_names.iter().position(|n| n == name)
                            .unwrap_or_else(|| die(format!("--seir-phydyn-deme-data {path}: taxon {name:?} is not a leaf of the input tree")));
                        pairs.push((node, label.to_string()));
                    }
                    let demes: Vec<String> = match seir_phydyn_demes.as_ref() {
                        Some(s) => s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
                        None => { let mut u: Vec<String> = pairs.iter().map(|(_, l)| l.clone()).collect(); u.sort(); u.dedup(); u }
                    };
                    let k = demes.len();
                    let leaf_demes: Vec<(evolmoves::tree::Node, i64)> = pairs.iter().map(|(node, label)| {
                        let idx = demes.iter().position(|d| d == label)
                            .unwrap_or_else(|| die(format!("--seir-phydyn-deme-data {path}: deme {label:?} is not in the deme set {demes:?}")));
                        (*node as evolmoves::tree::Node, idx as i64)
                    }).collect();
                    let n_vec: Vec<f64> = match seir_phydyn_population.as_ref() {
                        Some(s) => {
                            let v: Vec<f64> = s.split(',').map(|x| x.trim().parse::<f64>().unwrap_or_else(|_| die(format!("--seir-phydyn-population: bad number {x:?}")))).collect();
                            if v.len() == k { v } else { die(format!("--seir-phydyn-population needs exactly K={k} values, got {}", v.len())) }
                        }
                        None => vec![1000.0; k],
                    };
                    (leaf_demes, k, n_vec)
                } else {
                    (Vec::new(), 0, Vec::new())
                };
                let tp_params = TreePriorCliParams {
                    yule_lambda_prior, yule_root_prior, yule_weight: weight_yule_lambda,
                    bd_diversification_prior, bd_rho: bd_sampling_fraction, bd_root_prior,
                    bd_condition_on_survival: true, bd_slide_sigma: 0.3,
                    bd_initial_diversification: 1.0, bd_initial_turnover: 0.5,
                    bd_diversification_weight: weight_bd_diversification, bd_turnover_weight: weight_bd_turnover,
                    growth_ne_hyper_rate: growth_exp_ne_prior, growth_rate_sd,
                    growth_slide_sigma: 0.3, growth_initial_ne0: 1.0, growth_initial_rate: 0.0,
                    growth_ne0_weight: weight_growth_exp_ne, growth_rate_weight,
                    growth_n0_hyper_rate: growth_logistic_n0_prior, growth_k_hyper_rate: growth_logistic_k_prior,
                    growth_initial_n0: 1.0, growth_initial_k: 2.0,
                    growth_n0_weight: weight_growth_logistic_n0, growth_k_weight: weight_growth_logistic_k,
                    // FBD: initial ψ=0.5 is the fbdTerm default; conditionOnSampling=true is baked in the overlay arm.
                    fbd_diversification_prior, fbd_serial_rate_prior, fbd_rho: fbd_sampling_fraction, fbd_root_prior,
                    fbd_removal_prob, fbd_initial_serial_rate: 0.5,
                    fbd_diversification_weight: weight_fbd_diversification, fbd_turnover_weight: weight_fbd_turnover,
                    fbd_serial_rate_weight: weight_fbd_serial_rate, fbd_sa_weight: weight_fbd_sa,
                    // BDSKY: re_log_mean=0 / initial Re=1 / δ=1 / s=0.5 / σ=0.3 / conditionOnSampling=true are
                    // bdskyTerm defaults (registry passes only reSd/deltaPrior/rootPrior/ρ/intervals/changeTimes + weights).
                    bdsky_intervals, bdsky_change_times: bdsky_ct, bdsky_rho, bdsky_re_log_mean: 0.0, bdsky_re_log_sd: bdsky_re_sd,
                    bdsky_delta_prior, bdsky_root_prior, bdsky_slide_sigma: 0.3,
                    bdsky_initial_re: 1.0, bdsky_initial_delta: 1.0, bdsky_initial_s: 0.5, bdsky_condition_on_sampling: true,
                    bdsky_re_weight: weight_bdsky_re, bdsky_delta_weight: weight_bdsky_delta, bdsky_s_weight: weight_bdsky_sampling_proportion,
                    // BDSIR: nLogMean=ln(N) (det-math, matching TS Util.log); nLogSd=1 / initial R_0=2/δ=1/s=0.5 /
                    // σ=0.3 / conditionOnSampling=true are bdsirTerm defaults.  --bdsir-sample-n gate is DEFERRED-BY-NAME
                    // (the sampleN N-draw path; the default sampleN=false is the shipped+gated config).
                    bdsir_intervals, bdsir_rho, bdsir_population, bdsir_sample_n,
                    bdsir_r0_log_mean: bdsir_r0_mean, bdsir_r0_log_sd: bdsir_r0_sd, bdsir_delta_prior,
                    bdsir_n_log_mean: bdsir_population.dln(), bdsir_n_log_sd: 1.0, bdsir_root_prior, bdsir_slide_sigma: 0.3,
                    bdsir_initial_r0: 2.0, bdsir_initial_delta: 1.0, bdsir_initial_s: 0.5,
                    bdsir_r0_weight: weight_bdsir_r0, bdsir_delta_weight: weight_bdsir_delta,
                    bdsir_s_weight: weight_bdsir_sampling_proportion, bdsir_n_weight: weight_bdsir_n,
                    // PhyDyn: substeps omitted ⇒ -1 ⇒ adaptive phydyn_substeps_for; nLogMean=ln(N) via DetMath;
                    // nLogSd=1 (term default; no CLI flag).  R_0/γ/origin initial placeholders are drawn by
                    // sample_initial_phydyn (origin via the valid-by-construction growth-floor + bump).
                    phydyn_population, phydyn_sample_n, phydyn_substeps: phydyn_substeps.unwrap_or(-1),
                    phydyn_r0_log_mean: phydyn_r0_mean, phydyn_r0_log_sd: phydyn_r0_sd,
                    phydyn_gamma_prior, phydyn_origin_prior,
                    phydyn_n_log_mean: phydyn_population.dln(), phydyn_n_log_sd: 1.0, phydyn_slide_sigma: 0.3,
                    phydyn_r0_weight: weight_phydyn_r0, phydyn_gamma_weight: weight_phydyn_gamma,
                    phydyn_origin_weight: weight_phydyn_origin, phydyn_n_weight: weight_phydyn_n,
                    // EpiInf: substeps omitted via -1? CLI default 100 (the i64 flag's default is 100, not an
                    // Option).  slide σ=0.3 (term default; no CLI flag).  R_e/δ/s initial placeholders are drawn
                    // by sample_initial_epiinf; origin = root age (NOT sampled, no origin draw).
                    epiinf_rho, epiinf_substeps,
                    epiinf_re_log_mean: epiinf_re_mean, epiinf_re_log_sd: epiinf_re_sd,
                    epiinf_delta_prior, epiinf_root_prior, epiinf_slide_sigma: 0.3,
                    epiinf_initial_re: 0.0, epiinf_initial_delta: 0.0, epiinf_initial_s: 0.0,
                    epiinf_re_weight: weight_epiinf_re, epiinf_delta_weight: weight_epiinf_delta,
                    epiinf_s_weight: weight_epiinf_sampling_proportion,
                    // BDMM: reLogMean NOT CLI-exposed (bdmmTerm default 0); slide σ=0.3, migSigma=0.4,
                    // originFreqConc=200 are the bdmmTerm defaults (the registry passes only priors/weights).
                    // bdmm_rho = a K-vector all = --bdmm-rho (TS samplingFraction = types.map(()=>ρ)).
                    bdmm_k,
                    bdmm_intervals: if bdmm { bdmm_intervals.max(1) } else { 0 },
                    bdmm_change_times: bdmm_change_times.as_ref().map(|s| s.split(',').map(|x| x.trim().parse::<f64>().unwrap_or_else(|_| die(format!("--bdmm-change-times: bad number {x:?}")))).collect()).unwrap_or_default(),
                    bdmm_rho: vec![bdmm_rho; bdmm_k],
                    bdmm_re_log_mean: 0.0, bdmm_re_log_sd: bdmm_re_sd,
                    bdmm_delta_prior, bdmm_mig_prior, bdmm_root_prior, bdmm_origin_freq_alpha,
                    bdmm_skyline_delta, bdmm_skyline_s, bdmm_skyline_mig, bdmm_sample_origin_freq: bdmm_origin_freq,
                    bdmm_slide_sigma: 0.3, bdmm_mig_sigma: 0.4, bdmm_origin_freq_conc: 200.0,
                    bdmm_leaf_types,
                    bdmm_re_weight: weight_bdmm_re, bdmm_delta_weight: weight_bdmm_delta,
                    bdmm_s_weight: weight_bdmm_sampling_proportion, bdmm_mig_weight: weight_bdmm_migration,
                    bdmm_origin_freq_weight: weight_bdmm_origin_freq,
                    // MASCO: nsub=16, ne/mig σ=0.4 are the mascotTerm defaults (the registry passes only
                    // priors+weights).  ne0/mig0 pre-tiled above; change_times forwarded (empty ⇒ equidistant/L).
                    masco_k,
                    masco_ne: masco_ne_vec, masco_migration: masco_mig_vec,
                    masco_intervals: if masco { masco_ne_intervals.max(1) } else { 0 },
                    masco_change_times: masco_ct,
                    masco_leaf_demes,
                    masco_ne_hyper_rate: masco_ne_prior, masco_mig_prior_rate: masco_mig_prior,
                    masco_nsub: 16, masco_ne_sigma: 0.4, masco_mig_sigma: 0.4,
                    masco_ne_weight: weight_masco_ne, masco_mig_weight: weight_masco_migration,
                    // SEIR-PhyDyn: substeps omitted ⇒ -1 ⇒ adaptive seir_sir_substeps; R0/γ/origin/mig
                    // placeholders drawn by sample_initial_seir (the valid-origin construction).  seir_n = the
                    // per-deme fixed population; sample_seir_n opt-in (the sampled-N native gate is deferred-by-name).
                    seir_k, seir_n: seir_n_vec, seir_leaf_demes,
                    seir_r0_log_mean: seir_phydyn_r0_mean, seir_r0_log_sd: seir_phydyn_r0_sd,
                    seir_gamma_prior: seir_phydyn_gamma_prior, seir_origin_prior: seir_phydyn_origin_prior,
                    seir_mig_prior: seir_phydyn_mig_prior, seir_sample_n: seir_phydyn_sample_n,
                    seir_substeps: seir_phydyn_substeps.unwrap_or(-1),
                    seir_r0_weight: weight_seir_phydyn_r0, seir_gamma_weight: weight_seir_phydyn_gamma,
                    seir_origin_weight: weight_seir_phydyn_origin, seir_mig_weight: weight_seir_phydyn_mig,
                    seir_n_weight: weight_seir_phydyn_n,
                };
                let overlay = tree_prior_overlay(tp_kind, &tp_params);
                // --dates: per-leaf sampling dates → leaf_dates (Node, decimal-year).  Parse the TSV like TS
                // loadLeafAnnotationsTSV (skip empty/#-comment lines, strip \r, exactly 2 \t-cols, name→node via
                // parsed.node_names) + the SAME decimal-year coercion (parse_sampling_date — decimal OR YYYY[-MM[-DD]]).
                // derive_mode2_wire's step B sets dateOrigin=max(date) + age=origin−date; absent ⇒ contemporaneous.
                let leaf_dates: Vec<(evolmoves::tree::Node, f64)> = match dates.as_ref() {
                    None => Vec::new(),
                    Some(path) => {
                        let tsv = fs::read_to_string(path).unwrap_or_else(|e| die(format!("read --dates {path}: {e}")));
                        let mut out: Vec<(evolmoves::tree::Node, f64)> = Vec::new();
                        for (lineno, raw) in tsv.lines().enumerate() {
                            let line = raw.strip_suffix('\r').unwrap_or(raw);
                            if line.is_empty() || line.starts_with('#') { continue; }
                            let cols: Vec<&str> = line.split('\t').collect();
                            if cols.len() != 2 {
                                die(format!("--dates {path} line {}: expected exactly 2 tab-separated columns (name<TAB>date)", lineno + 1));
                            }
                            let name = cols[0];
                            let node = parsed.node_names.iter().position(|n| n == name)
                                .unwrap_or_else(|| die(format!("--dates {path}: taxon {name:?} is not a leaf of the input tree")));
                            let date = evolmoves::io::decimal_year::parse_sampling_date(cols[1])
                                .unwrap_or_else(|e| die(format!("--dates {path} line {}: {e}", lineno + 1)));
                            out.push((node as evolmoves::tree::Node, date));
                        }
                        out
                    }
                };
                let base = derive_mode2_wire_from_data(&parsed.history, &leaf_dates, strict_clock, clock_mean, clock_sd, coalescent_ne, 0.1, overlay)
                    .unwrap_or_else(|e| die(format!("--time-tree: {e}")));
                // S36 --constraint + --calibrate: inject monophyly_clades (the engine's Inc-17 candidate filter +
                // the −∞-or-0 indicator) + calibration_specs (node-age density) into the derived Mode2Wire JSON.
                // --calibrate BINDS the clade monophyletic too (TS nodeAgeCalibrationTerm's candidateFilter): the
                // filter reads ONLY monophyly_clades, so the calibrated taxa are ALSO added there — the extra 0
                // indicator is harmless (calibration_specs' own −∞-or-0 is the density guard; 0+density=density).
                // Key / within-clade / spec order is irrelevant (the engine PARSES mode2_json; monophyly is a SET
                // test, calibration is additive).  TS Number("")=0 for an empty param ⇒ empty/whitespace→0.0.
                if constraint.is_none() && calibrate.is_none() && date_uncertainty.is_none() {
                    base
                } else {
                    let resolve = |csv: &str| -> Vec<evolmoves::tree::Node> {
                        csv.split(',').map(|t| t.trim()).filter(|t| !t.is_empty())
                            .map(|t| parsed.node_names.iter().position(|n| n == t)
                                .unwrap_or_else(|| die(format!("--constraint/--calibrate: taxon {t:?} is not a leaf of the input tree"))) as evolmoves::tree::Node)
                            .collect()
                    };
                    let num = |s: &str| -> f64 { let t = s.trim(); if t.is_empty() { 0.0 } else { t.parse::<f64>().unwrap_or(f64::NAN) } };
                    let mut monophyly: Vec<Vec<evolmoves::tree::Node>> = Vec::new();
                    if let Some(spec) = &constraint {
                        for grp in spec.split('|').map(|s| s.trim()).filter(|s| !s.is_empty()) { monophyly.push(resolve(grp)); }
                    }
                    let mut cal_specs: Vec<serde_json::Value> = Vec::new();
                    if let Some(spec) = &calibrate {
                        if calibrate_correction {
                            die("--calibrate-correction is not yet supported by the native binary (the coalescent node-age marginal is function-valued) — deferred-by-name. Drop it for the naive calibration.".into());
                        }
                        for one in spec.split('|').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                            let f: Vec<&str> = one.split(':').map(|s| s.trim()).collect();
                            let taxa = resolve(f.first().copied().unwrap_or(""));
                            let fam = f.get(1).copied().unwrap_or("").to_lowercase();
                            let p: Vec<f64> = f.get(2).copied().unwrap_or("").split(',').map(num).collect();
                            let offset = match f.get(3) { Some(s) if !s.is_empty() => num(s), _ => 0.0 };
                            let needed = if fam == "exponential" || fam == "uniform" { 1 } else { 2 };
                            if p.len() < needed || p[..needed].iter().any(|x| !x.is_finite()) || !offset.is_finite() {
                                die(format!("--calibrate '{one}': family '{fam}' needs {needed} finite parameter(s) (and a finite offset)"));
                            }
                            let mut cw = serde_json::json!({ "taxa": taxa.clone(), "offset": offset, "kind": fam, "hd_correction": false, "is_root": false });
                            match fam.as_str() {
                                "lognormal" => { cw["log_mean"] = serde_json::json!(p[0]); cw["log_sd"] = serde_json::json!(p[1]); }
                                "exponential" => { cw["mean"] = serde_json::json!(p[0]); }
                                "gamma" => { cw["shape"] = serde_json::json!(p[0]); cw["rate"] = serde_json::json!(p[1]); }
                                "uniform" => { cw["width"] = serde_json::json!(p[0]); }
                                "normal" => { cw["mean"] = serde_json::json!(p[0]); cw["sd"] = serde_json::json!(p[1]); }
                                _ => die(format!("--calibrate '{one}': unknown family '{fam}' (lognormal|exponential|gamma|uniform|normal)")),
                            }
                            cal_specs.push(cw);
                            monophyly.push(taxa); // calibration binds the clade monophyletic (the candidate filter reads monophyly_clades)
                        }
                    }
                    // S36c --date-uncertainty: per-leaf sampled tip-date prior.  point_age = dateOrigin − date[leaf];
                    // uniform(1 param = half-width w>0 ⇒ [age−w,age+w]; ≥2 = increasing date bounds lo,hi ⇒
                    // [origin−hi, origin−lo]) | normal(sd>0 ⇒ mean=age).  params via the ported parse_date_or_number
                    // (decimal OR calendar).  dateOrigin = max(leaf dates) = present (TS run-analysis:1261).
                    let mut tip_specs: Vec<serde_json::Value> = Vec::new();
                    if let Some(spec) = &date_uncertainty {
                        if leaf_dates.is_empty() {
                            die("--date-uncertainty requires --dates (the point date each prior is centred on)".into());
                        }
                        let date_origin = leaf_dates.iter().map(|&(_, d)| d).fold(f64::NEG_INFINITY, f64::max);
                        for raw in spec.split('|').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                            let f: Vec<&str> = raw.split(':').map(|s| s.trim()).collect();
                            let name = f.first().copied().unwrap_or("");
                            let node = parsed.node_names.iter().position(|n| n == name)
                                .unwrap_or_else(|| die(format!("--date-uncertainty '{raw}': no leaf named {name:?}"))) as evolmoves::tree::Node;
                            let point_date = leaf_dates.iter().find(|&&(nd, _)| nd == node).map(|&(_, d)| d)
                                .unwrap_or_else(|| die(format!("--date-uncertainty '{raw}': leaf {name:?} has no --dates entry")));
                            let point_age = date_origin - point_date;
                            let fam = f.get(1).copied().unwrap_or("").to_lowercase();
                            let p: Vec<f64> = f.get(2).copied().unwrap_or("").split(',')
                                .map(|x| evolmoves::io::decimal_year::parse_date_or_number(x.trim())).collect();
                            let tw = match fam.as_str() {
                                "uniform" => {
                                    if p.len() == 1 && p[0].is_finite() && p[0] > 0.0 {
                                        serde_json::json!({ "node": node, "kind": "uniform", "lo": point_age - p[0], "hi": point_age + p[0] })
                                    } else if p.len() >= 2 && p[0].is_finite() && p[1].is_finite() && p[1] > p[0] {
                                        serde_json::json!({ "node": node, "kind": "uniform", "lo": date_origin - p[1], "hi": date_origin - p[0] })
                                    } else {
                                        die(format!("--date-uncertainty '{raw}': uniform needs a positive half-width, or two increasing date bounds lo,hi"));
                                    }
                                }
                                "normal" => {
                                    if !(!p.is_empty() && p[0].is_finite() && p[0] > 0.0) {
                                        die(format!("--date-uncertainty '{raw}': normal needs a positive sd"));
                                    }
                                    serde_json::json!({ "node": node, "kind": "normal", "mean": point_age, "sd": p[0] })
                                }
                                _ => die(format!("--date-uncertainty '{raw}': unknown family {fam:?} (uniform|normal)")),
                            };
                            tip_specs.push(tw);
                        }
                    }
                    let mut v: serde_json::Value = serde_json::from_str(&base).expect("derived mode2_json parses");
                    if !monophyly.is_empty() { v["monophyly_clades"] = serde_json::json!(monophyly); }
                    if !cal_specs.is_empty() { v["calibration_specs"] = serde_json::json!(cal_specs); }
                    if !tip_specs.is_empty() {
                        v["tip_date_specs"] = serde_json::json!(tip_specs);
                        v["tip_date_window_scale"] = serde_json::json!(tip_date_window);
                        v["w_tip_date_slide"] = serde_json::json!(weight_tip_date);
                    }
                    serde_json::to_string(&v).expect("re-serialize mode2_json")
                }
            } else {
                if strict_clock {
                    die("--strict-clock requires --time-tree".into());
                }
                if constraint.is_some() {
                    die("--constraint requires --time-tree".into());
                }
                String::new()
            };
            // branch-ω / branch-site-ω are FIXED-TOPOLOGY (the foreground branch set is a run constant keyed to
            // the start topology) — force the topology movers OFF (matches the TS plugins' disablesMoves).
            // branch-site-ω is ALSO FIXED-ALIGNMENT (the per-column z-map is keyed to the start columns; the
            // moving-alignment variant is deferred) ⇒ additionally zero the realign moves.  branch-ω KEEPS
            // alignment.  Warn if the user explicitly asked for a now-disabled mover.
            // branch-ω / branch-site-ω / partition are fixed-topology; CAT's topology co-sampling is opt-in
            // (default off) ⇒ also force reattach/pg off.  CAT KEEPS alignment (moving-align co-sampling).
            // Electric Monk indel-off: reject --sample-indel (indel model off ⇒ no λ/μ/r rates to sample).
            if electric_monk && sample_indel {
                die("--electric-monk turns the indel model OFF — there are no indel rates to sample (drop --sample-indel)".into());
            }
            // reattachMtm is a REALIGNING move ⇒ Electric Monk disables it too; pruneGraft (non-realigning SPR)
            // is zeroed only by the fixed-TOPOLOGY owners (branch-ω etc.), NOT by Electric Monk (it KEEPS SPR).
            let fixed_topology = branch_omega_on || bso_on || partition_on || sample_cat || sample_cmixture || mixdom || sample_mixdom || sample_raser_persite || sample_tkfdp || summed_out_msa;
            // Mode-2 (--time-tree) reparameterizes branch lengths as (node age × clock rate) ⇒ the Mode-1
            // branch-length + topology moves are INVALID (they write branchLength directly / don't re-key the
            // dated state); zero treeScale/branchSlide/pruneGraft/reattachMtm (the native Mode-1 move subset) —
            // the dated moves ride inside the Mode2Wire.  Alignment moves STAY (topology/length-preserving).
            // Cross-class effort weighting w_i = C_class·m_i (TS run-analysis `classWeightOf`).  The move→class
            // map (moveClassOf = descriptor.class ?? samples[0]): reattachMtm/pruneGraft/nni/nniAlign/SPRA/
            // slideNode/slideNodeAlign → TOPOLOGY; alignBranch/Node/Subtree → ALIGNMENT; treeScale/branchSlide/
            // sliceBranch → BRANCH-LENGTH.  C_topology defaults to 3 (DEFAULT_CLASS_WEIGHT_TOPOLOGY) ⇒ the DEFAULT
            // CLI run up-weights topology 3× — a chain-shaping scalar the native MUST apply to match the TS CLI.
            // The disabling (→0 under fixed_topology/alignment/time_tree) wins (0·C = 0).  Mode-2 dated moves ride
            // the mode2 wire with their own weights; class-scaling those is DEFERRED-BY-NAME (Mode-2 × non-unit C).
            let c_align = class_weight_alignment;
            let c_topo = class_weight_topology;
            let c_bl = class_weight_branch_length;
            // PARAM-class term-ops (indel λ/μ/r slides; the plugin scalar movers) — primary effectClass 'param'.
            // Applied to the indel slide weights below; the plugin-wire term-op weights × c_param is
            // DEFERRED-BY-NAME (a no-op at the default c_param=1, which every current gate uses).
            let c_param = class_weight_param;
            let eff_reattach_mtm = c_topo * if fixed_topology || electric_monk || time_tree { 0.0 } else { weight_spra_pendant_mtm };
            let eff_prune_graft = c_topo * if fixed_topology || time_tree { 0.0 } else { weight_spr };
            // S35 BMTR (batchReattachMTM, MT=116): a Mode-1 topology move — off in Mode-2 / fixed-topology /
            // Electric-Monk (like reattachMtm).  bmtr_reach 0 ⇒ ∞ (TS convention, whole reduced tree).
            let eff_batch_reattach = c_topo * if fixed_topology || electric_monk || time_tree { 0.0 } else { weight_batch_reattach };
            let bmtr_reach_eff = if bmtr_reach > 0.0 { bmtr_reach } else { f64::INFINITY };
            // S30 --forward-memory-budget: the native AlignNodes realign path is full-matrix only; a FINITE budget
            // switches TS to the linear-strip traceback (smide.ts) whose RNG order the engine does not reproduce
            // ⇒ refuse (deferred-by-name).  Infinity (default) ⇒ full matrix ⇒ byte-identical.
            if forward_memory_budget.is_finite() {
                die("--forward-memory-budget <finite>: the native engine's realign path is full-matrix only (the linear-strip traceback's RNG order is not reproduced) — deferred-by-name. Omit the flag (Infinity) for byte-identical behavior.".to_string());
            }
            let eff_tree_scale = c_bl * if time_tree { 0.0 } else { weight_scale };
            let eff_branch_slide = c_bl * if time_tree { 0.0 } else { weight_slide };
            if (fixed_topology || electric_monk) && (weight_spra_pendant_mtm > 0.0 || (fixed_topology && weight_spr > 0.0)) {
                eprintln!("note: the active owner disables topology move(s) (reattachMtm{})", if fixed_topology { " + pruneGraft" } else { "" });
            }
            // branch-site-ω / partition / C-mixture are fixed-ALIGNMENT; Electric Monk also disables realigning
            // (align) moves.  branch-ω + CAT keep alignment.
            // S34 RASER per-site: FIXED-alignment (column-keyed z) AND fixed-topology ⇒ zeroes all alignment +
            // topology + sliceBranch (= TS FIXED_ALIGNMENT_DISABLED_MOVES), keeps treeScale/branchSlide + its Gibbs.
            let fixed_alignment = bso_on || partition_on || sample_cmixture || electric_monk || sample_raser_persite || sample_tkfdp;
            // S38 (--branch-site-omega-moving): co-sample the alignment via alignBranch + alignNode (the born-only
            // column repair) — matches TS `bsKeepAlign = {alignBranch, alignNode}` (run-analysis.ts:394).  alignSubtree
            // stays OFF (the pre-existing gapped-codon AlignSubtree rewind crash; engine guard in engine/state.rs `EngineState` setup,
            // admits moving ⇒ alignBranch+alignNode only).  Topology stays fixed (fixed_topology includes bso_on).
            let bs_moving = bso_on && branch_site_omega_moving;
            let (eff_align_branch, eff_align_node, eff_align_subtree) = if bs_moving {
                (c_align * weight_branch, c_align * weight_node, 0.0)
            } else if fixed_alignment {
                if weight_branch > 0.0 || weight_node > 0.0 || weight_align > 0.0 {
                    eprintln!("note: --branch-site-omega / --partition / --electric-monk disables the realigning moves (alignBranch/alignNode/alignSubtree); branch-length scaling stays");
                }
                (0.0, 0.0, 0.0)
            } else {
                (c_align * weight_branch, c_align * weight_node, c_align * weight_align)
            };
            // §X5 move gating (matches ts/run-analysis move-class disabling): nni + slideNode are
            // NON-realigning topology (kept under electric-monk, like pruneGraft) ⇒ off under fixed_topology
            // || time_tree.  nniAlign / SPRA / slideNodeAlign REALIGN ⇒ also off under fixed_alignment (which
            // includes electric_monk).  sliceBranch is a branch-length move but its peeled fast-path is
            // disabled under the fixed-alignment factor-override owners + Mode-2 (F1.7 ELECTRIC_MONK_DISABLED_MOVES
            // ∪ sliceBranch).  No-owner runs ⇒ eff == raw weight.
            let eff_nni = c_topo * if fixed_topology || time_tree { 0.0 } else { weight_nni };
            let eff_slide_node = c_topo * if fixed_topology || time_tree { 0.0 } else { weight_slide_node };
            let eff_nnia = c_topo * if fixed_topology || time_tree || fixed_alignment { 0.0 } else { weight_nnia };
            let eff_spra = c_topo * if fixed_topology || time_tree || fixed_alignment { 0.0 } else { weight_spra };
            let eff_slide_node_align = c_topo * if fixed_topology || time_tree || fixed_alignment { 0.0 } else { weight_slide_node_align };
            let eff_slice_branch = c_bl * if time_tree || fixed_alignment { 0.0 } else { weight_slice_branch };
            // CO-7 faithfulness: RASER (global ν/α) × TOPOLOGY is DEFERRED-BY-NAME in the engine
            // (prune_graft_align_forward's internal base-A-proposal vs m·A-weight dual obs-table is unwired;
            // engine/topology/regraft.rs asserts).  TS supports raser×topology, so this is a native engine GAP — surface it as a
            // graceful die() (not the raw engine panic) when any topology mover is active.  RASER + align +
            // treeScale/branchSlide/ν/α slides IS supported (zero the topology movers to run raser).
            if sample_raser && (eff_reattach_mtm > 0.0 || eff_prune_graft > 0.0 || eff_nni > 0.0 || eff_nnia > 0.0
                || eff_spra > 0.0 || eff_slide_node > 0.0 || eff_slide_node_align > 0.0 || eff_batch_reattach > 0.0 || time_tree) {
                die("--sample-raser × topology moves (reattachMtm/pruneGraft/nni/nniAlign/SPRA/slideNode/batchReattach + Mode-2 dated-topology) is deferred-by-name in the native engine (the RASER compound-Q m·A weight is not yet wired through the topology-move realign path). Zero the topology movers (e.g. --weight-spra-pendant-mtm 0 --weight-spr 0 --weight-nni 0 --weight-nnia 0) to run RASER with align + branch-length + ν/α slides.".into());
            }
            // CO-5 S37 --adapt-weights: build the §X4c adapt_json (AdaptCfg).  Emit the RAW m_i + per-move
            // C_class separately (NOT the pre-multiplied effective weight — the L6 non-associativity landmine:
            // reweighting effective weights within a class ULP-desyncs selection).  Emit ONLY the ACTIVE
            // adapt-tracked builtins (eff>0) so parse_adapt's `raw_m>0` filter matches the TS mwInitial set;
            // the engine looks each code up in the raw/class maps (order-irrelevant — selection order comes
            // from parse_adapt's own hardcoded 9-code list).  adapt_move_class tracks exactly {0,1,5,6,7,8,9,10,11}.
            let adapt_json = if adapt_weights {
                match adapt_objective.as_str() {
                    "esjd" | "mixed" => {}
                    o => die(format!("--adapt-objective '{o}' is not recognized (expected 'esjd' or 'mixed')")),
                }
                // (code, RAW move weight m_i, C_class, EFFECTIVE weight) for the 9 adapt-tracked builtins,
                // in parse_adapt's `weights`-list order (tidy; behaviourally order-free).
                let tracked: [(u8, f64, f64, f64); 9] = [
                    (7, weight_align, c_align, eff_align_subtree),
                    (5, weight_branch, c_align, eff_align_branch),
                    (6, weight_node, c_align, eff_align_node),
                    (8, weight_spr, c_topo, eff_prune_graft),
                    (11, weight_nnia, c_topo, eff_nnia),
                    (10, weight_nni, c_topo, eff_nni),
                    (0, weight_scale, c_bl, eff_tree_scale),
                    (1, weight_slide, c_bl, eff_branch_slide),
                    (9, weight_spra_pendant_mtm, c_topo, eff_reattach_mtm),
                ];
                let mut raw_parts: Vec<String> = Vec::new();
                let mut cls_parts: Vec<String> = Vec::new();
                for (code, raw, c, eff) in tracked {
                    if eff > 0.0 {
                        raw_parts.push(format!("[{code},{raw}]"));
                        cls_parts.push(format!("[{code},{c}]"));
                    }
                }
                format!(
                    r#"{{"objective":"{}","interval":{},"gain0":{},"count0":0,"raw_weights":[{}],"class_weights":[{}]}}"#,
                    adapt_objective, adapt_weights_interval, adapt_weights_gain,
                    raw_parts.join(","), cls_parts.join(",")
                )
            } else {
                String::new()
            };
            let mut cfg = NativeRunConfig {
                // loadModel: a dense model file's own λ/μ/r (TS params.indel); else the built-in defaults.
                lambda: model_indel.map(|x| x.0).unwrap_or(LAMBDA), mu: model_indel.map(|x| x.1).unwrap_or(0.06), r: model_indel.map(|x| x.2).unwrap_or(0.4), seed, n: iterations,
                w_tree_scale: eff_tree_scale, w_branch_slide: eff_branch_slide, w_align_branch: eff_align_branch,
                w_align_node: eff_align_node, w_align_subtree: eff_align_subtree, w_prune_graft: eff_prune_graft,
                w_reattach_mtm: eff_reattach_mtm,
                reattach_attach_beta: eff_attach_beta,
                w_nni: eff_nni, w_nni_align: eff_nnia, subtree_expansion_prob: expansion_prob,
                w_prune_graft_align: eff_spra, w_slice_branch: eff_slice_branch,
                w_slide_node: eff_slide_node, w_slide_node_align: eff_slide_node_align,
                // S30 envelopes + S31 move-tuning + S35 BMTR (defaults = TS options-spec ⇒ byte-identical).
                band_width, local_envelope, minimal_realign_envelope,
                realign_only_when_necessary: !no_realign_only_when_necessary, // TS --no-realign-only-when-necessary negation
                scale_bound, max_internal_seq_len_ratio, max_seq_length, max_branch_length,
                pendant_tries, pendant_sigma, slide_reach, slide_decay, slice_width, slice_steps,
                w_batch_reattach: eff_batch_reattach, bmtr_candidates, bmtr_external: bmtr_external.clone(),
                bmtr_reach: bmtr_reach_eff, bmtr_realign: !bmtr_no_realign, bmtr_beta: reattach_attach_beta,
                indel_prior_h: indel_h, w_indel_kappa: c_param * weight_indel_kappa, w_indel_rate: c_param * weight_indel_rate,
                w_indel_r: c_param * weight_indel_r, bl_prior_rate,
                beta_power, // F4.4 betaPower (--beta-power, default 1.0 ⇒ untempered); the chain targets p(D|θ)^β·p(θ)
                temperature_sub: 1.0, temperature_indel: 1.0, // C2b: untempered single-chain template (the --replica driver clones this + overrides per rung)
                summed_out_model: summed_out_model_code, // CO-5 S40 --summed-out-msa (None ⇒ byte-identical)
                w_resample_ancestral: if summed_out_msa { 1.0 } else { 0.0 }, // the resampleAncestral MH op weight (TS term default 1)
                adapt_json, // CO-5 S37 --adapt-weights (empty ⇒ absent ⇒ byte-identical)
                has_gamma, gamma_k: gamma, w_gamma_alpha: weight_gamma_alpha, gamma_alpha_sigma: 0.3, gamma_alpha_prior_rate: 1.0,
                has_invariable: invariable, w_pinv: weight_pinv, p_inv_sigma: 0.5, beta_a: 1.0, beta_b: 1.0,
                gtr: gtr_wire,
                gy94: gy94_wire,
                raser: raser_wire,
                mutsel: mutsel_wire,
                site_omega: site_omega_wire,
                mutsel_sites: mutsel_sites_wire,
                branch_omega: branch_omega_wire,
                branch_site_omega: branch_site_omega_wire,
                partition: partition_wire,
                cat: cat_wire,
                cmixture: cmixture_wire,
                indel_off: electric_monk,
                mixfrag: mixfrag_wire,
                mixdom_term: mixdom_wire,
                site_nu: site_nu_wire, // S34 RASER per-site
                tkfdp_json, // S32 cap-2 TKF-DP coevolution
                trait_json,
                mode2_json,
                // §I1-WIRE — native --trace recording (default off ⇒ byte-identical `-o` Stockholm).
                // CO-5c: --rate4site also needs the thinned sampled-History trace (the per-site report
                // trace-averages engine_rate4site over it) ⇒ turn recording on.  DB-neutral (a readout).
                record_trace: trace.is_some() || rate4site || sample_histories.is_some(),
                thinning,
                burn_in,
                // A2 --target-ess single-chain ESS stop (None ⇒ full -n, byte-identical).
                target_ess,
                ess_metric: ess_metric.clone(),
                ess_check_interval: eff_ess_check_interval,
                ess_min_samples: 50, // TS runMCMC essMinSamples ?? 50 (run-analysis exposes no flag)
                // §A2 Electric-Monk gaps-as-missing ⇒ run_mcmc_native builds the IUPAC obs-table from `alphabet`.
                gaps_as_missing: electric_monk,
                alphabet: alphabet.clone(),
                // §I3 — set by the resume path below; None/0 ⇒ a fresh run (byte-identical).
                resume_rng_hex: None,
                resume_iter: 0,
                // §I3b — set by the `--sample-indel` / `--gamma`/`--invariable` / `--gtr` resume path below.
                resume_indel_sigma: None,
                resume_indel_window: None,
                resume_sub_mix: None,
                resume_gtr: None,
                resume_gy94: None,
                resume_cat: None,
                resume_raser: None,
                resume_mutsel: None,
                resume_site_omega: None,
                resume_branch_omega: None,
                resume_branch_site_omega: None,
                resume_mutsel_sites: None,
                resume_mixdom: None,
                resume_mode2: None,
            };
            // §I3 checkpoint/resume (base TKF92, native→native).  is_base: resume/checkpoint v1 supports ONLY a
            // base-TKF92 chain (free branch lengths, no resident sampled slots + no adapting ops) — the
            // `sampleInitial` draw phase is a no-op, so seeding the rng post-construction fully restores the
            // state.  Any sampled-param / Mode-2 / plugin / Electric-Monk run is refused (I3b, DEFERRED-BY-NAME).
            // §I3b — checkpoint/resume supports base TKF92 + `--sample-indel` (indel λ/μ/r + the 3 slides'
            // adaptation σ/window) + the folded rate mixture `--gamma`/`--invariable` (the drifted
            // [p_inv, gamma_alpha]; its slides are NON-adapting so there is no σ/window to carry, and though
            // +Γ/+I DRAW a sampleInitial α/p_inv the resume discards that [rng overwritten] and restores the
            // snapshot values + re-scores cur_ll).  Every OTHER sampled family (GTR/codon/CAT/MixDom/Mode-2/
            // trait/electric-monk) stays refused (I3b, DEFERRED-BY-NAME — each needs its own resident-slot +
            // per-op moveState codec).  The folded derived-q owners (GTR/GY94/RASER/MutSel), the growable DP
            // (CAT), the folded rate mixture (+Γ/+I), and the per-column owners (site-ω/branch-ω/branch-site-ω/
            // mutsel-sites via recompute_cur_ll_owner) are all resumable.  Still refused: partition / C-mixture /
            // MixDom / Mode-2 / trait / electric-monk.
            // Mode-2 (--time-tree) is resumable for the SIMPLE tree priors (coalescent / yule / birth-death /
            // growth / FBD / BDSKY / BDSIR / PhyDyn / EpiInf): `Mode2ResumeState` round-trips their drifted,
            // all-finite state (ages + clock rates + root + FBD-SA set + sampled scalars/vectors), and their
            // slides carry an isBurnIn guard ⇒ no σ-adaptation at burnIn=0 to carry.  Still refused: --partition
            // / C-mixture / MixFrag / trait / electric-monk, AND the STRUCTURED Mode-2 priors --bdmm / --masco /
            // --seir-phydyn (whose per-deme sampled params are NOT captured and whose slides DO adapt at iter 99
            // — deferred-by-name).  (Mode-2 × a substitution OWNER or trait mis-scores under the folded/owner
            // rescore and stays refused via those terms.)
            let is_resumable = cfg.partition.is_none()
                && cfg.cmixture.is_none() && cfg.mixfrag.is_none()
                && cfg.trait_json.is_empty() && !cfg.indel_off
                && !bdmm && !masco && !seir_phydyn;
            if (checkpoint.is_some() || resume.is_some()) && !is_resumable {
                die("--checkpoint/--resume: supports base TKF92 + --sample-indel + --gamma/--invariable + --gtr + --sample-gy-omega + --sample-cat + --sample-raser + --sample-mutsel + the per-column mixtures (--sample-site-omega / --branch-omega / --branch-site-omega / --sample-mutsel-sites) + --mixdom/--sample-mixdom + --time-tree (dated, SIMPLE tree priors) only (no --partition / C-mixture / MixFrag / trait / electric-monk / --bdmm / --masco / --seir-phydyn); those resumes are I3b, deferred-by-name".into());
            }
            // Run-identity fingerprint over the chain-defining opts (NOT iterations/output/checkpoint/resume/
            // snapshot-interval/trace) — a resume whose fingerprint differs from the checkpoint is refused.
            // (A Rust-internal canonical string; the TS-exact manifestDigest sha256 is I3b, deferred-by-name.)
            let al_fp = alphabet_spec.as_deref().unwrap_or("");
            let te_fp = target_ess.map(|t| format!("{t}")).unwrap_or_default();
            let run_fp = format!(
                "m={model};al={al_fp};te={te_fp};em={ess_metric};dci={eff_ess_check_interval};s={seed};l={LAMBDA};mu=0.06;r=0.4;blp={bl_prior_rate};bp={beta_power};ab={eff_attach_beta};cwa={class_weight_alignment};cwt={class_weight_topology};cwb={class_weight_branch_length};cwp={class_weight_param};ws={weight_scale};wsl={weight_slide};wb={weight_branch};wn={weight_node};wa={weight_align};wspr={weight_spr};wmtm={weight_spra_pendant_mtm};wnni={weight_nni};wnnia={weight_nnia};wspra={weight_spra};wsb={weight_slice_branch};wsn={weight_slide_node};wsna={weight_slide_node_align};ep={expansion_prob};si={sample_indel};wik={weight_indel_kappa};wir={weight_indel_rate};wirr={weight_indel_r};ih={indel_h};g={gamma};wga={weight_gamma_alpha};inv={invariable};wpi={weight_pinv};gtr={gtr};wge={weight_gtr_exch};wgf={weight_gtr_freq};gbs={gtr_block_size};gn={no_gtr_normalize};sgo={sample_gy_omega};sgk={sample_gy_kappa};wgo={weight_gy_omega};wgk={weight_gy_kappa};scat={sample_cat};ca={cat_alpha};cac={cat_aux_classes};cgtr={cat_gtr};wcr={weight_cat_reassign};wcp={weight_cat_profile};wca={weight_cat_alpha};wcrho={weight_cat_rho};sras={sample_raser};rcl={raser_classes};ral={raser_alpha};sraa={sample_raser_alpha};wrn={weight_raser_nu};wraa={weight_raser_alpha};smut={sample_mutsel};smk={sample_mutsel_kappa};mk={mutsel_kappa};mfsd={mutsel_fitness_sd};mnf={mutsel_nuc_freqs:?};mf={mutsel_fitness:?};wmf={weight_mutsel_fitness};wmk={weight_mutsel_kappa};sso={sample_site_omega};soc={site_omega_classes};sog={site_omega_grid:?};sod={site_omega_conc};wsor={weight_site_omega_reassign};wsow={weight_site_omega_weights};sms={sample_mutsel_sites};msk={mutsel_sites_kappa};msfsd={mutsel_sites_fitness_sd};msd={mutsel_sites_conc};msnf={mutsel_sites_nuc_freqs:?};wmsf={weight_mutsel_sites_fitness};wmsr={weight_mutsel_sites_reassign};wmsw={weight_mutsel_sites_weights};bo={branch_omega:?};bom={branch_omega_mode};bok={branch_omega_kappa};wbo={weight_branch_omega};bso={branch_site_omega:?};bsom={branch_site_omega_mode};bsok={branch_site_omega_kappa};wbso={weight_branch_site_omega};md={mixdom};smd={sample_mixdom};tt={time_tree};sclk={strict_clock};tpy={yule};tpbd={birth_death};tpge={growth_coalescent_exp};tpgl={growth_coalescent_logistic};tpfbd={fbd};tpbdsky={bdsky};tpbdsir={bdsir};tpphy={phydyn};tpepi={epiinf};tpbdmm={bdmm};tpmasco={masco};tpseir={seir_phydyn}"
            );
            // --resume: reload the snapshot, validate the fingerprint, and continue from its History + rng + iter.
            let parsed = if let Some(resume_path) = &resume {
                let txt = fs::read_to_string(resume_path).unwrap_or_else(|e| die(format!("--resume read {resume_path}: {e}")));
                let snap: Snapshot = serde_json::from_str(&txt).unwrap_or_else(|e| die(format!("--resume {resume_path}: corrupt snapshot ({e})")));
                if snap.fingerprint != run_fp {
                    die(format!("--resume {resume_path}: run-identity fingerprint mismatch (the checkpoint was written for a different model/seed/weights; refusing to resume)"));
                }
                // Validate the MT hex is parseable before the engine (which would otherwise panic).
                evolmoves::numerics::rng::MersenneTwister::from_hex(&snap.rng_hex).unwrap_or_else(|e| die(format!("--resume {resume_path}: {e}")));
                cfg.resume_rng_hex = Some(snap.rng_hex);
                cfg.resume_iter = snap.iter;
                // §I3b `--sample-indel` resume: the drifted λ/μ/r ride in cfg.lambda/mu/r (so EngineState::new
                // rebuilds cur_ll at them) + the slide σ/window counters restore the adaptation state.
                if let Some(isnap) = &snap.indel {
                    cfg.lambda = isnap.rates[0];
                    cfg.mu = isnap.rates[1];
                    cfg.r = isnap.rates[2];
                    cfg.resume_indel_sigma = Some(isnap.sigma);
                    cfg.resume_indel_window = Some(isnap.window);
                }
                // §I3b `--gamma`/`--invariable` resume: restore the drifted [p_inv, gamma_alpha] (run_mcmc_native
                // applies them AFTER sampleInitial + re-scores cur_ll).
                cfg.resume_sub_mix = snap.sub_mix;
                // §I3b `--gtr` resume: restore the drifted exch/freq + K/S adaptation (run_mcmc_native rebuilds
                // the resident q/pi + re-scores cur_ll).
                cfg.resume_gtr = snap.gtr.clone();
                // §I3b `--sample-gy-omega` resume: restore the drifted codon (ω, κ).
                cfg.resume_gy94 = snap.gy94;
                // §I3b `--sample-cat` resume: restore the drifted DP state (run_mcmc_native re-scores via SubFactor::Cat).
                cfg.resume_cat = snap.cat.clone();
                // §I3b `--sample-raser` / `--sample-mutsel` resume: restore the drifted (ν,α) / (fitness,κ).
                cfg.resume_raser = snap.raser;
                cfg.resume_mutsel = snap.mutsel.clone();
                // §I3b per-column OWNER resumes (run_mcmc_native re-scores via recompute_cur_ll_owner).
                cfg.resume_site_omega = snap.site_omega.clone();
                cfg.resume_branch_omega = snap.branch_omega.clone();
                cfg.resume_branch_site_omega = snap.branch_site_omega.clone();
                cfg.resume_mutsel_sites = snap.mutsel_sites.clone();
                // §I3b `--mixdom`/`--sample-mixdom` resume (run_mcmc_native re-scores via the ordered forward).
                cfg.resume_mixdom = snap.mixdom.clone();
                // §I3b `--time-tree` resume: restore the DRIFTED dated state (ages/rates/root/SA-set + simple-prior
                // params) into the EngineState::new-built Mode2State; run_mcmc_native then re-derives branch lengths
                // from the restored ages/rates + re-scores (the Inf config fields come from the fresh construction).
                cfg.resume_mode2 = snap.mode2.clone();
                ParsedTreeMsa { history: snap.history, node_names: snap.node_names }
            } else {
                parsed
            };
            // C2b: replica exchange (MC³) — intercept BEFORE the single-chain run.  Base-TKF92 v1 only;
            // the driver borrows `cfg` as the per-rung TEMPLATE (cloned per rung-block), so return early
            // before the single-chain path consumes `cfg`.
            if replica {
                if rungs == 0 { die("--rungs must be ≥ 1".into()); }
                if checkpoint.is_some() || resume.is_some() {
                    die("--replica does not support --checkpoint/--resume (C2b v1; deferred-by-name)".into());
                }
                if trace.is_some() || target_ess.is_some() {
                    die("--replica does not support --trace/--target-ess (C2b v1 outputs the cold-rung final history; deferred-by-name)".into());
                }
                // Base-TKF92-only gate: no sampled params / mixture / owner model / Mode-2 / trait / electric-monk
                // (those rungs need the resume-param carry across blocks — deferred-by-name).
                // CO-7: --replica now carries the FOLDED sampled-param rungs (--sample-indel, --gtr,
                // --sample-gy-omega, --sample-raser, --sample-mutsel) — their drifted state carries across
                // blocks + swaps via RungCarry (TS chainExtras[c]), and C2a tempering is already correct for the
                // Folded SubFactor.  STILL DEFERRED-BY-NAME (they DRAW sampleInitial rng ⇒ need the skip-on-resume
                // guard, OR are result-level-untempered owners / Mode-2 / trait): +Γ/+I, Mode-2, the per-column
                // OWNER models (site-ω/mutsel-sites/branch-ω/branch-site-ω/partition/cat/cmixture/mixdom),
                // electric-monk, MixFrag, trait.
                // CO-7: --replica carries the FOLDED sampled-param rungs — the substitution/indel param
                // families (--sample-indel / --gtr / --sample-gy-omega / --sample-raser / --sample-mutsel) AND
                // the folded rate mixture +Γ/+I (the α/p_inv sampleInitial draw is skipped on resume, so each
                // rung's mixture carries across blocks/swaps bit-identically).  STILL DEFERRED-BY-NAME:
                // --time-tree (Mode-2 — the tree-prior sampleInitial draws + the dated carry), the per-column
                // OWNER models (result-level T_sub owner tempering is deferred), electric-monk, MixFrag, trait.
                let replica_unsupported = time_tree
                    || cfg.site_omega.is_some() || cfg.mutsel_sites.is_some() || cfg.branch_omega.is_some()
                    || cfg.branch_site_omega.is_some() || cfg.partition.is_some() || cfg.cat.is_some()
                    || cfg.cmixture.is_some() || cfg.indel_off || cfg.mixfrag.is_some()
                    || cfg.mixdom_term.is_some() || !cfg.trait_json.is_empty();
                if replica_unsupported {
                    die("--replica (C2b) supports base TKF92 + the FOLDED sampled-param rungs (--sample-indel / --gtr / --sample-gy-omega / --sample-raser / --sample-mutsel) + the folded rate mixture (--gamma / --invariable) only; --time-tree (Mode-2), the per-column owner models (--sample-cat / --sample-cmixture / --sample-site-omega / --branch-omega / --branch-site-omega / --sample-mutsel-sites / --mixdom / --sample-mixdom / --partition), electric-monk, MixFrag and trait-ctmc replica rungs are deferred-by-name".into());
                }
                // ★ The TS `replicaConfig` (ts/cli/evolmoves.ts) does NOT pass `reattachAttach`/`reattachAttachBeta`,
                // so each rung's `runMCMC` falls to the kernel DEFAULT = UNIFORM attach (mcmc-runner.ts:4123 needs
                // an explicit `'likelihood'`).  The single-chain CLI cfg this `cfg` was built as DOES set the A1
                // default likelihood β=0.1 — so for the replica rungs reset it to uniform to match TS.
                cfg.reattach_attach_beta = 0.0;
                let cold = run_replica_native(
                    &parsed.history, &q, &pi, &cfg, rungs, hot_temp, swap_interval, indel_temper_fraction, iterations, seed,
                );
                let sto = history_to_stockholm(&cold, &alphabet, &parsed.node_names, '-', '*', &[]);
                fs::write(&output, sto).unwrap_or_else(|e| die(format!("write {output}: {e}")));
                return;
            }
            let resume_start_iter = cfg.resume_iter;
            let out = run_mcmc_native(&parsed.history, &q, &pi, cfg);
            // INC-O0b cross-engine trajectory-hash gate: fold the per-move trace + final MT state into a
            // deterministic FNV-1a digest (the SAME shared helper the wasm engine_run_mcmc_native_trajectory_hash
            // export uses), so the gate can prove native == wasm per-move.  Default-off ⇒ byte-neutral.
            if let Some(th_path) = &trajectory_hash {
                let hex = evolmoves::engine::trajectory_fnv1a(&out);
                fs::write(th_path, hex).unwrap_or_else(|e| die(format!("write {th_path}: {e}")));
            }
            let final_data = out.final_history.to_history_data();
            let sto = history_to_stockholm(&final_data, &alphabet, &parsed.node_names, '-', '*', &[]);
            fs::write(&output, sto).unwrap_or_else(|e| die(format!("write {output}: {e}")));
            // INC-O0d-3 --sample-histories: concatenate every thinned post-burn-in sampled History as
            // a multi-record Stockholm (one `//`-terminated block per draw).  record_trace was forced
            // on above; a flux harness lumps each block to (topology ⊕ alignment) and checks DB.
            if let Some(sh_path) = &sample_histories {
                let mut blob = String::new();
                for rec in &out.sampled_histories {
                    let data = rec.to_history_data();
                    blob.push_str(&history_to_stockholm(&data, &alphabet, &parsed.node_names, '-', '*', &[]));
                    if !blob.ends_with('\n') { blob.push('\n'); }
                }
                fs::write(sh_path, &blob).unwrap_or_else(|e| die(format!("write {sh_path}: {e}")));
            }
            // CO-5c --rate4site: write the trace-averaged per-site rate report (3 site-quantity TSVs), port
            // of the TS CLI's renderReport over result.sampledHistories[abCut..].  Default run ⇒ no
            // --auto-burn-in ⇒ abCut=0 ⇒ ALL thinned samples (record_trace was forced on above).  The
            // node→name map (index == node id, from parse) drives the coord-key canonicalization.
            if rate4site {
                // node→name pairs (index == node id, from parse) drive the coord-key canonicalization.
                let leaf_names: Vec<(u32, String)> = parsed.node_names.iter().enumerate()
                    .filter(|(_, n)| !n.is_empty())
                    .map(|(i, n)| (i as u32, n.clone()))
                    .collect();
                let (mean_tsv, lo_tsv, hi_tsv) = evolmoves::engine::engine_rate4site_report(
                    &out.sampled_histories, &q, &pi, rate4site_classes, rate4site_alpha,
                    &alphabet, electric_monk, &leaf_names,
                );
                for (infix, content) in [("rate4site", &mean_tsv), ("rate4site-lo", &lo_tsv), ("rate4site-hi", &hi_tsv)] {
                    let p = format!("{output}.{infix}.tsv");
                    fs::write(&p, content).unwrap_or_else(|e| die(format!("write {p}: {e}")));
                }
            }
            // --checkpoint: write a resumable snapshot (the evolved History + the exact MT stream position +
            // the absolute iteration = resume_start + iterations).  v1 writes at END only; periodic mid-run
            // snapshots (--snapshot-interval) need an engine callback ⇒ DEFERRED-BY-NAME (flag accepted, inert).
            // CO-6 faithfulness: TS honours --snapshot-interval (a mid-run snapshot every N iters); the native
            // writes ONLY an end-of-run snapshot.  Surface the divergence LOUDLY (not silently) when the user
            // asked for ≥1 mid-run snapshot — resume-from-the-end snapshot still works, so this is a note, not
            // a refusal.
            if checkpoint.is_some() && snapshot_interval > 0 && snapshot_interval < iterations {
                eprintln!("note: --snapshot-interval {snapshot_interval} requests periodic mid-run snapshots, which are deferred-by-name in the native binary — only a single end-of-run snapshot is written to the --checkpoint file (resume works from it).");
            }
            if let Some(cp_path) = &checkpoint {
                let total_iter = resume_start_iter + iterations;
                let rng_hex = evolmoves::numerics::rng::MersenneTwister::from_state(&out.final_rng_state.0, out.final_rng_state.1).save_state_hex();
                let snap = Snapshot {
                    iter: total_iter,
                    num_iterations: total_iter,
                    history: out.final_history.to_history_data(),
                    node_names: parsed.node_names.clone(),
                    rng_hex,
                    fingerprint: run_fp,
                    alphabet: alphabet.clone(),
                    model: model.clone(),
                    // §I3b — capture the indel adaptation state for a `--sample-indel` chain (None otherwise
                    // ⇒ a base-TKF92 snapshot is byte-identical to the pre-I3b format).
                    indel: if sample_indel {
                        Some(IndelSnapshot {
                            rates: out.final_indel_rates,
                            sigma: out.final_indel_sigma,
                            window: out.final_indel_window,
                        })
                    } else {
                        None
                    },
                    // §I3b — capture the folded rate-mixture [p_inv, gamma_alpha] for a +Γ/+I chain (None
                    // otherwise); `out.final_sub_mix` is [p_inv, gamma_alpha].
                    sub_mix: if has_gamma || invariable { Some(out.final_sub_mix) } else { None },
                    // §I3b — capture the full GTR run-state (exch/freq + K/S adaptation) for a --gtr chain.
                    gtr: out.final_gtr_resume.clone(),
                    // §I3b — capture the codon (ω, κ) for a --sample-gy-omega chain (None otherwise).
                    gy94: out.final_gy94,
                    // §I3b — capture the full CAT DP run-state (growable profiles + z_map + α [+ ρ]) for a --sample-cat chain.
                    cat: out.final_cat_resume.clone(),
                    // §I3b — capture the drifted RASER (ν,α) / MutSel (fitness,κ) (None otherwise).
                    raser: out.final_raser,
                    mutsel: out.final_mutsel.clone(),
                    // §I3b — capture the per-column OWNER drifted state (None otherwise).
                    site_omega: out.final_site_omega.clone(),
                    branch_omega: out.final_branch_omega.clone(),
                    branch_site_omega: out.final_branch_site_omega.clone(),
                    mutsel_sites: out.final_mutsel_sites.clone(),
                    // §I3b — capture the full MixDom run-state (per-domain params + ψ + K/S adaptation).
                    mixdom: out.final_mixdom_resume.clone(),
                    // §I3b — capture the dated DRIFTED state (ages + rates + root + FBD-SA set + simple-prior params).
                    mode2: out.final_mode2.clone(),
                };
                let js = serde_json::to_string(&snap).unwrap_or_else(|e| die(format!("--checkpoint serialize: {e}")));
                fs::write(cp_path, js).unwrap_or_else(|e| die(format!("--checkpoint write {cp_path}: {e}")));
            }
            // §I1-WIRE — emit the trace TSV (TS writeTraceHeader + per-thinned-post-burn-in writeTraceRow:
            // `iteration=iter+1, log_likelihood, tree_height, total_tree_length, alignment_length, 0, 0, 0`).
            // Floats formatted as JS `String(num)` (= Rust `{}` in the branch-length range the values inhabit),
            // matching the TS CLI's `[...].join('\t')`; tree_distance/alignment_distance/wall_clock_ms are 0.
            if let Some(trace_path) = trace {
                let mut t = String::new();
                t.push_str("iteration\tlog_likelihood\ttree_height\ttotal_tree_length\talignment_length\ttree_distance\talignment_distance\twall_clock_ms\n");
                for i in 0..out.thinned_iters.len() {
                    t.push_str(&format!(
                        "{}\t{}\t{}\t{}\t{}\t0\t0\t0\n",
                        out.thinned_iters[i] + 1,
                        out.log_likelihood_thinned[i],
                        out.thinned_tree_height[i],
                        out.thinned_total_tree_length[i],
                        out.thinned_alignment_length[i],
                    ));
                }
                fs::write(&trace_path, t).unwrap_or_else(|e| die(format!("write {trace_path}: {e}")));
            }
        }
        Cmd::ScoreMsa { test, reference, tsv, core_blocks, quiet } => {
            // Error messages match the TS handler EXACTLY (ts/cli/evolmoves.ts:2497-2557) — NO "evolmoves:"
            // prefix (that is the mcmc-path die()), plain `Error: …` + exit 1.
            for (label, p) in [("Test", &test), ("Reference", &reference)] {
                if !std::path::Path::new(p).exists() {
                    eprintln!("Error: {label} alignment not found: {p}");
                    exit(1);
                }
            }
            let test_text = fs::read_to_string(&test).unwrap_or_else(|_| { eprintln!("Error: Test alignment not found: {test}"); exit(1) });
            let ref_text = fs::read_to_string(&reference).unwrap_or_else(|_| { eprintln!("Error: Reference alignment not found: {reference}"); exit(1) });
            let test_rows = evolmoves::analysis::msa_score::parse_gapped_msa(&test_text);
            let ref_rows = evolmoves::analysis::msa_score::parse_gapped_msa(&ref_text);
            if test_rows.is_empty() {
                eprintln!("Error: no sequences parsed from test alignment: {test}");
                exit(1);
            }
            if ref_rows.is_empty() {
                eprintln!("Error: no sequences parsed from reference alignment: {reference}");
                exit(1);
            }
            let score = match evolmoves::analysis::msa_score::score_msa(&test_rows, &ref_rows, core_blocks) {
                Ok(s) => s,
                Err(msg) => { eprintln!("Error: {msg}"); exit(1); }
            };
            if score.common_taxa.is_empty() {
                eprintln!("Error: the test and reference alignments share no taxon names; nothing to score.");
                exit(1);
            }
            // fmt = TS `x.toFixed(4)` for finite, else 'n/a'.  Rust {:.4} == JS toFixed(4) for these ratio
            // values (ties at the 5th decimal are measure-zero for integer/integer).  The count fields
            // (refPairs/testPairs/sharedPairs) are integer-valued f64 ⇒ JS `String(n)` = the integer.
            let fmt = |x: f64| -> String { if x.is_finite() { format!("{x:.4}") } else { "n/a".to_string() } };
            let ic = |x: f64| -> i64 { x as i64 };
            if tsv {
                println!(
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    fmt(score.sps), fmt(score.precision), fmt(score.tcs),
                    ic(score.ref_pairs), ic(score.test_pairs), ic(score.shared_pairs),
                    score.ref_cols, score.matched_cols, score.common_taxa.len()
                );
            } else {
                if !quiet && (!score.test_only_taxa.is_empty() || !score.ref_only_taxa.is_empty()) {
                    let mut w = format!("Scoring {} common taxa", score.common_taxa.len());
                    if !score.test_only_taxa.is_empty() {
                        w.push_str(&format!("; {} test-only (ignored): {}", score.test_only_taxa.len(), score.test_only_taxa.join(", ")));
                    }
                    if !score.ref_only_taxa.is_empty() {
                        w.push_str(&format!("; {} reference-only (ignored): {}", score.ref_only_taxa.len(), score.ref_only_taxa.join(", ")));
                    }
                    eprintln!("{w}");
                }
                let mut o = String::new();
                if core_blocks {
                    o.push_str("scope:                      BAliBASE core blocks only (upper-case reference residues)\n");
                }
                o.push_str(&format!("SPS (sum-of-pairs recall):  {}   ({}/{} reference residue-pairs recovered)\n", fmt(score.sps), ic(score.shared_pairs), ic(score.ref_pairs)));
                o.push_str(&format!("precision (modeler):        {}   ({}/{} test residue-pairs correct)\n", fmt(score.precision), ic(score.shared_pairs), ic(score.test_pairs)));
                o.push_str(&format!("TCS (total-column score):   {}   ({}/{} reference columns recovered)\n", fmt(score.tcs), score.matched_cols, score.ref_cols));
                o.push_str(&format!("common taxa scored:         {}\n", score.common_taxa.len()));
                print!("{o}");
            }
        }
        Cmd::PosteriorPredictive { observed, posterior, model, output, num_samples, seed, max_leaf_length, quiet } => {
            use evolmoves::engine::{posterior_predictive, render_pp_html, render_pp_tsv, PpSample};
            use evolmoves::io::load_model_dense_json;
            use evolmoves::io::newick::{parse_newick, strip_newick_metadata};
            use evolmoves::tree::parse_branch;
            // File-existence check (TS: `Error: <label> file not found: <p>` + exit 1).
            for (p, label) in [(&observed, "observed"), (&posterior, "posterior"), (&model, "model")] {
                if !std::path::Path::new(p).exists() {
                    eprintln!("Error: {label} file not found: {p}");
                    exit(1);
                }
            }
            // Model (dense TKF92 + substitution JSON) → (alphabet, Q row-major, π, λ, μ, r).
            let model_text = fs::read_to_string(&model)
                .unwrap_or_else(|e| { eprintln!("Error: read model {model}: {e}"); exit(1) });
            let (alphabet, q, pi, lambda, mu, r) = load_model_dense_json(&model_text)
                .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            // Observed Stockholm → HistoryData (the summary-stat target).
            let obs_text = fs::read_to_string(&observed)
                .unwrap_or_else(|e| { eprintln!("Error: read observed {observed}: {e}"); exit(1) });
            let (obs_newick, obs_rows) = parse_stockholm_min(&obs_text)
                .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            let observed_hd = parse_tree_and_msa(&obs_newick, &obs_rows, &alphabet, '-')
                .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) })
                .history;
            // Posterior trace → per-record PpSample (tree Newick-parse order + branch lengths + max-id root).
            let trace_text = fs::read_to_string(&posterior)
                .unwrap_or_else(|e| { eprintln!("Error: read posterior {posterior}: {e}"); exit(1) });
            let records = split_stockholm_records(&trace_text);
            if records.is_empty() {
                eprintln!("Error: no Stockholm records in posterior trace");
                exit(1);
            }
            let mut samples: Vec<PpSample> = Vec::with_capacity(records.len());
            for rec in &records {
                let nh = extract_nh_newick(rec)
                    .unwrap_or_else(|| { eprintln!("Error: No #=GF NH line found"); exit(1) });
                let clean = strip_newick_metadata(&nh)
                    .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
                let parsed = parse_newick(&clean);
                let ordered_edges: Vec<[u32; 2]> = parsed
                    .ordered_edges
                    .iter()
                    .map(|&bk| { let (lo, hi) = parse_branch(bk); [lo, hi] })
                    .collect();
                let bl: Vec<(u32, u32, f64)> = parsed
                    .branch_lengths
                    .iter()
                    .map(|(&bk, &l)| { let (lo, hi) = parse_branch(bk); (lo, hi, l) })
                    .collect();
                let root = ordered_edges.iter().flat_map(|e| e.iter().copied()).max().unwrap_or(0);
                samples.push(PpSample { ordered_edges, bl, root });
            }
            if !quiet {
                let k = if num_samples > 0 { num_samples.min(samples.len()) } else { samples.len() };
                eprintln!("Running posterior-predictive on {k} samples (rng seed={seed})");
            }
            let res = posterior_predictive(
                &observed_hd, &samples, lambda, mu, r, &q, &pi, seed, num_samples, max_leaf_length,
            );
            let tsv = render_pp_tsv(&res);
            if let Some(prefix) = output {
                fs::write(format!("{prefix}.tsv"), &tsv)
                    .unwrap_or_else(|e| { eprintln!("Error: write {prefix}.tsv: {e}"); exit(1) });
                fs::write(format!("{prefix}.html"), render_pp_html(&res))
                    .unwrap_or_else(|e| { eprintln!("Error: write {prefix}.html: {e}"); exit(1) });
                if !quiet {
                    eprintln!("Wrote {prefix}.tsv and {prefix}.html");
                }
            } else {
                print!("{tsv}");
            }
        }
        Cmd::MarginalLikelihood {
            input, model, mcmc_k, mcmc_alpha, iters_per_rung, burnin_per_rung, thinning, seed,
            bootstrap, bootstrap_seed, bl_prior_rate, weight_scale, weight_branch, sample_indel, gamma, invariable, quiet,
        } => {
            use evolmoves::analysis::stepping_stone::{beta_ladder, stepping_stone_estimator, stepping_stone_bootstrap_se};
            if !(bl_prior_rate > 0.0) { die("marginal-likelihood: --bl-prior-rate must be > 0 (a proper β=0 chain)".into()); }
            if mcmc_k < 1 { die("marginal-likelihood: --mcmc-k must be >= 1".into()); }
            let text = fs::read_to_string(&input).unwrap_or_else(|e| die(format!("read {input}: {e}")));
            let (newick, rows) = parse_stockholm_min(&text).unwrap_or_else(|e| die(e));
            // loadModel: a dense model file supplies its own λ/μ/r; else the built-in defaults (0.05/0.06/0.4).
            let (alphabet, q, pi, model_indel) = resolve_model_with_rates(&model).unwrap_or_else(|e| die(e));
            let lam = model_indel.map(|x| x.0).unwrap_or(0.05);
            let muv = model_indel.map(|x| x.1).unwrap_or(0.06);
            let rv = model_indel.map(|x| x.2).unwrap_or(0.4);
            let mut parsed = parse_tree_and_msa(&newick, &rows, &alphabet, '-').unwrap_or_else(|e| die(e));
            // marginal-likelihood is always Mode-1 ⇒ suppress degree-2 nodes exactly as TS (before reject),
            // matching `assembleInitialHistory` so the stepping-stone chains start from the TS initial history.
            parsed.history = evolmoves::engine::suppress_degree2_nodes(&parsed.history);
            {
                let tree_set: evolmoves::tree::Tree = parsed.history.edges.iter()
                    .map(|e| evolmoves::tree::make_branch_key(e[0], e[1]))
                    .collect();
                evolmoves::io::reject_multifurcating(&tree_set, &parsed.node_names).unwrap_or_else(|e| die(e));
            }
            // F4.4 stepping-stone (TS `runSteppingStone`): K+1 β-tempered rungs via run_mcmc_native
            // (= engine_move_chain, bit-identical to runMCMC per rung), β = betaLadder(K, α)[k],
            // seed = seed + k·1000003, n = burnIn + iters.  Per-rung UNTEMPERED logL: β>0 ⇒ the recorded
            // β·LL thinned series ÷ β (1/β FIRST — the TS op order); β=0 ⇒ the untempered thinned series
            // (= TS's `makeTKFLogLikelihood` re-eval on the sampled history).  Then the estimator + bootstrap.
            let betas = beta_ladder(mcmc_k, mcmc_alpha);
            let boot_seed = bootstrap_seed.unwrap_or(seed.wrapping_add(0x12345));
            let indel_h = if sample_indel { 1.0 / lam } else { 0.0 };
            let (w_ik, w_ir, w_irr) = if sample_indel { (1.0, 1.0, 1.0) } else { (0.0, 0.0, 0.0) };
            let has_gamma = gamma >= 2;
            let mut per_rung: Vec<Vec<f64>> = Vec::with_capacity(betas.len());
            for (k, &beta) in betas.iter().enumerate() {
                let cfg = NativeRunConfig {
                    lambda: lam, mu: muv, r: rv,
                    seed: seed.wrapping_add((k as u32).wrapping_mul(1_000_003)),
                    n: burnin_per_rung + iters_per_rung,
                    w_tree_scale: weight_scale, w_branch_slide: weight_branch,
                    bl_prior_rate, beta_power: beta,
                    indel_prior_h: indel_h, w_indel_kappa: w_ik, w_indel_rate: w_ir, w_indel_r: w_irr,
                    has_gamma, gamma_k: gamma, w_gamma_alpha: if has_gamma { 1.0 } else { 0.0 },
                    gamma_alpha_sigma: 0.3, gamma_alpha_prior_rate: 1.0,
                    has_invariable: invariable, w_pinv: if invariable { 1.0 } else { 0.0 },
                    p_inv_sigma: 0.5, beta_a: 1.0, beta_b: 1.0,
                    record_trace: true, thinning, burn_in: burnin_per_rung,
                    alphabet: alphabet.clone(),
                    // S30/S31/S35 footgun fields — derive-Default gives type-zeros (scale_bound 0 ⇒ treeScale
                    // dead; caps 0 ⇒ reject everything; band_width 0 ⇒ NaN), so set to the serde defaults
                    // (= the pre-wiring run_mcmc_native hardcodes).  This chain runs treeScale/branchSlide.
                    band_width: f64::INFINITY, local_envelope: false, minimal_realign_envelope: false, realign_only_when_necessary: true,
                    scale_bound: 0.1, max_internal_seq_len_ratio: 2.0, max_seq_length: f64::INFINITY, max_branch_length: f64::INFINITY,
                    pendant_tries: 4, pendant_sigma: 0.0, slide_reach: f64::INFINITY, slide_decay: 1.0, slice_width: 1.0, slice_steps: 10,
                    w_batch_reattach: 0.0, bmtr_candidates: 32, bmtr_external: "carried".to_string(), bmtr_reach: f64::INFINITY,
                    bmtr_realign: true, bmtr_beta: 0.1,
                    ..Default::default()
                };
                let out = run_mcmc_native(&parsed.history, &q, &pi, cfg);
                let rung = if beta > 0.0 {
                    let inv = 1.0 / beta;
                    out.log_likelihood_thinned.iter().map(|&v| v * inv).collect::<Vec<f64>>()
                } else {
                    out.log_likelihood_untempered_thinned.clone()
                };
                if !quiet {
                    eprintln!("  rung {k}/{mcmc_k}: β={beta:.6} samples={}", rung.len());
                }
                per_rung.push(rung);
            }
            let (log_ml, log_increments) = stepping_stone_estimator(&per_rung, &betas);
            let log_se = if bootstrap >= 2 {
                stepping_stone_bootstrap_se(&per_rung, &betas, bootstrap, boot_seed)
            } else {
                f64::NAN
            };
            if !quiet {
                eprintln!("marginal-likelihood: log p(D) = {log_ml:.6} ± {log_se:.6}  (K={mcmc_k}, α={mcmc_alpha}, model={model})");
            }
            println!("{}", serde_json::to_string(&serde_json::json!({
                "logMarginalLikelihood": log_ml,
                "logSE": log_se,
                "logIncrements": log_increments,
                "betas": betas,
            })).unwrap_or_default());
        }
        Cmd::ConsensusTree { input, model, output, quiet } => {
            use evolmoves::analysis::consensus::{max_clade_credibility, render_tree_annotator_nexus, MccSample};
            use evolmoves::io::load_model_dense_json;
            use evolmoves::io::newick::{parse_newick, strip_newick_metadata};
            use evolmoves::tree::parse_branch;
            // Existence checks — input FIRST, then model (TS order + messages).
            if !std::path::Path::new(&input).exists() {
                eprintln!("Error: Input trace not found: {input}");
                exit(1);
            }
            if !std::path::Path::new(&model).exists() {
                eprintln!("Error: Model file not found: {model}");
                exit(1);
            }
            // TS loads the model (for its alphabet); MCC itself is tree-only, so we validate + discard.
            let model_text = fs::read_to_string(&model)
                .unwrap_or_else(|e| { eprintln!("Error: read model {model}: {e}"); exit(1) });
            let _ = load_model_dense_json(&model_text)
                .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            // Posterior trace → per-record MccSample (tree Newick-parse order + branch lengths + names).
            let trace_text = fs::read_to_string(&input)
                .unwrap_or_else(|e| { eprintln!("Error: read input {input}: {e}"); exit(1) });
            let records = split_stockholm_records(&trace_text);
            if records.is_empty() {
                eprintln!("Error: no Stockholm records found in input");
                exit(1);
            }
            if !quiet {
                eprintln!("Loaded {} posterior samples", records.len());
            }
            let mut samples: Vec<MccSample> = Vec::with_capacity(records.len());
            for rec in &records {
                let nh = extract_nh_newick(rec)
                    .unwrap_or_else(|| { eprintln!("Error: No #=GF NH line found"); exit(1) });
                let clean = strip_newick_metadata(&nh)
                    .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
                let parsed = parse_newick(&clean);
                let ordered_edges: Vec<[u32; 2]> = parsed
                    .ordered_edges
                    .iter()
                    .map(|&bk| { let (lo, hi) = parse_branch(bk); [lo, hi] })
                    .collect();
                let bl: Vec<(u32, u32, f64)> = parsed
                    .branch_lengths
                    .iter()
                    .map(|(&bk, &l)| { let (lo, hi) = parse_branch(bk); (lo, hi, l) })
                    .collect();
                samples.push(MccSample { ordered_edges, bl, names: parsed.node_names });
            }
            let result = max_clade_credibility(&samples);
            if !quiet {
                eprintln!(
                    "MCC tree: clade-credibility {:.4}, {} internal clades",
                    result.score, result.n_internal_clades
                );
            }
            let title = format!(
                "MCC tree from {} posterior samples (clade-credibility {:.4})",
                records.len(), result.score
            );
            let nexus = render_tree_annotator_nexus(&result.rooted_newick, &title);
            if let Some(prefix) = output {
                fs::write(format!("{prefix}.nex"), &nexus)
                    .unwrap_or_else(|e| { eprintln!("Error: write {prefix}.nex: {e}"); exit(1) });
                fs::write(format!("{prefix}.nwk"), format!("{}\n", result.rooted_newick))
                    .unwrap_or_else(|e| { eprintln!("Error: write {prefix}.nwk: {e}"); exit(1) });
                fs::write(format!("{prefix}.clades.tsv"), &result.clades_tsv)
                    .unwrap_or_else(|e| { eprintln!("Error: write {prefix}.clades.tsv: {e}"); exit(1) });
                if !quiet {
                    eprintln!("Wrote {prefix}.nex, {prefix}.nwk, {prefix}.clades.tsv");
                }
            } else {
                print!("{}\n", result.rooted_newick);
                if !quiet {
                    eprint!("\n--- per-clade support ---\n{}", result.clades_tsv);
                }
            }
        }
        Cmd::ConsensusAlignment { input, model, output, objective, method, gap_factor, match_prob_threshold, quiet } => {
            use evolmoves::analysis::consensus_alignment::{decode_mea, fsa_consensus_from_trace, render_baliphy_map, Column};
            use evolmoves::engine::build_msa_columns;
            use evolmoves::io::{load_model_dense_json, parse_stockholm_min, parse_tree_and_msa};
            use evolmoves::tree::Node;
            use rustc_hash::FxHashMap;
            // Existence checks — input FIRST, then model (TS order + messages).
            if !std::path::Path::new(&input).exists() {
                eprintln!("Error: Input trace not found: {input}");
                exit(1);
            }
            if !std::path::Path::new(&model).exists() {
                eprintln!("Error: Model file not found: {model}");
                exit(1);
            }
            let model_text = fs::read_to_string(&model)
                .unwrap_or_else(|e| { eprintln!("Error: read model {model}: {e}"); exit(1) });
            let (alphabet, _q, _pi, _l, _m, _r) = load_model_dense_json(&model_text)
                .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            let trace_text = fs::read_to_string(&input)
                .unwrap_or_else(|e| { eprintln!("Error: read input {input}: {e}"); exit(1) });
            let records = split_stockholm_records(&trace_text);
            if records.is_empty() {
                eprintln!("Error: no Stockholm records found in input");
                exit(1);
            }
            if !quiet {
                eprintln!("Loaded {} posterior samples", records.len());
            }
            // Per-record: parse the full tree+MSA history, then BuildMSA → columns.
            struct Sample {
                edges: Vec<[Node; 2]>,
                node_names: Vec<String>,
                seqs: Vec<(Node, Vec<u32>)>,
                columns: Vec<Column>,
            }
            let samples: Vec<Sample> = records.iter().map(|rec| {
                let (newick, rows) = parse_stockholm_min(rec).unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
                let parsed = parse_tree_and_msa(&newick, &rows, &alphabet, '-').unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
                let columns: Vec<Column> = build_msa_columns(&parsed.history)
                    .into_iter().map(|c| c.into_iter().collect()).collect();
                Sample { edges: parsed.history.edges, node_names: parsed.node_names, seqs: parsed.history.seqs, columns }
            }).collect();

            // Leaf (degree ≤ 1) detection + canonical per-NAME leaf id (index into the sorted leaf-name
            // list) — residues match across samples by leaf NAME, not node index (TS CLI relabel).
            let leaf_nodes_of = |edges: &[[Node; 2]]| -> Vec<Node> {
                let mut deg: FxHashMap<Node, u32> = FxHashMap::default();
                for e in edges {
                    *deg.entry(e[0]).or_insert(0) += 1;
                    *deg.entry(e[1]).or_insert(0) += 1;
                }
                let mut nodes: Vec<Node> = deg.iter().filter(|(_, &d)| d <= 1).map(|(&n, _)| n).collect();
                nodes.sort_unstable();
                nodes
            };
            let first = &samples[0];
            let name_of = |node_names: &[String], n: Node| -> String {
                node_names.get(n as usize).filter(|s| !s.is_empty()).cloned().unwrap_or_else(|| format!("Node{n}"))
            };
            let mut leaf_names: Vec<String> = leaf_nodes_of(&first.edges)
                .iter().map(|&n| name_of(&first.node_names, n)).collect();
            leaf_names.sort();
            let mut canon_id: FxHashMap<String, usize> = FxHashMap::default();
            for (i, nm) in leaf_names.iter().enumerate() {
                canon_id.insert(nm.clone(), i);
            }
            // Residue sequence per canonical leaf id (from the first sample; identical across samples).
            let mut seq_of_canon: Vec<Option<Vec<u32>>> = vec![None; leaf_names.len()];
            {
                let seqmap: FxHashMap<Node, &Vec<u32>> = first.seqs.iter().map(|(n, s)| (*n, s)).collect();
                for &n in &leaf_nodes_of(&first.edges) {
                    let nm = name_of(&first.node_names, n);
                    if let Some(&cid) = canon_id.get(&nm) {
                        if let Some(s) = seqmap.get(&n) {
                            seq_of_canon[cid] = Some((*s).clone());
                        }
                    }
                }
            }
            // Relabel each sample's columns to canonical leaf ids; drop empty columns.
            let relabel = |s: &Sample| -> Vec<Column> {
                let mut node2canon: FxHashMap<Node, usize> = FxHashMap::default();
                for &n in &leaf_nodes_of(&s.edges) {
                    let nm = name_of(&s.node_names, n);
                    if let Some(&cid) = canon_id.get(&nm) {
                        node2canon.insert(n, cid);
                    }
                }
                s.columns.iter().filter_map(|c| {
                    let lc: Column = c.iter().filter_map(|&(n, p)| node2canon.get(&n).map(|&cid| (cid as Node, p))).collect();
                    if lc.is_empty() { None } else { Some(lc) }
                }).collect()
            };
            let msas: Vec<Vec<Column>> = samples.iter().map(relabel).collect();

            let use_fsa = method == "fsa";
            let consensus = if use_fsa {
                let seq_lengths: Vec<usize> = (0..leaf_names.len())
                    .map(|cid| seq_of_canon[cid].as_ref().map(|s| s.len()).unwrap_or(0)).collect();
                let r = fsa_consensus_from_trace(&msas, &seq_lengths, gap_factor.unwrap_or(1.0), match_prob_threshold.unwrap_or(0.01));
                if !quiet {
                    eprintln!("Consensus (FSA-on-trace): {} columns over {} leaves", r.consensus.len(), leaf_names.len());
                }
                r
            } else {
                let obj: &'static str = if objective == "sps" { "sps" } else { "tcs" };
                let r = decode_mea(&msas, obj);
                if !quiet {
                    eprintln!("Consensus: {} columns over {} leaves, MEA score = {:.4}", r.consensus.len(), leaf_names.len(), r.mea_score);
                }
                r
            };

            // Render consensus MSA as FASTA rows (one per leaf, by canonical id).
            let rows: Vec<(String, String)> = (0..leaf_names.len()).map(|cid| {
                let seq_idx = &seq_of_canon[cid];
                let mut seq = String::new();
                for col in &consensus.consensus {
                    let p = col.iter().find(|&&(n, _)| n as usize == cid).map(|&(_, p)| p);
                    match (p, seq_idx) {
                        (Some(p), Some(si)) if p < si.len() => seq.push_str(&alphabet[si[p] as usize]),
                        _ => seq.push('-'),
                    }
                }
                (leaf_names[cid].clone(), seq)
            }).collect();
            let (fasta, tsv) = render_baliphy_map(&rows, &consensus.column_reliabilities);
            if let Some(prefix) = output {
                fs::write(format!("{prefix}.fasta"), &fasta)
                    .unwrap_or_else(|e| { eprintln!("Error: write {prefix}.fasta: {e}"); exit(1) });
                fs::write(format!("{prefix}.reliabilities.tsv"), &tsv)
                    .unwrap_or_else(|e| { eprintln!("Error: write {prefix}.reliabilities.tsv: {e}"); exit(1) });
                if !quiet {
                    eprintln!("Wrote {prefix}.fasta and {prefix}.reliabilities.tsv");
                }
            } else {
                print!("{fasta}");
                if !quiet {
                    eprint!("\n--- per-column reliabilities ---\n{tsv}");
                }
            }
        }
        Cmd::ModelFinder { input, ic, models, schemes, seq_type, gamma_categories, partition, emit_model, tsv, quiet } => {
            use evolmoves::analysis::model_finder::{
                model_finder, model_finder_partitioned, render_model_finder_table, render_model_finder_tsv,
                render_partitioned, render_partitioned_tsv, winner_hint_json, partitioned_winner_hint_json,
                Ic, ModelFinderOptions, SeqType,
            };
            if !std::path::Path::new(&input).exists() {
                eprintln!("Error: alignment not found: {input}");
                exit(1);
            }
            let text = fs::read_to_string(&input)
                .unwrap_or_else(|e| { eprintln!("Error: read {input}: {e}"); exit(1) });
            let rows = evolmoves::analysis::msa_score::parse_gapped_msa(&text);
            if rows.len() < 3 {
                eprintln!("Error: need at least 3 sequences to fit a tree (got {}).", rows.len());
                exit(1);
            }
            let ic_parsed = Ic::parse(&ic).unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            let models_parsed: Option<Vec<String>> = models.as_ref().map(|s| {
                s.split(',').map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect()
            });
            // Rate schemes: 'base'|'none'|'-' → the no-suffix model.
            let schemes_parsed: Option<Vec<String>> = schemes.as_ref().map(|s| {
                s.split(',')
                    .map(|t| {
                        let t = t.trim();
                        if t == "base" || t == "none" || t == "-" { String::new() } else { t.to_string() }
                    })
                    .collect()
            });
            let seq_type_parsed: Option<SeqType> = match seq_type.as_deref() {
                None => None,
                Some(s) => Some(SeqType::parse(s).unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) })),
            };
            let opts = ModelFinderOptions {
                models: models_parsed,
                rate_schemes: schemes_parsed,
                ic: ic_parsed,
                seq_type: seq_type_parsed,
                gamma_categories: Some(gamma_categories),
            };

            if let Some(spec) = partition.as_ref() {
                if !quiet {
                    eprintln!("Fitting model menu PER partition on {} sequences (this can take a while)...", rows.len());
                }
                let pres = model_finder_partitioned(&rows, spec, &opts)
                    .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
                if tsv {
                    print!("{}", render_partitioned_tsv(&pres));
                } else {
                    print!("{}", render_partitioned(&pres));
                }
                if let Some(file) = emit_model.as_ref() {
                    fs::write(file, partitioned_winner_hint_json(&pres))
                        .unwrap_or_else(|e| { eprintln!("Error: write {file}: {e}"); exit(1) });
                    if !quiet {
                        eprintln!("Per-partition winner hints written to {file}");
                    }
                }
                return;
            }

            if !quiet {
                eprintln!("Fitting model menu on {} sequences (this can take a while)...", rows.len());
            }
            let res = model_finder(&rows, &opts).unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            if tsv {
                print!("{}", render_model_finder_tsv(&res));
            } else {
                print!("{}", render_model_finder_table(&res));
            }
            if let Some(file) = emit_model.as_ref() {
                fs::write(file, winner_hint_json(&res))
                    .unwrap_or_else(|e| { eprintln!("Error: write {file}: {e}"); exit(1) });
                if !quiet {
                    eprintln!("Winner hint written to {file}");
                }
            }
        }
        Cmd::Init {
            input, model, output, newick, seed, tau_init, posterior_threshold, gap_factor,
            newton_iters, pair_strategy, aligner, top_k_factor, match_prob_threshold, quiet,
        } => {
            use evolmoves::engine::history_to_stockholm;
            use evolmoves::fsa::pair_selection::Strategy;
            use evolmoves::fsa::pipeline::{
                encode_with_gaps, initial_alignment_pipeline, is_aligned, parse_fasta, Aligner,
                FsaModelParams, PipelineInput, PresupTree,
            };
            use evolmoves::io::load_model_dense_json;
            use evolmoves::io::newick::{parse_newick, strip_newick_metadata};
            // Existence checks — input, model, newick (TS order + messages).
            if !std::path::Path::new(&input).exists() {
                eprintln!("Error: Input FASTA not found: {input}");
                exit(1);
            }
            if !std::path::Path::new(&model).exists() {
                eprintln!("Error: Model file not found: {model}");
                exit(1);
            }
            if let Some(nw) = &newick {
                if !std::path::Path::new(nw).exists() {
                    eprintln!("Error: Newick file not found: {nw}");
                    exit(1);
                }
            }
            let model_text = fs::read_to_string(&model)
                .unwrap_or_else(|e| { eprintln!("Error: read model {model}: {e}"); exit(1) });
            let (alphabet, q_flat, pi, lambda, mu, r) = load_model_dense_json(&model_text)
                .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            // DEFERRED-BY-NAME: multi-char (codon) alphabet init + IUPAC-collapse tolerant decode +
            // the mixture `getRepresentativeDense` model path (dense single-class model only here).
            if alphabet.iter().any(|t| t.chars().count() != 1) {
                eprintln!("Error: codon/multi-char-alphabet init is DEFERRED-BY-NAME in the native port");
                exit(1);
            }
            let a = pi.len();
            let qsub: Vec<Vec<f64>> = (0..a).map(|i| q_flat[i * a..(i + 1) * a].to_vec()).collect();

            let aligner_kind = match aligner.as_str() {
                "fsa" => Aligner::Fsa,
                "viterbi-sl" => Aligner::ViterbiSl,
                "profile-nj" => Aligner::ProfileNj,
                other => {
                    eprintln!("Error: --aligner must be one of fsa | viterbi-sl | profile-nj (got '{other}')");
                    exit(1);
                }
            };
            let strategy = match pair_strategy.as_str() {
                "full" => Strategy::Full,
                "erdos_renyi" => Strategy::ErdosRenyi,
                "auto" => Strategy::Auto,
                other => {
                    eprintln!("Error: --pair-strategy must be full | erdos_renyi | auto (got '{other}')");
                    exit(1);
                }
            };

            if !quiet {
                eprintln!("Parsing input FASTA...");
            }
            let fasta_text = fs::read_to_string(&input)
                .unwrap_or_else(|e| { eprintln!("Error: read input {input}: {e}"); exit(1) });
            let fasta = parse_fasta(&fasta_text);
            if fasta.names.is_empty() {
                eprintln!("Error: no sequences found in FASTA input");
                exit(1);
            }

            let aligned = is_aligned(&fasta.seqs);
            let mut sequences: Vec<Vec<u32>> = Vec::new();
            let mut presup_msa: Option<(Vec<Vec<u32>>, u32)> = None;
            if aligned {
                if !quiet {
                    eprintln!("Input is pre-aligned — skipping sequence annealing (step A)");
                }
                let mut col_assignments: Vec<Vec<u32>> = Vec::new();
                let mut n_cols: u32 = 0;
                for s in &fasta.seqs {
                    let (residues, col_map) = encode_with_gaps(s, &alphabet)
                        .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
                    sequences.push(residues);
                    col_assignments.push(col_map);
                    let cols = s.chars().count() as u32;
                    if cols > n_cols {
                        n_cols = cols;
                    }
                }
                presup_msa = Some((col_assignments, n_cols));
            } else {
                for s in &fasta.seqs {
                    let (residues, _col_map) = encode_with_gaps(s, &alphabet)
                        .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
                    sequences.push(residues);
                }
            }

            let presup_tree: Option<PresupTree> = match &newick {
                Some(nw) => {
                    if !quiet {
                        eprintln!("Loading tree (skipping BioNJ)");
                    }
                    let nw_text = fs::read_to_string(nw)
                        .unwrap_or_else(|e| { eprintln!("Error: read newick {nw}: {e}"); exit(1) });
                    let clean = strip_newick_metadata(&nw_text)
                        .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
                    let parsed = parse_newick(&clean);
                    // CO-10 (#38): map input sequences to tree leaves BY NAME (not parse-order position) —
                    // renumber so leaf names[i] = node i.  Rejects dup/missing/extra/unary (matches TS).
                    let (tree, branch_length, node_names) =
                        relabel_tree_to_input_order(&parsed.tree, &parsed.branch_lengths, &parsed.node_names, &fasta.names)
                            .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
                    Some(PresupTree { tree, branch_length, node_names })
                }
                None => None,
            };

            let input_pl = PipelineInput {
                sequences: &sequences,
                names: &fasta.names,
                params: FsaModelParams { lambda, mu, r, qsub, pi },
                presup_msa,
                presup_tree,
                tau_init,
                posterior_threshold,
                n_newton_iters: newton_iters,
                pair_strategy: strategy,
                aligner: aligner_kind,
                gap_factor,
                top_k_factor,
                match_prob_threshold,
                seed,
            };
            let out = initial_alignment_pipeline(&input_pl);
            if !quiet {
                eprintln!("Done. Tree has {} branches; MSA has {} columns", out.n_branches, out.n_cols);
            }
            let sto = history_to_stockholm(&out.history, &alphabet, &out.names, '-', '*', &[]);
            match output {
                Some(path) => {
                    fs::write(&path, &sto).unwrap_or_else(|e| { eprintln!("Error: write {path}: {e}"); exit(1) });
                    if !quiet {
                        eprintln!("Output written to {path}");
                    }
                }
                None => {
                    print!("{sto}");
                }
            }
        }
        Cmd::CalibrateWeights {
            model, input, simulate, sim_leaves, sim_fixtures, sim_branch_scale, grid, iterations, reps, seed, emit_weights, quiet,
        } => {
            use evolmoves::analysis::calibrate_weights::{
                calibrate, reference_fixture, render_emit_weights, render_table, simulate_fixture, CalibFixture,
            };
            use evolmoves::io::load_model_dense_json;
            use evolmoves::numerics::rng::MersenneTwister;
            if !std::path::Path::new(&model).exists() {
                eprintln!("Error: Model file not found: {model}");
                exit(1);
            }
            let model_text = fs::read_to_string(&model)
                .unwrap_or_else(|e| { eprintln!("Error: read model {model}: {e}"); exit(1) });
            let (alphabet, q_flat, pi, lambda, mu, r) = load_model_dense_json(&model_text)
                .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            // DEFERRED-BY-NAME: the modelless `--alphabet` default (buildModellessParams → autoPickProposalModel)
            // + codon/multi-char alphabets.  `-m <dense single-class model.json>` only.
            if alphabet.iter().any(|t| t.chars().count() != 1) {
                eprintln!("Error: codon/multi-char-alphabet calibrate-weights is DEFERRED-BY-NAME in the native port");
                exit(1);
            }
            let a = pi.len();
            let q_rows: Vec<Vec<f64>> = (0..a).map(|i| q_flat[i * a..(i + 1) * a].to_vec()).collect();
            let log = |m: &str| { if !quiet { eprint!("{m}"); } };

            let mut fixtures: Vec<CalibFixture> = Vec::new();
            if let Some(inp) = input.as_ref() {
                for path in inp.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                    if !std::path::Path::new(path).exists() {
                        eprintln!("Error: alignment not found: {path}");
                        exit(1);
                    }
                    let text = fs::read_to_string(path)
                        .unwrap_or_else(|e| { eprintln!("Error: read {path}: {e}"); exit(1) });
                    let rows = evolmoves::analysis::msa_score::parse_gapped_msa(&text);
                    if rows.len() < 3 {
                        eprintln!("Error: {path} has < 3 sequences.");
                        exit(1);
                    }
                    let base = path.rsplit('/').next().unwrap_or(path); // TS path.replace(/^.*\//,'')
                    match reference_fixture(base, &rows, &alphabet, &q_flat, &q_rows, &pi, lambda, mu, r) {
                        Ok(fx) => fixtures.push(fx),
                        Err(e) => { eprintln!("Error building fixture from {path}: {e}"); exit(1); }
                    }
                }
            }
            if simulate {
                let leaf_counts: Vec<usize> = sim_leaves
                    .split(',')
                    .filter_map(|s| s.trim().parse::<usize>().ok())
                    .filter(|&n| n >= 3)
                    .collect();
                log(&format!(
                    "Simulating {}×{} fixture(s) from the model (leaf counts {})...\n",
                    leaf_counts.len(),
                    sim_fixtures,
                    leaf_counts.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(",")
                ));
                let mut rng = MersenneTwister::new(seed);
                for nl in &leaf_counts {
                    for k in 0..sim_fixtures {
                        match simulate_fixture(
                            &format!("sim-n{nl}-{k}"), *nl, &alphabet, &q_flat, &q_rows, &pi, lambda, mu, r,
                            &mut rng, sim_branch_scale, 2000,
                        ) {
                            Ok(fx) => fixtures.push(fx),
                            Err(e) => { eprintln!("Error: {e}"); exit(1); }
                        }
                    }
                }
            }
            if fixtures.is_empty() {
                eprintln!("Error: no fixtures — pass --input <msa>[,<msa>...] and/or --simulate.");
                exit(1);
            }
            let grid_parsed: Vec<f64> = grid
                .split(',')
                .filter_map(|s| s.trim().parse::<f64>().ok())
                .filter(|x| x.is_finite() && *x > 0.0)
                .collect();
            log(&format!(
                "Calibrating topology weight over grid [{}] on {} fixture(s), {} iters × {} reps (objective: topology trace-ESS)...\n",
                grid_parsed.iter().map(|g| format!("{g}")).collect::<Vec<_>>().join(", "),
                fixtures.len(), iterations, reps
            ));
            let res = calibrate(&fixtures, &grid_parsed, iterations, reps, seed);
            print!("{}", render_table(&res));
            if let Some(file) = emit_weights.as_ref() {
                fs::write(file, render_emit_weights(&res))
                    .unwrap_or_else(|e| { eprintln!("Error: write {file}: {e}"); exit(1) });
                if !quiet {
                    eprintln!("Calibrated weights written to {file} (load with: mcmc --weights {file})");
                }
            }
        }
        Cmd::ParseOptions { raw, command } => {
            // N5 gate harness: coerce a raw-opts JSON via the ported options-spec + print the
            // optionValues JSON (matches TS parseOptions value-for-value).
            let text = fs::read_to_string(&raw).unwrap_or_else(|e| die(format!("read {raw}: {e}")));
            let raw_map: serde_json::Map<String, serde_json::Value> =
                serde_json::from_str(&text).unwrap_or_else(|e| die(format!("parse {raw}: {e}")));
            let out = evolmoves::cli::options_spec::parse_options(&raw_map, &command);
            println!("{}", serde_json::to_string(&serde_json::Value::Object(out)).unwrap());
        }
        Cmd::BuildManifest { config } => {
            // import-B2 gate harness: buildRunManifest(<BuilderConfig JSON>) + print the RunManifest JSON
            // (key order via serde_json preserve_order; matches TS buildRunManifest with timestamp/gitSha
            // /evolmovesVersion passed in the config).
            let text = fs::read_to_string(&config).unwrap_or_else(|e| die(format!("read {config}: {e}")));
            let cfg: evolmoves::cli::manifest_builder::BuilderConfig =
                serde_json::from_str(&text).unwrap_or_else(|e| die(format!("parse {config}: {e}")));
            let plugins = evolmoves::cli::plugin_descriptors::all_plugins();
            match evolmoves::cli::manifest_builder::build_run_manifest(&cfg, &plugins) {
                Ok(m) => println!("{}", serde_json::to_string(&m).unwrap()),
                Err(e) => die(e),
            }
        }
    }
}
