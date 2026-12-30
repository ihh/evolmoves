//! The clap command-line definitions (`Cli` + the `Cmd` subcommands).
//!
//! Split out of the former monolithic native `main.rs` (pure code motion).

#[allow(unused_imports)]
use crate::*;

#[derive(Parser)]
#[command(name = "evolmoves", version, about = "EvolMoves native MCMC (native-CLI M0 slice)")]
pub(crate) struct Cli {
    /// DEPRECATED / now a NO-OP: the native CLI is FAST by default (see --reproducible).  Retained so
    /// existing scripts/manifests carrying `--fast` still parse; it only errors if combined with
    /// --reproducible/--ledger (contradictory).
    #[arg(long, global = true)]
    pub(crate) fast: bool,
    /// Opt into the bit-identical, native⇔wasm-reproducible, LEDGER-AUDITABLE "Audit" numeric path (the
    /// reproducible detgemm matmul + the strict-order scalar kernels) instead of the DEFAULT fast path.
    /// The default (fast) reassociates / SIMD-vectorizes the hot kernels — same posterior (DB-correct) and
    /// deterministic on a given binary, but NOT bit-identical across tiers/CPUs, like the GPU tier.  Use
    /// --reproducible / --ledger for ledger submission or cross-tier audit (a niche but always-tested mode).
    #[arg(long, visible_alias = "ledger", global = true)]
    pub(crate) reproducible: bool,
    /// INC-O6: opt into the GPU-f32 throughput tier for the Felsenstein/Forward VALUE kernels.
    /// `neither` (default) = all-CPU; `felsenstein` = the Felsenstein peel may use the GPU; `both` =
    /// additionally the SMIDE Forward.  A `--gpu` run is the GPU-f32 statistical tier (a ~1e-3-perturbed,
    /// DB-correct-but-NOT-bit-identical posterior) — contradictory with --reproducible/--ledger (which is the
    /// bit-identical audit tier), and never ledger-audit-eligible.  Requires a GPU (`--features gpu` build);
    /// falls back to CPU per-call when no device / below the size crossover.
    /// Passing `--gpu` with no value selects `both`.
    // (`num_args(0..=1)` + `default_missing_value`: the TypeScript CLI's `--gpu` is a BOOLEAN flag, so a
    // copied TS command line must not fail with "a value is required"; TS's `--gpu` enables the whole
    // WebGPU backend, i.e. Felsenstein AND Forward, hence `both`.)
    #[arg(long, default_value = "neither", default_missing_value = "both", num_args = 0..=1, global = true)]
    pub(crate) gpu: String,
    #[command(subcommand)]
    pub(crate) cmd: Cmd,
}

/// ★ `Serialize` is LOAD-BEARING, not decoration.  The `--checkpoint`/`--resume` run-identity
/// fingerprint is derived from `serde_json::to_value(&cmd)` minus a DENY list of per-invocation
/// controls (see `commands::mcmc::mcmc_run_fingerprint`), mirroring the TS CLI's `manifestDigest` over
/// `opts` minus its own 17-key DENY set.  Before that, the fingerprint was a hand-written ALLOW-LIST
/// `format!` string that covered 121 of 382 fields — so a resume continued a different chain whenever a
/// chain-defining flag it had never been taught about changed.  Deriving it means a NEW flag is covered
/// BY DEFAULT: the only way to exclude one is to name it in the DENY list, which a cargo test checks
/// against the live field set.  Do not remove this derive.
#[derive(Subcommand, serde::Serialize)]
pub(crate) enum Cmd {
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
        /// trait / electric-monk refusals were LIFTED on 2026-12-19/26; what is still refused is
        /// --summed-out-msa and the STRUCTURED dated tree priors (--masco / --bdmm / --seir-phydyn),
        /// each by name.
        #[arg(long = "checkpoint")]
        checkpoint: Option<String>,
        #[arg(long = "resume")]
        resume: Option<String>,
        /// With `--checkpoint`: write a snapshot every N iterations (0 = only at end).  Default 1000, matching the options spec.
        // ⚠ W6.A-7: 1000, matching the options spec (and so the TypeScript CLI).  clap defaulted to 0
        //    ("only at end"), so with --checkpoint the two tiers wrote snapshots on different schedules.
        #[arg(long = "snapshot-interval", default_value_t = 1000)]
        snapshot_interval: usize,
        /// INC-O0b (Phase-2 gate): write a deterministic FNV-1a digest of the per-move trajectory
        /// (each move's move_type || log_hr bits || accepted, folded in order, + the final MT stream
        /// position) to this file.  The cross-engine gate diffs it against the wasm
        /// engine_run_mcmc_native_trajectory_hash digest to PROVE native == wasm per-move (today
        /// bit-identical by construction — same engine_move_chain_inner + detm/libm — but never tested).
        /// Single-chain only; default-off ⇒ byte-neutral for every other run.
        #[arg(long = "trajectory-hash")]
        trajectory_hash: Option<String>,
        /// W2-1 (endgame Phase B, the wasm tier's oracle): write the RESOLVED engine question — the
        /// EXACT four arguments `engine_run_mcmc_native(history_json, q_row_major, pi, config_json)`
        /// takes — to this file as JSON, then run as normal.  ★ It is a DUMP, not a dry run: the chain
        /// still executes, so the dump and the run are provably the same question.
        ///
        /// Why it exists: after the TS kernel is deleted the wasm tier has no oracle.  This file is what
        /// lets a Node harness feed the native binary's own resolved question to the WASM engine and
        /// compare the trajectory digest against a frozen golden cell — i.e. native == wasm over the
        /// whole engine, in one number, against a value the golden tier has already provenanced.
        ///
        /// ⚠ The `config` object carries FOUR nested JSON-in-a-string channels (`adapt_json`,
        /// `tkfdp_json`, `trait_json`, `mode2_json`), so the dump is JSON inside JSON strings.  That is
        /// faithful — they are what the engine actually receives — and the round-trip gate compares
        /// them BYTE-WISE rather than structurally for exactly that reason.
        #[arg(long = "dump-engine-config")]
        dump_engine_config: Option<String>,
        /// Write the per-move acceptance counters to this TSV file: a `move`/`accepted`/`proposed`
        /// header, one row per move that was proposed (alphabetical), then a lumped `termOperator` row
        /// for the model-parameter operators and an `iterations` total.  Use it to check that a run
        /// actually exercised the moves you expected.  Omitted ⇒ not written.
        //
        // (Rationale, deliberately NOT in the user-facing help: on a successful run this binary prints
        // NOTHING, so there was no machine-readable NATIVE surface for "did this configuration actually
        // exercise the move it claims to?" — every gate read that off the TS CLI's acceptance table, a
        // reference that disappears when TS is retired.  `cli::golden` RE-MEASURES these counters on
        // every verify, because a frozen fixture that exercises nothing passes forever.  Rendered by
        // `runner::render_acceptance_tsv` from `runner::summarize_acceptance` over the per-move trace
        // the engine always records; BTreeMap order ⇒ deterministic.  Default-off ⇒ byte-neutral.)
        #[arg(long = "move-stats")]
        move_stats: Option<String>,
        /// INC-O0d-3 (Phase-2 DB re-proof): write EVERY thinned post-burn-in sampled History as a
        /// multi-record Stockholm (one `# STOCKHOLM 1.0 … //` block per draw) to this file — the
        /// sampled-state STREAM a detailed-balance flux harness lumps to (topology ⊕ alignment) to
        /// re-prove DB directly against the Rust engine's own move loop (independent of the TS
        /// runMCMC DB proofs; the teeth are the THROUGHPUT build, where numerics leave bit-identity).
        /// Forces trace recording on; default-off ⇒ byte-neutral for every other run.
        #[arg(long = "sample-histories")]
        sample_histories: Option<String>,
        /// Write thinned post-burn-in sampled histories as a multi-record Stockholm trace (the posterior trace
        /// consumed by consensus-alignment / consensus-tree / posterior-predictive). Each record carries a
        /// `#=GF logL`. v1: fixed-parameter runs only (sampled-param runs need the per-draw `#=GF param.<slot>` trace).
        #[arg(long = "samples")]
        samples: Option<String>,
        /// Auto burn-in: detect the burn-in cut POST-HOC via the Geweke stationarity test (scan cut
        /// fractions 0,0.05,…,0.5; first stationary suffix wins, else drop the first 10%) and discard the
        /// pre-cut thinned records from --samples / --trace / --rate4site.  The chain is unchanged — this
        /// is a post-run slice.  Port of TS `--auto-burn-in` (cut over result.logLikelihoodThinned).
        #[arg(long = "auto-burn-in", default_value_t = false)]
        auto_burn_in: bool,
        /// Substitution model: jc69 | lg | wag | jtt | dayhoff (protein) | a dense model .json FILE.
        /// A built-in NAME uses the native convenience indel defaults (0.05/0.06/0.4); a dense FILE
        /// carries its own λ/μ/r.  If `--alphabet` is given AND `-m` is not a FILE, the MODELLESS path wins
        /// (built-in auto-picked matrix + modelless indel 0.01/0.011/0.5), matching the TS CLI.
        ///
        /// OMITTED ⇒ the MODELLESS path with the alphabet AUTO-DETECTED from the input residues
        /// (`--alphabet` overrides the detection).  ★ This used to carry `default_value = "jc69"`, so a
        /// copied TS command line with no `-m` silently ran JC69 + the native indel defaults while the TS
        /// CLI auto-detected the alphabet and ran its modelless HKY85(κ=2) + 0.01/0.011/0.5 — a SILENT
        /// WRONG ANSWER diverging at the INITIAL likelihood (n=1), found by the 2026-10-28 sweep.
        #[arg(short = 'm', long)]
        model: Option<String>,
        /// Final target (#145B): PROPOSE moves with `-m` (cheap), but ACCEPT against a DIFFERENT substitution
        /// model held constant — a dense single-class model .json FILE whose alphabet must match `-m`.  Only
        /// the swap model's substitution matrix is used; the indel pair-HMM stays `-m`'s.  Lets a cheap-proposal
        /// chain sample a different substitution target (the pluggable final-target / importance-style seam).
        #[arg(long = "final-target")]
        final_target: Option<String>,
        /// Modelless path (port of TS `buildModellessParams`): run from a built-in substitution model + the
        /// modelless indel defaults (0.01/0.011/0.5), no model file needed.  A preset (dna | rna | protein)
        /// or a custom single-char set (e.g. ACGT).  The matrix is auto-picked by alphabet kind: dna/rna →
        /// HKY85(κ=2, uniform π), protein → LG08.  Wins over a built-in `-m` NAME (not over a `-m` FILE).
        /// `--subst-model` overrides the auto-pick.
        /// DEFERRED-BY-NAME: `codon`, custom non-standard ('other') alphabets, custom 20-char non-PAML protein.
        #[arg(long = "alphabet")]
        alphabet_spec: Option<String>,
        /// Suppress the informational notes on stderr (warnings and errors still print).  Display only —
        /// the sampled chain and every output file are unchanged.
        #[arg(short = 'q', long = "quiet", default_value_t = false)]
        quiet: bool,
        // ⛔ THIS COMMENT WAS STALE TOO, and in the same way as the help strings below it (2026-12-28).
        // It read "the EIGHT flags below are PARSED so a command line copied from the TypeScript CLI gets a
        // clear named refusal (exit 1) instead of a clap 'unexpected argument' abort (exit 2)" — which
        // described the whole block as refusal-only.  ✔ MEASURED by running the binary: most of these now
        // RUN (`--families`, `--family-workers`, `--shared-tree`, `--nn-log-trajectories`, `--max-seconds`,
        // `--ledger-tier`, `--manifest`, `--diagnostics-json`, `--shared-topology-moves`), and the parse-then-
        // refuse rationale applies only to the survivors (`--auto`, `--chains`, `--asdsf`,
        // `--trace-dashboard`, plus `--shared-topology-beta`/`-mtm` beyond their default values).
        // ⇒ the block is now MIXED, and help text must say which it is for each flag.
        //
        // Their help text must stay USER-FACING: what the flag DOES and its valid values — and for a flag
        // that really is unavailable, what to use instead.  `refusals::census::
        // no_help_string_claims_a_flag_is_unavailable_unless_a_refusal_names_it` now holds that line: a
        // help string saying "Not available in this binary" for a flag no refusal names fails the build.
        /// Multi-family mode: additional alignment files run as a collection sharing the substitution and
        /// indel parameters given by -m.  Each family samples its own tree and alignment; per-family
        /// output is written as <output-base>.fam<N>.sto.  Repeat the flag for more families.
        #[arg(long = "families", num_args = 1.., value_name = "FILES")]
        families: Vec<String>,
        /// Number of families to run concurrently in multi-family mode.  Accepted, but families are run
        /// one after another here, so this changes only wall-clock expectations and never the results.
        #[arg(long = "family-workers", value_name = "N")]
        family_workers: Option<usize>,
        /// Multi-family mode: sample ONE tree shared by every family, with a per-family rate multiplier
        /// scaling its branch lengths.  Needs --families.
        #[arg(long = "shared-tree", default_value_t = false)]
        shared_tree: bool,
        /// Hands-free mode, whose default stop is multi-chain topology convergence (ASDSF).  Not
        /// available in this binary, which runs a single chain — use --auto-burn-in for the burn-in cut
        /// and --target-ess for a single-chain ESS stop.
        #[arg(long = "auto", default_value_t = false)]
        auto: bool,
        /// Number of independent chains for the hands-free ASDSF stop.  Not available in this binary —
        /// use --target-ess.
        #[arg(long = "chains", value_name = "K")]
        chains: Option<usize>,
        /// Threshold for the hands-free multi-chain ASDSF stop.  Not available in this binary — use
        /// --target-ess.
        #[arg(long = "asdsf", value_name = "THRESH")]
        asdsf: Option<f64>,
        /// High-level substitution-model selector; explicit flags still override it.  Two kinds of
        /// name: (1) a FIXED built-in matrix held constant — jc69, k80, hky85, f81 (DNA/RNA), lg, wag,
        /// jtt, dayhoff (protein), gy94 (codon), plus the aliases jc, k2p, hky, lg08, gy; with
        /// --alphabet and no -m FILE this picks the matrix, otherwise it is auto-picked by alphabet.
        /// (2) a STRUCTURE FAMILY that turns on a sampler: gtr, cat, cat-gtr, cmixture, mutsel,
        /// m0 (gy-omega, kaks), raser (covarion), fubar (site-omega).
        /// `mtrev` and `hivb` are not carried in this binary.
        #[arg(long = "subst-model", value_name = "NAME")]
        subst_model: Option<String>,
        /// Write each prune-regraft move's attachment-selection trajectory to this file as JSONL.  A pure
        /// sink: a run with and without it samples the identical chain.
        #[arg(long = "nn-log-trajectories", value_name = "FILE")]
        nn_log_trajectories: Option<String>,
        /// Reject sequences containing unknown characters instead of decoding them as wildcards.
        /// Default (lenient): uppercase, decode IUPAC degenerate codes (R/Y/N, B/Z/X) to multi-one-hot
        /// wildcards, and map any unrecognized character to a full wildcard.  (TS `--strict-input`.)
        #[arg(long = "strict-input", default_value_t = false)]
        strict_input: bool,
        /// Wall-clock budget in seconds: stop the chain once this much time has elapsed, even if
        /// --iterations has not been reached.
        #[arg(long = "max-seconds", value_name = "S")]
        max_seconds: Option<f64>,
        /// Declared reproducibility tier recorded in the ledger: wasm-f64 or gpu-f32.
        #[arg(long = "ledger-tier", value_name = "TIER")]
        ledger_tier: Option<String>,
        /// Write the run manifest (inputs, resolved settings and output digests) to this file as JSON.
        #[arg(long = "manifest", value_name = "FILE")]
        manifest: Option<String>,
        /// Write the convergence diagnostics (sample count, iterations, final log-likelihood, stop reason
        /// and per-move acceptance) to this file as JSON.
        #[arg(long = "diagnostics-json", value_name = "FILE")]
        diagnostics_json: Option<String>,
        /// Write the standalone HTML trace dashboard.  Not available in this binary — deferred-by-name.
        #[arg(long = "trace-dashboard", value_name = "FILE")]
        trace_dashboard: Option<String>,
        /// Shared-tree topology moves per iteration: one uniform nearest-neighbour interchange on the
        /// tree shared by all families, every family realigned, accepted over the pooled likelihood.
        /// Needs --shared-tree (with --families).  Default 0 (no shared-topology moves).
        #[arg(long = "shared-topology-moves", value_name = "N")]
        shared_topology_moves: Option<usize>,
        /// Draw the shared-tree interchange in proportion to the pooled carried-homology substitution
        /// score instead of uniformly: weight each candidate edge by exp(sum over families of B times
        /// that family's carried substitution log-likelihood).  0 (the default) draws uniformly;
        /// larger values concentrate the draw on better-scoring edges.
        #[arg(long = "shared-topology-beta", value_name = "B")]
        shared_topology_beta: Option<f64>,
        /// Number of tries for the shared-tree multiple-try topology move.  1 (the default) proposes a
        /// single shared offset per move; K > 1 draws K offsets, realigns every family under each, and
        /// picks one in proportion to its pooled weight, which usually raises the acceptance rate at K
        /// times the cost per move.
        #[arg(long = "shared-topology-mtm", value_name = "K")]
        shared_topology_mtm: Option<usize>,
        /// Permit the pure-TypeScript kernel fallback when the WASM kernel fails to load.  Meaningless
        /// natively (there is no TypeScript tier in this binary) — refused rather than silently ignored.
        #[arg(long = "allow-ts-fallback", default_value_t = false)]
        allow_ts_fallback: bool,
        /// Number of replica rungs run concurrently.  Not available in this binary (serial rung path only).
        #[arg(long = "rung-concurrency", value_name = "N")]
        rung_concurrency: Option<usize>,
        /// Adapt the replica temperature ladder during the run so swap rates even out.  Needs --replica,
        /// and the rungs must run serially (the only mode available here).
        #[arg(long = "adapt-ladder", default_value_t = false)]
        adapt_ladder: bool,
        /// Replica COUPLING-axis hot temperature.  Not available in this binary.
        #[arg(long = "s-coup", value_name = "S")]
        s_coup: Option<f64>,
        /// Explicit replica coupling-axis ladder.  Not available in this binary.
        #[arg(long = "ladder-coup", value_name = "LIST")]
        ladder_coup: Option<String>,
        /// Per-leaf annotation sidecars, as `feature=file`.  Each file is a TSV of `name<TAB>state`, one
        /// leaf per line.  Repeat or pass several pairs to attach more than one feature.
        ///
        /// ⚠ VARIADIC (`num_args = 1..`), matching the reference's `<feature=file...>`, and that is
        /// load-bearing even though the flag is refused: declared single-valued, a second pair was
        /// rejected by clap with `unexpected argument` (exit 2) BEFORE the refusal below could fire,
        /// so the user got a usage dump instead of the sentence naming what is missing.  A refusal
        /// that cannot be reached is not a refusal.
        #[arg(long = "leaf-annotations", num_args = 1.., value_name = "FEATURE=FILE")]
        leaf_annotations: Vec<String>,
        /// Register the tabulated-likelihood approximator: spec is "cMin:ratio:K" (e.g.
        /// 1e-4:1.414:30).  Tabulates both exp(Q·t) AND the indel alpha/beta/gamma(t) on the
        /// shared geometric grid; piecewise-constant lookup.
        #[arg(long = "tabulate-time-grid", value_name = "SPEC")]
        tabulate_time_grid: Option<String>,
        /// The annotation key the discrete trait is stored under (default: phylogeography.deme).  Its one
        /// effect here is to keep the trait distinct from MASCO's deme: --masco and --trait-ctmc both claim
        /// the default key, so give the trait its own (e.g. trait.host) to run them together.  Trait data
        /// itself is read from --trait-data, not from a key.
        #[arg(long = "trait-kind", default_value = "phylogeography.deme")]
        trait_kind: String,
        // ── The cap>2 TKF-DP DYNAMIC LATENT FIELD family (`--sample-dynfield` + its 25 companions).
        // OMITTED FROM THE PORT BY STANDING DIRECTIVE — the non-integration is INTENDED, not a gap.  They
        // are DECLARED (and `hide`-den from --help) purely so a copied TS command line gets ONE named
        // refusal naming the whole family instead of clap's "unexpected argument" (exit 2) on whichever
        // one happens to be scanned first.  All 26 are generated from the TS option spec, so the set
        // cannot drift (`native-cli-flag-surface` pins the complete-surface diff).
        #[arg(long = "sample-dynfield", default_value_t = false, hide = true)]
        dyn_sample_dynfield: bool,
        #[arg(long = "dynfield-classes", value_name = "V", hide = true)]
        dyn_dynfield_classes: Option<usize>,
        #[arg(long = "dynfield-fields", value_name = "V", hide = true)]
        dyn_dynfield_fields: Option<usize>,
        #[arg(long = "dynfield-rho-chain", value_name = "V", hide = true)]
        dyn_dynfield_rho_chain: Option<f64>,
        #[arg(long = "dynfield-alphaz", value_name = "V", hide = true)]
        dyn_dynfield_alphaz: Option<f64>,
        #[arg(long = "dynfield-arch-conc", value_name = "V", hide = true)]
        dyn_dynfield_arch_conc: Option<f64>,
        #[arg(long = "weight-dynfield-reassign", value_name = "V", hide = true)]
        dyn_weight_dynfield_reassign: Option<f64>,
        #[arg(long = "dynfield-reassign-subsample", value_name = "V", hide = true)]
        dyn_dynfield_reassign_subsample: Option<f64>,
        #[arg(long = "weight-dynfield-siteclass", value_name = "V", hide = true)]
        dyn_weight_dynfield_siteclass: Option<f64>,
        #[arg(long = "dynfield-siteclass-subsample", value_name = "V", hide = true)]
        dyn_dynfield_siteclass_subsample: Option<f64>,
        #[arg(long = "weight-dynfield-piclass", value_name = "V", hide = true)]
        dyn_weight_dynfield_piclass: Option<f64>,
        #[arg(long = "weight-dynfield-pifield", value_name = "V", hide = true)]
        dyn_weight_dynfield_pifield: Option<f64>,
        #[arg(long = "weight-dynfield-rho", value_name = "V", hide = true)]
        dyn_weight_dynfield_rho: Option<f64>,
        #[arg(long = "weight-dynfield-rhochain", value_name = "V", hide = true)]
        dyn_weight_dynfield_rhochain: Option<f64>,
        #[arg(long = "dynfield-field-rate-bins", value_name = "V", hide = true)]
        dyn_dynfield_field_rate_bins: Option<usize>,
        #[arg(long = "dynfield-field-rate-alpha", value_name = "V", hide = true)]
        dyn_dynfield_field_rate_alpha: Option<f64>,
        #[arg(long = "dynfield-field-rate-pinv", value_name = "V", hide = true)]
        dyn_dynfield_field_rate_pinv: Option<f64>,
        #[arg(long = "weight-dynfield-field-rate", value_name = "V", hide = true)]
        dyn_weight_dynfield_field_rate: Option<f64>,
        #[arg(long = "dynfield-site-rate-bins", value_name = "V", hide = true)]
        dyn_dynfield_site_rate_bins: Option<usize>,
        #[arg(long = "dynfield-site-rate-alpha", value_name = "V", hide = true)]
        dyn_dynfield_site_rate_alpha: Option<f64>,
        #[arg(long = "dynfield-site-rate-pinv", value_name = "V", hide = true)]
        dyn_dynfield_site_rate_pinv: Option<f64>,
        #[arg(long = "weight-dynfield-site-rate", value_name = "V", hide = true)]
        dyn_weight_dynfield_site_rate: Option<f64>,
        #[arg(long = "weight-dynfield-split-merge", value_name = "V", hide = true)]
        dyn_weight_dynfield_split_merge: Option<f64>,
        #[arg(long = "dynfield-split-merge-row-temper", value_name = "V", hide = true)]
        dyn_dynfield_split_merge_row_temper: Option<f64>,
        #[arg(long = "dynfield-split-merge-target", default_value_t = false, hide = true)]
        dyn_dynfield_split_merge_target: bool,
        #[arg(long = "dynfield-split-merge-select-beta", value_name = "V", hide = true)]
        dyn_dynfield_split_merge_select_beta: Option<f64>,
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
        /// Weight for the time-valid subtree-slide MTM — gibbsSPR over time-valid attachment edges, exploiting the relaxed-clock reattachment freedom. REQUIRES a time-tree chain with a UCLN clock term. Default 0 (off).
        #[arg(long = "weight-timevalid-slide-mtm", default_value_t = 0.0)]
        weight_timevalid_slide_mtm: f64,
        /// Weight for the SINGLE-TRY time-valid subtree-slide — one realignment DP at one drawn edge, single-MH accept. REQUIRES --time-tree. Default 0 (off).
        #[arg(long = "weight-timevalid-slide", default_value_t = 0.0)]
        weight_timevalid_slide: f64,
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
        // report (no sampler, DB-neutral), writes `<output>.rate4site{,-lo,-hi}.tsv`.  On a plain / +I-only
        // model the grid is these OWN (K, α) on base Q (p_inv ignored, as in TS).  T2.8: under `--gamma` the
        // grid instead uses the MODEL K + each draw's SAMPLED α (TS `resolveGrid`), so --rate4site-classes/
        // -alpha are IGNORED there.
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
        /// How a realignment move picks its branch: uniform (default), survival (weight exp(-mu*t),
        /// favouring SHORT branches) or opportunity (weight 1-exp(-mu*t), favouring LONG ones).
        /// NATIVE-ONLY and opt-in: uniform reproduces the reference exactly.
        #[arg(long = "realign-branch-pick", default_value = "uniform",
              value_parser = ["uniform", "survival", "opportunity"])]
        realign_branch_pick: String,
        /// Cap SMIDE Forward memory in cells (Infinity = full matrix; TS --forward-memory-budget).
        #[arg(long = "forward-memory-budget", default_value_t = f64::INFINITY)]
        forward_memory_budget: f64,
        // S31 move-tuning scalars (TS options-spec defaults).
        /// Reject any branch-length proposal that would exceed this length (default: no cap).  Applies to
        /// the branch-length movers and to the realigning topology moves' proposed lengths.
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
        /// Upper bound of the U(0,k) prior on the indel ratio κ=λ/μ for --sample-indel (0<k≤1; the process
        /// needs μ>λ i.e. κ<1 for a finite equilibrium length).  Default 1 = the full natural support U(0,1).
        /// Lower it (e.g. 0.95) to keep the chain away from the κ→1 length-runaway tail.
        #[arg(long = "indel-kappa-max", default_value_t = 1.0)]
        indel_kappa_max: f64,
        /// iid Exp(rate) per-branch length prior folded into the accept (0 = off).
        #[arg(long = "bl-prior-rate", default_value_t = 0.0)]
        bl_prior_rate: f64,
        /// F4.4 betaPower: temper the LIKELIHOOD by β∈[0,1] (the chain targets p(D|θ)^β·p(θ); the PRIOR is
        /// un-tempered).  1 = untempered (default).  For the full stepping-stone marginal likelihood use the
        /// `marginal-likelihood` subcommand (this is the single-rung primitive).
        #[arg(long = "beta-power", default_value_t = 1.0)]
        beta_power: f64,
        /// Discretised-Γ rate-mixture category count K (an integer >= 1).  The shape α is drawn from its
        /// Exp(1) prior in a sampleInitial phase and resampled by the alphaSlide move.  K = 1 is a legal
        /// single-category mixture: the likelihood is the plain single-class one, but α is still drawn,
        /// slid and priored.  K = 0 is refused.
        //
        // IMPLEMENTATION NOTE (not user-facing): `Option<usize>` rather than a defaulted `usize` so that an
        // EXPLICIT `--gamma 0` is distinguishable from the flag being ABSENT.  The two are different
        // questions and conflating them is what silently dropped `--gamma 0`/`--gamma 1`; the composition
        // census keys off PRESENCE, the range guard off the VALUE.
        #[arg(long = "gamma")]
        gamma: Option<usize>,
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
        /// K must be >= 1; `--sample-mutsel-sites 0` is refused.
        //
        // IMPLEMENTATION NOTE: `Option<usize>` so an explicit `0` is distinguishable from the flag being
        // absent — see the `--gamma` note.
        #[arg(long = "sample-mutsel-sites")]
        sample_mutsel_sites: Option<usize>,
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
        /// With --sample-cat: selection weight of the DATA-INFORMED per-class equilibrium (profile) resampling
        /// move (an expected-occupancy Dirichlet proposal from the residue composition of the class's columns,
        /// Metropolis-accepted against the exact likelihood). Default 0 (off; keep the random-walk move).
        #[arg(long = "weight-cat-profile-informed", default_value_t = 0.0)]
        weight_cat_profile_informed: f64,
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
        /// With --sample-tkfdp: co-sample the alignment on one branch at a time, realigning only the
        /// stretch between two coevolved columns that are aligned at both ends of that branch (so the
        /// coevolution pairing is preserved exactly). Keeps branch realignment live; node and subtree
        /// realignment stay off.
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
        /// With --summed-out-msa: the Service-A alignment-auxiliary P(align|seqs) model — 'tkf92' (default;
        /// the TKF92 pair-HMM alignment density) or 'uniform' (a flat density over alignments, which makes
        /// the auxiliary term constant and leaves the summed-out sequence model to carry the alignment).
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
        // ⚠ W6.A-7: `0.693`, NOT `std::f64::consts::LN_2`.  The options spec — which drives the
        //    TypeScript CLI's commander default and is read at runtime — says the STRING "0.693",
        //    so TS scores this prior at 0.693 while clap scored it at 0.6931471805599453.  A run
        //    that never passes this flag therefore used a different prior on each tier.
        #[arg(long = "bdsir-r0-mean", default_value_t = 0.693)]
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
        // ⚠ W6.A-7: `0.693`, NOT `std::f64::consts::LN_2`.  The options spec — which drives the
        //    TypeScript CLI's commander default and is read at runtime — says the STRING "0.693",
        //    so TS scores this prior at 0.693 while clap scored it at 0.6931471805599453.  A run
        //    that never passes this flag therefore used a different prior on each tier.
        #[arg(long = "phydyn-r0-mean", default_value_t = 0.693)]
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
        // ⚠ W6.A-7: `0.693`, NOT `std::f64::consts::LN_2`.  The options spec — which drives the
        //    TypeScript CLI's commander default and is read at runtime — says the STRING "0.693",
        //    so TS scores this prior at 0.693 while clap scored it at 0.6931471805599453.  A run
        //    that never passes this flag therefore used a different prior on each tier.
        #[arg(long = "epiinf-re-mean", default_value_t = 0.693)]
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
        // ⚠ W6.A-7: `0.693`, NOT `std::f64::consts::LN_2`.  The options spec — which drives the
        //    TypeScript CLI's commander default and is read at runtime — says the STRING "0.693",
        //    so TS scores this prior at 0.693 while clap scored it at 0.6931471805599453.  A run
        //    that never passes this flag therefore used a different prior on each tier.
        #[arg(long = "seir-phydyn-r0-mean", default_value_t = 0.693)]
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
    /// Forward-simulate a TKF92 evolutionary history along a supplied tree and write it as Stockholm.
    /// A deterministic, seeded GENERATOR: the same --seed and inputs reproduce the same bytes, so a
    /// fixture can be regenerated from its seed instead of committed as an opaque blob.
    Simulate {
        /// Substitution+indel model JSON.  If omitted, a built-in model is auto-picked for --alphabet.
        #[arg(short = 'm', long = "model")]
        model: Option<String>,
        /// Alphabet to auto-pick a built-in model for when -m is omitted (ignored when -m is given,
        /// since the model file's own alphabet wins).
        #[arg(long = "alphabet", default_value = "protein")]
        alphabet: String,
        /// The tree to simulate along: a path to a Newick file, or a literal Newick string.
        #[arg(long = "newick")]
        newick: String,
        /// RNG seed.  The same seed reproduces the same history byte-for-byte.
        #[arg(short = 's', long = "seed", default_value_t = 42)]
        seed: u32,
        /// Reject-and-retry the WHOLE history until every node is at most this many residues.
        /// ⚠ This is a rejection sampler, not a truncation: a cap below the model's equilibrium
        /// length yields whatever extreme short draw satisfies it (measured: a cap of 12 on the
        /// default protein model gives length 2, not ~12), and a cap far below it fails by name
        /// after 1000 redraws.  Use the model's indel rates to control length; use this as a
        /// safety valve against a runaway draw.
        #[arg(long = "max-seq-length")]
        max_seq_length: Option<usize>,
        /// Write the Stockholm here instead of stdout.
        #[arg(short = 'o', long = "output")]
        output: Option<String>,
        /// Suppress the informational note about the auto-picked model.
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
        // ⛔ `visible_alias` = the REFERENCE's spelling.  ✔ MEASURED: the TS option spec names this
        // flag differently, and the native accepted only its own name, so a command line copied
        // from the reference died as `error: unexpected argument` at exit 2 — a PARSE error that
        // says nothing about the flag existing under another name.  The FEATURE is present; only
        // the name differed, so an alias is the honest repair and a refusal would not be.
        #[arg(short = 'K', long = "mcmc-k", visible_alias = "rungs", default_value_t = 50)]
        mcmc_k: usize,
        /// β-ladder shape α (Xie 2011 default 0.3).
        #[arg(long = "mcmc-alpha", visible_alias = "alpha", default_value_t = 0.3)]
        mcmc_alpha: f64,
        /// MCMC iterations per rung (after the per-rung burn-in).
        // ✔ 500 is the SPEC value (`options_spec_table.rs` marginal-likelihood/numIterPerRung) and the
        // reference's commander default.  It was 1000 here — a third member of the wrong-default class
        // this subcommand has already produced twice (--weight-scale, --weight-branch), found by diffing
        // the two tiers' `--help` default tables rather than by reading either one.
        #[arg(long = "iters-per-rung", visible_alias = "num-iter-per-rung", default_value_t = 500)]
        iters_per_rung: usize,
        /// Burn-in iterations per rung (discarded before the sample window).
        #[arg(long = "burnin-per-rung", visible_alias = "burn-in-per-rung", default_value_t = 200)]
        burnin_per_rung: usize,
        /// Sample thinning factor.
        #[arg(long = "thinning", default_value_t = 1)]
        thinning: usize,

        // ⛔ THE CHAIN-TUNING SURFACE.  ✔ MEASURED 2026-12-16: these thirty flags are in the option
        // spec for `marginal-likelihood` — so the REFERENCE accepts them, because it builds its
        // parser from that spec via `applyOptionSpecs` — while the native defined NONE of them and
        // died at parse with `error: unexpected argument` (exit 2).
        //
        // ★★ AND THE CONSEQUENCE WAS NOT A MISSING FLAG, IT WAS A WRONG NUMBER.  Four of these
        // weights fell through to derive-Default ZERO while the spec defaults them to 5/3/1/1, so
        // the native sampled branch lengths ONLY — no alignment, no topology — and integrated a
        // DIFFERENT POSTERIOR than the reference.  ✔ MEASURED on the same input and seed:
        //     native  log p(D) = -166.28      reference log p(D) =  -89.22
        // ✔ and the diagnosis is confirmed by making the REFERENCE match: zeroing its alignment and
        // topology weights moves it to -162.62, beside the native, so ~75 of the 77 nats are this
        // narrowing.  ⚠ A ~2-nat residual remains UNEXPLAINED at 300 iters/rung (native -164.17 vs
        // narrowed reference -161.83, against a reported SE of ~0.13) and is NOT closed by this
        // change — it is recorded as open rather than absorbed into "Monte-Carlo noise".
        //
        // ⚠ Every default below is the SPEC's value, so the native's default chain becomes the
        // reference's default chain.  That is a deliberate BEHAVIOUR CHANGE to the primary output of
        // this subcommand, not a byte-neutral plumbing edit, and it is the point of the fix.
        /// Alignment-move weight (alignSubtree).
        #[arg(long = "weight-align", default_value_t = 5.0)]
        ml_weight_align: f64,
        /// SPR topology-move weight.
        #[arg(long = "weight-spr", default_value_t = 1.0)]
        ml_weight_spr: f64,
        /// SPR-with-alignment move weight.
        #[arg(long = "weight-spra", default_value_t = 1.0)]
        ml_weight_spra: f64,
        /// Slice-sampling branch move weight.
        #[arg(long = "weight-slice-branch", default_value_t = 0.0)]
        ml_weight_slice_branch: f64,
        /// Node-slide move weight.
        #[arg(long = "weight-slide-node", default_value_t = 0.0)]
        ml_weight_slide_node: f64,
        /// Node-slide-with-alignment move weight.
        #[arg(long = "weight-slide-node-align", default_value_t = 0.0)]
        ml_weight_slide_node_align: f64,
        /// SPRA pendant-MTM move weight — the reference maps this to reattachMtm
        /// (`ts/cli/evolmoves.ts`: `reattachMtm: parseFloat(opts.weightSpraPendantMtm)`).
        #[arg(long = "weight-spra-pendant-mtm", default_value_t = 0.0)]
        ml_weight_spra_pendant_mtm: f64,
        /// Batched multiple-try reattachment weight.
        #[arg(long = "weight-batch-reattach", default_value_t = 0.0)]
        ml_weight_batch_reattach: f64,
        /// Time-valid subtree-slide weight (dated trees).
        #[arg(long = "weight-timevalid-slide", default_value_t = 0.0)]
        ml_weight_timevalid_slide: f64,
        /// Time-valid subtree-slide MTM weight (dated trees).
        #[arg(long = "weight-timevalid-slide-mtm", default_value_t = 0.0)]
        ml_weight_timevalid_slide_mtm: f64,
        /// Pendant branch-length tries per reattachment.
        #[arg(long = "pendant-tries", default_value_t = 4)]
        ml_pendant_tries: usize,
        /// Pendant log-normal multiplier sigma.
        #[arg(long = "pendant-sigma", default_value_t = 0.0)]
        ml_pendant_sigma: f64,
        /// Attachment-point proposal policy.
        #[arg(long = "reattach-attach", default_value = "likelihood")]
        ml_reattach_attach: String,
        /// Attachment-proposal inverse temperature beta.
        #[arg(long = "reattach-attach-beta", default_value_t = 0.1)]
        ml_reattach_attach_beta: f64,
        /// BMTR candidate count.
        #[arg(long = "bmtr-candidates", default_value_t = 32)]
        ml_bmtr_candidates: usize,
        /// BMTR external proposal.
        #[arg(long = "bmtr-external", default_value = "carried")]
        ml_bmtr_external: String,
        /// BMTR reach (0 = unbounded).
        #[arg(long = "bmtr-reach", default_value_t = 0)]
        ml_bmtr_reach: usize,
        /// Disable BMTR realignment.
        #[arg(long = "bmtr-no-realign")]
        ml_bmtr_no_realign: bool,
        /// Defer the BMTR pendant draw (Rao-Blackwellised).
        #[arg(long = "bmtr-defer-pendant")]
        ml_bmtr_defer_pendant: bool,
        /// Subtree expansion probability for alignSubtree.
        #[arg(long = "expansion-prob", default_value_t = 0.5)]
        ml_expansion_prob: f64,
        /// Alignment envelope band width.
        #[arg(long = "band-width", default_value_t = f64::INFINITY)]
        ml_band_width: f64,
        /// Use the minimal realignment envelope.
        #[arg(long = "minimal-realign-envelope")]
        ml_minimal_realign_envelope: bool,
        /// Disable the DB-safe realign downgrade.
        #[arg(long = "no-realign-only-when-necessary")]
        ml_no_realign_only_when_necessary: bool,
        /// Tree-scaling move bound.
        #[arg(long = "scale-bound", default_value_t = 0.1)]
        ml_scale_bound: f64,
        /// Slide-move reach.
        #[arg(long = "slide-reach", default_value_t = f64::INFINITY)]
        ml_slide_reach: f64,
        /// Slide-move decay.
        #[arg(long = "slide-decay", default_value_t = 1.0)]
        ml_slide_decay: f64,
        /// Slice-sampling width.
        #[arg(long = "slice-width", default_value_t = 1.0)]
        ml_slice_width: f64,
        /// Slice-sampling step limit.
        #[arg(long = "slice-steps", default_value_t = 10)]
        ml_slice_steps: usize,
        /// Emit the estimate as JSON.
        #[arg(long = "json")]
        ml_json: bool,
        /// Per-rung seed basis (rung k seed = seed + k·1000003).
        #[arg(short = 's', long = "seed", default_value_t = 20260610)]
        seed: u32,
        /// Bootstrap replicates for the SE (< 2 ⇒ skip, SE = NaN).
        #[arg(long = "bootstrap", visible_alias = "bootstrap-replicates", default_value_t = 200)]
        bootstrap: usize,
        /// Bootstrap RNG seed (default: seed + 0x12345).
        #[arg(long = "bootstrap-seed")]
        bootstrap_seed: Option<u32>,
        /// Per-branch Exp(rate) length prior (REQUIRED for a proper β=0 chain; > 0).
        #[arg(long = "bl-prior-rate", visible_alias = "prior-rate", default_value_t = 1.0)]
        bl_prior_rate: f64,
        /// treeScale / branchSlide selection weights.
        // ⛔ DEFAULT CORRECTED 1.0 -> 2.0 (the spec's value).  ✔ This flag was already defined; its
        // DEFAULT simply disagreed with the reference, so every default run weighted treeScale
        // differently from the tier it is compared against.
        #[arg(long = "weight-scale", default_value_t = 2.0)]
        weight_scale: f64,
        // ⛔ `--weight-branch` is the NATIVE's own spelling; the reference calls this `--weight-slide`
        // and defaults it to 3, not 1.  ✔ MEASURED from the reference's own mapping
        // (`ts/cli/evolmoves.ts`: `branchSlide: parseFloat(opts.weightSlide)`).  Alias + corrected
        // default, so a command line copied from the reference runs AND means the same thing.
        #[arg(long = "weight-branch", visible_alias = "weight-slide", default_value_t = 3.0)]
        weight_branch: f64,
        /// Also sample the TKF92 indel rates (treats [λ,μ,r] as free; β=0 re-eval uses the BASE rates,
        /// matching TS runSteppingStone's `makeTKFLogLikelihood(baseConfig.params)` convention).
        #[arg(long = "sample-indel", default_value_t = false)]
        sample_indel: bool,
        /// +Γ discretised-Γ rate categories K (an integer >= 1, as in `mcmc`); K = 0 is refused.
        #[arg(long = "gamma")]
        gamma: Option<usize>,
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
        /// Reject sequences containing unknown characters instead of decoding them as wildcards.
        /// Default (lenient): uppercase, decode IUPAC degenerate codes (R/Y/N, B/Z/X) to the extended
        /// observed alphabet, and map any unrecognized character to a full wildcard.  The warm start
        /// writes the OBSERVED code, so ambiguity survives into the alignment.
        #[arg(long = "strict-input", default_value_t = false)]
        strict_input: bool,
        /// Suppress progress output.
        #[arg(short = 'q', long = "quiet", default_value_t = false)]
        quiet: bool,
    },
    /// Tune a fixed move-class weighting by topology mixing (topology trace-ESS) over a grid of pilot
    /// chains, from reference alignments and/or model simulation (I7 calibrate-weights).
    CalibrateWeights {
        /// Model parameters JSON (alphabet + TKF92 + dense sub matrix).  OPTIONAL: omit it and a
        /// built-in model is auto-picked for `--alphabet` (protein ⇒ LG08), as the reference does.
        #[arg(short = 'm', long = "model")]
        model: Option<String>,
        /// Alphabet for the built-in model when `-m` is omitted: `protein` (default) or `dna`.
        /// Protein is recommended — topology mixing has little signal on DNA/JC.
        ///
        /// ⚠ Ignored when `-m` names a FILE, whose own `alphabet` field wins; the reference behaves the
        /// same way (its `-m` help says the built-in is used "if omitted").
        #[arg(long = "alphabet", default_value = "protein")]
        alphabet: String,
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
    /// Print this binary's own CLI/plugin metadata as JSON: the options-spec table (every flag, its
    /// kind, group, default, choices and help text) and the plugin-descriptor registry.  This is the
    /// machine-readable description of what the binary accepts — use it to generate a UI, validate a
    /// manifest, or diff two builds' surfaces.
    Capabilities {
        /// Which table to print.
        #[arg(long = "what", default_value = "all", value_parser = ["all", "options", "plugins"])]
        what: String,
        /// Restrict the options table to one subcommand (e.g. `mcmc`).  Ignored for `plugins`.
        #[arg(long = "command")]
        command: Option<String>,
        /// Pretty-print instead of emitting one compact line.
        #[arg(long = "pretty", default_value_t = false)]
        pretty: bool,
    },
    /// Print the EvolBrew plugin registry (`web/public/registry.json`) as JSON.
    ///
    /// The web UI renders every config panel from this document: the tree-prior / factor radios, each
    /// plugin's parameters and operators, and the Results panels.  It was generated by
    /// `scripts/emit-registry.ts`, which imports the TypeScript registry and therefore cannot outlive
    /// it; emitting it here is what keeps the web build working after the TypeScript retirement.
    ///
    /// Provenance is OMITTED by default so the output is byte-reproducible and can be committed.
    Registry {
        /// Stamp this tool version into `evolmovesVersion` (default: the value the reference emitted).
        #[arg(long = "evolmoves-version")]
        evolmoves_version: Option<String>,
        /// Stamp this commit into `gitSha`.  Omitted => `null`, which is what a COMMITTED registry
        /// should say: a stale sha would make the UI footer name a build you are not running.
        #[arg(long = "git-sha")]
        git_sha: Option<String>,
        /// Pretty-print (2-space indent + trailing newline), matching the reference's file format.
        #[arg(long = "pretty", default_value_t = false)]
        pretty: bool,
    },
    /// Re-run a prior `evolmoves mcmc` from its run-manifest JSON (bit-identical to the original run).
    Launch {
        /// Path to the manifest.json written by `evolmoves mcmc --manifest`.
        manifest: String,
    },
    /// Import a BEAST2 XML analysis → EvolMoves sidecars + a run-manifest.
    ///
    /// ⚠ Deliberately NOT "a RUNNABLE run-manifest", which an earlier version of this line said: the
    /// manifest carries no output sink and `evolmoves launch` refuses one that has none, because
    /// `mcmc --output` is required here while the reference's is optional (a port gap in that flag's
    /// arity, named in `cli/launch.rs` and in the plan's W6.B register).  An adversarial review caught
    /// the over-promise.
    Import {
        /// Path to the BEAST XML file to import.
        xml: String,
        /// Output directory for the sidecars (default: <xml-basename>.evolmoves).
        #[arg(short = 'o', long)]
        out: Option<String>,
        /// Suppress the stderr notes.
        #[arg(short = 'q', long)]
        quiet: bool,
        /// Omit the provenance stamp (timestamp, git revision, version) from manifest.json, so two
        /// imports of the same XML produce byte-identical output.  The run itself is unaffected:
        /// nothing reads those fields back.
        #[arg(long = "no-provenance")]
        no_provenance: bool,
    },
    /// Print this binary's build provenance as JSON: the exact compiler build, the target and the CPU
    /// features it was compiled for, the optimisation settings, the numeric execution mode, and the
    /// versions of the libraries that can affect floating-point results.  Quote this alongside any
    /// numerical output you need to reproduce later — `--version` alone does not identify a build.
    //
    // (Recorded verbatim in every golden fixture as DIAGNOSTIC context, deliberately NOT part of the
    // pass/fail comparison — see `evolmoves::cli::build_info`.)
    BuildInfo {
        /// One compact line instead of pretty-printed JSON.
        #[arg(long)]
        compact: bool,
    },
    /// Verify, mint or re-baseline the golden fixtures: frozen, provenanced reference outputs that let
    /// this binary check itself against previously certified answers, with no other tool present.
    Golden {
        #[command(subcommand)]
        action: GoldenCmd,
    },
}

#[derive(Subcommand, serde::Serialize)]
pub(crate) enum GoldenCmd {
    /// Re-run every fixture and compare against its frozen outputs.  Reports one verdict per fixture —
    /// OK, FIXTURE STALE (you asked a different question), ENGINE CHANGED (same question, different
    /// answer), INDEX DESYNC, or GOLDEN UNTRUSTED — with a distinct exit code for each, so a changed
    /// question is never reported as a regression.  Exit 0 all OK, 1 engine changed, 2 stale,
    /// 3 index desync, 4 untrusted.
    Verify {
        /// Path to the fixture index (default: `rust/tests/golden/INDEX.json`, relative to the cwd).
        #[arg(long, default_value = "rust/tests/golden/INDEX.json")]
        index: String,
        /// Verify only fixtures whose id contains this substring.
        #[arg(long)]
        filter: Option<String>,
    },
    /// Create a fixture: run it, require its output to be byte-identical to the reference
    /// implementation's (supplied via --ts-output), and only then freeze.  Refuses if the two differ.
    /// Normally driven by `scripts/golden/mint.ts`, which produces the reference side.
    Mint {
        #[arg(long, default_value = "rust/tests/golden/INDEX.json")]
        index: String,
        /// Fixture id to create (must already be declared in the index).
        #[arg(long)]
        cell: String,
        /// The reference implementation's `-o` output for the SAME arguments (shorthand for
        /// `--ts-layer out.sto=<file>`).  Every frozen layer needs reference bytes: a fixture that
        /// cannot be shown equal to the reference cannot be created.
        #[arg(long = "ts-output")]
        ts_output: Option<String>,
        /// The reference implementation's `--trace` output for the same arguments (shorthand for
        /// `--ts-layer trace.tsv=<file>`; required when the fixture freezes the trace layer).
        #[arg(long = "ts-trace")]
        ts_trace: Option<String>,
        /// Repeatable `<layer>=<file>`: the reference implementation's bytes for one frozen layer
        /// (e.g. `stdout.txt=/tmp/ts.out`, `outprefix:.clades.tsv=/tmp/ts.clades.tsv`,
        /// `file:emit-model.json=/tmp/ts.emit.json`).  Needed for every layer other than the
        /// native-only ones, which the reference implementation does not produce at all.
        #[arg(long = "ts-layer")]
        ts_layer: Vec<String>,
        /// MANDATORY: the name of the live cross-implementation test that was passing when this fixture
        /// was created.  A fixture records existing evidence; it does not create new evidence.
        #[arg(long)]
        gate: String,
        /// MANDATORY, repeatable: independent computations that corroborate this answer, or the single
        /// value `ts-only` when the reference implementation was the only witness (which requires
        /// `trust: "single-oracle"` in the index).
        #[arg(long = "cross-check")]
        cross_check: Vec<String>,
        /// Repeatable, for a fixture that expects the program to REFUSE: a piece of text that was found
        /// in the reference implementation's own error output for the same arguments.  Required when the
        /// reference refuses too, because the two programs word their messages differently, so matching
        /// text is the only way to show they refused for the same reason.  Recorded as evidence in its
        /// own right, never as a claim that the two outputs are identical.
        #[arg(long = "ts-stderr-needle")]
        ts_stderr_needle: Vec<String>,
        /// For a fixture that expects a refusal the reference implementation does NOT share: a written
        /// explanation of what the reference does instead and what the difference costs.  The reference's
        /// own exit status must also be supplied (`--ts-layer exit-code=<file>`) and must actually
        /// differ, so the explanation is checked rather than taken on trust.
        #[arg(long = "declared-narrowing")]
        declared_narrowing: Option<String>,
        /// Source revision this fixture was created against.
        #[arg(long = "git-sha", default_value = "unknown")]
        git_sha: String,
        /// ISO date to record, in UTC.  (The driver passes a UTC date; the zone is named here
        /// because this field is what orders a fixture's re-baseline history.)
        #[arg(long, default_value = "unknown")]
        date: String,
    },
    /// Re-baseline a fixture after an intentional change.  --reason is mandatory; the previous outputs'
    /// checksums and build provenance are appended to the fixture's history, and it is marked as no
    /// longer certified against the reference implementation.
    Regen {
        #[arg(long, default_value = "rust/tests/golden/INDEX.json")]
        index: String,
        #[arg(long)]
        cell: String,
        /// MANDATORY free text: why this re-baseline is correct.  Recorded permanently.
        #[arg(long)]
        reason: String,
        #[arg(long = "git-sha", default_value = "unknown")]
        git_sha: String,
        #[arg(long, default_value = "unknown")]
        date: String,
    },
    /// Create a HIGH-PRECISION reference fixture: freeze an arbitrary-precision value computed offline
    /// by a committed generator script, so one kernel's accuracy is asserted against arithmetic that
    /// shares no code with this program.  Refuses unless the generator's checksum matches the committed
    /// file, the frozen value satisfies its own declared structural properties, the independent
    /// cross-check and higher-precision recomputation agreed everywhere, and this program's own answer
    /// is already inside the derived bound.
    MintKernel {
        #[arg(long, default_value = "rust/tests/golden/INDEX.json")]
        index: String,
        /// Fixture id to create (must already be declared in the index, with a probe block).
        #[arg(long)]
        cell: String,
        /// The generator's output bundle for this fixture: the reference value, its provenance and the
        /// derivation of its tolerance.
        #[arg(long)]
        oracle: String,
        /// MANDATORY: the test or write-up that motivated this fixture.  Unlike `mint --gate` this is
        /// context, not certification — a high-precision fixture creates evidence no test had, which is
        /// its reason to exist; what certifies it is the committed generator plus the cross-checks.
        #[arg(long = "motivated-by")]
        motivated_by: String,
        #[arg(long = "git-sha", default_value = "unknown")]
        git_sha: String,
        #[arg(long, default_value = "unknown")]
        date: String,
    },
}

/// ★★ **W6.A-7, discharged STRUCTURALLY (W8-1b's whole point): the clap defaults ARE the spec defaults.**
///
/// ⛔ Nothing guarded this. The option surface is stated in two places — the clap `#[arg(default_value…)]`
/// attributes here, and `cli/options_spec_table.rs` (the AUTHORED spec, which now also generates the
/// TypeScript CLI's commander defaults). A disagreement means the two tiers run DIFFERENT
/// parameters for a flag nobody passed, which is the quietest possible divergence: both exit 0, both write
/// plausible output, and no gate compares them.
///
/// ✔ **MEASURED 2026-11-28: the plan's row names ONE divergence (`--snapshot-interval` 1000 vs 0). There
/// are FIVE real ones.** The other four are a precision mismatch on the same constant: four phylodynamic
/// `r0-mean` / `re-mean` priors default to `std::f64::consts::LN_2` (0.6931471805599453) in clap and to
/// the string `"0.693"` in the spec. TS reads the spec value at runtime (`tree-prior-registry.ts`:
/// `r0PriorLogMean: num(opts.bdsirR0Mean)`), so a `--bdsir` run that does not set `--bdsir-r0-mean`
/// scores a DIFFERENT prior on each tier.
///
/// ⚠ Five further rows are REPRESENTATION, not divergence (`Infinity` vs `inf` for the same ±∞), and are
/// declared below rather than "fixed" by making one side lie about its spelling.
#[cfg(test)]
mod spec_default_tests {
    use clap::CommandFactory;
    use std::collections::BTreeMap;

    /// `(flag, spec, clap, why)` — pairs that differ in SPELLING only, for a value that is equal.
    /// ⛔ A row here is a claim that the two denote the SAME value; it is not a way to silence a real
    /// divergence. Each is `Infinity` (the JSON/JS spelling) against `inf` (Rust's `f64` Display).
    const REPRESENTATION_ONLY: &[(&str, &str, &str)] = &[
        ("band-width", "Infinity", "inf"),
        ("forward-memory-budget", "Infinity", "inf"),
        ("max-branch-length", "Infinity", "inf"),
        ("max-seq-length", "Infinity", "inf"),
        ("slide-reach", "Infinity", "inf"),
    ];

    /// Every `mcmc` flag's clap default, keyed by long name.
    fn clap_defaults() -> BTreeMap<String, String> {
        let cmd = super::Cli::command();
        let mcmc = cmd
            .get_subcommands()
            .find(|c| c.get_name() == "mcmc")
            .expect("the binary must have an `mcmc` subcommand");
        let mut out = BTreeMap::new();
        for a in mcmc.get_arguments() {
            let Some(long) = a.get_long() else { continue };
            let defs = a.get_default_values();
            if defs.len() == 1 {
                out.insert(long.to_string(), defs[0].to_string_lossy().into_owned());
            }
        }
        out
    }

    fn spec_defaults() -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        for s in evolmoves::cli::options_spec::specs_for("mcmc") {
            let Some(d) = s.default.as_ref() else { continue };
            // `cliFlag` is e.g. "-i, --input <file>" or "--band-width <k>".
            if let Some(i) = s.cli_flag.find("--") {
                let rest = &s.cli_flag[i + 2..];
                let name: String =
                    rest.chars().take_while(|c| c.is_alphanumeric() || *c == '-').collect();
                if !name.is_empty() {
                    out.insert(name, d.clone());
                }
            }
        }
        out
    }

    #[test]
    fn every_mcmc_clap_default_equals_the_spec_default() {
        let (clap, spec) = (clap_defaults(), spec_defaults());
        // ⛔ NON-VACUITY FIRST: an empty intersection makes every comparison below pass. ✔ Measured 206.
        let common: Vec<&String> = spec.keys().filter(|k| clap.contains_key(*k)).collect();
        assert!(
            common.len() >= 150,
            "only {} flags have a default on BOTH sides — the extraction broke, and an empty \
             intersection would make this gate pass while asserting nothing",
            common.len()
        );

        let mut bad: Vec<String> = Vec::new();
        for k in common {
            let (s, c) = (&spec[k], &clap[k]);
            if s == c {
                continue;
            }
            if REPRESENTATION_ONLY.iter().any(|(f, sp, cl)| f == k && sp == s && cl == c) {
                continue;
            }
            bad.push(format!("--{k}: spec={s:?} clap={c:?}"));
        }
        assert!(
            bad.is_empty(),
            "the clap defaults disagree with the options spec, so the two tiers run DIFFERENT \
             parameters for a flag nobody passed:\n  {}\n\
             Fix the clap side to match the spec (TypeScript is the executable spec until retirement), \
             or — if the values are genuinely the same and only spelled differently — add a \
             REPRESENTATION_ONLY row saying so.",
            bad.join("\n  ")
        );
    }

    #[test]
    fn no_representation_row_is_stale() {
        let (clap, spec) = (clap_defaults(), spec_defaults());
        for (f, sp, cl) in REPRESENTATION_ONLY {
            let s = spec.get(*f).unwrap_or_else(|| panic!("--{f} has no spec default any more"));
            let c = clap.get(*f).unwrap_or_else(|| panic!("--{f} has no clap default any more"));
            assert_eq!((s.as_str(), c.as_str()), (*sp, *cl),
                "--{f}'s pair moved to (spec={s:?}, clap={c:?}); an excuse must not outlive its reason");
        }
    }
}

/// ★★ **THE SECOND HALF OF THE CLAP↔SPEC CONTRACT: the POPULATIONS, not just the defaults.**
///
/// `spec_default_tests` above compares the two declarations' DEFAULTS, and it is in full house style
/// — but it compares only flags that appear on BOTH sides, so a flag with no spec row contributes no
/// pair and the gate passes.  ✔ MEASURED 2026-12-18: it passed with **12** `mcmc` flags defined in
/// clap and absent from the spec, five of them CHAIN-DEFINING (`--beta-power`,
/// `--weight-trait-{exch,freq,rate,bssvs}`).
///
/// ⛔ **A MISSING SPEC ROW IS NOT COSMETIC.**  The spec IS the manifest vocabulary: `launch` refuses
/// a manifest naming an option with no row, `manifest_option_flags` can only emit rows it knows, and
/// `manifest_role` — which decides whether an option binds a run's identity — lives only here.  So a
/// chain-defining flag outside the spec is unreachable through manifest replay on both tiers and
/// invisible to the ledger's binding-key partition.
///
/// ⚠ **THE REVERSE DIRECTION IS DERIVED FROM `CommandFactory`, NOT FROM `--help`.**  `--help` hides
/// the 26-flag dynfield family (omitted from the port by standing directive), so a `--help`-based
/// population would report 26 false "spec-only" rows.  `get_arguments()` returns hidden args too.
#[cfg(test)]
mod spec_population_tests {
    use clap::CommandFactory;
    use std::collections::BTreeSet;

    /// `(flag, why)` — flags the native binary defines that deliberately have NO spec row.
    ///
    /// ⛔ The bar for a row here is that the flag exists on the NATIVE tier ONLY and has no
    /// TypeScript analogue to register.  That is not a loophole: the TypeScript CLI registers
    /// commander options GENERICALLY from the spec (`ts/cli/evolmoves.ts`), so a spec row for a
    /// native-only flag would make TypeScript PARSE it and silently ignore it — the issue-#159
    /// silent-drop class, which is worse than the absence.  The test that the flag's absence from
    /// TypeScript is REAL is the reason text; it is checked for substance, not for truth, so write
    /// it as something the next reader can falsify in one grep.
    ///
    /// ⚠ `--gpu` is the counter-example that makes the rule a rule rather than a habit: it is a
    /// top-level global exactly like `--fast`/`--reproducible`, and it DOES carry a spec row
    /// (`manifest_role: "tier-forcing"`) — because the TypeScript CLI has `--gpu` too.  Being a
    /// global is not the reason; having no other tier is.
    const NATIVE_ONLY_MCMC_FLAGS: &[(&str, &str)] = &[
        ("fast",
         "Top-level global naming the native binary's DEFAULT fast numeric path (a deprecated no-op \
          since the flip). The TypeScript kernel has no fast/Audit split at all — it is always the \
          bit-identical path — so there is no TS option to register. grep '--fast' in ts/cli/."),
        ("reproducible",
         "Top-level global selecting the Audit (bit-identical, ledger-auditable) numeric tier, the \
          opposite half of --fast. Same reason: TypeScript has no tier to select. Unlike --gpu, \
          which IS in the spec because the TS CLI defines it, this names a native-only choice."),
        ("dump-engine-config",
         "W2-1 native-only diagnostic: writes the RESOLVED four-argument engine question so a Node \
          harness can feed the native binary's own question to the WASM engine. There is nothing to \
          dump on the TypeScript side, which builds that question in-process."),
        ("move-stats",
         "T4.2 native-only readout: the native binary prints NOTHING on a successful run, so the \
          per-move accepted/proposed counts need a sink. The TypeScript CLI prints the same numbers \
          as a human-readable acceptance table on stderr instead."),
        ("sample-histories",
         "Native-only sink for the thinned sampled histories. The TypeScript CLI exposes the same \
          data through --samples, which IS in the spec; this is the native binary's separate \
          whole-history stream and has no TS counterpart to register."),
        ("trajectory-hash",
         "INC-O0b native-only: the per-move trajectory digest that proves native==wasm move by move. \
          It exists to compare the native binary against the WASM build, so a TypeScript option for \
          it would have nothing to compare."),
        ("realign-branch-pick",
         "A NATIVE-ONLY mixing knob: it weights which branch a realignment move draws, by a function \
          of BRANCH LENGTHS ONLY (uniform / exp(-mu*t) / 1-exp(-mu*t)). The reference picks uniformly \
          and says so in `ts/mcmc.ts SampleSubtree` -- \"Sample a random branch uniformly from the \
          tree\" -- so there is no TypeScript option to register a row against, and its DEFAULT is \
          bit-identical to the reference. It needs no Hastings term because no realign move changes a \
          branch length, so the selection density cancels; see engine::align::BranchPick. Promote it \
          to a spec row only if the reference gains the same knob."),
    ];

    /// Hand-written, re-derived exactly by `the_stated_counts_are_re_derived_exactly`.
    ///
    /// ⛔ Deliberately NOT computed from the populations at load: a derived constant always agrees
    /// with itself, so a flag quietly added to clap would move the number with no diff and no
    /// failure. These are the figures a reader takes on trust, so they are the ones a test must
    /// re-derive.
    const STATED_COUNTS: &[(&str, usize)] = &[
        ("clap mcmc flags", 387),
        ("spec mcmc rows", 380),
        ("declared native-only", 7),
    ];

    /// Every long flag a user can pass to `mcmc`: the subcommand's own arguments INCLUDING hidden
    /// ones, UNIONED with the root command's GLOBAL arguments.
    ///
    /// ⛔⛔ **THE UNION IS NOT TIDINESS — without it the census reports a false narrowing.**
    /// ✔ MEASURED: `--gpu`, `--fast` and `--reproducible` are declared on the ROOT command with
    /// `global = true`, so `mcmc.get_arguments()` does not return them even though `mcmc --help`
    /// lists them and a user may pass them there.  A subcommand-only population therefore reported
    /// `--gpu` — which HAS a spec row — as "a spec row the native binary does not define", i.e. a
    /// capability narrowing that does not exist.
    ///
    /// ⚠ And `--help` is in NEITHER: clap synthesises it at parse time rather than exposing it as an
    /// argument, so it is not in this population and must not be declared native-only either.
    fn clap_flags() -> BTreeSet<String> {
        let cmd = super::Cli::command();
        let mcmc = cmd
            .get_subcommands()
            .find(|c| c.get_name() == "mcmc")
            .expect("the binary must have an `mcmc` subcommand");
        mcmc.get_arguments()
            .chain(cmd.get_arguments().filter(|a| a.is_global_set()))
            .filter_map(|a| a.get_long().map(str::to_string))
            .collect()
    }

    /// Every `mcmc` flag the option spec declares.
    fn spec_flags() -> BTreeSet<String> {
        evolmoves::cli::options_spec::specs_for("mcmc")
            .iter()
            .filter_map(|s| {
                // `cli_flag` is e.g. "-i, --input <file>" or "--band-width <k>".
                let i = s.cli_flag.find("--")?;
                let name: String = s.cli_flag[i + 2..]
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '-')
                    .collect();
                (!name.is_empty()).then_some(name)
            })
            .collect()
    }

    #[test]
    fn every_mcmc_clap_flag_has_a_spec_row_or_a_declared_reason() {
        let (clap, spec) = (clap_flags(), spec_flags());
        // ⛔ NON-VACUITY: a broken extractor returning an empty set would make this pass while
        //    asserting nothing. ✔ Measured 368 / 380.
        assert!(clap.len() >= 300 && spec.len() >= 300,
            "the flag extraction broke: clap={} spec={} — an empty or tiny population makes every \
             comparison below vacuous", clap.len(), spec.len());

        let declared: BTreeSet<&str> = NATIVE_ONLY_MCMC_FLAGS.iter().map(|(f, _)| *f).collect();
        let undeclared: Vec<&String> =
            clap.iter().filter(|f| !spec.contains(*f) && !declared.contains(f.as_str())).collect();
        assert!(undeclared.is_empty(),
            "{} `mcmc` flag(s) are defined in clap with NO option-spec row and no declared reason:\n  \
             --{}\n\
             A flag outside the spec cannot ride in a manifest (`launch` refuses an unknown key), \
             carries no manifest_role, and never reaches the web UI. Either add a spec row — and, if \
             the flag should work on BOTH tiers, the TypeScript hop that reads it, because a row \
             alone makes TS parse it and silently ignore it — or declare it in \
             NATIVE_ONLY_MCMC_FLAGS with a reason.",
            undeclared.len(),
            undeclared.iter().map(|s| s.as_str()).collect::<Vec<_>>().join("\n  --"));
    }

    #[test]
    fn every_mcmc_spec_row_is_defined_in_clap() {
        let (clap, spec) = (clap_flags(), spec_flags());
        let missing: Vec<&String> = spec.iter().filter(|f| !clap.contains(*f)).collect();
        assert!(missing.is_empty(),
            "{} spec row(s) name an `mcmc` flag the native binary does not define:\n  --{}\n\
             The spec is what both tiers register from, so a row with no clap arg means the native \
             binary REFUSES a command line the TypeScript accepts — a capability narrowing.",
            missing.len(),
            missing.iter().map(|s| s.as_str()).collect::<Vec<_>>().join("\n  --"));
    }

    #[test]
    fn no_native_only_declaration_is_stale() {
        let (clap, spec) = (clap_flags(), spec_flags());
        for (f, why) in NATIVE_ONLY_MCMC_FLAGS {
            assert!(clap.contains(*f),
                "--{f} is declared native-only but clap no longer defines it; an excuse must not \
                 outlive its reason");
            assert!(!spec.contains(*f),
                "--{f} is declared native-only but NOW HAS a spec row — delete the declaration \
                 rather than leaving a list that disagrees with the thing it describes");
            // The placeholder bar: a reason nobody can act on is worse than no list at all.
            assert!(why.len() > 80, "the declaration for --{f} is a placeholder, not a reason");
        }
    }

    #[test]
    fn the_stated_counts_are_re_derived_exactly() {
        let (clap, spec) = (clap_flags(), spec_flags());
        let actual = [
            ("clap mcmc flags", clap.len()),
            ("spec mcmc rows", spec.len()),
            ("declared native-only", NATIVE_ONLY_MCMC_FLAGS.len()),
        ];
        for ((n, want), (_, got)) in STATED_COUNTS.iter().zip(actual.iter()) {
            assert_eq!(*want, *got,
                "{n}: stated {want}, measured {got} — move the literal in the same change that moves \
                 the population, so the edit is visible in the diff");
        }
    }
}
