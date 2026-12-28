//! Run drivers: `run_mcmc_native`, `run_mcmc_minimal*`, `engine_move_chain`, trajectory hash.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// §I1 runner R3 — a self-contained serialized snapshot of the resident History (+ Mode-2 state) at one
/// thinned post-burn-in iteration: a DEEP copy BY CONSTRUCTION (every field a fresh Vec; L-clone — the
/// engine mutates ONE resident History in place, so each retained record must be standalone, matching TS's
/// fresh `sampledHistories` objects).  Fields canonical-sorted EXACTLY as the `final_*` read-outs
/// (edges/(lo,hi)/node; branch lengths via `branch_lengths_sorted`) so the per-record gate reuses the
/// final-history comparison path.  `None` Mode-2 fields ⇒ Mode-1.
#[derive(serde::Serialize)]
pub struct HistoryRecord {
    pub edges: Vec<[Node; 2]>,
    pub branch_length: Vec<(Node, Node, f64)>,
    pub pairwise: Vec<(Node, Node, Vec<[usize; 2]>)>,
    pub seq_len: Vec<(Node, usize)>,
    pub seqs: Vec<(Node, Vec<u32>)>,
    pub node_times: Option<Vec<(Node, f64)>>,
    pub clock_rates: Option<Vec<(Node, Node, f64)>>,
    pub ne: Option<f64>,
    pub root: Option<Node>,
}

/// Serialize the resident History (+ Mode-2) of `s` into a standalone `HistoryRecord` — the per-thinned-record
/// snapshot (R3).  Reuses `branch_lengths_sorted()` for BL (so a record's BL matches `final_branch_lengths`
/// exactly, incl. the Mode-2 derived path).  Call AFTER `s.step()` has returned (immutable borrow of `s`).
pub(crate) fn serialize_history_record(s: &EngineState) -> HistoryRecord {
    let h = &s.history;
    let mut edges: Vec<[Node; 2]> = h.tree.iter().map(|&bk| { let (a, b) = parse_branch(bk); [a, b] }).collect();
    edges.sort_unstable();
    let branch_length = s.branch_lengths_sorted();
    let mut pairwise: Vec<(Node, Node, Vec<[usize; 2]>)> = h.pairwise.iter().map(|(&bk, p)| { let (lo, hi) = parse_branch(bk); (lo, hi, p.clone()) }).collect();
    pairwise.sort_unstable_by_key(|&(a, b, _)| (a, b));
    let mut seq_len: Vec<(Node, usize)> = h.seq_len.iter().map(|(&n, &l)| (n, l)).collect();
    seq_len.sort_unstable_by_key(|&(n, _)| n);
    let mut seqs: Vec<(Node, Vec<u32>)> = h.seqs.iter().map(|(&n, v)| (n, v.clone())).collect();
    seqs.sort_unstable_by_key(|&(n, _)| n);
    let (node_times, clock_rates, ne, root) = match &s.mode2 {
        Some(m2) => {
            let mut nt: Vec<(Node, f64)> = m2.node_times.iter().map(|(&n, &t)| (n, t)).collect();
            nt.sort_unstable_by_key(|&(n, _)| n);
            let mut cr: Vec<(Node, Node, f64)> = m2.clock_rates.iter().map(|(&bk, &rate)| { let (lo, hi) = parse_branch(bk); (lo, hi, rate) }).collect();
            cr.sort_unstable_by_key(|&(a, b, _)| (a, b));
            (Some(nt), Some(cr), Some(m2.ne), Some(m2.root))
        }
        None => (None, None, None, None),
    };
    HistoryRecord { edges, branch_length, pairwise, seq_len, seqs, node_times, clock_rates, ne, root }
}

impl HistoryRecord {
    /// N3 (native-CLI): the Mode-1 [`HistoryData`] view of this record — the writer / a re-run input.
    /// Drops the Mode-2 age/rate fields (the native binary's M0 path is Mode-1); the pairwise tuples
    /// `(lo, hi, pairs)` become [`PairwiseData`].
    pub fn to_history_data(&self) -> HistoryData {
        HistoryData {
            edges: self.edges.clone(),
            branch_length: self.branch_length.clone(),
            seq_len: self.seq_len.clone(),
            seqs: self.seqs.clone(),
            pairwise: self
                .pairwise
                .iter()
                .map(|(lo, hi, pairs)| PairwiseData { lo: *lo, hi: *hi, pairs: pairs.clone() })
                .collect(),
        }
    }
}

/// N3 (native-CLI, M0) — run a base-TKF92 / Mode-1 / single-class move chain entirely in the engine with
/// the default scalars, returning the full [`MoveChainOut`] (incl. `final_history`).  A thin wrapper over
/// [`engine_move_chain`] with every plugin / override / Mode-2 arg at its "absent" default — the minimal
/// path a native `evolmoves mcmc` invocation needs before the full options-spec / `buildAnalysisConfig`
/// port (N4–N7).  `w_*` are the per-move selection weights (0 ⇒ that move off).
#[allow(clippy::too_many_arguments)]
pub fn run_mcmc_minimal(
    d: &HistoryData, q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64, seed: u32, n: usize,
    w_tree_scale: f64, w_branch_slide: f64, w_align_branch: f64, w_align_node: f64,
    w_align_subtree: f64, w_prune_graft: f64, w_reattach_mtm: f64,
    // `--sample-indel` (TKF92 λ/μ/r resampling): the λ-prior rate `h` (`<= 0` ⇒ the indel move is OFF ⇒
    // `None`, byte-identical to the pre-indel path) + the three per-axis selection weights.
    indel_prior_h: f64, w_indel_kappa: f64, w_indel_rate: f64, w_indel_r: f64,
    // `--bl-prior-rate`: iid Exp(rate) per-branch length prior folded into the accept (`<= 0` ⇒ absent).
    bl_prior_rate: f64,
) -> MoveChainOut {
    // Base (no mixture, no GTR) corner of the general native entry.  has_gamma/has_invariable=false ⇒
    // run_mcmc_native uses SubModel::none() (== parse_sub_model_json("")) ⇒ bit-identical to the old body.
    run_mcmc_native(d, q_row_major, pi, NativeRunConfig {
        lambda, mu, r, seed, n,
        w_tree_scale, w_branch_slide, w_align_branch, w_align_node, w_align_subtree, w_prune_graft, w_reattach_mtm,
        // §X5 move weights + expansion-prob: these shims preserve the pre-wiring hardcodes (0.5 / all-0).
        w_nni: 0.0, w_nni_align: 0.0, subtree_expansion_prob: 0.5,
        reattach_attach_beta: 0.1, // likelihood attach β=0.1 — the N3 native-binary mcmc default (NOT the serde default 0.0=uniform)
        target_ess: None, ess_metric: "alignment".to_string(), ess_check_interval: 50, ess_min_samples: 50, // A2: no auto-stop in the shims
        w_prune_graft_align: 0.0, w_slice_branch: 0.0, w_slide_node: 0.0, w_slide_node_align: 0.0,
        indel_prior_h, indel_kappa_max: 1.0, w_indel_kappa, w_indel_rate, w_indel_r, bl_prior_rate,
        beta_power: 1.0, temperature_sub: 1.0, temperature_indel: 1.0, // F4.4 — legacy wrapper: no tempering (byte-neutral)
        summed_out_model: None, align_aux_uniform: false, final_target_sub: None, w_resample_ancestral: 0.0, ancestral_onhp: false, record_state_keys: false, state_key_branch_bin_edges: Vec::new(), record_proposals: false, record_attach_selections: false, record_move_obs: false, adapt_json: String::new(), // CO-5 S40/S37: legacy wrappers never use --summed-out-msa / --adapt-weights
        has_gamma: false, gamma_k: 0, w_gamma_alpha: 0.0, gamma_alpha_sigma: 0.0, gamma_alpha_prior_rate: 0.0,
        has_invariable: false, w_pinv: 0.0, p_inv_sigma: 0.0, beta_a: 0.0, beta_b: 0.0,
        gtr: None,
        gy94: None,
        raser: None,
        mutsel: None,
        site_omega: None,
        mutsel_sites: None,
        branch_omega: None,
        branch_site_omega: None,
        partition: None,
        cat: None,
        cmixture: None,
        indel_off: false,
        mixfrag: None,
        mixdom_term: None,
        trait_json: String::new(),
        mode2_json: String::new(),
        record_trace: false, // §I1-WIRE — legacy wrapper: no trace (byte-neutral)
        thinning: 1,
        burn_in: 0,
        gaps_as_missing: false, // §A2 — legacy wrapper: ordinary gaps-absent parse (byte-neutral)
        extended_obs: false,    // legacy wrapper: canonical residues only ⇒ the legacy empty obs-table
        alphabet: Vec::new(),
        resume_rng_hex: None, // §I3 — legacy wrapper: fresh run (no resume)
        resume_iter: 0,
        resume_indel_sigma: None,
        resume_indel_window: None,
        resume_sub_mix: None,
        resume_gtr: None,
        resume_extra: None,
        resume_adapt: None,
        resume_mixdom: None,
        resume_mode2: None,
        // S30/S31/S35 new NRC fields — set EXPLICITLY (derive-Default gives the wrong type-zeros; see the NB on
        // NativeRunConfig).  Values = the serde defaults = the pre-wiring run_mcmc_native hardcodes ⇒ byte-identical.
        band_width: f64::INFINITY, forward_memory_budget: None, time_grid: None, realign_branch_pick: String::new(), local_envelope: false, minimal_realign_envelope: false, realign_only_when_necessary: true,
        scale_bound: 0.1, max_internal_seq_len_ratio: 2.0, max_seq_length: f64::INFINITY, max_branch_length: f64::INFINITY,
        pendant_tries: 4, pendant_sigma: 0.0, slide_reach: f64::INFINITY, slide_decay: 1.0, slice_width: 1.0, slice_steps: 10,
        w_batch_reattach: 0.0, w_tkfdp_topology: 0.0, bmtr_defer_pendant: false, bmtr_candidates: 32, bmtr_external: "carried".to_string(), bmtr_reach: f64::INFINITY,
        bmtr_realign: true, bmtr_beta: 0.1,
        site_nu: None, // S34 RASER per-site — base-TKF92 shim ⇒ off
        tkfdp_json: None, // S32 cap-2 TKF-DP — base-TKF92 shim ⇒ off
    })
}

/// §N7 native-CLI config struct — the single `(opts → engine)` payload the native `evolmoves mcmc` path
/// assembles, subsuming the `run_mcmc_minimal*` scaffold (Phase-2 cleanup #11).  [`run_mcmc_native`] is the
/// one entry; `run_mcmc_minimal{,_mix,_gamma}` are thin shims that fill it (each bit-identical to its old
/// body BY CONSTRUCTION — same SubModel per branch, same `gtr:None`).  `Deserialize` + `#[serde(default)]`
/// so the wasm boundary (`engine_run_mcmc_native`) can send one JSON (missing field ⇒ Default; callers send
/// the full config).  Carries only the FIXED-INIT families so far (base + folded +Γ/+I mixture + GTR — none
/// of which draw rng beyond the +Γ/+I `sampleInitial`); future families (codon/plugins/Mode-2) add fields.
/// serde default for `NativeRunConfig::subtree_expansion_prob` (the SampleSubtree expansion prob) — 0.5,
/// the TS `--expansion-prob` default + the value `run_mcmc_native` hardcoded before this field existed.
/// (The `#[derive(Default)]` f64 default would be 0.0; this keeps the DESERIALIZE path at 0.5.  No
/// `..Default::default()` consumer exists, so the derive's 0.0 is never used — all literals set it.)
pub(crate) fn nrc_half() -> f64 { 0.5 }
pub(crate) fn nrc_one() -> f64 { 1.0 } // F4.4 betaPower default (no tempering)
// reattachMtm attach-selection β.  The ENGINE default is `0.0 ⇒ None` (UNIFORM attach) — matching the
// pre-port hardcode AND the engine-logsub `engine_run_mcmc_native` cfgs (which omit this field and compare
// to `runMCMC {reattachAttach:'uniform'}`).  The LIKELIHOOD-attach β=0.1 that a DEFAULT CLI run uses
// (run-analysis.ts:1591) is set EXPLICITLY by the native-binary mcmc handler (`--reattach-attach likelihood`
// default) + the `run_mcmc_minimal*` shims (literal 0.1, the N3 native-binary default).  `≤0 ⇒ None`.
// Serde default == derive-Default (both 0.0) ⇒ no footgun for `..Default::default()` consumers.
pub(crate) fn nrc_attach_beta() -> f64 { 0.0 }
// S30/S31 native-CLI config knobs: serde defaults = the TS options-spec defaults.  ⚠ Each is a FOOTGUN for the
// three `..Default::default()` sites (derive-Default differs): band_width/max_seq_length/max_branch_length/
// slide_reach derive to 0.0 (⇒ zero-width band / zero caps — must be INF), realign_only derive false (must be
// true), max_internal_seq_len_ratio derive 0.0 (must be 2.0), scale_bound derive 0.0 (must be 0.1), pendant_tries
// 0 (must be 4), slice_steps 0 (must be 10), slide_decay/slice_width 0.0 (must be 1.0).  The `..Default` sites set
// them explicitly (like beta_power).  pendant_sigma IS derive-Default-safe (0.0 is the RAW --pendant-sigma default,
// coerced 0.0⇒1.0 at use in run_mcmc_native, mirroring reattach_attach_beta).
pub(crate) fn nrc_inf() -> f64 { f64::INFINITY }
pub(crate) fn nrc_true() -> bool { true }
pub(crate) fn nrc_scale_bound() -> f64 { 0.1 }
pub(crate) fn nrc_two() -> f64 { 2.0 }
pub(crate) fn nrc_four() -> usize { 4 }
pub(crate) fn nrc_ten_usize() -> usize { 10 }
// S37 adapt-weights (--adapt-weights): TS run-analysis defaults — objective 'esjd', interval 200, gain 0.4.
/// ★ **W2-1 — skip a `+∞` f64 when serialising, because JSON cannot encode infinity.**
///
/// `serde_json` writes a non-finite `f64` as `null`, and `null` is NOT a valid `f64` on the way back — so
/// a config containing `band_width: ∞` (the PRODUCTION default: this repo's standing rule is to run the
/// FULL envelope) serialised to something the engine then refuses to load.
///
/// ★ The fix matches the convention the TS callers already use, stated in
/// `ts/experiments/engine-vs-ts-bench.ts:118`: *"band_width / max_seq_length / max_branch_length are
/// OMITTED so serde supplies +Infinity (JSON can't encode it)"*.  Omitting is therefore not a workaround —
/// it is the existing wire contract, and `--dump-engine-config` was the thing not following it.
///
/// ⛔ **Only `+∞` may be skipped, and that is a correctness condition, not tidiness.** Skipping is sound
/// exactly because the field's `#[serde(default = …)]` supplies `+∞` when absent, so absent and `+∞` mean
/// the same thing.  A `-∞` or `NaN` means something DIFFERENT, has no absent-form, and must NOT be
/// silently turned into `+∞` — those still serialise to `null` and still fail loudly on the way back,
/// which is the right outcome for a value the engine should never have held.
/// serde: a `false` bool is OMITTED, so an opt-in recording flag leaves the dumped engine question
/// byte-unchanged for every run that does not ask for it.
pub(crate) fn skip_false(b: &bool) -> bool { !*b }

pub(crate) fn skip_positive_infinity(v: &f64) -> bool {
    v.is_infinite() && v.is_sign_positive()
}

pub(crate) fn nrc_adapt_objective() -> String { "esjd".to_string() }
pub(crate) fn nrc_adapt_interval() -> usize { 200 }
pub(crate) fn nrc_adapt_gain() -> f64 { 0.4 }

#[derive(serde::Serialize, serde::Deserialize, Default, Clone)]
#[serde(default)]
pub struct NativeRunConfig {
    pub lambda: f64,
    pub mu: f64,
    pub r: f64,
    pub seed: u32,
    pub n: usize,
    pub w_tree_scale: f64,
    pub w_branch_slide: f64,
    pub w_align_branch: f64,
    pub w_align_node: f64,
    pub w_align_subtree: f64,
    pub w_prune_graft: f64,
    pub w_reattach_mtm: f64,
    // reattachMtm attach-selection β (TS `--reattach-attach likelihood --reattach-attach-beta`).  `≤0 ⇒ None`
    // (UNIFORM attach) — the serde+derive default (see `nrc_attach_beta`); the native-binary mcmc handler +
    // the shims set 0.1 explicitly (the CLI default).
    #[serde(default = "nrc_attach_beta")] pub reattach_attach_beta: f64,
    // §X5 move weights + the SampleSubtree expansion prob — previously hardcoded (0.5 / 0.0,0.0 / "") in the
    // `EngineState::new` call below (so native `mcmc` could not run nni/nniAlign/SPRA/sliceBranch/slideNode/
    // slideNodeAlign nor set expansionProb ≠ 0.5).  Defaults (0.0 / 0.5) ⇒ byte-identical to the pre-wiring path.
    // w_nni/w_nni_align are positional args; the SPRA/slice/slide weights ride inside the x5_json channel.
    #[serde(default)] pub w_nni: f64,
    #[serde(default)] pub w_nni_align: f64,
    #[serde(default = "nrc_half")] pub subtree_expansion_prob: f64,
    #[serde(default)] pub w_prune_graft_align: f64,
    #[serde(default)] pub w_slice_branch: f64,
    #[serde(default)] pub w_slide_node: f64,
    #[serde(default)] pub w_slide_node_align: f64,
    // S30 envelopes + S31 move-tuning scalars (native-CLI config knobs; engine §X1-X3 + the move caps already
    // bit-identical-gated — these just thread the CLI flag → the EngineState::new positional args / x5_json that
    // run_mcmc_native hardcoded).  serde defaults = the TS options-spec defaults ⇒ a JSON omitting them (incl.
    // the engine-logsub shims' `..Default::default()`) runs the pre-wiring full-envelope path byte-identically.
    #[serde(skip_serializing_if = "skip_positive_infinity", default = "nrc_inf")] pub band_width: f64,
    /// ★ S30 `--forward-memory-budget`: a CELL COUNT.  `∞` (the default) builds the full forward
    /// matrix and is BYTE-IDENTICAL to the pre-budget engine; a FINITE value selects the linear-strip
    /// forward + traceback, which is a DIFFERENT forward OBJECT (the reference's
    /// `LinearSpaceBackedForward` throws on any interior M/I/D read).
    /// ⚠ Same `+∞`-omitted wire convention as `band_width`: JSON cannot encode infinity, so an absent
    /// key MEANS `∞` and every TS caller omits it rather than writing `null`.
    /// ⛔⛔ `Option`, NOT an `f64` with an ∞ default — and that is a CORRECTION, not a preference.
    /// Shipped as a plain `f64` it joined the four fields whose DERIVE-Default differs from their serde
    /// default, and `NativeRunConfig` has **104 `..Default::default()` consumers**, two of them
    /// PRODUCTION (`marginal_likelihood.rs`, `analysis/calibrate_weights.rs`).  Those got `0.0`, which
    /// is FINITE ⇒ the linear-strip forward ⇒ a DIFFERENT CHAIN.  ✔ Measured: `marginal-likelihood`
    /// moved ~0.72 nats against the reference.
    /// ⚠ `0` could not be made to mean "unlimited" instead, because the reference treats a budget of 0
    /// as a REAL (tiny) budget — ✔ measured, `--forward-memory-budget 0` moves the chain on BOTH tiers
    /// and they agree — so the sentinel had to be ABSENCE.  `None` ⇒ full matrix; `Some(b)` with finite
    /// `b` ⇒ the linear-strip path.  Absent on the wire is the same omission convention `band_width`
    /// uses for ∞, so every TS caller is unchanged.
    #[serde(skip_serializing_if = "Option::is_none", default)] pub forward_memory_budget: Option<f64>,
    /// F5.10 `--tabulate-time-grid`: the branch-length grid both time-dependent likelihood factors
    /// are read off.  ⛔ `Option`, NOT a bare `Vec` with a serde default — a derive-Default `Vec`
    /// is EMPTY, and an empty grid would panic in `snap_to`'s `points[0]`; this is the sibling of
    /// the `forward_memory_budget: f64 -> Option<f64>` repair recorded at `SERIALISED_FIELD_COUNT`,
    /// where a finite derive-Default silently re-targeted two subcommands.  `None` = no tabulation.
    #[serde(skip_serializing_if = "Option::is_none", default)] pub time_grid: Option<Vec<f64>>,
    /// How a realign move chooses its branch: `"uniform"` (default, bit-identical to every chain
    /// before this field existed), `"survival"` (∝ `exp(−μt)`) or `"opportunity"` (∝ `1−exp(−μt)`).
    ///
    /// ⛔ A non-uniform weight needs NO Hastings term, and the reason is narrow: it is a function of
    /// BRANCH LENGTHS, which no realign move changes, so the selection density cancels exactly.  See
    /// [`crate::engine::align::BranchPick`].  ⚠ Opt-in until the ESS/sec measurement is taken — this
    /// estate judges a move-proposal change on ESS/sec or RFdist/sec, never moves/sec.
    #[serde(default)] pub realign_branch_pick: String,
    #[serde(default)] pub local_envelope: bool,
    #[serde(default)] pub minimal_realign_envelope: bool,
    #[serde(default = "nrc_true")] pub realign_only_when_necessary: bool,
    #[serde(default = "nrc_scale_bound")] pub scale_bound: f64,
    #[serde(default = "nrc_two")] pub max_internal_seq_len_ratio: f64,
    #[serde(skip_serializing_if = "skip_positive_infinity", default = "nrc_inf")] pub max_seq_length: f64,
    #[serde(skip_serializing_if = "skip_positive_infinity", default = "nrc_inf")] pub max_branch_length: f64,
    #[serde(default = "nrc_four")] pub pendant_tries: usize,
    #[serde(default)] pub pendant_sigma: f64, // RAW --pendant-sigma default 0.0; coerced 0.0⇒1.0 at use (DEFAULT_PENDANT_SIGMA)
    #[serde(skip_serializing_if = "skip_positive_infinity", default = "nrc_inf")] pub slide_reach: f64,
    #[serde(default = "nrc_one")] pub slide_decay: f64,
    #[serde(default = "nrc_one")] pub slice_width: f64,
    #[serde(default = "nrc_ten_usize")] pub slice_steps: usize,
    // S35 BMTR (batchReattachMTM, MT=116): the X5Cfg already carries these — these NRC fields just let the native
    // mcmc handler set them (defaults reuse the engine-private x5_bmtr_* fns ⇒ the x5_json the engine reads).
    #[serde(default)] pub w_batch_reattach: f64,
    /// `\secref{cat-topology}` tkfdpTopology (MT = 118) — co-sample the TREE jointly with the
    /// alignment and the DP site-class partition.  TS `--weight-cat-topology` / `--weight-tkfdp-topology`
    /// (ONE move, two flags: the CAT and the TKF-DP owner each reach it).
    ///
    /// ⚠ Only the CAT variant is wired: it needs an `onHistoryProposed` repair term, and the engine's
    /// TKF-DP half additionally needs `repair_bookkeeping`/`annealed_repair`, which are ✔ MEASURED absent.
    /// With no CAT resident the move cannot run and the CLI refuses the flag by name.
    /// 0.0 ⇒ absent ⇒ byte-identical.
    #[serde(default)] pub w_tkfdp_topology: f64,
    /// M3b `--bmtr-defer-pendant` (`\secref{deferredpendant}`): the Rao-Blackwellised deferred-pendant
    /// BMTR variant.  `false` (the default) ⇒ the sampled-pendant path ⇒ byte-identical.
    #[serde(default)] pub bmtr_defer_pendant: bool,
    #[serde(default = "x5_bmtr_n")] pub bmtr_candidates: usize,
    #[serde(default = "x5_bmtr_ext")] pub bmtr_external: String,
    #[serde(skip_serializing_if = "skip_positive_infinity", default = "x5_inf")] pub bmtr_reach: f64,
    #[serde(default = "x5_true")] pub bmtr_realign: bool,
    #[serde(default = "x5_bmtr_beta")] pub bmtr_beta: f64,
    pub indel_prior_h: f64,
    /// `--indel-kappa-max`: upper bound of the `U(0,k)` prior on κ=λ/μ (0<k≤1).  Consumed as `<= 0.0 ⇒ 1.0`
    /// (the full natural support ⇒ byte-identical) — so an unset field (serde `#[serde(default)]`/`Default`
    /// ⇒ 0.0, a wasm-JSON caller that omits it, or a `..Default::default()` literal) is byte-neutral; the
    /// native mcmc command sets the (validated 0<k≤1) flag value.  Mirrors the `indel_prior_h > 0.0` convention.
    pub indel_kappa_max: f64,
    pub w_indel_kappa: f64,
    pub w_indel_rate: f64,
    pub w_indel_r: f64,
    pub bl_prior_rate: f64,
    // F4.4 betaPower (stepping-stone / power-posterior): the likelihood exponent β∈[0,1].  The SERDE default
    // (a JSON config omitting it) is `nrc_one` = 1.0 ⇒ `temper(1,·)` identity ⇒ byte-identical to the
    // pre-betaPower native run.  ⚠ FOOTGUN: the `#[derive(Default)]` default is `f64::default()` = **0.0**
    // (NOT 1.0) — and β=0 ZEROES the likelihood (prior-only chains).  So any `NativeRunConfig { … ..Default::
    // default() }` construction MUST set `beta_power: 1.0` explicitly (or run a β=0 chain by accident).
    #[serde(default = "nrc_one")] pub beta_power: f64,
    // C2b replica MC³: this rung's two-axis temperatures.  `#[derive(Default)]` gives 0.0 ⇒ the run_mcmc_native
    // fold treats `≤ 0.0` as 1.0 (untempered) so `..Default::default()` consumers + the non-replica mcmc path
    // stay byte-identical; the replica driver sets them explicitly per rung (cold rung = 1.0/1.0).
    #[serde(default = "nrc_one")] pub temperature_sub: f64,
    #[serde(default = "nrc_one")] pub temperature_indel: f64,
    // CO-5 S40 --summed-out-msa: the summed-out-MSA target (CO-3) rides the x5 channel. `summed_out_model`
    // = 0 fixed-pairhmm / 1 tkf92-identity (None ⇒ absent ⇒ byte-identical); `w_resample_ancestral` = the
    // resampleAncestral MH op weight (0 ⇒ off).  run_mcmc_native folds both into the x5_json.
    #[serde(default)] pub summed_out_model: Option<u8>,
    /// `--align-aux uniform`: use the COMBINATORIAL uniform-matches alignment nuisance instead of
    /// the model-based `tkf92` one.  ⚠ A plain `bool` is safe HERE, unlike `forward_memory_budget`
    /// (whose derive-Default `0.0` was a FINITE budget and silently re-targeted two subcommands):
    /// derive-Default `false` IS the reference's own default (`opts.alignAux ?? 'tkf92'`), so an
    /// absent field means exactly what it has always meant.
    /// ★ It also SKIPS when false, so the serialised question is byte-UNCHANGED for every run that
    /// does not ask for the uniform auxiliary — which keeps W2-1's `SERIALISED_FIELD_COUNT` at 108
    /// rather than moving it.  That guard fired on the first build here, and the right response was
    /// to ask why the count moved (a bare `bool` always serialises) rather than to bump the literal.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub align_aux_uniform: bool,
    /// T2.2 `--final-target`: the dense single-class SWAP substitution model `(q_row_major, pi)` used for the
    /// ACCEPT/weight target (the PROPOSAL/realign keeps the `-m` `scorer_q`).  `None` ⇒ byte-identical plain
    /// `-m` run.  `run_mcmc_native` overrides `s.q`/`s.pi` + sets `final_target` after `EngineState::new`
    /// (mirroring the GTR-resume override); serde-default so a wasm-JSON caller that omits it is byte-neutral.
    #[serde(default)] pub final_target_sub: Option<(Vec<f64>, Vec<f64>)>,
    #[serde(default)] pub w_resample_ancestral: f64,
    /// §A2 INC-4 — the STANDALONE ancestral `onHistoryProposed` plain hook (the reattachMtm K=1 redraw of
    /// `ancestral.sequences` on the selected candidate; `logHR = 0`).
    ///
    /// ⛔ **Added at the config boundary 2026-12-02 because the capability had NO surviving entry point.**
    /// ✔ MEASURED: the flag is read only from the raw `x5_json` (`engine/adapt.rs`), the native CLI never
    /// sets it, and `NativeRunConfig` did not carry it — so the ONLY driver that could reach §A2 INC-4 was
    /// `engine-logsub-parity`'s hand-built `x5_json`, which dies with TypeScript.  Under **D-C** ("no
    /// capability losses") a feature reachable solely from a retiring test tier is a loss waiting to
    /// happen.  `false` ⇒ the key is OMITTED from `x5_json` ⇒ byte-identical.
    #[serde(default)] pub ancestral_onhp: bool,
    /// W5-18 — record the LUMPED STATE KEY of the initial state and of the state after every
    /// ACCEPTED move, for the flux-balance gates (`analysis::state_lumping`).
    ///
    /// ⛔ OFF by default and read nowhere else: it costs a `build_msa` per accepted move, which is
    /// far too expensive for a production chain.  ⚠ Only ACCEPTED moves are recorded, because a
    /// rejected move is a self-loop and flux balance counts transitions `i→j` with `i ≠ j`.
    ///
    /// ⚠ The lumping takes leaf-set = DEGREE-1 nodes and leaf-order = those nodes sorted by ID,
    /// where the reference sorts leaf NAMES.  The two agree only on a fixture whose names sort like
    /// its ids — a FIXTURE obligation, stated here because it is invisible at the call site.
    #[serde(default)] pub record_state_keys: bool,
    /// ★★ W5 `_stat_db_mixed_labeled_brlen` — APPEND the branch-length-bin projection to each lumped
    /// state key, so the key is `state_key :: branch_length_bin_key`.
    ///
    /// ⛔ **Why a second projection exists at all, measured rather than argued.**  In the
    /// `(topology, alignment)` lumping alone, `treeScale` and `branchSlide` are STRUCTURALLY
    /// INVISIBLE: neither changes topology or alignment, so every one of their accepts is a
    /// SELF-LOOP and flux balance — which counts `i→j` with `i ≠ j` — has nothing to assess.
    /// ✔ MEASURED on a 700 k mixed chain: ZERO non-self transitions for both, over 33 363 and
    /// 32 109 accepts.  With the bins appended they have a state to move between.
    ///
    /// ⚠ It is a strictly FINER lumping, so pairs are thinner at a given chain length — the bound
    /// and the chain length must be re-derived for it, not inherited from the coarse key.
    ///
    /// ⚠ The EDGE LIST is the instrument's RESOLUTION and is carried here rather than hidden in a
    /// constant, because it is a statistical decision: a finer grid enlarges the lumped state space,
    /// so pairs thin out and `|ln(a/b)|` gets noisier at a given chain length.  ✔ MEASURED — the
    /// reference's seven bins give 206 640 distinct keys on a 4-taxon 6-column fixture and 14 825 on
    /// the 3-leaf binary one, and at neither does a branch-length mover clear a 30-count floor.
    ///
    /// EMPTY ⇒ off ⇒ the key is unchanged ⇒ every existing flux cell is byte-identical.
    #[serde(default)] pub state_key_branch_bin_edges: Vec<f64>,
    /// ★★ W5-57 (port-debt H-9) — arm the PROPOSAL-level recorder.  Off ⇒ the recorder is a bool test
    /// inside the mover and `proposal_rows` is empty ⇒ byte-identical.  See `proposal_rows`.
    #[serde(default)] pub record_proposals: bool,
    /// `--nn-log-trajectories` (EvolBrew 0D) — record each reattach-family move's FORWARD
    /// attachment selection into [`crate::engine::MoveChainOut::attach_selections`].
    ///
    /// ⛔ ITS OWN FLAG, not a rider on `record_proposals`: that channel records lumped STATE KEYS
    /// for `align_subtree_move` (W5-57 / port-debt H-9), where this one records the candidate branch
    /// set and its selection logits out of the reattach family.  Different data, different movers.
    ///
    /// ⚠ `skip_serializing_if` so an ordinary run's `--dump-engine-config` output is byte-UNCHANGED
    /// and W2-1's `SERIALISED_FIELD_COUNT` does not move — the `--align-aux uniform` lesson, where a
    /// bare `bool` always serialises and silently changed the dumped question for every run.
    #[serde(default, skip_serializing_if = "skip_false")] pub record_attach_selections: bool,
    /// `--diagnostics-json` — accumulate the per-move-type OBSERVATIONS the reference's `moves[]`
    /// profile reports: `sumEsjd` over every proposal, and `sumRfJump` / `topoChanges` over every
    /// ACCEPTED topology move.
    ///
    /// ⛔ THE WALL-CLOCK HALF OF THAT PROFILE IS DELIBERATELY NOT HERE.  `run_mcmc_native_with_stop`
    /// states the kernel-clock firewall as an absolute, and the harder fact under it is the TARGET:
    /// this engine ships as the `wasm32-unknown-unknown` cdylib, where std has no monotonic clock
    /// and this repo carries no shim.  Timing is a BOUNDARY concern — see
    /// `run_mcmc_native_observed`, which lets the `[[bin]]` hold the clock exactly as
    /// `--max-seconds` already does.
    #[serde(default, skip_serializing_if = "skip_false")] pub record_move_obs: bool,
    // CO-5 S37 --adapt-weights: the §X4a/b/c adaptive-move-weight controller config, as the `adapt_json`
    // AdaptCfg ({objective, interval, gain0, count0, raw_weights:[(code,m_i)], class_weights:[(code,C)]}).
    // Empty ⇒ absent ⇒ byte-identical.  run_mcmc_native passes it verbatim to EngineState::new.  ★ The native
    // CLI DEFAULT is class_weight_topology=3, so main.rs emits the §X4c RAW-m_i/C-class split (not effective
    // weights — the L6 non-associativity landmine: reweighting effective weights ULP-desyncs selection).
    #[serde(default)] pub adapt_json: String,
    // Folded rate mixture (+Γ / +I) — the two sampleInitial-drawing modifiers (α ~ Exp, p_inv ~ Beta).
    pub has_gamma: bool,
    pub gamma_k: usize,
    pub w_gamma_alpha: f64,
    pub gamma_alpha_sigma: f64,
    pub gamma_alpha_prior_rate: f64,
    pub has_invariable: bool,
    pub w_pinv: f64,
    pub p_inv_sigma: f64,
    pub beta_a: f64,
    pub beta_b: f64,
    // GTR substitution owner (`--gtr`): the resident exch/freq (fixed init from gtr_params_from_rate_matrix)
    // + block-Gibbs move config.  `None` ⇒ no GTR (the resident q/pi stay the input dense model).
    pub gtr: Option<GtrModelWire>,
    // GY94 codon substitution owner (`--sample-gy-omega`): ω/κ (fixed init, no rng draw) + the 61 codon
    // freqs (STANDARD_CODON_ORDER) + the ω/κ slide config.  `None` ⇒ no GY94.  Mutually exclusive with gtr
    // (the engine asserts n_sub_owners ≤ 1).
    pub gy94: Option<Gy94ModelWire>,
    // RASER covarion/heterotachy owner (`--sample-raser`): the base DNA/protein Q/π + m hidden rate classes
    // + ν/α (fixed init, no rng draw) + the ν/α slides.  `None` ⇒ no RASER.  Global scalars ⇒ composes with
    // align/topology; mutually exclusive with the other substitution owners.
    pub raser: Option<RaserModelWire>,
    // MutSel mechanistic codon owner (`--sample-mutsel`): per-AA (or per-codon) fitness (fixed init all-zero,
    // no rng draw) + HKY κ + nucleotide freqs + the fitness/κ slides.  `None` ⇒ no MutSel.  Mutually exclusive
    // with the other substitution owners; FIXED alignment.
    pub mutsel: Option<MutSelModelWire>,
    // codon-site-ω (FUBAR) owner (`--sample-site-omega`): a per-column ω-class over a FIXED GY94 ω-grid +
    // conjugate Dirichlet weights + per-column z-map (empty init, no rng draw) + the two Gibbs ops
    // (reassign + weight).  `None` ⇒ no site-ω.  CODON owner (mutually exclusive with the others); FIXED
    // alignment (z is column-keyed).
    pub site_omega: Option<SiteOmegaWire>,
    // MutSel-sites / MutSel-CAT owner (`--sample-mutsel-sites K`): a per-column class over K SAMPLED
    // amino-acid fitness profiles + conjugate Dirichlet weights + per-column z-map (empty init, no rng
    // draw) + three ops (reassign + weight + per-class fitness slide).  `None` ⇒ no MutSel-sites.  CODON
    // owner (mutually exclusive); FIXED alignment (z column-keyed).
    pub mutsel_sites: Option<MutSelSitesWire>,
    // branch-ω (PAML two-ratio branch model) owner (`--branch-omega`): per-BRANCH GY94 dispatch — foreground
    // clade carries its own ω (class 1), background ω (class 0); C per-class ω's (fixed init, no rng draw) +
    // per-class log-RW slides.  `fg_set` is the resolved foreground branch pairs.  `None` ⇒ no branch-ω.
    // CODON owner (mutually exclusive); FIXED topology (z is topology-keyed via the fg clade).
    pub branch_omega: Option<BranchOmegaWire>,
    // branch-SITE ω (Yang-Nielsen model A) owner (`--branch-site-omega`): the site×branch 4-class mixture —
    // a per-COLUMN class (z-map) × a per-BRANCH foreground dispatch (fg_set), three GY94 generators Q(ω0)/
    // Q(1)/Q(ω2).  reassign + weight Gibbs + ω0/ω2 slides.  `None` ⇒ no branch-site-ω.  CODON owner (mutually
    // exclusive); FIXED alignment (moving deferred) + FIXED topology (both z axes are keyed to the start state).
    pub branch_site_omega: Option<BranchSiteOmegaWire>,
    // partitioned-model owner (`--partition`): a GIVEN per-column category label (codon-position / ranges) →
    // per-category relative rate (`linked-rate`, the shared base Q scaled) or own GTR (`unlinked-gtr`).  The
    // `labels` are resolved NATIVELY (`partition_labels`, in build_msa column order).  `None` ⇒ no partition.
    // Any-alphabet substitution OWNER (mutually exclusive); FIXED alignment (labels column-keyed).
    pub partition: Option<PartitionWire>,
    // CAT (PhyloBayes DP site-profile mixture) owner (`--sample-cat`): a per-column latent class over a
    // GROWABLE set of F81/Poisson (CAT-Poisson) or shared-exchangeability (CAT-GTR) profiles; Neal Alg-8
    // reassignment + α slice-sampler + profile/ρ Dirichlet-RW.  Starts from one seeded class (NO rng draw).
    // `None` ⇒ no CAT.  Any-alphabet substitution OWNER (mutually exclusive).  (Moving-alignment co-sampling
    // — the CLI default — is the separately-§A2-gated repair the move loop drives; not forced off here.)
    pub cat: Option<CatWire>,
    // C-mixture (LG+C-style IMMUTABLE site-class profile mixture) owner (`--sample-cmixture`): a FIXED-K
    // profile mixture (weights + per-class π^(c) + shared exchangeabilities ρ) resampled by the data-informed
    // Holmes-Rubin block-Gibbs (weights / profiles / exch).  Seeded from a BlockyRateMatrix `-m` model.
    // `None` ⇒ no C-mixture.  Any-alphabet substitution OWNER (mutually exclusive); FIXED alignment.
    pub cmixture: Option<CMixtureWire>,
    // Electric Monk (`--electric-monk`): the indel factor is CONSTANT ZERO (IndelFactor::ConstantZero ⇒
    // logIndel ≡ 0) — a fixed-alignment, pure-Felsenstein profile.  `false` ⇒ ordinary TKF92/MixFrag indel.
    // Owns the INDEL factor (mutually exclusive with MixFrag).  Disables realigning moves (CLI-side).
    #[serde(default)]
    pub indel_off: bool,
    // MixFrag fragment-mixture indel owner (`--mixfrag [file]` fixed / `--sample-mixfrag [file]` sampled): the
    // indel TARGET factor becomes IndelFactor::Override (per-fragment geometric `r_f` + weight `w_f` mixture,
    // the TKF92 λ/μ as birth/death rates) instead of base TKF92.  `sample` present ⇒ the two MH logit-slides
    // mixfragExtSlide(114)/mixfragWeightSlide(115) over the now-MUTABLE mixture; absent ⇒ FIXED mixture.
    // `None` ⇒ no MixFrag (base TKF92, unless indel_off).  Owns the INDEL factor (mutually exclusive with
    // Electric Monk); KEEPS the realigning moves; composes with `--sample-indel` (λ/μ then feed the Override,
    // r-slide auto-zeroed).  mixfrag Some takes priority over indel_off in EngineState::new.
    pub mixfrag: Option<MixFragWire>,
    // MixDom generalised Phylo-HMM owner (`--mixdom` ordered / `--sample-mixdom` train) — owns BOTH the
    // substitution AND indel factors (the per-domain TKF92 × profile mixture, marginalised over per-column
    // domain assignments by the ψ-ORDERED forward).  The within-gap ordering ψ is co-sampled (resampleOrdering);
    // the 6 train move weights (w_freq/w_exch/w_indel_kappa/w_indel_rate/w_nu/w_kappa_main; absent ⇒ 0 ⇒ ordered,
    // 1 ⇒ --sample-mixdom) drive the data-informed param moves.  `None` ⇒ no MixDom.  Mutually exclusive with
    // EVERY other substitution AND indel owner; FIXED-topology (keeps the realigning + branch-length moves).  ψ
    // is seeded by a sampleInitial whole-tree SamplePaths INSIDE EngineState::new (the native path just passes
    // Some(resident) via MixDomTermWire::to_resident).
    pub mixdom_term: Option<MixDomTermWire>,
    // S34 RASER per-site ν (--sample-raser-persite, engine #110): a per-column ν-class over a FIXED grid of
    // covarion compound generators (the FUBAR pattern, grid axis = ν) + conjugate Dirichlet weights + the two
    // Gibbs ops.  `None` ⇒ no RASER-persite.  ANY alphabet; FIXED alignment (z is column-keyed).
    pub site_nu: Option<SiteNuWire>,
    // §A1 cap-2 TKF-DP (`--sample-tkfdp`): the pre-built `tkfdp` x5 sub-object JSON (cmixture_json / partition
    // (empty = all singletons) / potts_slot / alpha_z / sigma_h / leaf_names / weights), assembled in main.rs.
    // `None` ⇒ no TKF-DP (byte-identical).  Pushed verbatim into x5_parts in run_mcmc_native.
    #[serde(default)]
    pub tkfdp_json: Option<String>,
    // §A5 trait-CTMC (Lemey discrete-trait phylogeography) — a THIRD additive likelihood factor
    // (engine_likelihood = logSub + logIndel + traitLogLikelihood).  Carried as a TraitCfg-shaped JSON string
    // (the engine's existing `trait_json: &str` seam; `parse_trait` handles it, "" ⇒ None ⇒ byte-identical).
    // ADDITIVE: composes with any substitution/indel owner (NOT in n_sub_owners, no move-forcing); it only ADDS
    // the 4 term-ops (exch 104 / freq 105 / rate 106 / indicatorFlip 107).  trait's sampleInitial draws no rng.
    #[serde(default)]
    pub trait_json: String,
    // Mode-2 (dated time-tree) — the Mode2Wire JSON (node ages + per-edge clock rates + explicit root + the
    // TreePriorKind + per-prior params + clock config + dated-move weights).  Carried as a string (the engine's
    // existing `parse_mode2_json(&str) -> Option<Mode2State>` seam); "" ⇒ None ⇒ Mode-1 (byte-identical).  The
    // dated moves + tree-prior param-ops ride INSIDE the wire; branch lengths are DERIVED (B_n=ρ_n·(t_p−t_n)).
    #[serde(default)]
    pub mode2_json: String,
    // §I1-WIRE — native `--trace` recording config.  record_trace turns on the runner's sampled-history
    // recording (+ the per-thinned-sample trace diagnostics: iter/treeHeight/totalTreeLength/alignmentLength);
    // thinning/burn_in match TS `config.thinning ?? 1` / `config.burnIn ?? 0` (iterations).  ALL default
    // (false, 1, 0) ⇒ no recording ⇒ byte-identical to the pre-trace native path.
    #[serde(default)]
    pub record_trace: bool,
    #[serde(default = "x5_one_usize")]
    pub thinning: usize,
    #[serde(default)]
    pub burn_in: usize,
    // A2 — the hands-free `--target-ess` single-chain stop (TS runMCMC auto-stop).  When `target_ess` is Some,
    // the chain BREAKS early once the post-burn-in trace ESS (metric: alignment|topology|mixed|logL) reaches
    // the target (bounded by `n`), via the §I1 R5a-2/R5b machinery in `engine_move_chain_inner` (reached by
    // folding these into the x5 JSON below).  Defaults: None (⇒ runs the full `n`, byte-identical), metric
    // 'alignment', cadence/min 50 (TS `essCheckIntervalSamples ?? 50` / `essMinSamples ?? 50`).
    #[serde(default)] pub target_ess: Option<f64>,
    #[serde(default = "x5_alignment")] pub ess_metric: String,
    #[serde(default = "x5_fifty")] pub ess_check_interval: usize,
    #[serde(default = "x5_fifty")] pub ess_min_samples: usize,
    // §A2 Electric-Monk GAPS-AS-MISSING: the leaf observations carry the extended-alphabet WILDCARD index
    // (= A = pi.len()) at gap positions (a fully-ambiguous / missing-data residue).  `run_mcmc_native` builds
    // the matching CSR `ObsTable` (idx A → {0..A-1}; idx o<A → {o}) so the Felsenstein peel lights all base
    // states for a gap.  Single-class only (aug_dim=A); a rate mixture (+Γ/+I) is refused upstream (main.rs).
    // Default false ⇒ empty ObsTable ⇒ byte-identical to the pre-EM native path.
    #[serde(default)]
    pub gaps_as_missing: bool,
    /// The ingest decoded at least one EXTENDED-alphabet residue (an IUPAC degenerate code, or an
    /// unrecognised character mapped leniently to the full wildcard) WITHOUT gaps-as-missing — so the peel
    /// needs the same CSR `ObsTable` the gaps-as-missing path installs, to know which base states each
    /// extended index lights.  Set by the caller from `ParsedTreeMsa::uses_extended`.  Default false ⇒
    /// empty `ObsTable` ⇒ byte-identical for canonical-residue input (which is every pre-existing config:
    /// the ingest used to DROP a row containing a degenerate code, so no such run produced a number).
    #[serde(default)]
    pub extended_obs: bool,
    // The BASE alphabet tokens (single-char DNA/protein or codon strings) — needed by `gaps_as_missing` to
    // build the IUPAC `obs_expansion_table_csr` (the full extended-alphabet expansion).  Empty by default
    // (only consulted when `gaps_as_missing`); so a non-EM native/wasm run is byte-identical.
    #[serde(default)]
    pub alphabet: Vec<String>,
    // §I3 checkpoint/resume (base-TKF92 native→native).  `resume_rng_hex` = the MT state hex from a snapshot
    // (`MersenneTwister::save_state_hex`); when present the engine SEEDS the rng from it (not `new(seed)`) and
    // starts the iteration counter at `resume_iter`, continuing the exact stream/phase.  The resumed History
    // comes from the snapshot (main.rs feeds it as `d`).  Both default None/0 ⇒ a fresh run is byte-identical.
    // v1 scope = chains with NO resident sampled slots + NO adapting ops (the `sampleInitial` draw phase is a
    // no-op), so seeding the rng post-construction fully restores the state; sampled-param resume (restore the
    // resident slots + per-op moveState) is I3b, DEFERRED-BY-NAME (main.rs refuses it).
    #[serde(default)]
    pub resume_rng_hex: Option<String>,
    #[serde(default)]
    pub resume_iter: usize,
    /// §I3b — `--sample-indel` resume: the per-axis indel-slide adaptation state restored from a snapshot
    /// (step σ + the (proposed, accepted) window-since-last-adapt).  `None` ⇒ not restoring (fresh run / a
    /// non-indel resume).  The resumed λ/μ/r ride in `cfg.lambda`/`mu`/`r` (so `EngineState::new` rebuilds
    /// `cur_ll` at the drifted rates); these two restore the adaptation counters the move loop reads.
    #[serde(default)]
    pub resume_indel_sigma: Option<[f64; 3]>,
    #[serde(default)]
    pub resume_indel_window: Option<[(u32, u32); 3]>,
    /// §I3b — `--gamma`/`--invariable` resume: the drifted folded rate-mixture state `[p_inv, gamma_alpha]`.
    /// `None` ⇒ not a +Γ/+I resume.  The +Γ α-slide / +I p_inv-slide are NON-adapting (fixed σ ⇒ no window
    /// to restore), so the ONLY state is these two scalars; they are applied AFTER the (rng-drawing, then
    /// discarded) `sampleInitial` phase + a `recompute_cur_ll()` re-score.
    #[serde(default)]
    pub resume_sub_mix: Option<[f64; 2]>,
    /// §I3b — `--gtr` resume: the drifted exch/freq + the K/S adaptation state.  `None` ⇒ not a GTR resume.
    /// Applied AFTER construction — restore into the resident `GtrModel`, rebuild `q=build_gtr_q(exch,freq)`
    /// + `pi=freq`, then re-score `cur_ll`.
    #[serde(default)]
    pub resume_gtr: Option<GtrResumeState>,
    /// ★★ THE GENERIC SLOT CHANNEL on the resume wire — the serialised
    /// `{slotName: {kind, value}}` payload, routed back to whichever residents OWN those names.
    ///
    /// ⛔ **This REPLACED eight bespoke `resume_*` fields** (cat, gy94, raser, mutsel, site-ω,
    /// branch-ω, branch-site-ω, mutsel-sites).  ✔ Each was measured to carry ONLY `.sampled.*` —
    /// none ever read its resident's `adapt` group — so the retirement is behaviour-neutral, and
    /// the straight==resume byte-identity suites (`native-cli-resume-{gy94,scalar,percolumn,cat}`)
    /// are its gate.
    ///
    /// ⚠ Carries the SAMPLED half only; see `Snapshot::extra` for why the adaptation half waits on
    /// an operator-name vocabulary.  `gtr` and `mixdom` keep their bespoke fields BECAUSE their
    /// resume state genuinely includes K/S block-Gibbs adaptation.
    #[serde(default)]
    pub resume_extra: Option<String>,
    /// ★ The ADAPTATION channel's resume payload (`EngineState::capture_adapt_state`), the sibling
    /// of `resume_extra`.  Absent ⇒ every resident keeps its template adaptation ⇒ byte-identical
    /// to the pre-channel engine, which is what makes this additive.
    #[serde(default)]
    pub resume_adapt: Option<String>,
    /// §I3b — `--mixdom` / `--sample-mixdom` resume: the drifted per-domain params + ψ + K/S adaptation.
    /// `None` ⇒ not a MixDom resume.  Applied AFTER construction (which rng-seeds ψ — discarded by the
    /// snapshot rng overwrite): restore into the resident + re-score via the ORDERED forward (`q`/`pi` are the
    /// FIXED decoupled base — never rebuilt).
    #[serde(default)]
    pub resume_mixdom: Option<MixDomResumeState>,
    /// §I3b — `--time-tree` resume: the FULL drifted Mode-2 dated-tree state (node ages + clock rates + root +
    /// every tree-prior's sampled params + the structured-prior K/S adaptation).  `None` ⇒ not a dated resume.
    /// Applied AFTER construction (which rng-seeds any sampled-prior params — discarded by the snapshot rng
    /// overwrite): `*s.mode2 = restored`, re-derive branch lengths from the restored ages/rates, then re-score.
    #[serde(default)]
    pub resume_mode2: Option<Mode2ResumeState>,
}
// NB: `#[derive(Default)]` ignores the `#[serde(default = …)]` attrs and gives the raw TYPE default
// (0.0/false/""), which is WRONG for band_width/caps/realign_only/beta_power/BMTR etc.  A manual Default that
// deserialized "{}" would INFINITE-RECURSE (the container `#[serde(default)]` calls `Struct::default()`), so
// the `..Default::default()` consumers (calibrate-weights + the run_mcmc_minimal* shims) set these footgun
// fields EXPLICITLY (the long-standing `beta_power: 1.0` pattern).  A NEW NRC field whose serde default differs
// from its type default MUST be added to those sites.

/// INC-O0b cross-engine trajectory digest (Phase-2 gate-opener).  Fold the per-move trajectory of a
/// [`MoveChainOut`] into a deterministic, dependency-free 64-bit FNV-1a hex: for each move,
/// `move_type` (1 byte) ‖ `log_hr.to_bits()` (8 LE bytes, so ±∞/NaN fold as fixed patterns — no float
/// FORMATTING, unlike serde_json which maps non-finite → null) ‖ `accepted` (1 byte); then the 624-word
/// MT state (4 LE bytes each) ‖ the MT index (`usize` as u64 LE).  Pure integer ops ⇒ NO libm, NO float
/// arithmetic ⇒ bit-identical between the native binary and the wasm export BY CONSTRUCTION (both compile
/// this one fn).  Diffing the two digests over a MATCHED config proves native == wasm per-move (the audit
/// tier rests on this; today native == wasm is same-libm by construction but never tested).
pub fn trajectory_fnv1a(out: &MoveChainOut) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325; // FNV-1a 64-bit offset basis
    #[inline]
    fn fold(h: &mut u64, b: u8) {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3); // FNV-1a 64-bit prime
    }
    for rec in &out.trace {
        fold(&mut h, rec.move_type);
        for b in rec.log_hr.to_bits().to_le_bytes() { fold(&mut h, b); }
        fold(&mut h, rec.accepted as u8);
    }
    for w in &out.final_rng_state.0 {
        for b in w.to_le_bytes() { fold(&mut h, b); }
    }
    for b in (out.final_rng_state.1 as u64).to_le_bytes() { fold(&mut h, b); }
    format!("{h:016x}")
}

/// §N7 native-CLI runner — the ONE entry the native `evolmoves mcmc` path dispatches to (config-struct form
/// of `run_mcmc_minimal*`).  Builds the SubModel (base `SubModel::none()` ⇔ no mixture, else the +Γ/+I wire),
/// the GTR resident (if `cfg.gtr`), constructs `EngineState`, replays the `sampleInitial` rng-draw phase in
/// CLI registration order (gamma BEFORE invariable; GTR draws nothing), and runs `engine_move_chain_inner`.
/// Bit-identical to a REAL `runMCMC` (no resumeExtra) for the carried families.
#[allow(clippy::too_many_arguments)]
pub fn run_mcmc_native(d: &HistoryData, q_row_major: &[f64], pi: &[f64], cfg: NativeRunConfig) -> MoveChainOut {
    run_mcmc_native_with_stop(d, q_row_major, pi, cfg, None)
}

/// The chain, with the ONE caller-driven early stop — the Rust twin of TS `MCMCConfig.shouldStop`.
///
/// ⛔⛔ **THE KERNEL OWNS NO WALL CLOCK, AND THAT IS WHY THIS IS A CALLBACK AND NOT A CONFIG FIELD.**
/// `ts/run-controls.ts` states the contract for the reference and it binds this engine identically: a
/// `Date.now()` / `Instant::now()` inside the chain is a hidden, machine- and host-dependent input that
/// breaks the WASM-everywhere bit-exact reproducibility the audit tier rests on, and makes the same
/// seed take a different path on the CLI than in the browser.  TS enforces it with
/// `kernel-firewall-guard.test.ts`; on this side the equivalent fact is that `rust/src/engine/`
/// contains no `Instant::now` outside `#[cfg(test)]`.
///
/// ⇒ `--max-seconds` is therefore a BOUNDARY concern: the native `[[bin]]` reads the clock and hands in
/// a predicate, exactly as `run-analysis.ts` converts `--max-seconds` into `shouldStop` via
/// `wallClockShouldStop`.  ⚠ Putting `max_wall_clock_seconds` on `NativeRunConfig` would have been the
/// obvious implementation and is precisely what the firewall forbids — the config crosses the wasm
/// boundary, so a clock read behind it would run in the browser tier too.
///
/// ⚠ It is a PARAMETER, consumed immediately, not a stored closure: the no-closures HARD RULE targets
/// buried configuration, and this captures no run parameter that anyone needs to read back, serialize
/// or marshal.  `None` ⇒ byte-identical to a run without it (the check is a nullable test per iteration
/// and nothing else moves), which is why every existing caller keeps the old signature.
///
/// Semantics are TS's, position for position (`mcmc-runner.ts:4552`): the predicate is checked at the
/// TOP of the loop body, BEFORE the iteration is committed, and a true answer sets
/// `stopped_reason = "cancelled"` and breaks — so the stopped iteration is NOT counted and runs no
/// move.  `iterations` is derived as `trace.len()`, so that falls out rather than being bookkept.
pub fn run_mcmc_native_with_stop(
    d: &HistoryData,
    q_row_major: &[f64],
    pi: &[f64],
    cfg: NativeRunConfig,
    should_stop: Option<&dyn Fn() -> bool>,
) -> MoveChainOut {
    run_mcmc_native_observed(d, q_row_major, pi, cfg, should_stop, None)
}

/// The chain with BOTH boundary seams — the early stop and the per-move observer.
///
/// ⛔ `on_move` is how `--diagnostics-json` gets per-move WALL CLOCK without the engine owning one:
/// it is called `f(None)` before each move and `f(Some(code))` after, so the CALLER holds the clock.
/// See `engine_move_chain_inner_observed` for why that split is forced by the wasm target rather
/// than chosen.  Passing `None` is byte-identical to `run_mcmc_native_with_stop`.
pub fn run_mcmc_native_observed(
    d: &HistoryData,
    q_row_major: &[f64],
    pi: &[f64],
    cfg: NativeRunConfig,
    should_stop: Option<&dyn Fn() -> bool>,
    on_move: Option<&dyn Fn(Option<u8>)>,
) -> MoveChainOut {
    // ── A RESUME must not RE-DRAW an owner's latent state.  `EngineState::new` draws the summed-out
    // ancestral overlay at CONSTRUCTION (`state.rs`, mirroring TS `withAncestralSeqs.sampleInitial`), and
    // unlike the +Γ/+I draws below there is no `resume_summed_out` to skip it on: a resumed summed-out chain
    // would continue from a FRESHLY drawn overlay (with `cur_ll` already scored against it) while
    // `resume_rng_hex` restores the stream position — i.e. a different chain than the one checkpointed.  TS
    // skips `sampleInitial` entirely when the slot is already in `resumeExtra`, so this is a REFUSAL, not a
    // divergence to tolerate.  The native CLI refuses `--summed-out-msa × --checkpoint/--resume` by name
    // upstream (`resume_uncarried_owner`); this is the lib-level backstop for a direct-engine / wasm caller,
    // and is inert for every config that does not combine the two.
    assert!(
        !(cfg.summed_out_model.is_some() && cfg.resume_rng_hex.is_some()),
        "engine: --summed-out-msa resume is not wired — the ancestral overlay is re-DRAWN at construction \
         (no resume_summed_out restore), so a resume would continue a different chain.  Deferred-by-name."
    );
    // ★ S30 — the realign forward's memory budget is RUN-SCOPED, exactly as the reference makes it
    //   (`mcmc-runner.ts` sets it from `config.forwardMemoryBudget` once and restores in a `finally`).
    //   RAII so a panicking move cannot leak a finite budget into the next chain on this thread, and
    //   placed at the TOP of the run so every realign inside it sees the same value.
    //   ⛔ `∞` (the default) is the full-matrix path ⇒ byte-identical to the pre-budget engine.
    let _forward_memory_budget_guard =
        crate::engine::align::ForwardMemoryBudgetGuard::new(cfg.forward_memory_budget.unwrap_or(f64::INFINITY));
    // F5.10 `--tabulate-time-grid`: install the branch-length grid for THIS RUN only.  Taken here,
    // at the top of the run, for the same two reasons as the budget above — RAII so a panicking
    // move cannot leak a grid into the next chain on this thread, and run-scoped so the native warm
    // start (which runs BEFORE this) stays untabulated, matching the reference's deliberate
    // `TabulatedRateMatrix.getRepresentativeDense()` pass-through.
    let _time_grid_guard = crate::numerics::time_grid::TimeGridGuard::new(cfg.time_grid.clone());
    // SubModel: SubModel::none() for the base (== parse_sub_model_json("")); the +Γ/+I wire for a mixture.
    let sub = if cfg.has_gamma || cfg.has_invariable {
        SubModelWire {
            p_inv: 0.0, gamma_alpha: 1.0, gamma_k: if cfg.has_gamma { cfg.gamma_k } else { 1 },
            has_invariable: cfg.has_invariable, w_pinv: cfg.w_pinv, p_inv_sigma: cfg.p_inv_sigma,
            beta_a: cfg.beta_a, beta_b: cfg.beta_b,
            has_gamma: cfg.has_gamma, w_alpha: cfg.w_gamma_alpha, alpha_sigma: cfg.gamma_alpha_sigma,
            alpha_prior_rate: cfg.gamma_alpha_prior_rate,
        }.to_sub_model()
    } else {
        SubModel::none()
    };
    let gtr = cfg.gtr.map(|w| w.to_gtr_model());
    let gy94 = cfg.gy94.map(|w| w.to_gy94_model());
    let raser = cfg.raser.map(|w| w.to_raser_model());
    let mutsel = cfg.mutsel.map(|w| w.to_mutsel_model());
    let site_omega = cfg.site_omega.map(|w| w.to_resident());
    let mutsel_sites = cfg.mutsel_sites.map(|w| w.to_resident());
    let branch_omega = cfg.branch_omega.map(|w| w.to_resident());
    let branch_site_omega = cfg.branch_site_omega.map(|w| w.to_resident());
    let partition = cfg.partition.map(|w| w.to_resident());
    let cat = cfg.cat.map(|w| w.to_resident());
    let cmixture = cfg.cmixture.map(|w| w.to_resident());
    // MixFrag: split the wire into the resident mixture + optional sampling cfg (== parse_mixfrag_json).
    let (mixfrag, mixfrag_sample) = match cfg.mixfrag {
        Some(w) => (Some(crate::models::mixfrag::MixFragMixture { exts: w.exts, weights: w.weights }), w.sample),
        None => (None, None),
    };
    // ★★ THE GENERIC SLOT PAYLOAD, PARSED ONCE — here rather than at the restore site, because the
    //    ψ pre-install below needs it BEFORE `EngineState::new` runs.  The restore at the bottom of
    //    this function consumes this same parse, so there is one place the payload is decoded and
    //    one place a malformed one is refused.
    let resume_slots: Option<crate::engine::slots::SlotList> = cfg.resume_extra.as_ref().map(|json| {
        let v: serde_json::Value = serde_json::from_str(json)
            .unwrap_or_else(|e| panic!("resume: the slot payload is not JSON: {e}"));
        crate::engine::slots::deserialize_extra(&v).unwrap_or_else(|e| panic!("resume: {e}"))
    });
    // MixDom: wire → resident via the shared conversion (ψ left empty; EngineState::new seeds it by SamplePaths).
    let mut mixdom_term = cfg.mixdom_term.and_then(|w| w.to_resident());
    // ★ A SUPPLIED ψ is installed BEFORE construction so `EngineState::new` skips its seed draws
    //   entirely (CO-7's rule — see the comment at that seed).  The full `apply_to` restore still runs
    //   below; this only moves ψ earlier, so the resident ends up identical either way.
    //   ⚠ The ORDER matters, not the value: installing ψ after construction (as the restore alone did)
    //   leaves the seed draws already burned, which re-phases the chain for any caller with no
    //   `resume_rng_hex` to overwrite the stream — i.e. every coupled `--families` block.
    //
    // ⛔⛔ **BOTH CHANNELS SUPPLY ψ, AND KEYING THIS ON `resume_mixdom` ALONE WAS A SECOND SILENT
    //    WRONG CHAIN for `--replica × --mixdom`** — the sibling of the re-score gate further down,
    //    one channel over.  The generic `resume_extra` payload carries `indel.ordering` (MixDom
    //    declares it, and `capture_sampled_slots()` writes it), so a `RungCarry` block ALREADY had a
    //    supplied ψ — but it arrived at the RESTORE, after `EngineState::new` had burned a variable
    //    number of SamplePaths draws seeding a ψ that was about to be thrown away.  ✔ MEASURED: with
    //    only the re-score gate fixed, the two tiers agree through the first two iterations of block
    //    2 and then separate at iteration 13, the native REJECTING a branch-length move the
    //    reference accepts — the re-phased-move-stream signature, not a wrong value.
    //    ★ The reference consumes nothing here for the same reason: `runMCMC` skips a term's
    //    `sampleInitial` when its slot is already present in `resumeExtra`, and `indel.ordering` is.
    if let Some(md) = mixdom_term.as_mut() {
        if let Some(ms) = cfg.resume_mixdom.as_ref() {
            md.sampled.psi = ms.psi.iter()
                .map(|(lo, hi, p)| (crate::tree::make_branch_key(*lo, *hi), p.clone()))
                .collect();
        } else if let Some(psi) = resume_slots
            .as_ref()
            .and_then(|sl| crate::engine::slots::branch_paths(sl, "indel.ordering").ok())
        {
            md.sampled.psi = psi
                .iter()
                .map(|(k, path)| (*k as crate::tree::BranchKey, path.iter().map(|x| *x as u8).collect()))
                .collect();
        }
    }
    // ★★ THE SUMMED-OUT OVERLAY PRE-INSTALL — the ψ pre-install above, one owner over.
    //
    // ⛔⛔ **`--summed-out-msa` declares `ancestral.sequences` and `capture_sampled_slots()` writes
    //    it, so a `RungCarry` block ALREADY had a supplied overlay — but it arrived at the RESTORE,
    //    after `EngineState::new` had burned a variable number of `sample_ancestral_sequences` draws
    //    seeding one that was about to be thrown away.**  That is the same re-phased-move-stream
    //    defect the MixDom ψ gate had, reached through the one channel nothing consulted here.
    //    ⚠ Decoded HERE rather than inside `new()` so `state.rs` takes a plain overlay and not the
    //    slot vocabulary; the generic restore at the bottom of this function still runs, so the
    //    resident ends up identical either way and only the DRAW ORDER moves.
    let resume_anc: Option<rustc_hash::FxHashMap<crate::tree::Node, Vec<u32>>> = resume_slots
        .as_ref()
        .and_then(|sl| crate::engine::slots::ancestral_seqs(sl, "ancestral.sequences").ok())
        .map(|rows| {
            rows.iter()
                .map(|(n, seq)| (*n as crate::tree::Node, seq.iter().map(|x| *x as u32).collect()))
                .collect()
        });
    let site_nu = cfg.site_nu.map(|w| w.to_resident()); // S34 RASER per-site
    // Mode-2 (dated time-tree): parse the Mode2Wire JSON → Mode2State ("" ⇒ None ⇒ Mode-1 byte-identical).
    let mode2 = parse_mode2_json(&cfg.mode2_json);
    // §A2 Electric-Monk gaps-as-missing: the FULL IUPAC CSR obs-table (the §27b `obs_expansion_table_csr`,
    // byte-identical to TS `obsExpansionTableCSR`): each extended observed index (base symbol / IUPAC
    // degenerate code / the full-wildcard 'N'/'X') lights its base-state set, so a gap-as-missing leaf
    // residue (= ext.wildcard_index, e.g. DNA 'N' = 14) lights ALL base states (missing data = flat CLV).
    // Built from the BASE alphabet (threaded in `cfg.alphabet`).  Off ⇒ empty ⇒ the legacy identity fallback
    // (byte-identical to the pre-EM native path).
    // ★ B3 step 1 — the C·A expansion a folded rate MIXTURE needs (the `light_up` table branch uses `flat`
    // VERBATIM, no broadcast — unlike the no-table legacy branch) is NO LONGER sized here from the
    // STRUCTURE flags.  That expression — `(has_gamma ? gamma_k : 1) + has_invariable` — was a SECOND,
    // config-time notion of `C` that disagreed with the peel's own `MixtureCfg::peel_blocks()` in a `+I`
    // chain's pre-`sampleInitial` window (p_inv still the 0.0 placeholder ⇒ `is_trivial()` ⇒ the peel takes
    // C=1 against this 2-block table).  The table is now built at ONE block and DERIVED up to the canonical
    // `peel_blocks()` by `EngineState::new` / `recompute_cur_ll` — so there is a single provenance for `C`
    // and the obs-table can no longer address a space the peel is not in.  Byte-identical for every config
    // whose settled `peel_blocks()` equals the old flag expression (i.e. all of them: the flags are an exact
    // prediction once `p_inv` is drawn).
    let obs_table = if cfg.gaps_as_missing || cfg.extended_obs { ObsTable::iupac(&cfg.alphabet) } else { ObsTable::legacy() };
    let indel = if cfg.indel_prior_h > 0.0 {
        // `<= 0.0 ⇒ 1.0`: an unset indel_kappa_max (serde/Default 0.0, or a legacy wrapper) is the full
        // natural support U(0,1) ⇒ byte-identical; the native mcmc command sets the validated 0<k≤1 value.
        let kappa_max = if cfg.indel_kappa_max > 0.0 { cfg.indel_kappa_max } else { 1.0 };
        Some(IndelMoveCfg { h: cfg.indel_prior_h, kappa_max, w_kappa: cfg.w_indel_kappa, w_rate: cfg.w_indel_rate, w_r: cfg.w_indel_r })
    } else {
        None
    };
    let blp = if cfg.bl_prior_rate > 0.0 { Some(cfg.bl_prior_rate) } else { None };
    // §X5 move weights (SPRA/sliceBranch/slideNode/slideNodeAlign) ride the x5_json channel.  All-zero ⇒
    // empty string ⇒ byte-identical to the pre-wiring path.  SPRA's realignOnly/minimalEnv flags are OMITTED
    // so X5Cfg's `?? true` defaults hold (the CLI-default SPRA).  thinning/burn_in/record stay on the
    // post-construction struct-field path below (unchanged — X5Cfg's thinning/burn_in are overridden there).
    // A2: the `--target-ess` stop fields ALSO ride the x5 JSON (the §I1 R5a-2/R5b X5Cfg the inner runner reads).
    // For a non-logL metric the stop needs the sampled-history sigs ⇒ record_sampled + ess_also_compute_alignment.
    let mut x5_parts: Vec<String> = Vec::new();
    // C2b replica MC³: fold this rung's two-axis temperatures into the x5 JSON (EngineState::new reads
    // `temperature_sub`/`temperature_indel` → stamps sub.mix.t_* + the base IndelFactor.temp_indel + a tempered
    // cur_ll).  `≤ 0.0` (the `#[derive(Default)]` 0.0) ⇒ untempered 1.0 ⇒ byte-identical to the pre-C2b path.
    {
        let tsub_axis = if cfg.temperature_sub > 0.0 { cfg.temperature_sub } else { 1.0 };
        // ★★ F4.4 betaPower ENTERS HERE, as the `'sub'` TEMPERATURE — not as a multiplier on the
        //    total likelihood, which is what it used to be (owner decision, 2026-12-16).  `T_sub =
        //    1/β` ⇒ `invT_sub = β` ⇒ `β · logSub` inside `engine_likelihood`, which EVERY move's
        //    target is built from.  Two properties follow by construction, not by discipline:
        //    SUBSTITUTION-ONLY (logIndel and the trait factor untouched) and UNIVERSAL (a realign
        //    or regraft kernel sees the same β as `treeScale`, so a rung has ONE stationary law).
        //    ⚠ β=1 leaves `tsub` at the axis value ⇒ byte-identical for every non-stepping-stone run.
        //    ⚠ β=0 ⇒ T_sub = ∞ ⇒ `temper_logsub`'s `inv == 0` branch ⇒ the reference rung is the
        //      INDEL PRIOR, a normalised generative law — which is what keeps `∏ r_k = p(D)` valid.
        //    ⛔ Mirrors `ts/mcmc-runner.ts`'s `baseParams` injection; the two must move together.
        // ⛔ β is carried as β ITSELF, never as `T_sub = 1/β`: β=0 means T_sub=∞, and a non-finite
        //    f64 cannot cross this JSON boundary — `format!` renders it `inf`, which does not parse
        //    (and `serde_json` would write `null`, which is not an f64 on the way back).  Same trap
        //    W2-1 hit with `--dump-engine-config`.  β is finite on all of [0,1]; `EngineState::new`
        //    reconstructs the effective temperature.
        let tsub = tsub_axis;
        let beta = if cfg.beta_power >= 0.0 { cfg.beta_power } else { 1.0 };
        let tind = if cfg.temperature_indel > 0.0 { cfg.temperature_indel } else { 1.0 };
        if tsub != 1.0 || tind != 1.0 || beta != 1.0 {
            x5_parts.push(format!(
                r#""temperature_sub":{tsub},"temperature_indel":{tind},"beta_power":{beta}"#));
        }
    }
    if cfg.w_prune_graft_align != 0.0 || cfg.w_slice_branch != 0.0 || cfg.w_slide_node != 0.0 || cfg.w_slide_node_align != 0.0 {
        // spra_realign_only / spra_minimal_env: the SPRA dispatch (core-moves.ts:186-187) resolves
        // `config.realignOnlyWhenNecessary ?? true` / `config.minimalRealignEnvelope ?? true`, but run-analysis
        // ALWAYS passes them DEFINED (realignOnly default true via the --no- negation flag; minimalRealign
        // default FALSE, opt-in), so `?? true` never fires and SPRA reads the cfg values directly.  The engine's
        // x5_true default (true/true) is WRONG for the default-minimal_env case ⇒ push both explicitly from cfg
        // (S30: the same CLI flags that drive the global NNIA positional).
        x5_parts.push(format!(
            r#""w_prune_graft_align":{},"w_slice_branch":{},"w_slide_node":{},"w_slide_node_align":{},"spra_realign_only":{},"spra_minimal_env":{}"#,
            cfg.w_prune_graft_align, cfg.w_slice_branch, cfg.w_slide_node, cfg.w_slide_node_align,
            cfg.realign_only_when_necessary, cfg.minimal_realign_envelope
        ));
    }
    // S31 slide/slice move PARAMS (consumed by slideNode / sliceBranch / alphaZSlice).  Each pushed ONLY when it
    // differs from the X5Cfg serde default (x5_inf/x5_one/x5_ten) ⇒ a default run omits it ⇒ byte-identical; and
    // f64::INFINITY is NOT valid JSON (`format!` emits "inf", unparseable), so slide_reach is pushed only when
    // FINITE (default INF ⇒ omit ⇒ X5Cfg's x5_inf).
    if cfg.slide_reach.is_finite() { x5_parts.push(format!(r#""slide_reach":{}"#, cfg.slide_reach)); }
    if cfg.slide_decay != 1.0 { x5_parts.push(format!(r#""slide_decay":{}"#, cfg.slide_decay)); }
    if cfg.slice_width != 1.0 { x5_parts.push(format!(r#""slice_width":{}"#, cfg.slice_width)); }
    if cfg.slice_steps != 10 { x5_parts.push(format!(r#""slice_steps":{}"#, cfg.slice_steps)); }
    // §A1 cap-2 TKF-DP (`--sample-tkfdp`): the pre-built `tkfdp` sub-object JSON (built in main.rs, valid JSON
    // incl. the nested cmixture_json string + potts_slot/leaf_names arrays) rides the x5 channel verbatim —
    // EngineState::new does `x5.tkfdp.take().and_then(build_tkfdp_resident)`.  `None` ⇒ byte-identical.
    if let Some(j) = cfg.tkfdp_json.as_ref() { x5_parts.push(format!(r#""tkfdp":{j}"#)); }
    // S35 BMTR (batchReattachMTM, MT=116): the X5Cfg fields.  w_batch_reattach==0 ⇒ absent ⇒ byte-identical.
    // bmtr_reach default INF (x5_inf) ⇒ pushed only when FINITE (same JSON-INF rule as slide_reach).
    // tkfdpTopology (MT=118): 0 ⇒ the key is OMITTED ⇒ serde default 0.0 ⇒ byte-identical.
    if cfg.w_tkfdp_topology != 0.0 {
        x5_parts.push(format!(r#""w_tkfdp_topology":{}"#, cfg.w_tkfdp_topology));
    }
    // M3b deferred pendant: pushed ONLY when true, so an omitting caller is byte-identical.
    if cfg.bmtr_defer_pendant {
        x5_parts.push(r#""bmtr_defer_pendant":true"#.to_string());
    }
    if cfg.w_batch_reattach != 0.0 {
        let reach = if cfg.bmtr_reach.is_finite() { format!(r#","bmtr_reach":{}"#, cfg.bmtr_reach) } else { String::new() };
        x5_parts.push(format!(
            r#""w_batch_reattach":{},"bmtr_candidates":{},"bmtr_external":"{}","bmtr_realign":{},"bmtr_beta":{}{}"#,
            cfg.w_batch_reattach, cfg.bmtr_candidates, cfg.bmtr_external, cfg.bmtr_realign, cfg.bmtr_beta, reach
        ));
    }
    // CO-5 S40 --summed-out-msa: fold the summed-out model code + the resampleAncestral op weight into x5
    // (EngineState::new does `x5.summed_out_model.map(|m| SummedOutResident{model:m,…})` + reads
    // w_resample_ancestral for the op-108 MH).  None ⇒ omitted ⇒ byte-identical.
    if let Some(m) = cfg.summed_out_model {
        x5_parts.push(format!(r#""summed_out_model":{},"w_resample_ancestral":{}"#, m, cfg.w_resample_ancestral));
        // `--align-aux uniform`.  Pushed ONLY when true, so an omitting caller is byte-identical.
        if cfg.align_aux_uniform {
            x5_parts.push(r#""align_aux_uniform":true"#.to_string());
        }
    }
    // §A2 INC-4 the standalone ancestral hook.  Pushed ONLY when true, so an omitting caller is
    // byte-identical (the engine's own serde default is false).
    if cfg.ancestral_onhp {
        x5_parts.push(r#""ancestral_onhp":true"#.to_string());
    }
    // W5-18 — pushed ONLY when true, so an omitting caller is byte-identical (serde default false).
    if !cfg.state_key_branch_bin_edges.is_empty() {
        let e: Vec<String> = cfg.state_key_branch_bin_edges.iter().map(|v| format!("{v}")).collect();
        x5_parts.push(format!(r#""state_key_branch_bin_edges":[{}]"#, e.join(",")));
    }
    if cfg.record_state_keys {
        x5_parts.push(r#""record_state_keys":true"#.to_string());
    }
    if cfg.record_proposals {
        x5_parts.push(r#""record_proposals":true"#.to_string());
    }
    if cfg.record_attach_selections {
        x5_parts.push(r#""record_attach_selections":true"#.to_string());
    }
    if cfg.record_move_obs {
        x5_parts.push(r#""record_move_obs":true"#.to_string());
    }
    let ess_needs_sigs = cfg.target_ess.is_some() && cfg.ess_metric != "logL";
    if let Some(te) = cfg.target_ess {
        x5_parts.push(format!(
            r#""target_ess":{},"ess_metric":"{}","ess_check_interval":{},"ess_min_samples":{}"#,
            te, cfg.ess_metric, cfg.ess_check_interval, cfg.ess_min_samples
        ));
        if ess_needs_sigs {
            x5_parts.push(r#""record_sampled":true,"ess_also_compute_alignment":true"#.to_string());
        }
    }
    let x5 = if x5_parts.is_empty() { String::new() } else { format!("{{{}}}", x5_parts.join(",")) };
    let mut s = EngineState::new(
        d, q_row_major, pi, cfg.lambda, cfg.mu, cfg.r, cfg.seed, cfg.scale_bound, cfg.w_tree_scale, cfg.w_branch_slide, blp, indel,
        cfg.w_align_branch, cfg.w_align_node, cfg.w_align_subtree, cfg.subtree_expansion_prob, cfg.w_prune_graft,
        cfg.max_internal_seq_len_ratio, cfg.max_seq_length, cfg.max_branch_length, cfg.w_reattach_mtm, cfg.pendant_tries,
        if cfg.pendant_sigma > 0.0 { cfg.pendant_sigma } else { 1.0 }, // S31: TS mcmc-runner.ts:4138 `pendantSigma>0 ? v : DEFAULT_PENDANT_SIGMA(1.0)`
        Some(cfg.reattach_attach_beta).filter(|&b| b > 0.0),
        cfg.w_nni, cfg.w_nni_align, cfg.realign_only_when_necessary, cfg.band_width, cfg.minimal_realign_envelope, 0, cfg.local_envelope, &cfg.adapt_json, &x5, &cfg.trait_json,
        sub, gtr, gy94, obs_table, mode2, cfg.indel_off,
        // mixfrag, mixfrag_sample, RASER, MUTSEL, site_omega, branch_omega, branch_site_omega,
        // mutsel_sites, cat, partition, cmixture, mixdom_term, site_nu
        mixfrag, mixfrag_sample, raser, mutsel, site_omega, branch_omega, branch_site_omega, mutsel_sites, cat, partition, cmixture, mixdom_term, site_nu,
        resume_anc,
    );
    // §I1-WIRE — native --trace recording config (default false/1/0 ⇒ byte-identical to the pre-trace path).
    s.thinning = cfg.thinning.max(1);
    s.burn_in_iters = cfg.burn_in;
    // A2: a non-logL `--target-ess` stop needs the sampled-history sigs even without `--trace` (the x5
    // record_sampled must survive this override).
    s.record_sampled = cfg.record_trace || ess_needs_sigs;
    // sampleInitial in CLI registration order: gammaIidRateMixture(595) BEFORE invariableSitesPrior(600).
    // (GTR/GY94/RASER sampleInitial draw no rng — fixed inits — so no phase here.)
    // CO-7: SKIP the (rng-DRAWING) α/p_inv sampleInitial when the folded mixture is being RESUMED
    // (resume_sub_mix present) — the resumed [p_inv, gamma_alpha] replaces the draw.  This matches TS
    // runMCMC, which skips a term's sampleInitial when its slot is already present in resumeExtra (so a
    // resume consumes NO rng for it).  Single-chain resume stays byte-identical: resume_rng_hex sets the
    // ABSOLUTE stream position in the later restore block regardless of whether the draw happened.  Replica
    // block 1+ (resume_sub_mix present, resume_rng_hex NONE) now consumes NO sampleInitial rng ⇒ its fresh
    // per-block seed stream matches TS buildRungSubConfig's (which also skips via chainExtras[c]).
    if cfg.has_gamma && cfg.resume_sub_mix.is_none() {
        s.sample_initial_gamma_alpha(cfg.gamma_alpha_prior_rate);
    }
    if cfg.has_invariable && cfg.resume_sub_mix.is_none() {
        s.sample_initial_pinv(cfg.beta_a, cfg.beta_b);
    }
    // Mode-2 tree-prior sampleInitial (registration order: the tree prior at 1334, AFTER gamma/invariable).
    // The Yule λ is DRAWN (λ ~ Exp) — yuleTerm.sampleInitial — since run-analysis seeds only the tree.*
    // warm-start slots, not yule.lambda; the wire carries sample_yule_lambda + a placeholder λ.  The default
    // constant-coalescent (fixed Ne) draws nothing here (⇒ byte-identical to the pre-Yule native path).
    // ★★ CO-7'S RULE, APPLIED TO THE DATED TREE PRIOR: a SUPPLIED tree-prior state is not
    //    re-drawn, and the draws are NOT consumed.  TS `runMCMC` skips a term's `sampleInitial`
    //    when its slot is already in `resumeExtra`, and `Mode2ResumeState` carries EVERY sampled
    //    tree-prior parameter together, so `resume_mode2.is_some()` means every one of those slots
    //    is present.
    //    ⚠ Single-chain `--resume` is byte-identical either way — `resume_rng_hex` sets the
    //    ABSOLUTE stream position later, discarding whatever was consumed here.  What this skip is
    //    LOAD-BEARING for is the `--replica` inter-swap block, which has NO rng overwrite: each
    //    block runs with a fresh seed from iteration 0, so burning a draw the reference does not
    //    consume re-phases that block's entire move stream.
    //    ✔ MEASURED: without it, `--time-tree --yule --replica` separates from the reference at
    //    trace row 11 — the FIRST row past the first swap block — while the DEFAULT constant
    //    coalescent is byte-identical, because its fixed Ne draws nothing here.  That contrast is
    //    what localises the defect to the draw rather than to the carry.
    let skip_tree_prior_draws = cfg.resume_mode2.is_some();
    let draw_yule = !skip_tree_prior_draws && s.mode2.as_ref().map(|m| m.sample_yule_lambda).unwrap_or(false);
    if draw_yule {
        s.sample_initial_yule_lambda();
    }
    let draw_bd = !skip_tree_prior_draws && s.mode2.as_ref().map(|m| m.sample_bd).unwrap_or(false);
    if draw_bd {
        s.sample_initial_bd();
    }
    // Growth coalescent: both exp + logistic set sample_growth; dispatch on the TreePriorKind (their
    // sampleInitial draw a DIFFERENT param set — exp: Ne0,g / logistic: N0,K,g).
    let growth_kind = if skip_tree_prior_draws { None } else { s.mode2.as_ref().filter(|m| m.sample_growth).map(|m| m.tree_prior_kind) };
    match growth_kind {
        Some(TreePriorKind::GrowthExp) => s.sample_initial_growth_exp(),
        Some(TreePriorKind::GrowthLogistic) => s.sample_initial_growth_logistic(),
        _ => {}
    }
    // FBD draws d,ε,ψ (sample_fbd; FBD keeps sample_bd=false so the draw_bd guard above does NOT fire).
    let draw_fbd = !skip_tree_prior_draws && s.mode2.as_ref().map(|m| m.sample_fbd).unwrap_or(false);
    if draw_fbd {
        s.sample_initial_fbd();
    }
    let draw_bdsky = !skip_tree_prior_draws && s.mode2.as_ref().map(|m| m.sample_bdsky).unwrap_or(false);
    if draw_bdsky {
        s.sample_initial_bdsky();
    }
    let draw_bdsir = !skip_tree_prior_draws && s.mode2.as_ref().map(|m| m.sample_bdsir).unwrap_or(false);
    if draw_bdsir {
        s.sample_initial_bdsir();
    }
    let draw_phydyn = !skip_tree_prior_draws && s.mode2.as_ref().map(|m| m.sample_phydyn).unwrap_or(false);
    if draw_phydyn {
        s.sample_initial_phydyn();
    }
    let draw_epiinf = !skip_tree_prior_draws && s.mode2.as_ref().map(|m| m.sample_epiinf).unwrap_or(false);
    if draw_epiinf {
        s.sample_initial_epiinf();
    }
    let draw_bdmm = !skip_tree_prior_draws && s.mode2.as_ref().map(|m| m.sample_bdmm).unwrap_or(false);
    if draw_bdmm {
        s.sample_initial_bdmm();
    }
    let draw_seir = !skip_tree_prior_draws && s.mode2.as_ref().map(|m| m.sample_seir).unwrap_or(false);
    if draw_seir {
        s.sample_initial_seir();
    }
    // T2.2 `--final-target`: swap the TARGET substitution generator to a dense single-class model, leaving the
    // PROPOSAL generator `scorer_q`/`scorer_pi` (= the `-m` base, set at EngineState::new) untouched — the exact
    // q≠scorer_q split TS's makeSubstitutionSwapTarget relies on (ACCEPT/weight under the swap, PROPOSE under
    // -m).  Mirrors the GTR-resume q/pi override; recompute cur_ll under the swap (single-class ⇒ trivial mix,
    // the native refuses --final-target × --gtr/--gamma/--invariable).  `final_target` gates off the carried-CLV
    // weight fast-path (topology/moves.rs) so the reattach weight uses the EXACT peel TS uses under finalTarget.
    if let Some((sq, sp)) = &cfg.final_target_sub {
        // ★★ THE PROPOSAL KEEPS THE CHAIN'S OWN GENERATOR, WHICH IS NOT ALWAYS THE `-m` INPUT.
        //    `scorer_q` is initialised to the RAW `-m` matrix, which is right for a plain chain — there
        //    `s.q == scorer_q`, so this is a NO-OP — but WRONG the moment an owner DERIVES the resident
        //    generator from sampled parameters.  Under `--gtr` the resident `q` at this point IS the
        //    GTR-derived generator, and the reference's proposal reads exactly that (`params.sub`, the
        //    FOLDED GTR), while its target reads the swap model alone.  Capturing `s.q` HERE — before the
        //    swap overwrites it — is what keeps the two roles correct for both cases with one line.
        // ⚠ LIKE THE E-STEP SOURCE IN `state.rs`'s GTR arms, this is NOT DEMONSTRATED by any gate cell:
        //   ✔ reverting it leaves every cross-tier cell byte-identical, because the GTR resident SEEDS its
        //   exchangeabilities/frequencies FROM the `-m` model, so the derived generator reproduces the raw
        //   one at iteration 0 and the two reads coincide until the first accepted GTR move — which then
        //   writes `scorer_q` directly.  ✔ `scorer_q` DOES reach the output (zeroing it moves the
        //   freq-active cell), so the gap is in the cells, not in the quantity.  Kept because a resident
        //   whose seed did NOT reproduce the input (a normalisation difference, a future owner) would
        //   silently hand the proposal the wrong generator.
        s.scorer_q = s.q.clone();
        s.scorer_pi = s.pi.clone();
        s.q = sq.clone();
        s.pi = sp.clone();
        s.final_target = true;
        s.recompute_cur_ll();
    }
    // The realign branch-pick mode — set AFTER construction (it affects no initial value, only
    // which branch each realign move draws).  ⛔ An unknown spelling PANICS by name rather than
    // falling back to uniform: a typo'd mode that silently ran the default is the no-op class this
    // estate has already shipped once (`--gpu`).
    s.branch_pick = crate::engine::align::BranchPick::from_wire(&cfg.realign_branch_pick)
        .unwrap_or_else(|e| panic!("{e}"));
    // §I3 resume — SEED the rng from the snapshot's MT state (continuing the exact f64 stream) + set the
    // absolute iteration counter.  Applied AFTER construction (the `sampleInitial` draw phase is a no-op for
    // the base-TKF92 resume scope ⇒ this fully restores the chain state).  Same module ⇒ direct field set.
    if let Some(hex) = &cfg.resume_rng_hex {
        s.rng = MersenneTwister::from_hex(hex).unwrap_or_else(|e| panic!("resume_rng_hex: {e}"));
        s.iter = cfg.resume_iter;
    }
    // §I3b `--sample-indel` resume: restore the per-axis slide adaptation state (σ + window counts).  λ/μ/r
    // were already rebuilt into `s` via `cfg.lambda`/`mu`/`r` (so `cur_ll` is correct at the drifted rates);
    // these finish the restore so the iter-99 σ-adapt sees the full 0..iter window.
    if let Some(sig) = cfg.resume_indel_sigma {
        s.indel_sigma = sig;
    }
    if let Some(win) = cfg.resume_indel_window {
        s.indel_window = win;
    }
    // §I3b `--gamma`/`--invariable` resume: restore the drifted [p_inv, gamma_alpha] + re-score cur_ll (the
    // sampleInitial phase above drew a FRESH α/p_inv — discarded here, like its rng draw [rng was overwritten]).
    if let Some([pinv, alpha]) = cfg.resume_sub_mix {
        s.sub.mix.p_inv = pinv;
        s.sub.mix.gamma_alpha = alpha;
        s.recompute_cur_ll();
    }
    // §I3b `--gtr` resume: restore the drifted exch/freq + K/S adaptation into the resident GtrModel, rebuild
    // the resident generator q=build_gtr_q(exch,freq)/pi=freq (what an accepted freq/exch move does), then
    // re-score cur_ll (recompute_cur_ll reads the rebuilt q/pi; single-class GTR ⇒ trivial mix).
    if let Some(gs) = cfg.resume_gtr.as_ref() {
        if let Some(gm) = s.gtr.as_mut() {
            gs.apply_to(gm);
            s.q = crate::kernels::block_gibbs::build_gtr_q(&gm.sampled.exch, &gm.sampled.freq, gm.cfg.normalize);
            s.pi = gm.sampled.freq.clone();
        }
        s.recompute_cur_ll();
    }
    // §I3b `--sample-cat` resume: restore the drifted DP state (growable K profiles + column→class z_map + α
    // [+ ρ]).  No derived q/pi to rebuild (the profiles ARE the generator — rebuilt per-eval inside the CAT
    // peel).  Re-score cur_ll through the CAT OWNER factor (SubFactor::Cat) — which `recompute_cur_ll`
    // does automatically via `SubOwnerRef::sub_factor` (the former `recompute_cur_ll_folded`, which
    // hardcoded `SubFactor::Folded` and would have silently corrupted cur_ll here, no longer exists).
    // ★★ THE GENERIC SLOT RESTORE — route the payload back to the residents that OWN its names,
    // then run each affected resident's own post-restore (derived rebuild and/or re-score).
    //
    // ⛔ NOT PURE TRANSPORT, and the plan said so before this was written: the values go back
    // generically, but 10 of the 14 bespoke blocks ALSO rebuilt derived state (`q`/`pi`) or
    // re-scored `cur_ll`, and that half stays per-resident because it is per-resident arithmetic,
    // not serialisation.
    if let Some(slots) = resume_slots.as_ref() {
        s.restore_sampled_slots(slots).unwrap_or_else(|e| panic!("{e}"));
    }
    // ★ The ADAPTATION channel, restored AFTER the sampled slots and after every bespoke
    // `resume_*` block, so where a resident has BOTH a bespoke carry and an adapt group the generic
    // value is the one that lands.  ⛔ That order is deliberate: the two must not disagree, and the
    // generic payload is the one the capture wrote from this same resident.
    if let Some(json) = cfg.resume_adapt.as_ref() {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(json) {
            s.restore_adapt_state(&v);
        }
        // The post-restore.
        //
        // ⛔ **NOT PURE TRANSPORT, and this is where that shows.**  Most residents need only a
        // re-score (a per-column owner's generator is rebuilt inside its own peel; CAT's profiles
        // ARE its generator).  But the three GENERATOR-MUTATING owners derive `s.q`/`s.pi` FROM
        // the scalars that were just restored, and nothing else will do it for them:
        // GY94 rebuilds the codon matrix from (ω, κ), MutSel rebuilds both from (fitness, κ), and
        // RASER rebuilds the m·A compound q from (ν, α) (its π is ν/α-independent).  Omitting
        // these would leave the chain scoring against the generator of the PRE-resume parameters
        // — a silently wrong carried likelihood, with the sampled scalars restored correctly.
        //
        // ⚠ The three are MUTUALLY EXCLUSIVE substitution owners, so at most one fires; that is
        // why one shared `recompute_cur_ll()` below is equivalent to the per-owner calls these
        // blocks used to make, rather than merely cheaper.
        //
        // ⛔⛔ IT MUST BE `recompute_cur_ll`, NOT A HAND-SPELLED `engine_likelihood`, and the first
        // version of this block got that wrong in the way this repo has paid for before.  It wrote
        // `SubFactor::Cat(cr)` + `IndelFactor::Rates { .. }` inline.  The substitution half was
        // merely redundant (`sub_owner()` already dispatches to `SubFactor::Cat`), but the INDEL
        // half was a RE-SPELLED FACTOR: a substitution owner owns only the substitution factor, so
        // `--sample-cat` composes with an INDEL owner, and `indel_factor()` then returns
        // `Override` (`--mixfrag`) or `ConstantZero` (`--electric-monk`) where the literal said
        // `Rates`.  That is the #86/#90D wrong-factor class — a resume that re-scores `cur_ll`
        // against a factor the chain is not using, i.e. a silently wrong carried likelihood.
        //
        // ⚠ **LATENT, not live, and that is MEASURED rather than assumed:** both indel-owner
        // compositions are already refused at checkpoint time (`--mixfrag --checkpoint` →
        // *deferred-by-name*; electric-monk's resume likewise), so no reachable configuration
        // could have taken the wrong branch.  It is fixed anyway, because the literal becomes
        // wrong the day either refusal is lifted and nothing would connect the two changes —
        // and because `recompute_cur_ll` is simply the correct shape: it reads BOTH factors off
        // the resident state and additionally calls `resync_obs_tables()`, which the inline form
        // skipped.
        if let Some(gy) = s.gy94.as_mut() {
            let (q_new, pi_new) = crate::models::codon::build_gy94_rate_matrix(
                gy.sampled.omega, gy.sampled.kappa, &gy.cfg.codon_freqs, gy.cfg.normalize)
                .expect("gy94 resume codon matrix build");
            s.q = q_new;
            s.pi = pi_new;
        }
        if let Some(ms) = s.mutsel.as_mut() {
            let (q_new, pi_new) = ms.build_q(&ms.sampled.fitness, ms.sampled.kappa);
            s.q = q_new;
            s.pi = pi_new;
        }
        if let Some(rs) = s.raser.as_mut() {
            s.q = rs.compound().0;
        }
        s.recompute_cur_ll();
    }
    // §I3b `--mixdom`/`--sample-mixdom` resume: restore the drifted per-domain params + ψ (OVERWRITING the
    // rng-seeded ψ; those seed draws are discarded by the snapshot rng overwrite) + K/S adaptation.  MixDom
    // owns BOTH factors + q/pi are the FIXED decoupled base (never rebuilt); re-score via the ORDERED forward
    // (NOT recompute_cur_ll: MixDom is not a `SubOwnerRef` tag, so that would score base-TKF92 on the
    // decoupled q/pi).  One of the two deliberate non-uses of the shared re-score.
    //
    // ⛔⛔ **THE RE-SCORE IS GATED ON "A RESTORE HAPPENED", NOT ON `resume_mixdom` BEING SET, and
    // that distinction was a SILENT WRONG CHAIN for `--replica × --mixdom`.**  MixDom's state has
    // THREE restore channels — the bespoke `resume_mixdom` (`--resume` + the coupled `--families`
    // driver) and the GENERIC `resume_extra` / `resume_adapt` pair (`RungCarry`, which carries every
    // declared resident).  ✔ MEASURED with the replica refusal lifted: the generic channel restores
    // MixDom's six slots and its `adapt` group correctly, and then the `resume_adapt` block's shared
    // `recompute_cur_ll()` OVERWRITES `cur_ll` with the base-TKF92 score on the decoupled `q`/`pi` —
    // the exact mis-score this comment warns about, reached through the one channel the gate did not
    // name.  The native trace separated at iteration 11 (the first past the first swap block) with
    // tree height, total tree length and alignment length IDENTICAL and `logL` off by **0.830894
    // nats** — *the same state scored differently*, which is why the structural columns could not see
    // it.  ⇒ the condition is the UNION of the channels, so a fourth channel inherits the re-score
    // instead of having to remember it.
    let mixdom_restored =
        cfg.resume_mixdom.is_some() || cfg.resume_extra.is_some() || cfg.resume_adapt.is_some();
    if let Some(ms) = cfg.resume_mixdom.as_ref() {
        let md = s.mixdom_term.as_mut().expect("resume_mixdom without a mixdom resident");
        ms.apply_to(md);
    }
    if mixdom_restored && s.mixdom_term.is_some() {
        let ll = {
            let md = s.mixdom_term.as_ref().expect("checked just above");
            // ⚠ The TARGET, i.e. TEMPERED on the `'sub'` axis — `cur_ll` carries what the accepts
            //   compare against, and on a hot rung that is `orderedLogZ / T_sub`.
            crate::engine::mixdom::mixdom_target(
                &s.history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, &s.obs_table, s.sub.mix.t_sub,
                    s.trait_model.as_ref())
        };
        s.cur_ll = ll;
    }
    // ★★ The SUMMED-OUT twin of the MixDom re-score above — same owner shape, same gate, same
    //    reason.  `summed-out` OWNS BOTH likelihood factors (`ts/ancestral-target.ts:166-168`
    //    registers its whole target as a `'substitution-felsenstein'` override with
    //    `'indel-pairhmm'` overridden to a constant 0), so it is NOT a `SubOwnerRef` tag and
    //    `recompute_cur_ll` would score BASE TKF92 on the decoupled `q`/`pi` instead of
    //    `ell(h, anc)`.  ⛔ That is not hypothetical here: the `resume_adapt` block above ends in a
    //    shared `recompute_cur_ll()`, so a `RungCarry` block restored the overlay correctly and then
    //    OVERWROTE `cur_ll` with the wrong target — the same silent wrong chain the MixDom gate had.
    //    ⚠ Gated on the UNION of the channels (summed-out has no bespoke `resume_*` field at all, so
    //    for this owner the union IS the generic pair), so a future channel inherits the re-score.
    if (cfg.resume_extra.is_some() || cfg.resume_adapt.is_some()) && s.summed_out.is_some() {
        let ll = {
            let so = s.summed_out.as_ref().expect("checked just above");
            crate::engine::summed_out::summed_out_target(
                &s.history, so, &so.sampled.anc, &s.q, &s.pi, s.lambda, s.mu, s.r, s.sub.mix.t_sub,
                    s.trait_model.as_ref())
        };
        s.cur_ll = ll;
    }
    // §I3b `--time-tree` resume: replace the WHOLE resident Mode2State with the snapshot's drifted state (node
    // ages + clock rates + root + sampled-prior params + adaptation; the sampleInitial prior draws from new()
    // are discarded by the snapshot rng overwrite).  Then RE-DERIVE branch lengths from the restored ages/rates
    // (history.branch_length is a Mode-2 derived quantity) + re-score via the general owner path.
    if let Some(m2r) = cfg.resume_mode2.as_ref() {
        if let Some(m2) = s.mode2.as_mut() {
            m2r.apply_to(m2);
        }
        // Re-derive branch lengths from the restored (ages, rates) — split the borrow via clones (the maps are
        // small; this runs once at resume).
        let (nt, cr, root) = {
            let m2 = s.mode2.as_ref().expect("resume_mode2 without a mode2 resident");
            (m2.node_times.clone(), m2.clock_rates.clone(), m2.root)
        };
        derive_branch_lengths_into(&nt, &cr, &s.history.tree, root, &mut s.history.branch_length);
        s.recompute_cur_ll();
    }
    engine_move_chain_inner_observed(s, cfg.n, should_stop, on_move)
}

/// §N7 native-CLI `--gamma K`: a base-TKF92 Mode-1 chain with a discretised-Γ rate mixture whose shape α is
/// drawn in a `sampleInitial` phase (reproducing TS `runMCMC`'s single `gammaIidRateMixture.sampleInitial`
/// α draw on the chain rng) BEFORE the move loop — so this is bit-identical to a REAL `runMCMC
/// {priorTerms:[gammaIidRateMixture({K})]}` with NO `resumeExtra`.  Mirrors [`run_mcmc_minimal`]'s M0
/// defaults, but builds a +Γ `SubModel` (`has_gamma`, `gamma_k=K`, the alphaSlide `w_alpha`/σ/prior-rate)
/// and inserts `sample_initial_gamma_alpha` between `EngineState::new` and `engine_move_chain_inner`.  The
/// initial `gamma_alpha` in the wire is a placeholder — `sample_initial_gamma_alpha` overwrites it with the
/// drawn α and re-scores `cur_ll`.  (`run_mcmc_minimal*` are the temporary native-CLI scaffold; the full
/// `buildAnalysisConfig` port, N7, folds them into one config-struct entry.)
#[allow(clippy::too_many_arguments)]
pub fn run_mcmc_minimal_gamma(
    d: &HistoryData, q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64, seed: u32, n: usize,
    w_tree_scale: f64, w_branch_slide: f64, w_align_branch: f64, w_align_node: f64,
    w_align_subtree: f64, w_prune_graft: f64, w_reattach_mtm: f64,
    indel_prior_h: f64, w_indel_kappa: f64, w_indel_rate: f64, w_indel_r: f64,
    bl_prior_rate: f64,
    // +Γ config: category count K (≥2), the alphaSlide selection weight + σ (TS default 0.3), and the
    // Exp(rate) α-prior rate (TS default 1.0 ⇒ α ~ Exp(1)).
    gamma_k: usize, w_gamma_alpha: f64, gamma_alpha_sigma: f64, gamma_alpha_prior_rate: f64,
) -> MoveChainOut {
    // +Γ-only: the general folded-mixture entry with +I disabled (the committed §N7 gate + wasm binding
    // keep this exact signature; the body is the mixture entry's has_gamma-only corner).
    run_mcmc_minimal_mix(
        d, q_row_major, pi, lambda, mu, r, seed, n,
        w_tree_scale, w_branch_slide, w_align_branch, w_align_node, w_align_subtree, w_prune_graft, w_reattach_mtm,
        indel_prior_h, w_indel_kappa, w_indel_rate, w_indel_r, bl_prior_rate,
        true, gamma_k, w_gamma_alpha, gamma_alpha_sigma, gamma_alpha_prior_rate,
        false, 0.0, 0.5, 1.0, 1.0,
    )
}

/// §N7 native-CLI folded rate-MIXTURE (`--gamma` and/or `--invariable`): a base-TKF92 Mode-1 chain whose
/// +Γ shape α and/or +I invariant fraction p_inv are DRAWN in a `sampleInitial` phase, in CLI registration
/// order (gamma(595) BEFORE invariable(600)), reproducing a REAL `runMCMC {priorTerms:[gammaIidRateMixture,
/// invariableSitesPrior]}` with NO `resumeExtra`.  `has_gamma`/`has_invariable` gate each term; the drawn
/// values overwrite the wire placeholders (`gamma_alpha`/`p_inv`).  Subsumes [`run_mcmc_minimal_gamma`]
/// (its has_gamma-only corner).  The `p_inv` placeholder is 0.0 so a +Γ-only chain has NO invariable class.
#[allow(clippy::too_many_arguments)]
pub fn run_mcmc_minimal_mix(
    d: &HistoryData, q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64, seed: u32, n: usize,
    w_tree_scale: f64, w_branch_slide: f64, w_align_branch: f64, w_align_node: f64,
    w_align_subtree: f64, w_prune_graft: f64, w_reattach_mtm: f64,
    indel_prior_h: f64, w_indel_kappa: f64, w_indel_rate: f64, w_indel_r: f64,
    bl_prior_rate: f64,
    has_gamma: bool, gamma_k: usize, w_gamma_alpha: f64, gamma_alpha_sigma: f64, gamma_alpha_prior_rate: f64,
    has_invariable: bool, w_pinv: f64, p_inv_sigma: f64, beta_a: f64, beta_b: f64,
) -> MoveChainOut {
    // Folded-mixture corner (no GTR) of the general native entry — bit-identical to the old body: for any
    // real call (has_gamma||has_invariable) run_mcmc_native builds the identical SubModelWire.
    run_mcmc_native(d, q_row_major, pi, NativeRunConfig {
        lambda, mu, r, seed, n,
        w_tree_scale, w_branch_slide, w_align_branch, w_align_node, w_align_subtree, w_prune_graft, w_reattach_mtm,
        // §X5 move weights + expansion-prob: these shims preserve the pre-wiring hardcodes (0.5 / all-0).
        w_nni: 0.0, w_nni_align: 0.0, subtree_expansion_prob: 0.5,
        reattach_attach_beta: 0.1, // likelihood attach β=0.1 — the N3 native-binary mcmc default (NOT the serde default 0.0=uniform)
        target_ess: None, ess_metric: "alignment".to_string(), ess_check_interval: 50, ess_min_samples: 50, // A2: no auto-stop in the shims
        w_prune_graft_align: 0.0, w_slice_branch: 0.0, w_slide_node: 0.0, w_slide_node_align: 0.0,
        indel_prior_h, indel_kappa_max: 1.0, w_indel_kappa, w_indel_rate, w_indel_r, bl_prior_rate,
        beta_power: 1.0, temperature_sub: 1.0, temperature_indel: 1.0, // F4.4 — legacy wrapper: no tempering (byte-neutral)
        summed_out_model: None, align_aux_uniform: false, final_target_sub: None, w_resample_ancestral: 0.0, ancestral_onhp: false, record_state_keys: false, state_key_branch_bin_edges: Vec::new(), record_proposals: false, record_attach_selections: false, record_move_obs: false, adapt_json: String::new(), // CO-5 S40/S37: legacy wrappers never use --summed-out-msa / --adapt-weights
        has_gamma, gamma_k, w_gamma_alpha, gamma_alpha_sigma, gamma_alpha_prior_rate,
        has_invariable, w_pinv, p_inv_sigma, beta_a, beta_b,
        gtr: None,
        gy94: None,
        raser: None,
        mutsel: None,
        site_omega: None,
        mutsel_sites: None,
        branch_omega: None,
        branch_site_omega: None,
        partition: None,
        cat: None,
        cmixture: None,
        indel_off: false,
        mixfrag: None,
        mixdom_term: None,
        trait_json: String::new(),
        mode2_json: String::new(),
        record_trace: false, // §I1-WIRE — legacy wrapper: no trace (byte-neutral)
        thinning: 1,
        burn_in: 0,
        gaps_as_missing: false, // §A2 — legacy wrapper: ordinary gaps-absent parse (byte-neutral)
        extended_obs: false,    // legacy wrapper: canonical residues only ⇒ the legacy empty obs-table
        alphabet: Vec::new(),
        resume_rng_hex: None, // §I3 — legacy wrapper: fresh run (no resume)
        resume_iter: 0,
        resume_indel_sigma: None,
        resume_indel_window: None,
        resume_sub_mix: None,
        resume_gtr: None,
        resume_extra: None,
        resume_adapt: None,
        resume_mixdom: None,
        resume_mode2: None,
        // S30/S31/S35 new NRC fields — set EXPLICITLY (derive-Default gives the wrong type-zeros; see the NB on
        // NativeRunConfig).  Values = the serde defaults = the pre-wiring run_mcmc_native hardcodes ⇒ byte-identical.
        band_width: f64::INFINITY, forward_memory_budget: None, time_grid: None, realign_branch_pick: String::new(), local_envelope: false, minimal_realign_envelope: false, realign_only_when_necessary: true,
        scale_bound: 0.1, max_internal_seq_len_ratio: 2.0, max_seq_length: f64::INFINITY, max_branch_length: f64::INFINITY,
        pendant_tries: 4, pendant_sigma: 0.0, slide_reach: f64::INFINITY, slide_decay: 1.0, slice_width: 1.0, slice_steps: 10,
        w_batch_reattach: 0.0, w_tkfdp_topology: 0.0, bmtr_defer_pendant: false, bmtr_candidates: 32, bmtr_external: "carried".to_string(), bmtr_reach: f64::INFINITY,
        bmtr_realign: true, bmtr_beta: 0.1,
        site_nu: None, // S34 RASER per-site — base-TKF92 shim ⇒ off
        tkfdp_json: None, // S32 cap-2 TKF-DP — base-TKF92 shim ⇒ off
    })
}

/// A REAL multi-move chain (treeScale + branchSlide) run entirely in the Rust engine
/// (one boundary crossing for the whole chain) — a thin `n`-step loop over
/// [`EngineState::step`], so it is trajectory-identical to the resident handle.
/// Returns the per-move `(move_type, logHR, accepted)` trace + final branch lengths.
#[allow(clippy::too_many_arguments)]
pub fn engine_move_chain(
    d: &HistoryData, q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64,
    seed: u32, n: usize, w_tree_scale: f64, w_branch_slide: f64, log_scale_bound: f64,
    bl_prior_rate: Option<f64>, indel: Option<IndelMoveCfg>, w_align_branch: f64, w_align_node: f64,
    w_align_subtree: f64, subtree_expansion_prob: f64, w_prune_graft: f64,
    max_internal_seq_len_ratio: f64, max_seq_length: f64, max_branch_length: f64,
    w_reattach_mtm: f64, reattach_k: usize, pendant_sigma: f64, attach_likelihood: Option<f64>,
    w_nni: f64, w_nnia: f64, realign_only_when_necessary: bool, band_width: f64, minimal_realign_envelope: bool, minimal_env_flank_erode: usize, local_envelope: bool, adapt_json: &str, x5_json: &str, trait_json: &str, sub: SubModel, gtr: Option<GtrModel>,
    gy94: Option<Gy94Model>, obs_table: ObsTable, mode2: Option<Mode2State>,
    indel_off: bool,
    mixfrag: Option<crate::models::mixfrag::MixFragMixture>,
    mixfrag_sample: Option<MixFragSampleCfg>,
    raser: Option<RaserModel>,
    mutsel: Option<MutSelModel>,
    site_omega: Option<SiteOmegaResident>,
    branch_omega: Option<BranchOmegaResident>,
    branch_site_omega: Option<BranchSiteOmegaResident>,
    mutsel_sites: Option<MutSelSitesResident>,
    cat: Option<CatResident>,
    partition: Option<PartitionResident>,
    cmixture: Option<CMixtureResident>,
    mixdom_term: Option<MixDomResident>,
    site_nu: Option<SiteNuResident>,
) -> MoveChainOut {
    let s = EngineState::new(d, q_row_major, pi, lambda, mu, r, seed, log_scale_bound, w_tree_scale, w_branch_slide, bl_prior_rate, indel, w_align_branch, w_align_node, w_align_subtree, subtree_expansion_prob, w_prune_graft, max_internal_seq_len_ratio, max_seq_length, max_branch_length, w_reattach_mtm, reattach_k, pendant_sigma, attach_likelihood, w_nni, w_nnia, realign_only_when_necessary, band_width, minimal_realign_envelope, minimal_env_flank_erode, local_envelope, adapt_json, x5_json, trait_json, sub, gtr, gy94, obs_table, mode2, indel_off, mixfrag, mixfrag_sample, raser, mutsel, site_omega, branch_omega, branch_site_omega, mutsel_sites, cat, partition, cmixture, mixdom_term, site_nu, None);
    engine_move_chain_inner(s, n)
}

/// The post-construction chain loop + readout of [`engine_move_chain`], split out so a caller can insert a
/// `sampleInitial` rng-draw phase (the native runner's `sample_initial_*` — reproducing TS `runMCMC`'s
/// per-term `sampleInitial` on the SAME chain rng) BETWEEN `EngineState::new` and the move loop.  Every
/// existing caller goes through `engine_move_chain`, which draws no sampleInitial rng ⇒ byte-identical; the
/// native-CLI `run_mcmc_minimal_with_init` path calls `new` → `s.sample_initial_gamma_alpha(..)` → here.
#[allow(clippy::too_many_arguments)]
/// W5-18 — the lumped state key of a history, with the leaf set and leaf ORDER derived.
///
/// ⛔ Leaf ⟺ DEGREE 1 (root-independent, the repo-wide rule), and the order is those nodes sorted
/// by ID.  The TypeScript reference sorts leaf NAMES; the two coincide only on a fixture whose
/// names sort like its ids, which is a FIXTURE obligation — stated here because nothing downstream
/// can detect a violation (both orders produce a well-formed key, just a different lumping).
fn lumped_state_key_with(h: &crate::engine::History, edges: &[f64]) -> String {
    let base = lumped_state_key(h);
    if edges.is_empty() {
        return base;
    }
    // The leaf set the bin key needs is the same DEGREE-1 set `lumped_state_key` derives; rebuilt
    // here rather than threaded, because this path is opt-in and off the hot loop.
    let leaves: rustc_hash::FxHashSet<crate::tree::Node> = crate::tree::get_tree_nodes(&h.tree)
        .into_iter().filter(|&n| crate::tree::degree(n, &h.tree) == 1).collect();
    format!("{base}::{}", crate::analysis::state_lumping::branch_length_bin_key_with(h, &leaves, edges))
}

fn lumped_state_key(h: &crate::engine::History) -> String {
    use rustc_hash::FxHashSet;
    let mut leaves: Vec<crate::tree::Node> = Vec::new();
    for &bk in h.tree.iter() {
        let (a, b) = crate::tree::parse_branch(bk);
        for nd in [a, b] {
            if crate::tree::degree(nd, &h.tree) == 1 && !leaves.contains(&nd) {
                leaves.push(nd);
            }
        }
    }
    leaves.sort_unstable();
    let set: FxHashSet<crate::tree::Node> = leaves.iter().copied().collect();
    let order: Vec<(crate::tree::Node, usize)> =
        leaves.iter().enumerate().map(|(i, &nd)| (nd, i)).collect();
    crate::analysis::state_lumping::state_key(h, &set, &order)
}

pub(crate) fn engine_move_chain_inner(s: EngineState, n: usize) -> MoveChainOut {
    engine_move_chain_inner_with_stop(s, n, None)
}

/// The chain loop, with the ONE caller-driven early stop.  See `run_mcmc_native_with_stop` for why the
/// clock lives at the boundary and this takes a predicate rather than a config field.
pub(crate) fn engine_move_chain_inner_with_stop(
    s: EngineState,
    n: usize,
    should_stop: Option<&dyn Fn() -> bool>,
) -> MoveChainOut {
    engine_move_chain_inner_observed(s, n, should_stop, None)
}

/// The chain loop with BOTH caller-driven seams: the early stop, and the per-move boundary observer
/// `--diagnostics-json` needs.
///
/// ⛔⛔ **`on_move` EXISTS BECAUSE THE ENGINE MUST NOT OWN A CLOCK, and that is a property of the
/// TARGET, not a preference.**  The reference brackets each move with `Date.now()`
/// (`ts/mcmc-runner.ts:4658,4795`) to fill `wallClockByMoveType`.  This engine ships as the
/// `wasm32-unknown-unknown` cdylib, where std has no monotonic clock and this repo carries no shim,
/// and `run_mcmc_native_with_stop` states the firewall as an absolute.  So the engine says only
/// WHEN — `f(None)` before the move, `f(Some(code))` after — and whoever supplied the hook says how
/// long.  Exactly the seam `--max-seconds` already uses, pointed the other way.
///
/// ⚠ The window therefore INCLUDES move selection, where the reference's starts just after it
/// (`moveType` is known there; here it is not known until `step()` returns).  That is a declared
/// difference and it is unobservable in the gate: `totalMs` is wall clock, so the two tiers could
/// never be byte-compared on it anyway.
pub(crate) fn engine_move_chain_inner_observed(
    mut s: EngineState,
    n: usize,
    should_stop: Option<&dyn Fn() -> bool>,
    on_move: Option<&dyn Fn(Option<u8>)>,
) -> MoveChainOut {
    let mut trace = Vec::with_capacity(n);
    let mut log_likelihoods = Vec::with_capacity(n);
    let mut log_priors = Vec::with_capacity(n);
    // §I1 runner R2 — thinning + burn-in (TS runMCMC: emit a thinned record at `(iter+1)%thinning==0`,
    // discarding the first `burnIn` ITERATIONS' thinned records).  A pure SELECTION of the already-
    // bit-identical per-iter series (L1 store-don't-recompute — push the cached ll/lp, never re-eval).
    // thinning/burn_in come via x5_json (default 1/0 ⇒ thinned == per-iter ⇒ byte-identical).
    let (thinning, burn_in) = (s.thinning.max(1), s.burn_in_iters);
    let record_sampled = s.record_sampled; // §I1 R3
    let record_per_iter = s.record_per_iter; // §I1 R4
    let mut log_likelihood_thinned: Vec<f64> = Vec::new();
    let mut log_prior_thinned: Vec<f64> = Vec::new();
    let mut burn_in_records: usize = 0;
    let mut sampled_histories: Vec<HistoryRecord> = Vec::new(); // §I1 R3 (empty unless record_sampled)
    // §A4 T2.8 — per-thinned-post-burn-in `(gamma_alpha, p_inv)`, index-parallel to sampled_histories (same
    // record_sampled gate).  `--rate4site` under `--gamma` reads each draw's SAMPLED α (TS resolveGrid reads
    // `rates.gammaAlpha` off each sample's extra).  Readout-only ⇒ byte-neutral.
    let mut sampled_sub_mix: Vec<(f64, f64)> = Vec::new();
    let mut sampled_tree_prior_params: Vec<Vec<f64>> = Vec::new();
    let mut sampled_site_classes: Vec<Vec<u32>> = Vec::new();
    let mut sampled_psi: Vec<Vec<(Node, Node, Vec<u8>)>> = Vec::new(); // W5-35
    // `--samples` v2 — the per-draw reference parameter slots (see `MoveChainOut`).
    let mut sampled_param_slots: Vec<Vec<(String, Vec<f64>)>> = Vec::new();
    let mut state_key_trace: Vec<String> = Vec::new();
    let mut state_key_move_type: Vec<u8> = Vec::new();
    let mut scalar_param_names: Vec<String> = Vec::new();
    let mut sampled_scalar_params: Vec<Vec<f64>> = Vec::new();
    let mut sampled_node_times: Vec<Vec<(Node, f64)>> = Vec::new();
    let mut sampled_clock_rates: Vec<Vec<(Node, Node, f64)>> = Vec::new();
    // §I1-WIRE — per-thinned-post-burn-in-sample trace diagnostics for the native `--trace` TSV: the 0-based
    // iteration index + treeHeight/totalTreeLength/alignmentLength (TS onThinnedSample → writeTraceRow).
    // Populated under the SAME `record_sampled` gate ⇒ empty by default ⇒ byte-neutral.
    let mut thinned_iters: Vec<usize> = Vec::new();
    let mut thinned_tree_height: Vec<f64> = Vec::new();
    let mut thinned_total_tree_length: Vec<f64> = Vec::new();
    let mut thinned_alignment_length: Vec<usize> = Vec::new();
    // §I1 R8 — per-sampled-history seqLen Σ/max (parallel to sampled_histories; TS trace.totalSeqLength/maxSeqLength).
    let mut total_seq_length: Vec<usize> = Vec::new();
    let mut max_seq_length: Vec<usize> = Vec::new();
    // §I1 R4 — per-iter move-type/accept (empty unless record_per_iter) + the lengthCapRejections counter
    // (reset to 0; respects_length_cap increments it on each cap-caused rejection during the chain below).
    let mut per_iter_move_type: Vec<u8> = Vec::new();
    let mut per_iter_accepted: Vec<bool> = Vec::new();
    // §I1 R5a-2/R5b/R7 — hands-free --target-ess stop + the per-cadence ESS snapshot series (full snapshot:
    // samples, essLL, rHatLL, essAlignment, essTopology, burnIn, postBurnIn).  R7: `stopped_reason` defaults
    // to "iterations" (TS `result.stoppedReason` init, mcmc-runner.ts:4023 — the chain ran its full N), set
    // to "targetESS" iff the ESS stop fires, or "cancelled" iff the caller-supplied stop predicate does
    // (TS `stoppedReason: 'cancelled'`, which is ALSO how a boundary wall-clock cap surfaces — the kernel
    // owns no clock; see `run_mcmc_native_with_stop`).  ⚠ An earlier version of this comment said
    // 'cancelled' was DEFER-BY-NAME and "not single-chain"; that was WRONG on both counts — `shouldStop`
    // is the single-chain mechanism, and it is what `--max-seconds` rides on.  ('asdsf' IS multi-chain.)
    let mut stopped_reason: Option<String> = Some("iterations".to_string());
    let mut ess_checks: Vec<(usize, f64, f64, f64, f64, usize, usize)> = Vec::new();
    // §I1 R5b — the per-thinned-sample structure signatures (parallel to log_likelihood_thinned), accumulated
    // ONLY when the ESS stop needs structure info (a structure metric, or TS alsoComputeAlignment) AND records
    // are kept — mirroring TS `recordSampled ? sampledHistories : undefined`.  Empty ⇒ histPost empty ⇒ the
    // structure metrics are NaN (the logL-only path, byte-identical to R5a-2).  Run-constant gate ⇒ sigs stay
    // index-parallel to the thinned logL.
    let need_ess_sigs = s.target_ess.is_some() && record_sampled && (s.ess_metric != "logL" || s.ess_also_compute_alignment);
    let mut sampled_sigs: Vec<crate::analysis::trace_diag::HistSig> = Vec::new();
    let cfg_record_state_keys = s.record_state_keys; // W5-18
    let cfg_record_move_obs = s.record_move_obs; // `--diagnostics-json`
    let mut move_obs_acc: rustc_hash::FxHashMap<u8, (f64, f64, usize)> = Default::default();
    let cfg_state_key_branch_bins = s.state_key_branch_bin_edges.clone(); // W5 brlen projection
    // ★ W5-57: arm the proposal recorder for this chain (and drop any rows a previous chain on this
    //   thread left behind).  Disarmed + drained after the loop.
    crate::engine::proposal_rec_arm(s.record_proposals);
    // `--nn-log-trajectories`: same discipline — arm (and drop any rows a previous chain on this
    // thread left behind); disarmed + drained after the loop.
    attach_rec_arm(s.record_attach_selections);
    LENGTH_CAP_REJ.with(|c| c.set(0));
    for iter in 0..n {
        // ★ The ONLY caller-driven early stop (TS `config.shouldStop`, mcmc-runner.ts:4552).  Checked
        //   BEFORE the iteration is committed, so a stop neither counts the iteration nor runs a move.
        //   `None` ⇒ this is a nullable test and nothing else ⇒ byte-identical.
        if let Some(stop) = should_stop {
            if stop() {
                stopped_reason = Some("cancelled".to_string());
                break;
            }
        }
        if cfg_record_state_keys && iter == 0 {
            state_key_trace.push(lumped_state_key_with(&s.history, &cfg_state_key_branch_bins));
        }
        // `--diagnostics-json`: snapshot what the observations are measured AGAINST.  ⚠ The tree
        // clone is unconditional while armed because the move TYPE is not known until `step()`
        // returns — selection happens inside it — so there is no way to clone only for a topology
        // move.  Disarmed, none of this runs.
        let obs_before: Option<(f64, Tree)> = if cfg_record_move_obs {
            Some((s.cur_ll + s.log_prior_full(), s.history.tree.clone()))
        } else {
            None
        };
        // The BOUNDARY's timing window opens here.  ⛔ The engine never reads a clock (the firewall);
        // it only says WHEN, and the `[[bin]]` that supplied the hook says how long.
        if let Some(f) = on_move {
            f(None);
        }
        let (move_type, log_hr, accepted) = s.step();
        if let Some(f) = on_move {
            f(Some(move_type));
        }
        if let Some((t_before, pre_tree)) = obs_before {
            let slot = move_obs_acc.entry(move_type).or_insert((0.0, 0.0, 0));
            // ESJD over EVERY proposal — a reject contributes exactly 0 because the target is
            // unchanged, which is the reference's own construction (`ts/mcmc-runner.ts:4913`).
            let d = (s.cur_ll + s.log_prior_full()) - t_before;
            slot.0 += d * d;
            // RF only for an ACCEPTED topology move, pre-tree vs post-tree (`:4849`).
            if accepted && crate::runner::topology_move_codes().contains(&move_type) {
                let rf = robinson_foulds(&pre_tree, &s.history.tree) as f64;
                slot.1 += rf;
                if rf > 0.0 {
                    slot.2 += 1;
                }
            }
        }
        // `--nn-log-trajectories`: the move cannot know its own iteration index, so the rows it
        // just recorded are stamped here with the RAW 0-based loop index, which is what the
        // reference's `onProposal(iter, …)` passes.
        //
        // ⚠ I FIRST WROTE `iter + 1` ON THE EVIDENCE THAT THE REFERENCE'S FIRST JSONL ROW READS
        // `"iter":1`, AND THAT INFERENCE WAS WRONG: the first row reads 1 because the first
        // RECORDED PROPOSAL happens at loop index 1, not because the index is 1-based.  ✔ The
        // cross-tier comparison caught it — every row was off by exactly one while `logHR`, `j`,
        // `x`, `logWs` and `chosenIdx` all matched to the byte.  Read the MAPPING, not one value.
        attach_rec_stamp_iter(iter);
        trace.push(MoveTraceRecord { move_type, log_hr, accepted });
        if cfg_record_state_keys && accepted {
            state_key_trace.push(lumped_state_key_with(&s.history, &cfg_state_key_branch_bins));
            state_key_move_type.push(move_type);
        }
        if record_per_iter {
            per_iter_move_type.push(move_type);
            per_iter_accepted.push(accepted);
        }
        // §P3 inc2 — per-iteration series (TS pushes currentLL/currentPrior EVERY iter, post-move).
        // F4.4: the recorded series IS the chain's target `cur_ll`, matching TS's resident `currentLL`.
        // ⛔ It is NOT re-scaled by β here: since 2026-12-16 β IS the substitution temperature and is
        //    already inside `cur_ll` (`temper_logsub` within `engine_likelihood`).  Multiplying again
        //    would temper the substitution half TWICE and the indel half ONCE — the defect the
        //    `log_likelihood_untempered_thinned` series used to paper over.
        let ll = s.cur_ll;
        let lp = s.log_prior_full();
        log_likelihoods.push(ll);
        log_priors.push(lp);
        let mut ess_stop = false;
        if (iter + 1) % thinning == 0 {
            if iter < burn_in {
                burn_in_records += 1;
            } else {
                log_likelihood_thinned.push(ll);
                log_prior_thinned.push(lp);
                // §I1 R3 — snapshot the resident History at THIS thinned post-burn-in iter (same order/condition
                // as the thinned scalar series; a standalone deep copy via serialize_history_record — L-clone).
                if record_sampled {
                    sampled_histories.push(serialize_history_record(&s));
                    // W5-35 — ψ alongside the history, in CANONICAL branch-key order so the row is
                    // comparable across samples (an `FxHashMap`'s iteration order is not a property
                    // of the model).
                    if let Some(md) = s.mixdom_term.as_ref() {
                        let mut rows: Vec<(Node, Node, Vec<u8>)> = md
                            .sampled.psi
                            .iter()
                            .map(|(bk, path)| {
                                let (lo, hi) = crate::tree::parse_branch(*bk);
                                (lo, hi, path.clone())
                            })
                            .collect();
                        rows.sort_by_key(|(lo, hi, _)| (*lo, *hi));
                        sampled_psi.push(rows);
                    }
                    // `--samples` v2 — the reference's per-draw `#=GF param.<slot>` values, taken from
                    // the SAME `capture_sampled_slots()` walk the checkpoint uses so the two cannot
                    // disagree about what a slot is called.  Filtered to the reference's CLOSED list
                    // and kept in ITS order, because that order is the emission order.
                    //
                    // ⚠ The full capture is taken and then filtered rather than reaching into the four
                    // owning residents directly: a targeted capture would re-state which resident owns
                    // which slot name, and that is the hand-maintained-list drift class this estate
                    // keeps paying for.  The cost sits behind `record_sampled` and is paid once per
                    // THINNED draw, not per iteration.
                    {
                        let mut all = s.capture_sampled_slots();
                        // ⛔⛔ FOUR OF THE TWELVE HAVE NO RESIDENT TO DECLARE THEM, and that is a MEASURED
                        //    property of this engine, not an oversight here: the I6b resident census found
                        //    `indel` and `sub_mix` among the *"genuinely-unowned"* slot names — their state
                        //    lives as plain `EngineState` fields (`lambda`/`mu`/`r`, `sub.mix.*`), so
                        //    `capture_sampled_slots()` returns nothing for them.
                        //    ✔ MEASURED before this block existed: `--gtr` and `--sample-cmixture` were
                        //    byte-identical to the reference (their slots DO come from residents) while
                        //    `--sample-indel`, `--gamma`, `--invariable` emitted NO param line at all.
                        //
                        //    ⚠ THE PRESENCE PREDICATE IS THE STRUCTURE FLAG, NOT THE VALUE.  `--invariable`
                        //    SEEDS `p_inv = 0` (the Batch-C ⑨ trap this file has already paid for), so a
                        //    `p_inv > 0.0` test would silently drop the slot from every draw before the
                        //    first accepted slide.  `sub.moves` is `Some` iff a rate mixture was CONFIGURED
                        //    (`SubModel::none()` carries `None`), independent of its move weights, which is
                        //    exactly the reference's rule: the slot exists iff the TERM registered it.
                        let mix_terms = s.sub.moves;
                        if s.indel.is_some() {
                            all.push((
                                "indel.rates".to_string(),
                                crate::engine::slots::SlotValue::RealArray(vec![s.lambda, s.mu, s.r]),
                            ));
                        }
                        if mix_terms.is_some_and(|m| m.has_gamma) {
                            all.push((
                                "rates.gammaAlpha".to_string(),
                                crate::engine::slots::SlotValue::RealArray(vec![s.sub.mix.gamma_alpha]),
                            ));
                            all.push((
                                "rates.gammaK".to_string(),
                                crate::engine::slots::SlotValue::RealArray(vec![s.sub.mix.gamma_k as f64]),
                            ));
                        }
                        if mix_terms.is_some_and(|m| m.has_invariable) {
                            all.push((
                                "rates.invariantFraction".to_string(),
                                crate::engine::slots::SlotValue::RealArray(vec![s.sub.mix.p_inv]),
                            ));
                        }
                        let mut row: Vec<(String, Vec<f64>)> = Vec::new();
                        for name in crate::engine::slots::SAMPLED_PARAM_SLOTS {
                            if let Some((_, v)) = all.iter().find(|(n, _)| n == name) {
                                if let crate::engine::slots::SlotValue::RealArray(xs) = v {
                                    row.push(((*name).to_string(), xs.clone()));
                                }
                            }
                        }
                        sampled_param_slots.push(row);
                    }
                    // §A4 T2.8 — parallel to sampled_histories: each draw's (α_γ, p_inv) for the rate4site report.
                    sampled_sub_mix.push((s.sub.mix.gamma_alpha, s.sub.mix.p_inv));
                    // W5-3 — the dated chain's own state, which no length-derived channel can see
                    // (`upDown` preserves ρ·Δt).  Sorted so the read-out is deterministic.
                    // W5-5 — the sampled SCALAR model parameters.  The schema is built once, from
                    // whichever owners are resident; the row is index-parallel to it.  ⚠ Adding an
                    // owner is ONE pair of pushes here and nothing else.
                    {
                        let first = scalar_param_names.is_empty();
                        let mut row: Vec<f64> = Vec::new();
                        let mut push = |name: &str, v: f64, row: &mut Vec<f64>| {
                            if first {
                                scalar_param_names.push(name.to_string());
                            }
                            row.push(v);
                        };
                        push("indel.lambda", s.lambda, &mut row);
                        push("indel.mu", s.mu, &mut row);
                        push("indel.r", s.r, &mut row);
                        push("rates.gammaAlpha", s.sub.mix.gamma_alpha, &mut row);
                        push("rates.pInv", s.sub.mix.p_inv, &mut row);
                        // ★ DERIVED, not hand-written.  Each resident declares its own trace
                        // entries as `(name, value)` pairs via `engine::slots::SampledSlots`, and
                        // this loop is the only place they are emitted.  What used to be here was
                        // ELEVEN hand-written blocks restating, per resident, which of its fields
                        // are sampled and how they are named — a second copy of a fact the
                        // `*ResumeState` mirrors and (for `--families`) a linkage spec each need
                        // too, and which therefore drifted: ✔ MEASURED, this writer covered 6 of 15
                        // residents while the resume mirrors covered 2 of 12, and `run.rs` itself
                        // records that `--gtr`'s parameters "had no channel at all" until a later
                        // increment noticed.
                        //
                        // ⛔ THE ORDER IS THE CONTRACT.  The sequence below reproduces the previous
                        // hand-written order exactly, because the trace's column order is observable
                        // output; it is asserted by a byte-identity A/B over configs exercising each
                        // resident, not by the census (which only compares NAMES).
                        //
                        // ⚠ `indel.*`, `rates.*` and `bl.*` stay inline: they are not residents —
                        // they read `EngineState`'s own scalars and its branch-length map — and
                        // half-declaring them would be a worse lie than leaving them visible here.
                        // ★ DERIVED from `declare_trace_residents!` (engine/state.rs) — the ONE place the
                        // resident set and its column ORDER are declared.  The hand-written array that used to
                        // live here could lose an entry with every slot-census test still green.
                        for group in s.trace_resident_entries() {
                            for (name, v) in group {
                                push(&name, v, &mut row);
                        }
                        }
                        // W5-26 — per-sample BRANCH LENGTHS, named `bl.{lo}_{hi}`.  ⚠ Only under
                        // `record_sampled`, and the schema is fixed from the first sample, so a
                        // chain whose TOPOLOGY moves would see its branch set change underneath the
                        // names: a cell reading these must hold the topology fixed, which is the
                        // only regime where a per-branch series means anything anyway.
                        for (lo, hi, v) in s.branch_lengths_sorted() {
                            push(&format!("bl.{lo}_{hi}"), v, &mut row);
                        }
                        sampled_scalar_params.push(row);
                    }
                    // W5-14 — the per-column CLASS ASSIGNMENTS of whichever per-column owner is
                    // resident, flattened by SORTED coord key.  ⚠ The sort is what makes the row
                    // comparable across samples at all: a `z_map` is an FxHashMap, so its iteration
                    // order is not a property of the model and column 0 would not stay column 0.
                    // ⚠ The coord key encodes the COLUMN, so this is only a stable per-column trace
                    // while the alignment is fixed — every consumer of it is a fixed-alignment cell.
                    {
                        let zm = s
                            .site_omega
                            .as_ref()
                            .map(|r| &r.sampled.z_map)
                            .or_else(|| s.site_nu.as_ref().map(|r| &r.sampled.z_map))
                            // W5-27 — CAT's own per-column class map.  ⚠ Unlike the fixed-grid
                            // owners above, CAT's class COUNT grows and shrinks with the DP, so the
                            // ids here are not drawn from a fixed set; a consumer must compare
                            // class EQUALITY between columns rather than read an id as a label.
                            .or_else(|| s.cat.as_ref().map(|r| &r.sampled.z_map))
                            // W5-36 — MutSel-sites.  ⚠ Back to a FIXED grid: its K profiles are a
                            // constant of the run, so unlike CAT the id IS a label here.
                            .or_else(|| s.mutsel_sites.as_ref().map(|r| &r.sampled.z_map))
                            // W5-38 — branch-site ω (4 fixed site classes).
                            .or_else(|| s.branch_site_omega.as_ref().map(|r| &r.sampled.z_map));
                        // ⚠⚠ THIS CHAIN IS A HAND-MAINTAINED LIST OF OWNERS, and an owner missing
                        // from it traces NOTHING — silently, since an empty channel is also what a
                        // run with no per-column owner legitimately produces.  ✔ That is not
                        // hypothetical: branch-site ω was absent until W5-38, and the only thing
                        // that caught it was a consumer asserting the channel is PARALLEL to
                        // `sampled_histories`.  ⇒ every consumer should assert that length match,
                        // and a new per-column owner must be added here.
                        // [[hand-maintained-list-drift-class]]
                        if let Some(zm) = zm {
                            let mut ks: Vec<(&String, usize)> = zm.iter().map(|(k, &v)| (k, v)).collect();
                            ks.sort_by(|a, b| a.0.cmp(b.0));
                            sampled_site_classes.push(ks.into_iter().map(|(_, v)| v as u32).collect());
                        }
                    }
                    // W5-7 — whichever tree prior is active, flattened by the SAME extractor the
                    // `final_tree_prior_params` read-out uses, so the two cannot disagree.
                    if let Some(m2) = s.mode2.as_ref() {
                        sampled_tree_prior_params.push(tree_prior_sampled_params(m2));
                    }
                    if let Some(m2) = s.mode2.as_ref() {
                        let mut nt: Vec<(Node, f64)> = m2.node_times.iter().map(|(&n, &t)| (n, t)).collect();
                        nt.sort_by_key(|x| x.0);
                        sampled_node_times.push(nt);
                        let mut cr: Vec<(Node, Node, f64)> = m2
                            .clock_rates
                            .iter()
                            .map(|(&bk, &r)| { let (a, b) = crate::tree::parse_branch(bk); (a, b, r) })
                            .collect();
                        cr.sort_by_key(|x| (x.0, x.1));
                        sampled_clock_rates.push(cr);
                    }
                    // §I1 R8 — per-sampled-history seqLen Σ/max over ALL nodes (integer ⇒ order-independent).
                    total_seq_length.push(s.history.seq_len.values().map(|&v| v as usize).sum());
                    max_seq_length.push(s.history.seq_len.values().map(|&v| v as usize).max().unwrap_or(0));
                    // §I1-WIRE — the native --trace row diagnostics (TS onThinnedSample passes `iter`; the row
                    // uses `iter+1`).  treeHeight/totalTreeLength/alignmentLength of THIS thinned post-burn-in history.
                    thinned_iters.push(iter);
                    thinned_tree_height.push(trace_tree_height(&s.history));
                    thinned_total_tree_length.push(trace_total_tree_length(&s.history));
                    thinned_alignment_length.push(trace_alignment_length(&s.history));
                }
                // §I1 R5b — the parallel structure signature (TS sampledHistories feeding the structure ESS),
                // pushed BEFORE the ESS check so it includes the current thinned sample (TS pushes
                // sampledHistories at mcmc-runner.ts:4714, before the check at :4725).
                if need_ess_sigs {
                    sampled_sigs.push(history_signature(&s.history));
                }
                // §I1 R5a-2/R5b — hands-free ESS check (TS mcmc-runner.ts:4725-4755, INSIDE the post-burn-in
                // else, AFTER pushing the thinned sample).  Fires at `n >= ess_min_samples && n %
                // ess_check_interval == 0` over the (bit-identical) thinned logL + sigs.  All four metrics
                // (logL/alignment/topology/mixed) via trace_stop_ess; essTarget per metric drives the stop.
                if let Some(target) = s.target_ess {
                    let nthin = log_likelihood_thinned.len();
                    if nthin >= s.ess_min_samples && nthin % s.ess_check_interval == 0 {
                        let (ess_ll, r_hat_ll, ess_aln, ess_topo, ess_target, b_in, p_bin) = crate::analysis::trace_diag::trace_stop_ess(
                            &log_likelihood_thinned, &sampled_sigs, &s.ess_metric, s.ess_also_compute_alignment, 200,
                        );
                        ess_checks.push((nthin, ess_ll, r_hat_ll, ess_aln, ess_topo, b_in, p_bin)); // TS onDiagnostic snapshot
                        // Stop when essTarget finite && >= target (TS: Number.isFinite(essTarget) && >=).
                        if ess_target.is_finite() && ess_target >= target {
                            stopped_reason = Some("targetESS".to_string());
                            ess_stop = true;
                        }
                    }
                }
            }
        }
        if ess_stop {
            break; // TS mcmc-runner.ts:4760 `if (essStop) break;` — after the thinned block, before onProposal
        }
    }
    let length_cap_rejections = LENGTH_CAP_REJ.with(|c| c.get()); // §I1 R4 — cap-caused rejections over the chain
    let proposal_rows: Vec<(String, String, f64, f64, bool, u8)> =
        crate::engine::proposal_rec_take()
            .into_iter()
            .map(|r| (r.src, r.tgt, r.src_ll, r.tgt_ll, r.accepted, r.move_type))
            .collect(); // ★ W5-57 (port-debt H-9)
    let move_obs: Vec<(u8, f64, f64, usize)> = {
        // Canonical by move code — a map iteration order must never reach an output file.
        let mut v: Vec<(u8, f64, f64, usize)> =
            move_obs_acc.iter().map(|(k, t)| (*k, t.0, t.1, t.2)).collect();
        v.sort_unstable_by_key(|r| r.0);
        v
    };
    #[allow(clippy::type_complexity)]
    let attach_selections: Vec<(usize, u8, bool, f64, Node, Node, Vec<BranchKey>, Vec<f64>, usize)> =
        attach_rec_take()
            .into_iter()
            .map(|r| (r.iter, r.move_type, r.accepted, r.log_hr, r.j, r.x, r.cand_branches, r.log_ws, r.chosen_idx))
            .collect(); // `--nn-log-trajectories`
    let mut final_pairwise: Vec<(Node, Node, Vec<[usize; 2]>)> = s
        .history
        .pairwise
        .iter()
        .map(|(&bk, p)| {
            let (lo, hi) = parse_branch(bk);
            (lo, hi, p.clone())
        })
        .collect();
    final_pairwise.sort_unstable_by_key(|&(a, b, _)| (a, b));
    let final_gtr = s.gtr.as_ref().map(|gm| (gm.sampled.exch.clone(), gm.sampled.freq.clone()));
    let final_gy94 = s.gy94.as_ref().map(|gy| (gy.sampled.omega, gy.sampled.kappa));
    let final_raser = s.raser.as_ref().map(|rs| (rs.sampled.nu, rs.sampled.alpha));
    let final_trait = s.trait_model.as_ref().map(|tm| (tm.sampled.exch.clone(), tm.sampled.freq.clone(), tm.sampled.rate, tm.sampled.indicators.clone()));
    let final_ancestral = s.ancestral_resident.as_ref().map(|anc| {
        let mut v: Vec<(Node, Vec<u32>)> = anc.iter().map(|(&n, seq)| (n, seq.clone())).collect();
        v.sort_by_key(|&(n, _)| n); // ascending node order (deterministic read-out from the FxHashMap)
        v
    });
    let final_mutsel = s.mutsel.as_ref().map(|ms| (ms.sampled.fitness.clone(), ms.sampled.kappa));
    let final_site_omega = s.site_omega.as_ref().map(|so| {
        let mut zm: Vec<(String, usize)> = so.sampled.z_map.iter().map(|(k, &v)| (k.clone(), v)).collect();
        zm.sort_unstable();
        (zm, so.sampled.weights.clone())
    });
    let final_site_nu = s.site_nu.as_ref().map(|sn| {
        let mut zm: Vec<(String, usize)> = sn.sampled.z_map.iter().map(|(k, &v)| (k.clone(), v)).collect();
        zm.sort_unstable();
        (zm, sn.sampled.weights.clone())
    });
    let final_mixfrag = if s.mixfrag.as_ref().is_some_and(|m| m.cfg.sample.is_some()) {
        s.mixfrag.as_ref().map(|m| (m.sampled.mixture.exts.clone(), m.sampled.mixture.weights.clone()))
    } else {
        None
    };
    let final_branch_omega = s.branch_omega.as_ref().map(|bo| bo.sampled.grid_omegas.clone());
    let final_branch_site_omega = s.branch_site_omega.as_ref().map(|bs| {
        let mut zm: Vec<(String, usize)> = bs.sampled.z_map.iter().map(|(k, &v)| (k.clone(), v)).collect();
        zm.sort_unstable();
        (zm, bs.sampled.weights.clone(), [bs.sampled.omega0, bs.sampled.omega2])
    });
    let final_mutsel_sites = s.mutsel_sites.as_ref().map(|ms| {
        let mut zm: Vec<(String, usize)> = ms.sampled.z_map.iter().map(|(k, &v)| (k.clone(), v)).collect();
        zm.sort_unstable();
        let flat: Vec<f64> = ms.sampled.profiles.iter().flatten().copied().collect();
        (zm, ms.sampled.weights.clone(), flat)
    });
    let final_cat = s.cat.as_ref().map(|cr| {
        let mut zm: Vec<(String, usize)> = cr.sampled.z_map.iter().map(|(k, &v)| (k.clone(), v)).collect();
        zm.sort_unstable();
        let flat: Vec<f64> = cr.sampled.profiles.iter().flatten().copied().collect();
        (zm, cr.sampled.profiles.len(), flat, cr.sampled.alpha_z, cr.sampled.rho.clone().unwrap_or_default())
    });
    let final_tkfdp_potts = s.tkfdp.as_ref().map(|rs| rs.sampled.potts_slot.clone());
    let final_tkfdp_partition = s.tkfdp.as_ref().map(|rs| {
        let mut v: Vec<(String, String)> = rs.sampled.partition.iter().map(|(k, c)| (k.clone(), c.clone())).collect();
        v.sort(); // deterministic read-out from the FxHashMap
        v
    });
    let final_tkfdp_alphaz = s.tkfdp.as_ref().map(|rs| rs.sampled.alpha_z);
    let final_partition = s.partition.as_ref().map(|pr| {
        let freqs_flat: Vec<f64> = pr.sampled.freqs.iter().flatten().copied().collect();
        let exch_flat: Vec<f64> = pr.sampled.exch.iter().flatten().copied().collect();
        (pr.sampled.q.clone(), freqs_flat, exch_flat)
    });
    let final_cmixture = s.cmixture.as_ref().map(|cm| {
        let freqs_flat: Vec<f64> = cm.sampled.frequencies.iter().flatten().copied().collect();
        (cm.sampled.weights.clone(), freqs_flat, cm.sampled.exchangeabilities.clone())
    });
    let mut final_seqs: Vec<(Node, Vec<u32>)> = s.history.seqs.iter().map(|(&n, v)| (n, v.clone())).collect();
    final_seqs.sort_unstable_by_key(|&(n, _)| n);
    let mut final_edges: Vec<[Node; 2]> = s.history.tree.iter().map(|&bk| { let (a, b) = parse_branch(bk); [a, b] }).collect();
    final_edges.sort_unstable();
    let (final_node_times, final_clock_rates, final_ne, final_tree_prior_params) = match &s.mode2 {
        Some(m2) => {
            let mut nt: Vec<(Node, f64)> = m2.node_times.iter().map(|(&n, &t)| (n, t)).collect();
            nt.sort_unstable_by_key(|&(n, _)| n);
            let mut cr: Vec<(Node, Node, f64)> = m2.clock_rates.iter().map(|(&bk, &rate)| { let (lo, hi) = parse_branch(bk); (lo, hi, rate) }).collect();
            cr.sort_unstable_by_key(|&(a, b, _)| (a, b));
            (Some(nt), Some(cr), Some(m2.ne), tree_prior_sampled_params(m2))
        }
        None => (None, None, None, Vec::new()),
    };
    let final_sampled_ancestors = match &s.mode2 {
        Some(m2) => { let mut v: Vec<Node> = m2.sampled_ancestors.iter().copied().collect(); v.sort_unstable(); v }
        None => Vec::new(),
    };
    let final_psi = s.mixdom_term.as_ref().map(|md| {
        let mut rows: Vec<(Node, Node, Vec<u8>)> = md.sampled.psi.iter().map(|(&bk, p)| { let (lo, hi) = parse_branch(bk); (lo, hi, p.clone()) }).collect();
        rows.sort_unstable_by_key(|&(a, b, _)| (a, b));
        rows
    });
    let final_mixdom = s.mixdom_term.as_ref().map(|md| {
        let freq: Vec<f64> = md.sampled.params.domains.iter().flat_map(|dm| dm.freq.iter().copied()).collect();
        let exch: Vec<f64> = md.sampled.params.domains.iter().flat_map(|dm| dm.exch.iter().copied()).collect();
        let indel: Vec<f64> = md.sampled.params.domains.iter().flat_map(|dm| [dm.ins_rate, dm.del_rate]).collect();
        (freq, exch, indel, md.sampled.params.dom_dist.clone(), md.sampled.params.kappa_main)
    });
    let acceptance = crate::runner::summarize_acceptance(&trace);
    let final_move_weights = s.adapt.as_ref().map(|a| a.active.iter().copied().zip(a.raw.iter().copied()).collect::<Vec<_>>());
    let move_weight_adapt_count = s.adapt.as_ref().map(|a| a.count);
    // CO-4 Tier B: snapshot the final adapted guarded logσ (sorted by code for determinism).
    let final_guarded_log_sigma = {
        let mut v: Vec<(usize, f64)> = s.guarded_log_sigma.iter().map(|(&c, &ls)| (c, ls)).collect();
        v.sort_by_key(|&(c, _)| c);
        v
    };
    let iterations = trace.len(); // §I1 R7 — actual committed-iteration count (= N, or the stop iter if early)
    let wall_clock_ms = vec![0.0f64; log_likelihood_thinned.len()]; // §I1 R8 — TS logLikelihoodThinned.map(()=>0)
    let final_rng_state = s.rng.save_state(); // §I1 R8 — exact MT stream position (== TS result.finalRngState)
    // C2b: the UNTEMPERED (T=1) swap components of the final history.  `log_sub_history_mix` is untempered by
    // construction (only SubFactor::Folded::log_sub applies `temper_logsub`); `log_indel_history(…, 1.0)` is
    // the base-TKF92 indel at T=1.  (Owner/override × replica is deferred-by-name; base/folded is the scope.)
    // C2b replica swap criterion needs the UNTEMPERED (T=1) current logSub.  Dispatch through the SAME
    // SubFactor the move loop uses (`SubOwnerRef::sub_factor`) so per-column / compound owners score through their
    // resident — the old hardcoded `log_sub_history_mix(&s.history, &s.q, &s.pi, …)` passed the BASE q/pi/
    // obs_table and PANICKED (`unreachable`) on the compound-alphabet owners (SiteNu m·A, TkfDp), and would
    // mis-score the other per-column owners (Cat/site-ω/…).  `mix.t_sub` forced to 1.0 so the Folded arm
    // (base / +Γ / +I / GTR / GY94 / MutSel / RASER — q folded into `s.q`) is UNtempered; this is
    // BYTE-IDENTICAL to the old line for every case that did not panic (the Folded arm is
    // `temper_logsub(log_sub_history_mix(…), 1.0)` = `log_sub_history_mix(…)`, which ignores `t_sub`), and
    // the field is consumed only by the base-TKF92-only replica swap, so no non-replica gate compares it.
    // ⛔⛔ **MIXDOM OWNS BOTH FACTORS AND IS NOT A `SubOwnerRef` TAG, so the shared dispatch above
    //    scores the WRONG ENERGIES for it** — the third face of the same gap the two blocks above
    //    close.  ✔ The reference's split is read off its own override registration
    //    (`ts/substmodels/mixdom.ts`: `orderedFactorKey: 'substitution-felsenstein'`,
    //    `ownedZeroFactors: ['indel-pairhmm']`), and `makeTargetLogLikelihoodComponents` routes the
    //    swap's untempered components THROUGH those overrides ⇒ `logSub` IS the whole ordered logZ
    //    and `logIndel` is identically **0**.  The native was handing the swap criterion the
    //    base-TKF92 fold on the DECOUPLED `q`/`pi` plus a base-TKF92 indel — two quantities MixDom's
    //    target does not contain.
    //    ⚠ It is invisible to the per-iteration TRACE: a differing swap decision at the LAST block
    //    boundary moves only `-o`, which is why the measured symptom was a cold trace byte-identical
    //    to the reference beside a final history whose branch lengths were a different rung's.
    //    ★ **`--summed-out-msa` IS THE SECOND BOTH-FACTOR OWNER AND TAKES THE IDENTICAL ARM**, and
    //    that is read off its own registration rather than inferred from MixDom:
    //    `ts/ancestral-target.ts:166-168` is the SAME split — `['substitution-felsenstein',
    //    seqOverride]` plus `['indel-pairhmm', async () => 0]` — so the swap's untempered `logSub`
    //    is the whole `ell(h, anc)` and its `logIndel` is identically 0.
    //    ⚠ **UNREACHABLE TODAY, and kept anyway** — `final_log_*_untempered` has exactly ONE
    //    consumer (`bin/evolmoves/replica.rs`), and `--summed-out-msa × --replica` is refused on a
    //    MEASURED REFERENCE defect (GitHub issue #76).  So this arm costs nothing today and is
    //    correct on the day that refusal lifts, which is the only time anything would connect the
    //    two changes.  It is ALSO why the 22-config byte-neutrality A/B could not have seen it.
    let (final_log_sub_untempered, final_log_indel_untempered) = match (s.mixdom_term.as_ref(), s.summed_out.as_ref()) {
        (Some(md), _) => (
            mixdom_forward_logz_ordered(&s.history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, &s.obs_table),
            0.0,
        ),
        (None, Some(so)) => (
            crate::engine::summed_out::summed_out_ell(
                &s.history, so, &so.sampled.anc, &s.q, &s.pi, s.lambda, s.mu, s.r),
            0.0,
        ),
        (None, None) => {
            // \u{2605} `target_mix()`, not `s.sub.mix`: this readout is the TARGET's untempered substitution
            //   logL, and under `--final-target` the swap model is peeled SINGLE-CLASS.  \u{26d4} Pairing the
            //   CHAIN's mixture with `s.obs_table` (the TARGET's table) is the fourth instance of that
            //   hand-spelling found in this increment, and the only one a CANONICAL-residue fixture cannot
            //   see: there both tables are the legacy family (`aug == 0`), so the coherence assert OPTS OUT
            //   and the mismatch is silent \u{2014} it took an IUPAC-bearing alignment, where the two roles really
            //   do differ in width, to make it fail loudly.
            let mut mix_ut = s.target_mix();
            mix_ut.t_sub = 1.0;
            (
                s.sub_owner().sub_factor(&s.q, &s.pi, mix_ut).log_sub(&s.history, &s.obs_table),
                log_indel_history(&s.history, s.lambda, s.mu, s.r, 1.0),
            )
        }
    };
    MoveChainOut { trace, acceptance, log_likelihoods, log_priors, log_likelihood_thinned, log_prior_thinned, burn_in_records, sampled_histories, sampled_sub_mix, sampled_node_times, sampled_clock_rates, scalar_param_names, sampled_scalar_params, sampled_tree_prior_params, sampled_site_classes, sampled_psi, sampled_param_slots, state_key_trace, state_key_move_type, proposal_rows, attach_selections, move_obs, thinned_iters, thinned_tree_height, thinned_total_tree_length, thinned_alignment_length, length_cap_rejections, per_iter_move_type, per_iter_accepted, stopped_reason, ess_checks, iterations, total_seq_length, max_seq_length, wall_clock_ms, final_rng_state, final_log_sub_untempered, final_log_indel_untempered, final_branch_lengths: s.branch_lengths_sorted(), final_history: serialize_history_record(&s), final_indel_rates: [s.lambda, s.mu, s.r], final_indel_sigma: s.indel_sigma, final_indel_window: s.indel_window, final_pairwise, final_sub_mix: [s.sub.mix.p_inv, s.sub.mix.gamma_alpha], final_gtr, final_gtr_resume: s.gtr.as_ref().map(GtrResumeState::from_model), final_gy94, final_raser, final_trait, final_ancestral, final_mutsel, final_site_omega, final_site_nu, final_mixfrag, final_branch_omega, final_branch_site_omega, final_mutsel_sites, final_cat, final_tkfdp_potts, final_tkfdp_partition, final_tkfdp_alphaz, final_extra: crate::engine::slots::serialize_extra(&s.capture_sampled_slots()).ok(), final_partition, final_cmixture, final_seqs, final_edges, final_node_times, final_mode2: s.mode2.as_ref().map(Mode2ResumeState::from_resident), final_clock_rates, final_ne, final_tree_prior_params, final_sampled_ancestors, final_psi, final_mixdom, final_mixdom_resume: s.mixdom_term.as_ref().map(MixDomResumeState::from_resident), final_move_weights, move_weight_adapt_count, final_guarded_log_sigma, final_adapt: Some(s.capture_adapt_state().to_string()) }
}

/// ★★ **W2-1 — the `--dump-engine-config` round-trip contract.**
///
/// `NativeRunConfig` gained `Serialize` so the native binary can write out the RESOLVED engine question —
/// the exact four arguments `engine_run_mcmc_native` takes. That dump is the foundation of the wasm tier's
/// post-TS oracle (W2-2): a Node harness feeds these bytes to the WASM engine and compares the trajectory
/// digest against a frozen golden cell.
///
/// ⛔ **So the dump must LOSE NOTHING.** A field that serialises but does not deserialise back would make
/// the wasm leg run a DIFFERENT question than the native leg — and the comparison would still produce a
/// number, so the harness would report a confident wrong answer rather than failing.
///
/// ⚠ **The round-trip is asserted over `serde_json::Value`, not via `PartialEq` on the struct**, because
/// the config carries `f64` fields and a derived `PartialEq` would make the contract depend on float
/// equality semantics (`NaN != NaN`) that have nothing to do with serialisation. The `Value` comparison is
/// field-for-field and recurses into every nested wire.
///
/// ⚠ **And a `Value` round-trip alone has one blind spot, which the field COUNT closes:** a field dropped
/// from serialisation ENTIRELY is absent from both sides and compares equal. The stated count is a
/// hand-written literal for the same reason `STATED_COUNTS` is elsewhere in this repo — so a field that
/// stops being written is a visible, deliberate edit rather than a silent narrowing of the dump.
#[cfg(test)]
mod dump_engine_config_contract {
    use super::*;

    /// ✔ MEASURED 2026-11-27 from a real `--dump-engine-config` run: the serialised config has this many
    /// top-level fields. ⛔ If this changes, a field was added to or removed from the engine's question —
    /// which is exactly when someone should re-read whether the wasm harness still asks the same thing.
    ///
    /// ⚠ 107 → 108 on 2026-12-02 (W12-106): `ancestral_onhp` was added so §A2 INC-4 has a
    /// config-boundary entry point at all — it had been reachable ONLY from a jest-built raw
    /// `x5_json`, which dies with TypeScript.  The key is OMITTED unless true, so the wasm oracle's
    /// bytes are unchanged for every existing cell; this literal moved because the DEFAULT config
    /// serialises the new `false`.
    ///
    /// ⚠ 108 → 109 on 2026-12-04 (W5-18): `record_state_keys` was added so the flux-balance gates
    /// can read the chain's LUMPED STATE TRACE.  ⛔ It is a TEST-TIER instrument — the CLI hardcodes
    /// it false and nothing else reads it — and the x5 key is OMITTED unless true, so the wasm
    /// oracle's bytes are unchanged for every existing cell.  This literal moved only because the
    /// DEFAULT config now serialises the new `false`.
    // ⚠ 110 -> 111: `realign_branch_pick`.  It has no `skip_serializing_if`, so it is ALWAYS in the
    // dump — which is what the wasm oracle wants, since the mode changes which branch each realign
    // move draws and a leg that silently defaulted it would be comparing two different chains.
    // ⚠ 106 -> 107 on 2026-12-20: `w_tkfdp_topology` (`\secref{cat-topology}`, MT = 118).  It likewise
    // carries NO `skip_serializing_if`, for the SAME reason and a sharper one: it is a move WEIGHT, so
    // it changes which move `selectMove` draws at every iteration — a leg that silently defaulted it to
    // 0 would run a chain with the move absent and compare it against one where it fires.  ✔ That is
    // not hypothetical: the port's one real defect was this weight arriving UNSCALED by the topology
    // class multiplier, which changed the selection distribution and nothing else, and the first byte
    // comparison failed for a reason that had nothing to do with the kernel.
    // ⚠ The x5 WIRE key is still omitted at 0.0 (so an off run's engine-facing bytes are unchanged);
    // what this literal counts is the CONFIG dump, which always carries it.
    // ⚠ 107 -> 108 on 2026-12-20: `bmtr_defer_pendant` (M3b, `\secref{deferredpendant}`).  Its x5 WIRE
    // key is omitted at `false`, so an off run's engine-facing bytes are unchanged; the CONFIG dump always
    // carries it, which is what this literal counts.
    // ⚠ BACK TO 108 from 109 on 2026-12-22, and the move is itself EVIDENCE of a defect this
    //   increment fixed: `forward_memory_budget` shipped as a plain `f64` whose serde default was ∞
    //   but whose DERIVE-Default was `0.0`, and the dump's config is built through
    //   `..Default::default()` — so it carried a FINITE 0.0, failed `skip_positive_infinity`, and was
    //   SERIALISED.  As an `Option` it is `None` at the default and correctly OMITTED, exactly as
    //   `band_width` omits ∞.  ⇒ if this ever reads 109 again with no new field, suspect the same
    //   derive-Default trap rather than bumping the number.
    const SERIALISED_FIELD_COUNT: usize = 108;

    /// The JSON-in-a-string channels. They are compared BYTE-WISE rather than parsed, because their
    /// contents are what the engine literally receives; a re-serialisation that changed key order inside
    /// one of them would be invisible to a structural comparison and fatal to a digest comparison.
    const EMBEDDED_JSON_CHANNELS: &[&str] = &["adapt_json", "tkfdp_json", "trait_json", "mode2_json"];

    fn round_trip(cfg: &NativeRunConfig) -> NativeRunConfig {
        let text = serde_json::to_string(cfg).expect("config must serialise");
        serde_json::from_str(&text).expect("config must deserialise from its own output")
    }

    /// ⛔ **The PRODUCTION default, not `Default::default()`.**
    ///
    /// ★ This distinction is the whole reason the first version of this test was VACUOUS and shipped a
    /// broken dump.  `NativeRunConfig` uses *derive*-Default, which gives `band_width: 0.0` — while the
    /// value every real run carries is `f64::INFINITY` (the full envelope, which this repo's standing rule
    /// requires for divergent alignments).  A fixture built from `Default::default()` therefore exercises
    /// the ONE value of that field which serialises cleanly, and says nothing about the one that does not.
    ///
    /// ✔ MEASURED before the fix: `--dump-engine-config` wrote `"band_width": null` and the WASM engine
    /// refused the result with `invalid type: null, expected f64` — i.e. the dump could not drive the very
    /// engine it exists to drive, while this test was green.
    fn production_defaults() -> NativeRunConfig {
        NativeRunConfig {
            band_width: f64::INFINITY,
            max_seq_length: f64::INFINITY,
            max_branch_length: f64::INFINITY,
            slide_reach: f64::INFINITY,
            bmtr_reach: f64::INFINITY,
            ..Default::default()
        }
    }

    #[test]
    fn the_config_round_trips_field_for_field() {
        let mut populated = production_defaults();
        populated.lambda = 0.011;
        populated.mu = 0.0101;
        populated.seed = 7;
        populated.n = 13;
        populated.adapt_json = r#"{"objective":"esjd","interval":200}"#.to_string();
        populated.trait_json = r#"{"states":["us","uk"]}"#.to_string();
        populated.mode2_json = r#"{"ne":1.25}"#.to_string();
        populated.tkfdp_json = Some(r#"{"cap":2}"#.to_string());

        for (label, cfg) in [
            ("derive-default", NativeRunConfig::default()),
            ("production-default", production_defaults()),
            ("populated", populated),
        ] {
            let before = serde_json::to_value(&cfg).expect("to_value");
            let after = serde_json::to_value(round_trip(&cfg)).expect("to_value");
            assert_eq!(before, after, "{label}: the config did not round-trip field-for-field");

            let (b, a) = (before.as_object().unwrap(), after.as_object().unwrap());
            for ch in EMBEDDED_JSON_CHANNELS {
                assert_eq!(b.get(*ch), a.get(*ch), "{label}: embedded channel {ch} did not survive byte-wise");
            }
        }
    }

    /// ★★ **A `+∞` field must be OMITTED, never written as `null`** — the defect that shipped a dump the
    /// WASM engine refused.
    ///
    /// ⚠ Asserted in BOTH directions. Writing `null` is the bug; but so is omitting a FINITE value, which
    /// would silently substitute `+∞` on the way back — a wrong answer where `null` was at least a loud
    /// failure.
    #[test]
    fn an_infinite_field_is_omitted_and_a_finite_one_is_written() {
        let inf = serde_json::to_value(production_defaults()).expect("to_value");
        let obj = inf.as_object().unwrap();
        for f in ["band_width", "max_seq_length", "max_branch_length", "slide_reach", "bmtr_reach"] {
            assert!(
                !obj.contains_key(f),
                "{f} is +∞ and must be OMITTED (serde's default supplies +∞ when absent). Writing it                  yields `null`, which is not a valid f64 — the dump then cannot drive the WASM engine it                  exists to drive, and the failure surfaces as `invalid type: null, expected f64`."
            );
        }
        // And the round-trip really does restore +∞, not 0.0 — omission is only sound because the serde
        // default says so, and this is what checks that it still does.
        let back = round_trip(&production_defaults());
        assert!(back.band_width.is_infinite() && back.band_width.is_sign_positive(), "band_width lost its +∞");
        assert!(back.bmtr_reach.is_infinite(), "bmtr_reach lost its +∞");

        // The other direction: a FINITE value must be written, or it would round-trip to +∞.
        let finite = NativeRunConfig { band_width: 4.0, ..production_defaults() };
        let v = serde_json::to_value(&finite).expect("to_value");
        assert_eq!(v.get("band_width").and_then(|x| x.as_f64()), Some(4.0), "a finite band_width must be written");
        assert_eq!(round_trip(&finite).band_width, 4.0, "a finite band_width must survive the round-trip");
    }

    #[test]
    fn the_dump_writes_every_field_it_is_supposed_to() {
        let v = serde_json::to_value(NativeRunConfig::default()).expect("to_value");
        let n = v.as_object().expect("the config serialises as an object").len();
        assert_eq!(
            n, SERIALISED_FIELD_COUNT,
            "the engine's serialised question changed size ({n} fields, expected {SERIALISED_FIELD_COUNT}). \
             That is not automatically wrong — but the wasm oracle (W2-2) feeds exactly these bytes to the \
             WASM engine, so a field that appeared or vanished changes what the two legs are comparing. \
             Re-read the harness, then update this literal deliberately."
        );
        // Non-vacuity: the channels the doc calls out must actually be present, or the byte-wise
        // assertion above is checking four `None`s against four `None`s.
        for ch in EMBEDDED_JSON_CHANNELS {
            assert!(v.get(*ch).is_some(), "the embedded channel {ch} is missing from the dump");
        }
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/resume-extra-partial-seeding.test.ts` — the PARTIAL-RESUME matrix.
//
// The SEMANTIC is already ported per family, and this file says so in its own comment at the `+Γ`/`+I`
// skip: *"this matches TS runMCMC, which skips a term's sampleInitial when its slot is already present
// in resumeExtra, so a resume consumes NO rng for it."*  ⛔ What was MISSING is any test of the matrix.
//
// ★ The port is re-expressed in a form STRONGER than the TS original, which checks only that the
// supplied VALUE survives: here the final RNG state is required to be UNMOVED as well.  That is the
// property the comment actually claims and the one a resume depends on — a seeding that returned the
// supplied value but still consumed a draw would pass the TS assertion and desync every later move.
// ============================================================================
#[cfg(test)]
mod partial_resume_seeding_tests {
    use super::*;

    fn tiny_history() -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.3), (1, 3, 0.5), (2, 3, 0.7)],
            seq_len: vec![(0, 4), (1, 4), (2, 4), (3, 4)],
            seqs: vec![(0, vec![0, 1, 2, 3]), (1, vec![0, 1, 3, 3]), (2, vec![1, 1, 2, 3])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 3, pairs: ung },
            ],
        }
    }

    /// A ZERO-iteration run: the chain does nothing, so everything observed is the product of
    /// construction + `sampleInitial` alone.  ⛔ That isolation is the point — with iterations the rng
    /// state would move for reasons unrelated to seeding and the assertion would be unfalsifiable.
    fn cfg_with(resume_sub_mix: Option<[f64; 2]>) -> NativeRunConfig {
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05;
        c.mu = 0.06;
        c.r = 0.4;
        c.seed = 4242;
        c.n = 0;
        c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.has_gamma = true;
        c.gamma_k = 4;
        c.gamma_alpha_prior_rate = 1.0;
        c.has_invariable = true;
        c.beta_a = 1.0;
        c.beta_b = 1.0;
        c.resume_sub_mix = resume_sub_mix;
        c
    }

    fn run(resume: Option<[f64; 2]>) -> MoveChainOut {
        let d = tiny_history();
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
        let q = crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true);
        run_mcmc_native(&d, &q, &pi, cfg_with(resume))
    }

    /// **ABSENT ⇒ the family IS seeded (a draw happens); PRESENT ⇒ the supplied value survives
    /// VERBATIM and the rng stream is UNMOVED.**
    ///
    /// ★ Both halves are required and neither alone is sufficient.  "The value survives" is satisfied
    /// by an implementation that draws and then overwrites — which is exactly the bug the skip exists
    /// to prevent, because the overwrite leaves the stream advanced.  "The stream is unmoved" is
    /// satisfied by an implementation that never seeds at all.  ⚠ The rng state is compared as the
    /// WHOLE MT19937 word array plus `mti`, which is the finest observable in this engine.
    #[test]
    fn a_supplied_sub_mixture_is_used_verbatim_and_consumes_no_rng() {
        let seeded = run(None);
        let supplied = [0.1234_f64, 0.9876];
        let resumed = run(Some(supplied));

        // (1) ABSENT ⇒ the draw happened, so the values are NOT the ones a resume would supply...
        assert!(
            (seeded.final_sub_mix[0] - supplied[0]).abs() > 1e-9
                || (seeded.final_sub_mix[1] - supplied[1]).abs() > 1e-9,
            "the freshly-seeded mixture coincides with the supplied one — the test cannot discriminate"
        );
        // ...and the draws are in range (p_inv ∈ (0,1) from Beta(1,1), α > 0 from Exp(1)).
        assert!(
            seeded.final_sub_mix[0] > 0.0 && seeded.final_sub_mix[0] < 1.0 && seeded.final_sub_mix[1] > 0.0,
            "the freshly-seeded mixture {:?} is out of support",
            seeded.final_sub_mix
        );

        // (2) PRESENT ⇒ verbatim, BITWISE.
        assert_eq!(resumed.final_sub_mix[0].to_bits(), supplied[0].to_bits(), "p_inv was not used verbatim");
        assert_eq!(resumed.final_sub_mix[1].to_bits(), supplied[1].to_bits(), "gamma_alpha was not used verbatim");

        // (3) PRESENT ⇒ NO rng consumed, so the stream must differ from the seeded run's.
        assert_ne!(
            resumed.final_rng_state, seeded.final_rng_state,
            "the resumed run left the rng where the seeded run did — the sampleInitial skip did not fire"
        );
    }

    /// **The skip is PER FAMILY, not a single global flag.**
    ///
    /// ⛔ The engine's skip is spelled out twice — `if cfg.has_gamma && cfg.resume_sub_mix.is_none()`
    /// and `if cfg.has_invariable && cfg.resume_sub_mix.is_none()` — so a family whose structure flag
    /// is OFF must consume nothing whether or not a resume value is supplied.  ⚠ Without this, a
    /// resume carrying a stale `[p_inv, α]` for a chain that has no mixture at all would silently
    /// advance the stream relative to a fresh run of the same configuration.
    #[test]
    fn a_family_that_is_structurally_absent_consumes_no_rng_either_way() {
        let base = |resume: Option<[f64; 2]>| {
            let d = tiny_history();
            let pi = vec![0.3, 0.2, 0.25, 0.25];
            let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
            let q = crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true);
            let mut c = cfg_with(resume);
            c.has_gamma = false;
            c.has_invariable = false;
            run_mcmc_native(&d, &q, &pi, c)
        };
        let a = base(None);
        let b = base(Some([0.1234, 0.9876]));
        assert_eq!(
            a.final_rng_state, b.final_rng_state,
            "supplying a resume value for a structurally-absent mixture moved the rng stream"
        );
        // ⛔ NON-VACUITY: the WITH-mixture runs above must actually differ from this one, or
        //    `final_rng_state` is insensitive to seeding and both assertions are empty.
        let with_mixture = run(None);
        assert_ne!(
            a.final_rng_state, with_mixture.final_rng_state,
            "turning the mixture on consumed no rng — final_rng_state cannot see sampleInitial at all"
        );
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/substitution-swap-target.test.ts` (#146) — the `--final-target`
// substitution SWAP.
//
// ⛔ The SUBJECT does not survive the port and that is a decision, not a gap: a TS
// `PluggableFinalTarget` is a PAIR OF CLOSURES (`substitutionLogL` / `columnLogProb`), which the
// no-closures HARD RULE forbids.  Rust instead SWAPS `s.q`/`s.pi` and sets a bool.  ⇒ two of the
// suite's three assertions re-express exactly against `engine_likelihood`; the third
// (`Σ_columns columnLogProb == the wholesale substitutionLogL`) largely EVAPORATES, because
// `peel_columns_sum` IS the per-column sum by construction and there is no second memo path to
// disagree with it.  ⚠ Recorded rather than quietly dropped.
// ============================================================================
#[cfg(test)]
mod final_target_swap_tests {
    use super::*;

    fn tiny() -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..6).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.3), (1, 3, 0.5), (2, 3, 0.7)],
            seq_len: vec![(0, 6), (1, 6), (2, 6), (3, 6)],
            seqs: vec![
                (0, vec![0, 1, 2, 3, 0, 2]),
                (1, vec![0, 1, 3, 3, 1, 2]),
                (2, vec![1, 1, 2, 3, 0, 3]),
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 3, pairs: ung },
            ],
        }
    }

    /// Two genuinely different reversible generators: the PROPOSAL model (`-m`) and the SWAP model.
    fn two_models() -> ((Vec<f64>, Vec<f64>), (Vec<f64>, Vec<f64>)) {
        let pi_a = vec![0.25, 0.25, 0.25, 0.25];
        let exch_a = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0]; // JC-like
        let qa = crate::kernels::block_gibbs::build_gtr_q(&exch_a, &pi_a, true);
        let pi_b = vec![0.4, 0.1, 0.3, 0.2];
        let exch_b = vec![0.3, 4.0, 0.6, 1.1, 5.0, 0.4]; // strongly transition-biased
        let qb = crate::kernels::block_gibbs::build_gtr_q(&exch_b, &pi_b, true);
        ((qa, pi_a), (qb, pi_b))
    }

    fn base_cfg() -> NativeRunConfig {
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05;
        c.mu = 0.06;
        c.r = 0.4;
        c.seed = 7;
        c.n = 0;
        c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c
    }

    /// **The chain's SCORED likelihood is the SWAP model's substitution + the PROPOSAL model's
    /// indel — the FACTOR DECOMPOSITION, re-expressed without closures.**
    ///
    /// ★ This is the suite's assertion 3, and the one that actually says what `--final-target` means:
    /// the swap touches the SUBSTITUTION factor only.  ⛔ An implementation that swapped the whole
    /// target (indel included) would still produce a finite, plausible number on every run, and no
    /// cross-tier gate would see it — because both tiers would have to be wrong the same way for the
    /// bug to exist at all, which is exactly the W12 thesis.
    #[test]
    fn the_scored_likelihood_is_the_swap_substitution_plus_the_proposal_indel() {
        let d = tiny();
        let ((qa, pia), (qb, pib)) = two_models();

        let mut c = base_cfg();
        c.final_target_sub = Some((qb.clone(), pib.clone()));
        let swapped = run_mcmc_native(&d, &qa, &pia, c);

        // The two halves, computed INDEPENDENTLY of the run.
        let h = History::from_data(&d);
        let table = ObsTable::default();
        let swap_sub = log_sub_history_space(
            &h, SubSpace::new(&qb, &pib, MixtureCfg::trivial(), &table),
        );
        let base_sub = log_sub_history_space(
            &h, SubSpace::new(&qa, &pia, MixtureCfg::trivial(), &table),
        );
        let indel = IndelFactor::Rates { lambda: 0.05, mu: 0.06, r: 0.4, temp_indel: 1.0 }.log_indel(&h);

        assert!(
            (swapped.final_log_sub_untempered - swap_sub).abs() < 1e-9,
            "the scored substitution is {} but the SWAP model says {swap_sub} (the base model says {base_sub})",
            swapped.final_log_sub_untempered
        );
        assert!(
            (swapped.final_log_indel_untempered - indel).abs() < 1e-9,
            "the scored indel is {} but the PROPOSAL model's indel is {indel} — the swap reached the \
             wrong factor",
            swapped.final_log_indel_untempered
        );
        // ⛔ NON-VACUITY: the two substitution models must genuinely disagree on this history, or
        //    "it equals the swap" and "it equals the base" are the same assertion.
        assert!(
            (swap_sub - base_sub).abs() > 1.0,
            "the two models differ by only {} nats — the swap is unobservable here",
            (swap_sub - base_sub).abs()
        );
    }

    /// **Absent `--final-target` ⇒ the base model scores, BITWISE — the flag is opt-in.**
    ///
    /// ⚠ Pinned bitwise rather than to a tolerance: `final_target_sub: None` must leave `s.q`/`s.pi`
    /// untouched and skip the extra `recompute_cur_ll`, so "no swap" is byte-identical to a build
    /// that has no swap path at all.
    #[test]
    fn an_absent_swap_leaves_the_base_model_scoring_bitwise() {
        let d = tiny();
        let ((qa, pia), _) = two_models();
        let plain = run_mcmc_native(&d, &qa, &pia, base_cfg());
        let h = History::from_data(&d);
        let table = ObsTable::default();
        let base_sub = log_sub_history_space(
            &h, SubSpace::new(&qa, &pia, MixtureCfg::trivial(), &table),
        );
        assert_eq!(
            plain.final_log_sub_untempered.to_bits(),
            base_sub.to_bits(),
            "with no swap the scored substitution is not bitwise the base model's"
        );
    }

    /// **A swap to the IDENTICAL model is an exact NO-OP — the native-only identity.**
    ///
    /// ★ Worth its own test because it cannot be satisfied vacuously by two tiers agreeing on the
    /// wrong thing: it is an identity WITHIN one implementation.  ⛔ It is also the check that
    /// separates "the swap is applied" from "the swap path corrupts something on the way through":
    /// `recompute_cur_ll` runs in the swapped branch and not in the plain one, so a swap that
    /// perturbed the state would show up here even at q == q.
    #[test]
    fn swapping_to_the_same_model_is_an_exact_no_op() {
        let d = tiny();
        let ((qa, pia), _) = two_models();
        let plain = run_mcmc_native(&d, &qa, &pia, base_cfg());
        let mut c = base_cfg();
        c.final_target_sub = Some((qa.clone(), pia.clone()));
        let self_swapped = run_mcmc_native(&d, &qa, &pia, c);
        assert_eq!(
            self_swapped.final_log_sub_untempered.to_bits(),
            plain.final_log_sub_untempered.to_bits(),
            "a self-swap moved the substitution likelihood"
        );
        assert_eq!(
            self_swapped.final_log_indel_untempered.to_bits(),
            plain.final_log_indel_untempered.to_bits(),
            "a self-swap moved the indel likelihood"
        );
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/priors-term-operators.test.ts` — move SELECTION is proportional to
// the weights, across the BUILTIN/TERM-OP boundary.
//
// ⛔ The engine's `selectMove` normaliser is `builtins + Σ(term_axes)` assembled as ONE separate
// left-fold, and `state.rs` already calls that association load-bearing — but no test read it.  The
// existing `runner.rs::builtin_and_termop_split` pins only the COUNTER split over op codes, i.e. how
// a trace is SUMMARISED, not how a move is CHOSEN.
// ============================================================================
#[cfg(test)]
mod move_selection_weight_tests {
    use super::*;

    fn tiny() -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..5).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.3), (1, 3, 0.5), (2, 3, 0.7)],
            seq_len: vec![(0, 5), (1, 5), (2, 5), (3, 5)],
            seqs: vec![(0, vec![0, 1, 2, 3, 0]), (1, vec![0, 1, 3, 3, 1]), (2, vec![1, 1, 2, 3, 0])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 3, pairs: ung },
            ],
        }
    }

    /// `w_tree_scale` (BUILTIN, code 0) against `w_indel_kappa` (TERM-OP, code 2).
    fn run_with(w_builtin: f64, w_termop: f64, n: usize) -> MoveChainOut {
        let d = tiny();
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
        let q = crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true);
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05;
        c.mu = 0.06;
        c.r = 0.4;
        c.seed = 20261202;
        c.n = n;
        c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.w_tree_scale = w_builtin;
        c.indel_prior_h = 1.0 / 0.05; // the λ-prior rate; >0 ⇒ the indel term-ops are registered
        c.w_indel_kappa = w_termop;
        c.record_trace = true;
        c.thinning = 1;
        run_mcmc_native(&d, &q, &pi, c)
    }

    /// ⚠ Read off `trace` (one record per iteration at `thinning = 1`), NOT `per_iter_move_type`:
    /// that array is gated on the x5-only `record_per_iter` flag, which `NativeRunConfig` does not
    /// expose — ✔ measured, it comes back EMPTY and every count is 0, which is a silently-passing
    /// shape for a `== 0` assertion.  The non-vacuity floor (`b + t == n`) is what caught it.
    fn counts(out: &MoveChainOut) -> (usize, usize) {
        let b = out.trace.iter().filter(|r| r.move_type == 0).count();
        let t = out.trace.iter().filter(|r| r.move_type == 2).count();
        (b, t)
    }

    /// **EQUAL weights on one builtin and one term-op give a ~50/50 proposal split.**
    ///
    /// ⛔ This is the assertion that crosses the boundary.  The builtins and the term-op pool are
    /// accumulated SEPARATELY and then normalised together; an implementation that normalised them
    /// independently — or that appended the term-op pool after the draw — would still propose BOTH
    /// kinds, still run to completion, and still pass the counter-split test, while sampling from the
    /// wrong move mixture.  ⚠ A WRONG STATIONARY LAW is not the failure here (each move is
    /// individually valid); the failure is that the chain explores the wrong thing, which no
    /// likelihood or acceptance check can see.
    #[test]
    fn equal_weights_split_proposals_evenly_across_the_builtin_termop_boundary() {
        let n = 4000usize;
        let out = run_with(1.0, 1.0, n);
        let (b, t) = counts(&out);
        assert_eq!(b + t, n, "{} of {n} iterations proposed neither move (codes {:?})", n - b - t,
                   out.trace.iter().map(|r| r.move_type).filter(|&m| m != 0 && m != 2).take(3).collect::<Vec<_>>());
        // ⚠ The tolerance is DERIVED from the binomial s.e. at p = ½: σ = √(n/4) = 31.6 at n = 4000,
        //   so ±5σ ≈ ±158.  Not a fitted number.
        let se = (n as f64 / 4.0).sqrt();
        let dev = (b as f64 - n as f64 / 2.0).abs();
        assert!(dev < 5.0 * se, "builtin {b} / term-op {t}: {dev:.1} off half, which is {:.1} s.e.", dev / se);
    }

    /// **A 3:1 weight ratio gives a 3:1 proposal ratio — the split is PROPORTIONAL, not merely
    /// balanced.**
    ///
    /// ⛔ The equal-weight test above is satisfied by an implementation that ignores the weights
    /// entirely and tosses a fair coin between the two pools.  ⚠ The ratio is checked in BOTH
    /// directions (builtin-heavy and term-op-heavy) because an implementation that normalised only
    /// one pool would be right on one side and wrong on the other.
    #[test]
    fn the_proposal_split_is_proportional_to_the_weights_in_both_directions() {
        let n = 4000usize;
        for &(wb, wt, want) in &[(3.0_f64, 1.0_f64, 0.75_f64), (1.0, 3.0, 0.25)] {
            let out = run_with(wb, wt, n);
            let (b, t) = counts(&out);
            assert_eq!(b + t, n, "weights ({wb},{wt}): {} iterations proposed neither", n - b - t);
            let p = b as f64 / n as f64;
            let se = (want * (1.0 - want) / n as f64).sqrt();
            assert!(
                (p - want).abs() < 5.0 * se,
                "weights ({wb},{wt}): builtin share {p:.4}, want {want} ({:.1} s.e. off; counts {b}/{t})",
                (p - want).abs() / se
            );
        }
    }

    /// **A ZERO weight means the move is never proposed — exactly, not rarely.**
    ///
    /// ⚠ The engine builds the term-op pool by PUSHING only the axes whose weight is positive, so a
    /// zero weight must make the code UNREACHABLE rather than merely improbable.  ⛔ Asserted as an
    /// exact count, with the complementary direction asserted too, so a chain that proposed nothing
    /// at all cannot satisfy it.
    #[test]
    fn a_zero_weight_move_is_never_proposed() {
        let n = 500usize;
        let no_termop = run_with(1.0, 0.0, n);
        let (b, t) = counts(&no_termop);
        assert_eq!(t, 0, "a zero-weight term-op was proposed {t} times");
        assert_eq!(b, n, "the only positive-weight move was proposed {b} of {n} times");

        let no_builtin = run_with(0.0, 1.0, n);
        let (b2, t2) = counts(&no_builtin);
        assert_eq!(b2, 0, "a zero-weight builtin was proposed {b2} times");
        assert_eq!(t2, n, "the only positive-weight move was proposed {t2} of {n} times");
    }
}
