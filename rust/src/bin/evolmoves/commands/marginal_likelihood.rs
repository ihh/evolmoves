//! `evolmoves marginal-likelihood`.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion: the dispatch arm's body,
//! verbatim, behind a `let`-else that destructures the same `Cmd` pattern).

#[allow(unused_imports)]
use crate::*;

pub(crate) fn run(cmd: Cmd) {
    // ⛔ FOUR of the spec's flags have NO field on `NativeRunConfig`, so the engine cannot honour
    // them from this subcommand: the two dated time-valid movers, the SPRA pendant-MTM weight and
    // the BMTR deferred-pendant switch.  ✔ Their spec defaults are all 0/false, so accepting the
    // DEFAULT is faithful; a non-default value is REFUSED BY NAME rather than silently dropped.
    // ⚠ That distinction is the whole point: a flag quietly ignored looks exactly like a flag
    // honoured, and this estate has measured that failure repeatedly today.
    fn refuse_unwired(flag: &str, why: &str) -> ! {
        die(format!("marginal-likelihood: {flag} is not wired on the native tier ({why}).  The \
                     reference accepts it; this is a PORT GAP, not a refusal on the merits."))
    }
    let Cmd::MarginalLikelihood {
        input, model, mcmc_k, mcmc_alpha, iters_per_rung, burnin_per_rung, thinning, seed,
        bootstrap, bootstrap_seed, bl_prior_rate, weight_scale, weight_branch, sample_indel, gamma, invariable, quiet,
     ml_weight_align, ml_weight_spr, ml_weight_spra, ml_weight_slice_branch,
        ml_weight_slide_node, ml_weight_slide_node_align, ml_weight_spra_pendant_mtm,
        ml_weight_batch_reattach, ml_weight_timevalid_slide, ml_weight_timevalid_slide_mtm,
        ml_pendant_tries, ml_pendant_sigma, ml_reattach_attach, ml_reattach_attach_beta,
        ml_bmtr_candidates, ml_bmtr_external, ml_bmtr_reach, ml_bmtr_no_realign,
        ml_bmtr_defer_pendant, ml_expansion_prob, ml_band_width, ml_minimal_realign_envelope,
        ml_no_realign_only_when_necessary, ml_scale_bound, ml_slide_reach, ml_slide_decay,
        ml_slice_width, ml_slice_steps, ml_json,
    } = cmd else { unreachable!() };
    if ml_weight_timevalid_slide != 0.0 || ml_weight_timevalid_slide_mtm != 0.0 {
        refuse_unwired("--weight-timevalid-slide[-mtm]", "NativeRunConfig has no dated-mover weights");
    }
    if ml_bmtr_defer_pendant {
        refuse_unwired("--bmtr-defer-pendant", "NativeRunConfig has no bmtr_defer_pendant");
    }
    if ml_reattach_attach != "likelihood" {
        refuse_unwired("--reattach-attach <non-likelihood>", "the config carries only reattach_attach_beta");
    }
    use evolmoves::analysis::stepping_stone::{beta_ladder, stepping_stone_estimator, stepping_stone_bootstrap_se};
    // DELIBERATE native-stricter divergence (A2b): the TS CLI has NO `--prior-rate > 0` guard and runs a
    // rate ≤ 0 straight into `exponentialBranchLengthPrior(rate)` (`ln(rate)` ⇒ −∞/NaN garbage).  The
    // native engine CANNOT reproduce that: `NativeRunConfig.bl_prior_rate ≤ 0` is the engine's SENTINEL
    // for "no branch-length prior at all", so a rate ≤ 0 would silently score a DIFFERENT (prior-free)
    // target instead of TS's garbage.  Refuse rather than silently mis-score (changing the sentinel is an
    // engine change, out of scope here).
    if !(bl_prior_rate > 0.0) { die("marginal-likelihood: --bl-prior-rate must be > 0 (a proper β=0 chain)".into()); }
    if mcmc_k < 1 { die("marginal-likelihood: --mcmc-k must be >= 1".into()); }
    // TS `evolmoves.ts` marginal-likelihood: `if (!(numIterationsPerRung > 0)) → 'Error: --num-iter-per-rung
    // must be > 0'`.  Without it the native rung runs n = burnin only ⇒ an EMPTY post-burn-in sample window
    // ⇒ the stepping-stone estimator reduces over zero samples.  Same refusal, named for the native flag.
    if iters_per_rung == 0 { die("marginal-likelihood: --iters-per-rung must be > 0".into()); }
    let text = fs::read_to_string(&input).unwrap_or_else(|e| die(format!("read {input}: {e}")));
    let (newick, rows) = parse_stockholm_min(&text).unwrap_or_else(|e| die(e));
    // loadModel: a dense model file supplies its own λ/μ/r; else the built-in defaults (0.05/0.06/0.4).
    // ★ `marginal-likelihood` has no substitution-owner flags at all, so a C-mixture profile-mixture model
    // can NEVER be inert here: the placeholder zero generator would silently reduce every stepping-stone
    // rung (measured: `log p(D) = -inf ± NaN`, exit 0).  Refuse by name (see
    // `model.rs require_profile_mixture_owner`).
    require_profile_mixture_owner(&model, false, "-m");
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
    // Same flag-presence / effective-value split as `mcmc` (see commands/mcmc.rs `gamma_flag`): the old
    // `gamma >= 2` from a `default_value_t = 0` arg silently DROPPED `--gamma 0`/`--gamma 1`, so the
    // stepping-stone rungs ran a plain chain while reporting a +Γ run's log p(D).
    let gamma_flag = gamma.is_some();
    let gamma = gamma.unwrap_or(0);
    if gamma_flag && gamma < 1 {
        die(format!("gammaIidRateMixture: K must be an integer ≥ 1, got {gamma}"));
    }
    let has_gamma = gamma_flag && gamma >= 1;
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
            // ⛔ WIRED 2026-12-16.  These were HARDCODED, and the comment above explains why the
            // literals exist (derive-Default gives wrong type-zeros) — but four of them, the MOVE
            // WEIGHTS, were not in the list at all and so fell through to ZERO.  The chain sampled
            // branch lengths only, and this subcommand's primary output was a DIFFERENT INTEGRAL
            // than the reference's: -166.28 vs -89.22 on the same input and seed.
            w_align_subtree: ml_weight_align, w_prune_graft: ml_weight_spr,
            w_prune_graft_align: ml_weight_spra,
            // ✔ the reference's own mapping: reattachMtm <- --weight-spra-pendant-mtm
            w_reattach_mtm: ml_weight_spra_pendant_mtm,
            w_slice_branch: ml_weight_slice_branch, w_slide_node: ml_weight_slide_node,
            w_slide_node_align: ml_weight_slide_node_align,
            subtree_expansion_prob: ml_expansion_prob,
            // ⚠ `--reattach-attach uniform` is REFUSED above rather than mapped: the config has only
            // a β, and the engine coerces β=0 to 1.0 at use, so there is no value here that means
            // "uniform".  Silently running the likelihood policy under a flag that asked for
            // uniform is the silent-drop class, so it refuses by name instead.
            reattach_attach_beta: ml_reattach_attach_beta,
            band_width: ml_band_width, local_envelope: false,
            minimal_realign_envelope: ml_minimal_realign_envelope,
            realign_only_when_necessary: !ml_no_realign_only_when_necessary,
            scale_bound: ml_scale_bound, max_internal_seq_len_ratio: 2.0,
            max_seq_length: f64::INFINITY, max_branch_length: f64::INFINITY,
            pendant_tries: ml_pendant_tries, pendant_sigma: ml_pendant_sigma,
            slide_reach: ml_slide_reach, slide_decay: ml_slide_decay,
            slice_width: ml_slice_width, slice_steps: ml_slice_steps,
            w_batch_reattach: ml_weight_batch_reattach, bmtr_candidates: ml_bmtr_candidates,
            bmtr_external: ml_bmtr_external.clone(),
            bmtr_reach: if ml_bmtr_reach == 0 { f64::INFINITY } else { ml_bmtr_reach as f64 },
            bmtr_realign: !ml_bmtr_no_realign,
            bmtr_beta: ml_reattach_attach_beta,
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
