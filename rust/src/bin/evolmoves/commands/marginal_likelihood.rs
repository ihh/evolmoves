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
    // ⛔⛔ RE-CLASSED 2026-12-22: this message USED to end *"The reference accepts it; this is a PORT
    //    GAP, not a refusal on the merits"* — ✔ MEASURED FALSE for its one remaining user.  The
    //    reference does NOT accept `--weight-timevalid-slide[-mtm]` here: it THROWS, uncaught,
    //    *"runMCMC: timeValidSlide/timeValidSlideMtm move requires a uclnClockTerm in priorTerms"*,
    //    which is correct — the dated movers draw reattachment clock rates from the UCLN created-rate
    //    marginal, and `marginal-likelihood` has no dated tree.  ⇒ a MIRRORED refusal in which the
    //    native is the BETTER tier (one named line vs a Node stack trace), not a capability gap.
    fn refuse_unwired(flag: &str, why: &str) -> ! {
        die(format!("marginal-likelihood: {flag} is not accepted ({why}).  The reference refuses it \
                     too — it throws 'requires a uclnClockTerm in priorTerms', because the dated movers \
                     need a UCLN clock and this subcommand has no dated tree."))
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
        refuse_unwired("--weight-timevalid-slide[-mtm]", "the native config has no dated-mover weights, and a dated mover has no meaning without --time-tree");
    }
    // ⛔⛔ `--bmtr-defer-pendant` STAYS REFUSED — but for a COMPLETELY DIFFERENT, MEASURED reason than
    //    the one that stood here.  The old text said "NativeRunConfig has no bmtr_defer_pendant";
    //    ✔ that became FALSE on 2026-12-20 when the M3b deferred-pendant variant shipped and added
    //    the field.  I WIRED it, and the measurement said to put it back:
    //      reference, --weight-batch-reattach 2, with and without the flag:  -72.92024808735172 BOTH
    //      native   , same, WIRED:                                           -64.72578190898832
    //    ⇒ **the REFERENCE SILENTLY DROPS IT in this subcommand.**  ✔ Root-caused: the option spec
    //    declares `bmtrDeferPendant` for BOTH `mcmc` and `marginal-likelihood`, and
    //    `ts/run-analysis.ts:1668` plumbs it — but that is the `mcmc` path; the `marginal-likelihood`
    //    action never reads the key.  ⚠ Its `manifestRole` is **"binding"**, so a posted manifest
    //    records it as part of the run's IDENTITY while it changes nothing — the issue-#159 class,
    //    with the identity claim making it worse.
    // ★ So wiring it makes the native DIVERGE from the reference, and matching the reference means
    //   propagating a silent drop.  The estate's posture settles it: REFUSE by name.  ✔ Without the
    //   flag the two tiers are BIT-IDENTICAL (-72.92024808735172), which is what makes this a
    //   refusal on one flag rather than a divergence in the subcommand.
    if ml_bmtr_defer_pendant {
        die("marginal-likelihood: --bmtr-defer-pendant is refused. The REFERENCE declares it in the option spec for this subcommand (manifestRole \"binding\") and then SILENTLY DROPS it — ✔ MEASURED, its log p(D) is bit-identical with and without the flag, while the native engine does honour it. Matching the reference would mean propagating a silent drop; wiring it would diverge. Omit the flag: without it the two tiers agree bit-for-bit.".to_string());
    }
    // ★★ `--reattach-attach uniform` — PORTED 2026-12-22, and the refusal's reason was WRONG about
    //    which field it described.  It said "the config carries only reattach_attach_beta"; ✔ that IS
    //    the encoding — `run.rs` reads `Some(cfg.reattach_attach_beta).filter(|&b| b > 0.0)` into the
    //    engine's `attach_likelihood: Option<f64>`, so **β = 0.0 IS "uniform"**, which is exactly how
    //    the `mcmc` handler has expressed it all along.  ⚠ The "coerced 0.0⇒1.0 at use" note the
    //    register quoted belongs to `pendant_sigma`, a DIFFERENT field that merely shares the
    //    raw-default-0 convention.
    //    ⇒ resolved here with the same three-arm match `mcmc` uses, so the two subcommands cannot
    //    drift on what the policy names mean.
    //    ⛔⛔ AND `nn` HAD ITS OWN "not ported" ARM HERE TOO — RETIRED 2026-12-23 as a
    //    MISCLASSIFICATION, with a second defect of its own: this row's register entry described
    //    `nn` as "the learned attachment residual ... the seam exists (`candidateScorer`) and the
    //    policy does not", i.e. a NEURAL network, and sized it **L** on that reading.  ✔ The
    //    reference says otherwise in its own source — `ts/mcmc-runner.ts:2829` documents
    //    `'nn'` as "symmetric nearest-neighbour interchange (NNI/NNIA)" and `:2961` routes it to
    //    `nnAttachmentProposal` — so the two subcommands' register rows disagreed about what the
    //    value even MEANT (M "the kernel exists" vs L "the policy does not"), which is how a
    //    four-size sizing error survives.  See the `mcmc` handler for the full measurement: the
    //    reference coerces every out-of-vocabulary value to `likelihood` (here too, at this
    //    subcommand's own action), so no capability is lost by refusing it.
    let ml_eff_attach_beta: f64 = match ml_reattach_attach.as_str() {
        "likelihood" => ml_reattach_attach_beta,
        "uniform" => 0.0,
        other => die(format!("marginal-likelihood: --reattach-attach must be likelihood|uniform, got {other}")),
    };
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
    // (`let parsed`, not `let mut`: nothing rewrites the history any more — see the next comment.)
    let parsed = parse_tree_and_msa(&newick, &rows, &alphabet, '-').unwrap_or_else(|e| die(e));
    // ⛔⛔ DO NOT RE-ADD `suppress_degree2_nodes` HERE.  It was here, with a comment claiming it matched
    // `assembleInitialHistory` "so the stepping-stone chains start from the TS initial history" — a
    // Pattern-8 claim about the OTHER TIER that is FALSE for this subcommand: `assembleInitialHistory`
    // is the `mcmc` ingest path, while `marginal-likelihood` (`ts/cli/evolmoves.ts`) calls
    // `parseStockholmLenient` and suppresses NOTHING.  Suppressing a degree-2 root DELETES AN INTERNAL
    // NODE AND A BRANCH, i.e. it reports the evidence for a DIFFERENT MODEL than the user supplied.
    // ✔ MEASURED 2026-12-16 — this single call was the whole of the ~47-nat divergence (port-debt I-1):
    // the SAME TypeScript `runMCMC`, same seed, same β=1, on `protein-clean4.stk` gives mean untempered
    // logL −87.47 on the tree AS PARSED and −39.99 with the root suppressed.
    // ⚠ The INITIAL state cannot see it: both trees score −169.7357 to 1e-6 there (TKF92 is not
    // Chapman-Kolmogorov, so the merge is near- but not exactly neutral).  The difference is in the
    // chain's EQUILIBRIUM, which is why an initial-state probe REFUTES the hypothesis and is wrong.
    {
        let tree_set: evolmoves::tree::Tree = parsed.history.edges.iter()
            .map(|e| evolmoves::tree::make_branch_key(e[0], e[1]))
            .collect();
        // ✔ A DECLARED native-stricter divergence, MEASURED rather than assumed (2026-12-16): on a
        // multifurcating input (`(A,B,C,D);`) the reference dies with an UNCAUGHT exception + stack
        // trace from inside `runSteppingStone`; the native refuses by name.  Keeping the refusal is
        // not a narrowing of a working capability — it is the better tier on an input neither
        // supports.  ⛔ Unlike the degree-2 suppression above, this changes no model: it only decides
        // which of two failures the user sees.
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
    // ⚠ A WALL CLOCK, at the CLI boundary and nowhere else.  The reference reports `elapsedSec` in
    // its `--json` object, so a port that omits it hands a consumer `undefined`.  ⛔ It is NOT a
    // kernel clock: the firewall bans a clock that INFLUENCES the chain, and this one is read once
    // on each side of the ladder loop and only printed.  ⚠ It also makes the `--json` object
    // non-deterministic, exactly as the reference's is — which is why the cross-tier gate compares
    // the KEY SET and the deterministic fields, never the whole blob.
    // The SAME obs table `run.rs:689` builds for the chain, so the re-peel below scores each
    // sampled history under the table the chain actually ran with.  ⛔ Deriving a different one
    // here would silently score the rungs against a different observation model.
    let obs_table = if parsed.uses_extended {
        evolmoves::engine::ObsTable::iupac(&alphabet)
    } else {
        evolmoves::engine::ObsTable::legacy()
    };
    let started = std::time::Instant::now();
    // Per-rung (accepted, proposed) totals, the reference's `perRungAcceptanceTotals`: it sums
    // EVERY entry of each rung's acceptance table, builtins and the lumped termOperator alike.
    let mut per_rung_acceptance: Vec<(u32, u32)> = Vec::with_capacity(betas.len());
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
            // ✔ `--reattach-attach uniform` IS mapped (β = 0.0 ⇒ the engine's `attach_likelihood:
            // None`), ported 2026-12-22.  ⚠ The comment that stood here said it "is REFUSED above
            // rather than mapped ... the engine coerces β=0 to 1.0 at use" — both halves went false
            // with that port (the 0⇒1 coercion belongs to `pendant_sigma`, a different field).
            reattach_attach_beta: ml_eff_attach_beta,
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
        // ★★ THE STATISTIC IS `log p_sub`, NOT THE TOTAL LIKELIHOOD — because β is now the
        //    SUBSTITUTION temperature (owner decision, 2026-12-16).  Rung k samples
        //    `p_sub^{β_k} · p_indel · p(θ)`, so `r_k = E[f^{Δβ}]` has `f = p_sub`.  Feeding it the
        //    total would be the estimator for a tempering scheme the chain no longer runs.
        //
        //    ⛔ THIS ALSO RETIRES THE TWO-ROUTE ACQUISITION, which was its own defect: rungs with
        //    β>0 divided the chain's RECORDED total by β while β=0 used a different recorded
        //    series — and the reference went further and re-PEELED each sampled history at β=0.
        //    Two routes for one quantity is the carried-vs-recomputed seam, and it is the live
        //    suspect for the ~7e-16 cross-tier `logSE` difference (port-debt I-1 tail), which the
        //    estimate absorbed and a resampled multiset did not.  ONE route now, both tiers:
        //    re-peel the UNTEMPERED substitution likelihood on each sampled history, which is
        //    exactly what `makeTKFLogLikelihoodComponents(...).logSub` does on the reference side.
        //    ⚠ `sampled_histories` is already populated: `run.rs:811` sets `record_sampled` from
    //      `record_trace`, which this subcommand already enables.  No config change, no rng moved.
        let rung: Vec<f64> = out.sampled_histories.iter()
            .map(|rec| evolmoves::engine::engine_log_sub(&rec.to_history_data(), &q, &pi, &obs_table))
            .collect();
        {
            let a = &out.acceptance;
            let acc: u32 = a.builtin.values().map(|v| v[0]).sum::<u32>() + a.term_operator[0];
            let prop: u32 = a.builtin.values().map(|v| v[1]).sum::<u32>() + a.term_operator[1];
            per_rung_acceptance.push((acc, prop));
        }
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
    // ⛔ `--json` WAS PARSED AND IGNORED: the native printed JSON unconditionally, so a command line
    // copied from the reference WITHOUT the flag got JSON where the reference prints one human line
    // — this subcommand's PRIMARY output, in the wrong format, at exit 0.  ✔ The reference
    // (`ts/cli/evolmoves.ts`): `log p(D) = ${x.toFixed(4)}` + ` ± ${se.toFixed(4)} (bootstrap SE, N
    // replicates)` when the SE is finite, else the bare value.
    // ⚠ ONE declared residual, named rather than smuggled in: Rust `{:.4}` rounds half-to-EVEN and
    // JS `toFixed` half-AWAY-from-zero, the 30-site class CLAUDE.md records — unobservable except on
    // an exact `.00005` tie, and choosing a convention is that class's decision, not this fix's.
    // ✔ The `--json` OBJECT shape, which this comment used to defer, is CLOSED: all thirteen of the
    // reference's keys are emitted below, in its own order.
    if ml_json {
        // ⛔ ALL THIRTEEN of the reference's keys, in its own order (serde_json carries
        // `preserve_order`).  The native used to emit FOUR, so a consumer reading `K`, `seed`,
        // `priorRate` or `perRungAcceptanceTotals` off this object got `undefined` with no error
        // anywhere — the silent-drop class, in the one output a script actually parses.
        let accept_json: Vec<serde_json::Value> = per_rung_acceptance.iter()
            .map(|&(a, p)| serde_json::json!({ "accepted": a, "proposed": p }))
            .collect();
        println!("{}", serde_json::to_string(&serde_json::json!({
            "logMarginalLikelihood": log_ml,
            "logSE": log_se,
            "K": mcmc_k,
            "alpha": mcmc_alpha,
            "numIterationsPerRung": iters_per_rung,
            "burnInPerRung": burnin_per_rung,
            "seed": seed,
            "priorRate": bl_prior_rate,
            "bootstrapReplicates": bootstrap,
            "elapsedSec": started.elapsed().as_secs_f64(),
            "perRungAcceptanceTotals": accept_json,
            "logIncrements": log_increments,
            "betas": betas,
        })).unwrap_or_default());
    } else if log_se.is_finite() {
        println!("log p(D) = {log_ml:.4} ± {log_se:.4} (bootstrap SE, {bootstrap} replicates)");
    } else {
        println!("log p(D) = {log_ml:.4}");
    }
}
