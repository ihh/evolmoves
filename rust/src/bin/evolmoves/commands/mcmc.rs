//! `evolmoves mcmc`.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion: the dispatch arm's body,
//! verbatim, behind a `let`-else that destructures the same `Cmd` pattern).

#[allow(unused_imports)]
use crate::*;
/// JS `Number.prototype.toString()` — the rendering TS's `[…].join('\t')` produces for every
/// float column of the trace.  ⛔ NOT Rust `Display`: see the function's own doc for the two
/// regimes where they differ and the measured `-o` divergence that found it.
use evolmoves::io::newick::js_number_to_string as js_num;

/// ★★ #39 -- A RESUMED RUN **CONTINUES** AN EXISTING TRACE; IT MUST NOT TRUNCATE ONE.
///
/// Ported from `ts/cli/evolmoves.ts` (2026-12-28).  The native wrote every trace with `fs::write`,
/// which TRUNCATES, so `mcmc --resume --trace <the same file>` DESTROYED the records of the run
/// being continued: a gate extension looked like a fresh short chain even though the sampler state
/// resumed correctly, and the run exited 0.  The reference's own words for the same defect: *"Opening
/// 'w' truncated it, so the records from the run being resumed were destroyed."*
///
/// The header is emitted ONLY for an initial run -- appending it again mid-file would corrupt the
/// TSV, which is the reference's stated reason too.
///
/// ⚠ `resume_append` is FALSE when the file does not exist: a `--resume` whose trace file is absent
/// is an initial write of that file, header and all, exactly as the reference computes it
/// (`!!opts.resume && !!tracePath && fs.existsSync(tracePath)`).
fn write_or_append_trace(path: &str, header: &str, body: &str, resume_append: bool) {
    use std::io::Write;
    if resume_append {
        let mut f = fs::OpenOptions::new()
            .append(true)
            .open(path)
            .unwrap_or_else(|e| die(format!("append {path}: {e}")));
        f.write_all(body.as_bytes()).unwrap_or_else(|e| die(format!("append {path}: {e}")));
    } else {
        let mut t = String::with_capacity(header.len() + body.len());
        t.push_str(header);
        t.push_str(body);
        fs::write(path, t).unwrap_or_else(|e| die(format!("write {path}: {e}")));
    }
}

pub(crate) fn run(cmd: Cmd) {
    // ★ BEFORE the destructure, which MOVES `cmd`: the run-identity fingerprint is derived from the
    // whole parsed command (see `mcmc_run_fingerprint`), so it cannot be computed after this point.
    let run_fp = mcmc_run_fingerprint(&cmd);
    let Cmd::Mcmc {
        input, output, iterations, replica, rungs, hot_temp, swap_interval, indel_temper_fraction,
        seed, model, final_target, alphabet_spec, quiet, target_ess, ess_metric, diagnostic_interval,
        families, family_workers, shared_tree, auto, chains, asdsf, subst_model, nn_log_trajectories,
        strict_input, max_seconds, ledger_tier, manifest, diagnostics_json, trace_dashboard,
        shared_topology_moves, shared_topology_beta, shared_topology_mtm, allow_ts_fallback,
        rung_concurrency, adapt_ladder, s_coup, ladder_coup, leaf_annotations, tabulate_time_grid,
        trait_kind,
        dyn_sample_dynfield, dyn_dynfield_classes, dyn_dynfield_fields, dyn_dynfield_rho_chain, dyn_dynfield_alphaz, dyn_dynfield_arch_conc, dyn_weight_dynfield_reassign, dyn_dynfield_reassign_subsample, dyn_weight_dynfield_siteclass, dyn_dynfield_siteclass_subsample, dyn_weight_dynfield_piclass, dyn_weight_dynfield_pifield, dyn_weight_dynfield_rho, dyn_weight_dynfield_rhochain, dyn_dynfield_field_rate_bins, dyn_dynfield_field_rate_alpha, dyn_dynfield_field_rate_pinv, dyn_weight_dynfield_field_rate, dyn_dynfield_site_rate_bins, dyn_dynfield_site_rate_alpha, dyn_dynfield_site_rate_pinv, dyn_weight_dynfield_site_rate, dyn_weight_dynfield_split_merge, dyn_dynfield_split_merge_row_temper, dyn_dynfield_split_merge_target, dyn_dynfield_split_merge_select_beta,
        trace, thinning, burn_in,
        checkpoint, resume, snapshot_interval, trajectory_hash, dump_engine_config, move_stats, sample_histories, samples, auto_burn_in,
        weight_scale, weight_slide, weight_branch, weight_node, weight_align, weight_spr, weight_spra_pendant_mtm,
        reattach_attach, reattach_attach_beta,
        weight_nni, weight_nnia, weight_spra, weight_slice_branch, weight_slide_node, weight_slide_node_align, expansion_prob,
        weight_timevalid_slide, weight_timevalid_slide_mtm,
        class_weight_alignment, class_weight_topology, class_weight_branch_length, class_weight_param, weights,
        adapt_weights, adapt_weights_interval, adapt_weights_gain, adapt_objective,
        rate4site, rate4site_classes, rate4site_alpha,
        band_width, local_envelope, minimal_realign_envelope, no_realign_only_when_necessary, realign_branch_pick, forward_memory_budget,
        max_branch_length, max_internal_seq_len_ratio, max_seq_length, scale_bound, pendant_sigma, pendant_tries,
        slice_steps, slice_width, slide_decay, slide_reach,
        weight_batch_reattach, bmtr_candidates, bmtr_external, bmtr_reach, bmtr_no_realign, bmtr_defer_pendant,
        sample_indel, weight_indel_kappa, weight_indel_rate, weight_indel_r, indel_rate_prior_mean, indel_kappa_max,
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
        sample_cat, cat_alpha, cat_aux_classes, cat_gtr, weight_cat_reassign, weight_cat_profile, weight_cat_profile_informed, weight_cat_alpha, weight_cat_rho, weight_cat_topology,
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
    } = cmd else { unreachable!() };

    // ★★ #45 -- REFUSE PATH COLLISIONS BEFORE ANY SINK IS OPENED.  Ported from
    // `ts/cli/evolmoves.ts` mcmcPathArgs/refusePathCollision (2026-12-28).  The native used to open
    // every output without comparing paths, so `--trace` naming the `-i` input exited 0 having
    // OVERWRITTEN the only copy of the input alignment with TSV, and two outputs naming one file
    // exited 0 having produced just one of the two requested artifacts.  This is the earliest point
    // in the command at which every path is known -- deliberately BEFORE the `--indel-model` front
    // door below, because none of that machinery can change a path and a late check is a check that
    // can be reached after a sink has already been truncated.
    {
        use evolmoves::cli::path_collisions::{
            find_path_collision, PathArg, MCMC_ALLOWED_SAME_PATH,
        };
        let mut ins_: Vec<PathArg> = Vec::new();
        let mut add_in = |label: &str, v: &Option<String>| {
            if let Some(x) = v.as_deref().filter(|x| !x.is_empty()) {
                ins_.push(PathArg::new(label, x));
            }
        };
        add_in("-m/--model", &model);
        add_in("--final-target", &final_target);
        add_in("--dates", &dates);
        add_in("--weights", &weights);
        add_in("--seir-phydyn-deme-data", &seir_phydyn_deme_data);
        add_in("--bdmm-deme-data", &bdmm_deme_data);
        add_in("--mixfrag", &mixfrag);
        add_in("--sample-mixfrag", &sample_mixfrag);
        add_in("--trait-data", &trait_data);
        add_in("--masco-deme-data", &masco_deme_data);
        add_in("--resume", &resume);
        if !input.is_empty() {
            ins_.push(PathArg::new("-i/--input", input.clone()));
        }
        for f in &families {
            if !f.is_empty() {
                ins_.push(PathArg::new("--families", f.clone()));
            }
        }
        // `--leaf-annotations name=path`: the PATH half is what the run reads.
        for e in &leaf_annotations {
            if let Some(eq) = e.find('=') {
                let (n, pth) = (e[..eq].trim(), e[eq + 1..].trim());
                if !pth.is_empty() {
                    ins_.push(PathArg::new(format!("--leaf-annotations {n}"), pth));
                }
            }
        }
        let mut outs_: Vec<PathArg> = Vec::new();
        let mut add_out = |label: &str, v: &Option<String>| {
            if let Some(x) = v.as_deref().filter(|x| !x.is_empty()) {
                outs_.push(PathArg::new(label, x));
            }
        };
        add_out("--trace", &trace);
        add_out("--samples", &samples);
        add_out("--manifest", &manifest);
        add_out("--diagnostics-json", &diagnostics_json);
        add_out("--trace-dashboard", &trace_dashboard);
        add_out("--nn-log-trajectories", &nn_log_trajectories);
        add_out("--checkpoint", &checkpoint);
        if !output.is_empty() {
            outs_.push(PathArg::new("-o/--output", output.clone()));
            // Multi-family mode writes one `<stem>.fam<N>.sto` per family (primary + --families).
            if !families.is_empty() {
                let low = output.to_lowercase();
                let stem = [".sto", ".stk", ".stockholm"]
                    .iter()
                    .find_map(|ext| low.strip_suffix(ext).map(|_| &output[..output.len() - ext.len()]))
                    .unwrap_or(&output)
                    .to_string();
                for f in 0..=families.len() {
                    outs_.push(PathArg::new(
                        format!("-o/--output (family {f})"),
                        format!("{stem}.fam{f}.sto"),
                    ));
                }
            }
        }
        let cwd = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
        if let Some(msg) = find_path_collision(&ins_, &outs_, MCMC_ALLOWED_SAME_PATH, &cwd) {
            die(msg);
        }
    }

    // #39 -- see `write_or_append_trace`. Computed ONCE, here, so both the replica and single-chain
    // writers below share one definition of "this run is continuing an existing trace".
    let resume_append_trace = resume.is_some()
        && trace.as_deref().map(|p| std::path::Path::new(p).exists()).unwrap_or(false);
    let trace_header =
        "iteration\tlog_likelihood\ttree_height\ttotal_tree_length\talignment_length\ttree_distance\talignment_distance\twall_clock_ms\n"
            .to_string();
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
    // S1 (W6.B) — `--subst-model <name>`, the SUBSTITUTION half of the same front door, ported as the
    // exact sibling of `--indel-model` above (TS `model-selectors.ts resolveSubstModelSelector`).
    //
    // TWO BRANCHES, and only one of them is a flag resolver:
    //   (a) a STRUCTURE FAMILY (gtr, cat, cat-gtr, cmixture, mutsel, m0/gy-omega/kaks, raser/covarion,
    //       fubar/site-omega) expands to concrete plugin flags.  An EXPLICIT flag always wins — the
    //       reference sets each target only where it is not already truthy — so these are `||`.
    //   (b) a FIXED built-in MATRIX name, which the reference feeds to
    //       `buildModellessParams(alphabetSpec, substModel)`.  ★★ PORTED 2026-12-22 — carried as
    //       `fixed_subst` to that same builder; see the branch below for the measurement that rules
    //       out the obvious `-m` shadowing.
    //
    // ⚠ BOTH BRANCHES ARE PORTED.  (`gtr` is unaffected by (b): it is ALSO a family key, and the
    // family branch is checked first — the reference resolves in that order too.)
    let subst_sel = subst_model.as_deref().unwrap_or("").trim().to_ascii_lowercase();
    let (gtr, sample_cat, cat_gtr, sample_cmixture, sample_mutsel, sample_gy_omega, sample_raser, sample_site_omega, model, fixed_subst) =
        if subst_sel.is_empty() {
            (gtr, sample_cat, cat_gtr, sample_cmixture, sample_mutsel, sample_gy_omega, sample_raser, sample_site_omega, model, None)
        } else {
            // (a) the structure families, in the reference's own table order.
            let fam_gtr = subst_sel == "gtr";
            let fam_cat = matches!(subst_sel.as_str(), "cat" | "cat-gtr" | "catgtr");
            let fam_catgtr = matches!(subst_sel.as_str(), "cat-gtr" | "catgtr");
            let fam_cmix = matches!(subst_sel.as_str(), "cmixture" | "c-mixture");
            let fam_mutsel = matches!(subst_sel.as_str(), "mutsel" | "fmutsel");
            let fam_gy = matches!(subst_sel.as_str(), "m0" | "gy-omega" | "kaks");
            let fam_raser = matches!(subst_sel.as_str(), "raser" | "covarion");
            let fam_site = matches!(subst_sel.as_str(), "fubar" | "site-omega");
            let is_family = fam_gtr || fam_cat || fam_cmix || fam_mutsel || fam_gy || fam_raser || fam_site;
            if is_family {
                (gtr || fam_gtr, sample_cat || fam_cat, cat_gtr || fam_catgtr, sample_cmixture || fam_cmix,
                 sample_mutsel || fam_mutsel, sample_gy_omega || fam_gy, sample_raser || fam_raser,
                 sample_site_omega || fam_site, model, None)
            } else {
                // ⛔⛔ (b) A FIXED BUILT-IN MATRIX NAME IS **REFUSED**, and the first version of this port
                // got it wrong in a way only a cross-tier byte compare could show.  The obvious route is
                // to shadow `-m` with the name and let `model_spec` resolve it; ✔ MEASURED, that
                // DIVERGES — `--subst-model {wag,jc69,jtt}` on `test.stk` gives native ≠ TS on all three,
                // because the reference does NOT take the `-m` path at all: it prints "Building model
                // from alphabet + built-in substitution model" and calls
                // `buildModellessParams(alphabetSpec, substModel)`, which keeps the MODELLESS indel
                // defaults and the USER's alphabet while swapping only the generator, whereas `-m <name>`
                // resolves a built-in carrier with its own rates.
                //
                // ⇒ the real gap is in `model.rs build_modelless_params`, which auto-picks the generator
                // by ALPHABET KIND and takes no by-name selector — the same gap the k80/hky85/f81 names
                // have, where it is larger still (those need an EMPIRICAL pi from the input composition).
                // Refused by name rather than routed through a path measured to disagree.
                // ⚠ A name that is neither a family NOR a matrix the reference knows is a TYPO, and it
                // deserves a different sentence: the fixed-matrix refusal tells the reader to use `-m`,
                // which is useless advice for a misspelling.  The list is the reference's own vocabulary
                // (`ts/model-selectors.ts`), so it stays accurate advice after the fixed branch lands.
                const FIXED: &[&str] = &["jc69", "jc", "k80", "k2p", "hky85", "hky", "f81",
                                         "lg", "lg08", "wag", "jtt", "dayhoff", "mtrev", "hivb",
                                         "gy94", "gy"];
                if !FIXED.contains(&subst_sel.as_str()) {
                    die(format!(
                        "--subst-model '{}' is not a known model. Structure families: cat, cat-gtr, \
                         cmixture, fubar, gtr, kaks, m0, mutsel, raser (+ aliases catgtr, c-mixture, \
                         covarion, fmutsel, gy-omega, site-omega). Fixed built-in matrices: jc69, k80, \
                         hky85, f81, lg, wag, jtt, dayhoff, gy94 (+ aliases jc, k2p, hky, lg08, gy). \
                         ('mtrev' and 'hivb' are known to the reference but their matrices are not \
                         carried natively — they refuse by name from the matrix loader.)",
                        subst_model.as_deref().unwrap_or("")));
                }
                // ★★ PORTED 2026-12-22: the fixed name is carried to `build_modelless_params`, which
                //    selects the generator BY NAME exactly as the reference's
                //    `buildModellessParams(alphabetSpec, substModel)` does.  The refusal that stood here
                //    is LIFTED, and its stated reason for k80/hky85/f81 — that they "need an EMPIRICAL
                //    pi from the input composition" — was ✔ MEASURED FALSE: the reference passes
                //    `observedFreqs: uniform`, so those three are no harder than the others.
                //    ⛔ The warning above about `-m` SHADOWING still holds and is why this is threaded
                //    through the MODELLESS builder instead: `-m <name>` resolves a built-in carrier with
                //    its own indel rates, which MEASURABLY diverges.
                (gtr, sample_cat, cat_gtr, sample_cmixture, sample_mutsel, sample_gy_omega,
                 sample_raser, sample_site_omega, model, Some(subst_sel.clone()))
            }
        };
    // ── Cluster E/I sibling: the TS `mcmc` flags the native binary now PARSES so that a copied TS command
    // line gets a NAMED refusal (exit 1) instead of a clap abort ("error: unexpected argument", exit 2),
    // which told the user nothing about why.  `-q/--quiet` and the TS BOOLEAN `--gpu` spelling are
    // IMPLEMENTED (see args.rs); these eight are deferred-by-name, each naming what is missing.
    // (`--json` is NOT in this set: TS `mcmc` has no `--json` option either — `evolmoves mcmc --json`
    // is "unknown option" on BOTH tiers, so the native surface is already faithful there.)
    if !families.is_empty() {
        // F-1: the UNCOUPLED cut of `--families`.  ⛔ The four refusals below are the REFERENCE's own
        // (`ts/cli/evolmoves.ts runFamiliesMode`), word for word — this port targets the first cut the
        // reference itself ships, not the general case, which is scope the reference does not have.
        if replica {
            die("--families is single-chain only (not --replica).".to_string());
        }
        if time_tree {
            die("--families does not support --time-tree (time-tree × multi-family coupling is a later increment).".to_string());
        }
        if auto || target_ess.is_some() {
            die("--families does not support --auto / --target-ess hands-free convergence yet.".to_string());
        }
        // ★ THE COUPLED PATH, refused BY NAME until F-4.
        // ⛔⛔ THIS COMMENT'S PREMISE WAS INCOMPLETE, and the gap was a SILENT WRONG ANSWER (2026-12-21).
        //   It said the shared ('global') slots are *exactly* the canonical TKF92 parameter slots
        //   (`TKF92_SLOT_SPECS` ∩ present).  ✔ MEASURED against the live reference on a 2-family
        //   collection, reading its own "Shared (global) parameters:" line:
        //       --sample-indel   → indel.rates                                   (ported, F-4)
        //       --gtr            → gtr.{exchangeabilities,frequencies,normalize}  (ported, F-5)
        //       --sample-mixfrag → mixfrag.mixture                                ⛔ NOT TKF92 slots
        //       --sample-mixdom  → mixdom.{sub.frequencies,sub.exchangeabilities,indel,top.kappa,top.nu}
        //       --sample-raser / --sample-cat → NONE (genuinely per-family; the native agrees)
        //   ⇒ TWO owners pool on the reference and were running here as N INDEPENDENT families, at
        //   exit 0, with every family's output file looking normal — i.e. each family walking its own
        //   copy of a shared parameter, which targets `prior^F` instead of `prior`: a DIFFERENT
        //   STATIONARY LAW, not a slower chain.  Refused by name below rather than left silent.
        //   ⚠ A refusal here is a declared, countable narrowing (a `port` register row); a silently
        //   mis-targeted chain is not, and this estate's standing posture is that a refusal is safe
        //   while a plausible-looking wrong chain is not.
        //   So a run that
        //   samples any of them is COUPLED: its families share parameters and the accept is over
        //   Σ_f ΔLL.  ⛔ Running those families as if they were independent would silently sample a
        //   DIFFERENT model from the one asked for, so this refuses rather than approximating.
        // F-4 ported the shared-INDEL path; F-5 the shared-GTR one — BOTH of its movers, since
        // `buildMultiFamilyDefault` installs `gtrPooledFreqCollectionOperator` alongside the ordinary
        // single-family `freqBlockGibbs`, so a coupled --gtr run resamples the shared frequencies by
        // two different routes per round.  What remains is the C-mixture owner.
        let coupled = sample_cmixture;
        // ⛔ MEASURED SILENT DIVERGENCES — see the census note above.  Each names its OWN shared slots
        //    (the reference's own wording) so a reader is sent to the sampler that must be pooled, not
        //    to `--families`, which IS ported.
        // ★ `--sample-mixfrag` is PORTED (F-6): `mixfrag.mixture` is the third `GLOBAL_SLOTS_*`
        //   family, with the reference's two slides (ext, weight) as coupled movers placed LAST in
        //   its own term order.  The refusal that stood here is lifted; its gate is re-based onto the
        //   byte-identity cells rather than loosened.
        // ★★ `--sample-mixdom` IS PORTED (F-7) — the fifth `GLOBAL_SLOTS_*` family, and the refusal
        //    that stood here is LIFTED.  ✔ Byte-identical to the reference on 10 cuts (2 and 3 families,
        //    DIFFERENT tree shapes and lengths, n = 24..400, six seeds) on every family's `-o` AND the
        //    shared-parameter acceptance tally cell by cell, with EVERY family's alignment measured to
        //    have moved (the byte comparison is non-vacuous — at block_iters = 3 only the PRIMARY family
        //    realigns, so a short cut would have compared three unchanged files).
        //    ⛔⛔ THE REFUSAL'S RECORDED ROOT CAUSE WAS FALSE, and its "recipe" would have BROKEN working
        //    code.  It said ψ (`indel.ordering`) is a GLOBAL override slot, seeded once from family 0 and
        //    frozen.  ✔ `ts/multifamily-override-sharing.ts:250-257` SPLITS the MixDom term before
        //    `--families` ever sees it: `splitOverrideTerm` routes the five PARAMETER slots (+ their six
        //    movers) to a global term and `indel.ordering` (+ every `effectClass: 'ordering'` op, i.e.
        //    `resampleOrdering`) to a PER-FAMILY LATENT term.  ✔ `ts/linkage.ts:80-88` makes the un-split
        //    term unreachable here — a term whose slots resolve to MIXED scopes THROWS.  ✔ And a 2-family
        //    corpus with DIFFERENT tree shapes runs at exit 0, which a borrowed ψ could not survive
        //    (`mixdomColumnOrder` throws on a branch ψ lacks).  The earlier reading came from
        //    `mixdomTrainTarget.stateSchema`, which DOES list ψ — but that term is never registered whole.
        //    ★ THE TWO REAL DIVERGENCES, both now matched, both found by diffing the per-move sweep trace:
        //      · ψ SEEDING.  The reference seeds every family's ψ UP FRONT on one dedicated stream
        //        `MT((seed ^ 0x1234567) >>> 0)` before any block — after ONE THROWAWAY draw, because
        //        `splitOverrideTerm`'s `globalTerm.sampleInitial` calls the FULL `sampleInitial` and only
        //        THEN deletes the latent slots from the map it returns.  So each block finds ψ already in
        //        its `resumeExtra` and never seeds it.  The native seeded ψ inside EVERY block from that
        //        block's own rng, which picks different ψ AND re-phases the block's whole move stream.
        //        ★ The fix is CO-7's rule, which `run.rs` already applied to the rate mixture (*"SKIP the
        //        (rng-DRAWING) α/p_inv sampleInitial when the folded mixture is being RESUMED"*) and which
        //        ψ was the one resident left out of.
        //      · THE PROPOSAL'S COLUMN ORDER.  The sweep proposes from
        //        `{ history: families[0].history, extra: currentGlobal }` (`multifamily-mcmc.ts:451`) —
        //        `currentGlobal` ALONE, which carries the five parameter slots and NOT ψ — so the
        //        data-informed E-step reads no ordering and `makeTrainEStepCache` takes its
        //        `BuildMSA(h)` branch while the TARGET keeps the ψ order.  ✔ Passing ψ to the proposal
        //        diverged at the first sweep move of ROUND 3 (`dPrior`/`logHR` off by ~1.7e-3 and nearly
        //        cancelling — a different PROPOSAL) with moves 1-18 agreeing to the BIT; the onset is late
        //        because ψ only separates from the plain order once `resampleOrdering` has drifted it.
        //        ⚠ DB-correct EITHER WAY (the reverse-E-step firewall makes any occupancy statistic
        //        valid), so this reaches mixing and never the stationary law — the same class as the
        //        measured "the reference does not POOL its proposals" finding, and again the reason only a
        //        byte comparison could separate them.
        // ⛔⛔ A MEASURED SILENT WRONG ANSWER (2026-12-21), and the refusal below was NOT reaching it.
        //    The old guard was `gtr && (gamma || invariable)`, so a `--families --gamma 4` run with NO
        //    `--gtr` fell straight through and printed "No shared sampling terms" — N INDEPENDENT
        //    families, each sampling its OWN alpha, i.e. targeting `prior^F` instead of `prior`: a
        //    DIFFERENT STATIONARY LAW rather than a slower chain, at exit 0 with a plausible file.
        //    ✔ MEASURED on the reference, which POOLS them BY NAME:
        //      --gamma 4              -> rates.gammaAlpha, rates.gammaK
        //      --invariable           -> rates.invariantFraction
        //      --gamma 4 --invariable -> all three
        //    ⇒ the owner is the RATE MIXTURE itself, not its combination with --gtr.  Same class as
        //    the `--gtr --families` defect F-5 fixed (the dispatch keyed on the wrong flag) and the
        //    two F-7 found — a fifth and sixth owner.
        // ★★ PORTED 2026-12-22 — the refusal that stood here (and its `--gtr` sibling) are LIFTED.
        //    The folded rate mixture is now the FIFTH `GLOBAL_SLOTS_*` family: `rates.gammaAlpha` +
        //    `rates.gammaK` (+ `rates.invariantFraction`) are ONE object across the collection,
        //    seeded once on the dedicated stream, threaded as a single `[p_inv, gamma_alpha]`,
        //    suppressed in every per-family block and moved by two coupled slides whose Jacobians
        //    DIFFER (α multiplicative-log, p_inv logit).
        //    ⚠ The `--gtr` sibling refusal is gone for a reason that EXPIRED rather than being
        //    worked around: it said *"the mixture values are per-family state here, so pooling would
        //    score each family's statistic at another family's mixture"*.  Once the mixture is
        //    shared that sentence is false — and `pooled_holmes_rubin_stats` already takes a
        //    `MixtureCfg` and routes through the mixture-aware `hr_estep_gated`, so the composition
        //    needed no new pooling, only one shared value to pool at.
        //
        // ⛔⛔ EXCEPT WITH `--gtr`, AND THE REASON IS A MEASURED REFERENCE DEFECT (2026-12-22).
        //    ✔ The coupled rate mixture is byte-identical to the reference on 48 cuts WITHOUT --gtr.
        //    With --gtr it diverges on the shared-parameter TALLY alone (per-family bytes still
        //    match) — localised, by diffing both tiers' per-move accept assembly, to the POOLED
        //    collection operator and only to it: moves 1-6 were bit-identical and the first
        //    divergence was the pooled move, with `ll` and `dPrior` agreeing exactly and only the
        //    PROPOSAL differing.
        //    ⇒ ROOT CAUSE, read off the reference: `gtr-pooled.ts` builds
        //      `subCur = tkf92ParamsFromState(globalExtra, base).sub` — the mixture-FOLDED BLOCKY
        //      matrix — and hands it to `pooledHolmesRubinStats`, which calls the SINGLE-CLASS
        //      `holmesRubinEStepAuto`.  It then indexes both the statistic and `Mcur` at BASE
        //      alphabet positions, so under +Γ/+I the pooled conditional is built from RATE CLASS 0
        //      alone.  Its single-family sibling does NOT do this: `freqBlockGibbs` goes through
        //      `foldedStats`, which routes a mixture to the pooled-across-rate-classes E-step that
        //      `\secref{gtrmixgibbs}` added.  ⇒ the mixture fix reached the single operator and
        //      never reached the collection one.
        //    ⚠ It is a MIXING defect, not a wrong answer: the proposal's Hastings is computed with
        //      the SAME statistic forward and reverse, so the reverse-E-step firewall keeps detailed
        //      balance exact whatever the occupancy statistic is.  ⛔ But matching it would mean
        //      reproducing an incoherent E-step — a single-class walk over a blocky generator — and
        //      that is not a transcription, it is propagating the defect into the tier that is about
        //      to become the specification.  Refused by name instead, with the defect filed.
        if gtr && (gamma.is_some() || invariable) {
            die("--families with --gtr AND a rate mixture (--gamma / --invariable) is refused: the reference's \
                POOLED collection operator (ts/substmodels/gtr-pooled.ts) runs the SINGLE-CLASS Holmes-Rubin \
                E-step over the mixture-FOLDED blocky generator and then reads it at base-alphabet indices, so \
                its pooled conditional is built from rate class 0 alone - while its single-family sibling routes \
                a mixture through the pooled-across-rate-classes E-step (issue #73). Matching that would \
                propagate an incoherent E-step into the native tier; it is a MIXING defect (detailed balance is \
                exact either way, by the reverse-E-step firewall), so the two tiers would sample the same law by \
                different proposals and could not be byte-compared. --families with --gamma/--invariable and NO \
                --gtr IS ported and byte-identical. Drop --gtr, or drop the mixture.".to_string());
        }
        if coupled {
            die("--families with --sample-cmixture is the COUPLED path: the families share those parameters and a shared-parameter move is accepted over the SUM of the per-family likelihood changes. Not yet ported for the C-mixture owner: its shared state is a per-class profile set, not a single generator, so the pooled conditional is a different object from the GTR one. --sample-indel and --gtr ARE ported. Drop the flag, or use the TypeScript CLI — deferred-by-name.".to_string());
        }
    }
    // ⛔ BOTH messages used to say `--families` itself "the native binary does not support".  That
    //    became FALSE the day the families driver landed directly above, and a refusal asserting a
    //    stale fact is worse than none: it sends a reader to the wrong place — here, to porting a
    //    feature that is already ported, instead of to the two narrower things that really are
    //    missing.  Each now names its OWN gap.
    // ★★ `--family-workers` is HONOURED, not refused (2026-12-21) — and the ground is a measurement,
    //    not a reading.  ✔ MEASURED on the reference: its per-family output is BYTE-IDENTICAL at
    //    `--family-workers` 1, 2 and 3 over a 3-family collection.  The flag sizes a WORKER POOL and
    //    changes only WALL CLOCK, never the answer: `family_seed` fixes each family's stream
    //    independently of scheduling, so a serially-mapped run samples the same chains.
    //    ⇒ refusing it rejected a command line whose ANSWER the native can reproduce exactly, which
    //    is a capability loss under D-C for no correctness gain.
    // ⛔ NOT the issue-#159 silent-drop class, and the distinction is the measurement above: a silent
    //    drop is when a flag the user passed changes what SHOULD happen and is ignored.  Here the
    //    flag cannot change the answer on either tier, so honouring it serially IS faithful — and the
    //    note below means a user expecting a speed-up is told, rather than left to infer it.
    if let Some(w) = family_workers {
        if w == 0 {
            die("--family-workers must be >= 1.".to_string());
        }
        if families.is_empty() {
            die("--family-workers sizes the multi-family worker pool and has no meaning without --families.".to_string());
        }
        if !quiet && w > 1 {
            eprintln!("Note: --family-workers {w} accepted; the native driver maps families SERIALLY, so the results are identical and only the wall clock differs.");
        }
    }
    // ★ `--shared-tree` (mode B) is PORTED.  ⛔ It is a VARIANT of `--families`, not a move on top of
    //    one: with no collection there is nothing to share a tree WITH, so the flag would be parsed
    //    and silently ignored — the issue-#159 silent-drop class.  ⚠ The REFERENCE accepts the flag
    //    alone and ignores it (✔ measured: exit 0, an ordinary single-family run), so refusing here
    //    is a DECLARED narrowing in the louder direction rather than a mirrored refusal.
    if shared_tree && families.is_empty() {
        die("--shared-tree shares ONE tree across a multi-family COLLECTION, so it has no effect \
             without --families: there is nothing to share a tree with. Add --families <file>..., or \
             drop --shared-tree. (The reference accepts the flag alone and ignores it; the native \
             refuses rather than running a chain whose flag did nothing.)".to_string());
    }
    // ★★ NARROWED 2026-12-25 FROM `if auto` TO THE BARE-`--auto` CASE ONLY, ON MEASUREMENT.
    //    The reference computes `useAsdsf = autoMode && !replica && targetESS === undefined`
    //    (`ts/cli/evolmoves.ts`), so the multi-chain ASDSF stop — the only unported piece — is taken
    //    ONLY by a bare `--auto`.  With `--target-ess` or `--replica` the flag is redundant with
    //    behaviour the native already has, and ✔ the reference agrees BYTE-FOR-BYTE:
    //      · `--auto --target-ess N`  == `--target-ess N` alone        (trace AND `-o`, n=400)
    //      · `--replica --auto`       == `--replica --auto-burn-in`    (trace, at a BITING 19-of-41 cut)
    //    ⛔ Refusing those two was rejecting command lines the native already serves — the class this
    //    burn-down keeps finding.  What SURVIVES is a real capability gap: K>=2 independent chains with
    //    an ASDSF topology-convergence stop (`numChains = max(2, chains || 2)`, so even `--chains 1` is
    //    forced to 2 — the multi-chain path is unavoidable for a bare `--auto`).
    if auto && target_ess.is_none() && !replica {
        die("--auto alone selects the MULTI-CHAIN ASDSF topology-convergence stop (>=2 independent              chains), which the native binary does not have — deferred-by-name. ★ --auto IS accepted              when it is redundant with something the native does have: with --target-ess it is inert              (measured byte-identical to --target-ess alone) and with --replica it is exactly              --auto-burn-in (measured byte-identical at a biting cut). So add --target-ess <N> for the              single-chain ESS stop, or --replica, or drop --auto."
            .to_string());
    }
    // ⚠ UNLIKE `--auto`, these two stay refused UNCONDITIONALLY, and the reason is a posture call
    //   rather than a capability gap.  ✔ MEASURED: the reference reads `numChains`/`asdsfThreshold`
    //   ONLY inside its `else if (useAsdsf)` arm, so with `--target-ess` or `--replica` it IGNORES
    //   them — `--chains 7 --asdsf 0.001` is byte-identical to neither flag, on both paths.  That is
    //   exactly the shape `--shared-tree` alone already refuses here: a user who writes `--chains 7`
    //   asked for seven chains and would get one, on EITHER tier.  Refusing is the louder direction,
    //   and matching the reference would mean running a chain whose flag did nothing (issue #159).
    if chains.is_some() {
        die("--chains sets the number of independent chains for the --auto ASDSF stop, which the native              binary does not have — deferred-by-name. ⚠ Note the reference does not honour it outside              that stop either: with --target-ess or --replica it IGNORES --chains (measured              byte-identical), so this refusal is the louder direction rather than a missing feature on              those paths. Use --target-ess for the single-chain ESS stop."
            .to_string());
    }
    if asdsf.is_some() {
        die("--asdsf sets the threshold for the --auto multi-chain ASDSF stop, which the native binary              does not have — deferred-by-name. ⚠ Note the reference does not honour it outside that              stop either: with --target-ess or --replica it IGNORES --asdsf (measured byte-identical),              so this refusal is the louder direction rather than a missing feature on those paths. Use              --target-ess for the single-chain ESS stop."
            .to_string());
    }
    // ★ 2026-10-28 sweep — five more TS `mcmc` flags were UNDEFINED here, so a copied TS command line
    // died with clap's `unexpected argument` (exit 2, and `--max-seconds` helpfully suggested
    // `--masco`) instead of NAMING the gap.  Same class the CO closeout already fixed by name for the
    // eight flags above; CLAUDE.md's "the mcmc FLAG SURFACE now covers every TS flag" was stale.
    // ★★ `--manifest` PORTED 2026-12-23.  The reference writes it from the RAW commander bag BEFORE
    //    the run starts (`ts/cli/evolmoves.ts:1065`), NOT through `buildRunManifest` — see
    //    `crate::mcmc_manifest` for the measured key-set and value rules, both of which are DERIVED
    //    from the option spec rather than hand-listed.
    if let Some(mpath) = manifest.as_deref() {
        let argv: Vec<String> = std::env::args().collect();
        // Like the primary inputs, a calibrated-weights file must resolve from the ORIGINAL cwd, so
        // the serialised copy carries its absolute path (the reference does the same, and says why:
        // "the live options also define checkpoint identity", so only the COPY is rewritten).
        let abs_of = |p: &str| std::fs::canonicalize(p)
            .map(|q| q.display().to_string())
            .unwrap_or_else(|_| std::path::Path::new(p)
                .to_path_buf()
                .canonicalize()
                .map(|q| q.display().to_string())
                .unwrap_or_else(|_| {
                    let cwd = std::env::current_dir().unwrap_or_default();
                    cwd.join(p).display().to_string()
                }));
        let mut m = crate::mcmc_manifest::build_mcmc_manifest(
            &argv,
            Some(&crate::util::read_evolmoves_version()),
            crate::util::read_git_sha().as_deref(),
            Some(&crate::util::iso_timestamp()),
            Some(&abs_of(input.as_str())),
            model.as_deref().map(|x| abs_of(x)).as_deref(),
            Some(&abs_of(output.as_str())),
            trace.as_deref().map(|x| abs_of(x)).as_deref(),
        );
        if let Some(w) = weights.as_deref() {
            if let Some(o) = m.get_mut("options").and_then(|o| o.as_object_mut()) {
                o.insert("weights".into(), serde_json::Value::String(abs_of(w)));
            }
        }
        // F1.6 — the conditional `leafAnnotationAbsPaths` inputs key, so a `launch` replay finds the
        // sidecars from a different cwd.  ✔ MEASURED on the reference, and all three details are
        // load-bearing: the `--leaf-annotations` entries come FIRST in argv order, the synthetic
        // `sampling.date` entry for `--dates` comes LAST, and the key is OMITTED ENTIRELY when the
        // list is empty (so every run without a sidecar is byte-unchanged).
        //
        // ⚠ `options.leafAnnotations` carries the RAW argument and needs nothing here: the flag is
        //   commander-VARIADIC, so `mcmc_manifest` already records it as a JSON ARRAY.  It is THIS
        //   key that resolves each path.
        //
        // ⛔ A MALFORMED entry is SKIPPED here and DIES at the loader below — see
        //   `split_leaf_annotation_entry`, which documents why the two sites must differ.
        let mut la_abs: Vec<serde_json::Value> = Vec::new();
        for entry in &leaf_annotations {
            if let Some((feature, file)) = crate::util::split_leaf_annotation_entry(entry) {
                la_abs.push(serde_json::json!({ "feature": feature, "path": abs_of(file) }));
            }
        }
        if let Some(dts) = dates.as_deref() {
            la_abs.push(serde_json::json!({ "feature": "sampling.date", "path": abs_of(dts) }));
        }
        if !la_abs.is_empty() {
            if let Some(i) = m.get_mut("inputs").and_then(|i| i.as_object_mut()) {
                i.insert("leafAnnotationAbsPaths".into(), serde_json::Value::Array(la_abs));
            }
        }
        let body = serde_json::to_string_pretty(&m).unwrap_or_else(|e| die(format!("--manifest serialize: {e}")))
            + "\n";
        std::fs::write(mpath, &body).unwrap_or_else(|e| die(format!("--manifest write {mpath}: {e}")));
        if !quiet {
            eprintln!("Wrote run manifest to {mpath}");
        }
    }
    if trace_dashboard.is_some() {
        die("--trace-dashboard (write the standalone HTML trace dashboard) is not ported — deferred-by-name. Use --trace and render the dashboard with the TypeScript CLI.".to_string());
    }
    // ★ 2026-10-28 sweep, continued — a FULL diff of the TS `mcmc` option spec against the native clap
    // set (366 vs 352 long flags) found ELEVEN more undefined flags beyond the five above, i.e. the
    // "covers every TS flag" claim was stale by SIXTEEN, not five.  Each is now defined + refused BY NAME
    // so a copied TS command line names the gap instead of dying as clap's "unexpected argument" (exit 2).
    // (The remaining 26 undefined TS flags are the `--sample-dynfield` / `--dynfield-*` /
    // `--weight-dynfield-*` family, OMITTED FROM THE PORT BY STANDING DIRECTIVE — see the dynfield refusal
    // below, which names the whole family in one place.)
    // F2.8 increment 6c: `--shared-topology-moves` is PORTED (the uniform-NNI, K=1 corner, which is
    // BOTH reference defaults).  The two REMAINING halves stay refused BY NAME rather than being
    // accepted and silently ignored — each selects a different sampler:
    //   * `--shared-topology-beta > 0` draws the interchange ∝ exp(Sum_f beta * carried-logSub_f) and
    //     owes the pooled importance ratio `logQrev - logQfwd`; honouring the flag WITHOUT that term
    //     would be a silently biased sampler, which is strictly worse than refusing.
    //   * `--shared-topology-mtm > 1` is the offset-only multiple-try variant, a different proposal.
    // ⚠ A ZERO/ONE value is the reference's own default, so it is accepted (and inert) rather than
    //   refused — refusing it would reject a command line that asks for exactly what we do.
    let st_topology_moves: usize = shared_topology_moves.unwrap_or(0).max(0) as usize;
    // ★★ `--shared-topology-beta` IS PORTED (2026-12-28) — the data-guided interchange selection with its
    //   forward/reverse pooled importance ratio.  Only the MTM variant stays refused.
    // ★★ `--shared-topology-mtm > 1` IS PORTED (2026-12-28) — the offset-only multiple-try variant.
    //   The refusal that stood here is LIFTED; K is threaded to the driver, which dispatches on `> 1`
    //   exactly as `ts/multifamily-sharedtree.ts:401` does.  ⚠ K is validated as >= 1 by the engine
    //   assert rather than refused here: the reference throws on K < 1 too (`K must be >= 1`), and clap
    //   already rejects a negative for a `usize`.
    let st_topology_mtm: usize = shared_topology_mtm.unwrap_or(1).max(1);
    if allow_ts_fallback {
        die("--allow-ts-fallback permits the TypeScript kernel fallback when the WASM kernel fails to load; the native binary HAS no TypeScript tier, so the flag has no meaning here — refused rather than silently ignored. Drop it.".to_string());
    }
    if rung_concurrency.is_some() {
        die("--rung-concurrency runs replica rungs in PARALLEL worker threads; the native --replica driver is the SERIAL rung path (--rung-concurrency 1) only — deferred-by-name.".to_string());
    }
    // ★ W6.B `--adapt-ladder` is PORTED (2026-12-21) — the refusal that stood here is lifted.
    //   ⛔ It is still refused in the ONE place the reference refuses it: `--rung-concurrency > 1`,
    //   where the reference throws "adaptLadder requires serial rungs" — and the native refuses the
    //   parallel rung path outright anyway, so that pairing cannot arise here.
    if adapt_ladder && !replica {
        die("--adapt-ladder adapts the REPLICA temperature ladder and has no meaning without --replica.".to_string());
    }
    if s_coup.is_some() || ladder_coup.is_some() {
        // ⛔ ✔ MEASURED 2026-12-21: `--s-coup` is INERT on the REFERENCE without `--sample-tkfdp` —
        //    a plain `--replica --rungs 3` run at `-n 200` is byte-identical with and without it.
        //    The coupling axis only exists when a TKF-DP cluster coupling term is resident, so
        //    porting these two flags on their own would be a declaration nothing reads.
        die("--s-coup / --ladder-coup configure the replica COUPLING tempering axis (T_coup), which the native --replica driver does not temper — deferred-by-name. They are MEASURED inert on the reference without --sample-tkfdp, so the axis, not the flags, is the missing piece: it needs the TKF-DP sub/coupling likelihood decomposition exposed per rung.".to_string());
    }
    // ★★ F5.10 `--tabulate-time-grid cMin:ratio:K` — PORTED 2026-12-23, and the port is a SNAP, not
    //    a pair of tabulation tables.  The reference registers a `tabulatedLikelihood` term whose two
    //    slots make `tkf92ParamsFromState` wrap `params.sub` in a `TabulatedRateMatrix` AND populate
    //    `params.tkfProbsTabulation` on the SAME grid.  ⛔ `ts/run-analysis.ts:1232` hardcodes
    //    `mode: 'piecewise-constant'`, so the piecewise-LINEAR branch of both tabulations is
    //    unreachable from either CLI; under piecewise-constant BOTH return the EXACT value at the
    //    nearest grid point, so the whole feature is "evaluate the time-dependent factors at
    //    `snap(t)`".  See `numerics/time_grid.rs` for the derivation and the tie rule.
    let time_grid: Option<Vec<f64>> = match tabulate_time_grid.as_deref() {
        None => None,
        Some(spec) => {
            // The reference's own arity check and message (`ts/run-analysis.ts:1225`), verbatim —
            // a malformed value is refused by BOTH tiers, which is why the FIRST measurement of
            // this row (which passed a bare `8`) read a format refusal as a missing capability.
            let parts: Vec<&str> = spec.split(':').collect();
            if parts.len() != 3 {
                die("--tabulate-time-grid expects \"cMin:ratio:K\" (e.g. 1e-4:1.414:30)".to_string());
            }
            // `parseFloat`/`parseInt` on an unparseable string give NaN, which fails
            // `geometric_grid`'s `> 0` / `> 1` guards; mirror that by mapping a parse error onto the
            // same domain complaint rather than inventing a second refusal the reference lacks.
            let c_min: f64 = parts[0].trim().parse().unwrap_or(f64::NAN);
            let ratio: f64 = parts[1].trim().parse().unwrap_or(f64::NAN);
            let k: i64 = parts[2].trim().parse().unwrap_or(-1);
            match evolmoves::numerics::time_grid::geometric_grid(
                c_min, ratio, if k < 0 { 0 } else { k as usize },
            ) {
                Ok(points) => {
                    if !quiet {
                        eprintln!(
                            "Registered F5.10 tabulated likelihood (cMin={c_min}, ratio={ratio}, K={k} grid points, piecewise-constant)."
                        );
                    }
                    Some(points)
                }
                Err(e) => die(e),
            }
        }
    };
    // The cap>2 dynfield family: ONE named refusal for all 26 flags (see `args.rs`).  Declared-and-refused
    // rather than undefined so the user is told it is a DIRECTIVE omission, not a missing port.
    if dyn_sample_dynfield
        || dyn_dynfield_classes.is_some()
        || dyn_dynfield_fields.is_some()
        || dyn_dynfield_rho_chain.is_some()
        || dyn_dynfield_alphaz.is_some()
        || dyn_dynfield_arch_conc.is_some()
        || dyn_weight_dynfield_reassign.is_some()
        || dyn_dynfield_reassign_subsample.is_some()
        || dyn_weight_dynfield_siteclass.is_some()
        || dyn_dynfield_siteclass_subsample.is_some()
        || dyn_weight_dynfield_piclass.is_some()
        || dyn_weight_dynfield_pifield.is_some()
        || dyn_weight_dynfield_rho.is_some()
        || dyn_weight_dynfield_rhochain.is_some()
        || dyn_dynfield_field_rate_bins.is_some()
        || dyn_dynfield_field_rate_alpha.is_some()
        || dyn_dynfield_field_rate_pinv.is_some()
        || dyn_weight_dynfield_field_rate.is_some()
        || dyn_dynfield_site_rate_bins.is_some()
        || dyn_dynfield_site_rate_alpha.is_some()
        || dyn_dynfield_site_rate_pinv.is_some()
        || dyn_weight_dynfield_site_rate.is_some()
        || dyn_weight_dynfield_split_merge.is_some()
        || dyn_dynfield_split_merge_row_temper.is_some()
        || dyn_dynfield_split_merge_target
        || dyn_dynfield_split_merge_select_beta.is_some()
    {
        die("the cap>2 TKF-DP dynamic latent field (--sample-dynfield and its --dynfield-* / --weight-dynfield-* companions) is deliberately NOT part of the native port — it is an intentional omission, not a missing feature. Use the TypeScript CLI for dynfield; --sample-tkfdp (the cap-2 Potts column clustering) IS ported.".to_string());
    }
    // S4 (W6.B) — `--ledger-tier <tier>`, ported.  ⚠ MEASURED: in the reference this option has
    // EXACTLY ONE consumer (`ts/cli/evolmoves.ts:823`) — it is a DECLARATION recorded for the ledger,
    // not a second way to pick the exec mode, so the whole of its behaviour is: accept the two-member
    // enum, and warn when `--gpu` makes the declared tier unachievable.  (The native counterpart that
    // SELECTS a tier is `--reproducible`; the refusal this replaces had the relationship right and
    // concluded the wrong thing from it.)
    if let Some(tier) = &ledger_tier {
        if !matches!(tier.as_str(), "wasm-f64" | "gpu-f32") {
            die(format!("--ledger-tier '{tier}' is not a known tier (expected wasm-f64 or gpu-f32)."));
        }
        if evolmoves::numerics::exec_mode::gpu_policy() != evolmoves::numerics::exec_mode::GpuPolicy::Neither
            && tier == "wasm-f64"
        {
            // Wording taken VERBATIM from the reference so a cross-tier gate can pin one sentence.
            eprint!("Note: --gpu output is not bit-exact; its ledger tier is gpu-f32 regardless of --ledger-tier.\n");
        }
    }
    // S7 (W6.B) — `--trait-kind <key>` is now ACCEPTED.  ⚠ MEASURED INERT natively, which is why the
    // refusal could be lifted by deletion: the reference stores the trait under a leaf-annotation
    // REGISTRY kind (`run-analysis.ts` registers the key, loads the TSV under it and merges it into
    // `history.leafAnnotations`), whereas this binary reads `--trait-data` STRAIGHT into the
    // `(node, state-index)` wire — there is no annotation registry on the native path for a key to
    // select.  The ONE place the kind is semantically load-bearing is the MASCO collision rule, and
    // that was already keyed on `trait_kind` below (MASCO owns 'phylogeography.deme').  ⚠ The kind is
    // also not observable in `-o`: the mcmc history writer emits no `#=GS` annotations on either tier.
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
    // ── #188: a NON-FINITE cross-class share falls back to 1, matching TS EXACTLY.
    // `ts/run-analysis.ts`:1636-1638 builds `classWeights` through an explicit finiteness filter —
    //   `if (typeof v === 'number' && Number.isFinite(v) && v !== 1) classWeights[cls] = v;`
    // — and `classWeightOf` then reads `classWeights[cls] ?? 1`.  So in TS a NaN or ±∞ share is DROPPED
    // and that class multiplies by 1; it does NOT poison the move-weight total and it does NOT refuse.
    // ★ The reference is ASYMMETRIC here, which is easy to get wrong in both directions: TS REFUSES a
    // non-finite MOVE weight (`mcmc-runner.ts`:4321, `!(totalWeight > 0)` catches NaN) but SILENTLY
    // NORMALISES a non-finite CLASS share.  MEASURED on the TS CLI: `--weight-scale nan` exits 1 "(got
    // NaN)", while `--class-weight-topology nan` exits 0 and runs a normal chain whose acceptance table
    // shows the topology movers at a C of 1 (5 reattachMtm proposals in 20 iterations — the C=3 default
    // would give ~9).  Note the consequence the `??` ordering produces: a non-finite
    // `--class-weight-topology` drops to 1, NOT to the 3 default, because `cfg.classWeightTopology ??
    // DEFAULT` sees NaN (not nullish) and the finiteness filter then discards it.  Reproduced below by
    // applying the filter AFTER the `unwrap_or(3.0)`.
    // Byte-neutral for every finite share (the common case) BY CONSTRUCTION: `is_finite()` ⇒ unchanged.
    let finite_or_one = |c: f64| if c.is_finite() { c } else { 1.0 };
    let class_weight_alignment: f64 = finite_or_one(class_weight_alignment.or(file_cwa).unwrap_or(1.0));
    let class_weight_topology: f64 = finite_or_one(class_weight_topology.or(file_cwt).unwrap_or(3.0));
    let class_weight_branch_length: f64 = finite_or_one(class_weight_branch_length.or(file_cwb).unwrap_or(1.0));
    let class_weight_param: f64 = finite_or_one(class_weight_param.or(file_cwp).unwrap_or(1.0));
    // CO-5 S40 --summed-out-msa setup (TS run-analysis.ts:486-541): resolve the P_seq model code
    // (0 fixed-pairhmm / 1 tkf92-identity), validate the Service-A alignAux, and enforce the
    // owns-BOTH-factors single-ownership (mutually exclusive with the other indel-factor owners —
    // the native analogue of checkFactorExclusivity's 'indel-factor' group).  Topology is disabled
    // below (fixed_topology += summed_out_msa); alignment + branch-length + resampleAncestral stay on.
    let summed_out_model_code: Option<u8> = if summed_out_msa {
        if mixfrag.is_some() || sample_mixfrag.is_some() || mixdom || sample_mixdom || electric_monk {
            die("--summed-out-msa OWNS the indel likelihood factor, so it is mutually exclusive with --mixfrag / --sample-mixfrag / --mixdom / --sample-mixdom / --electric-monk (and the --indel-model selectors that set them)".into());
        }
        // ★★ `--align-aux uniform` PORTED 2026-12-23.  The reference's two modes differ only in the
        //    nuisance factor `P(align | seqs)` that carries the explicit MSA: `tkf92` is the
        //    model-based per-branch specific-path / joint-Forward conditional (O(L²) per branch),
        //    `uniform` the combinatorial uniform-matches reference, which is a CLOSED FORM
        //    (`ts/alignment-auxiliary.ts logUniformMatchesAux`) depending on the alignment only
        //    through its match COUNT and on the sequences only through their LENGTHS — O(1) per
        //    branch.  That is why the port is one small engine function, not a second DP.
        match align_aux.as_str() {
            "tkf92" | "uniform" => {}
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
    //
    // ⛔⛔ `nn` HAD ITS OWN "not ported" ARM HERE AND THAT WAS A MISCLASSIFICATION — RETIRED
    //    2026-12-23.  The arm read `"nn" => die("--reattach-attach nn is not ported ...")` and the
    //    register carried it as a W6.B **Port** row (a capability the reference has and we lack).
    //    ✔ MEASURED, and it is not: the reference CLI **cannot reach the nn policy either**.  The
    //    mechanism is CENTRAL and SPEC-DRIVEN — `ts/options-spec.ts` `coerceOption`'s enum branch:
    //        const sv = String(v); return s.choices && s.choices.includes(sv) ? sv : s.default;
    //    so the reference DOES validate every enum against the spec's own `choices`; it just FAILS
    //    SOFT, substituting the default instead of erroring.  (`ts/cli/evolmoves.ts:3125` is a
    //    redundant hand-written copy of the same rule in the `marginal-likelihood` action — an
    //    earlier draft of this comment named it as THE mechanism, which was wrong.)
    //    The decisive control is a garbage value: `--reattach-attach banana` and `nn` both exit 0 on
    //    the reference with a trace BIT-IDENTICAL to `likelihood` — `nn` alone matching is also
    //    consistent with "nn is implemented and agrees here", but a value that CANNOT have an
    //    implementation separates the two readings.
    //    ✔ And it holds on BOTH routes, which is what closes D-C: direct flags AND `launch` of a
    //    hand-edited manifest give the same digests (n=60, seed 7, thinning 1) —
    //    {likelihood, nn, banana} `7043af879f7aef38`, `uniform` `446895fab1443955`.  So `launch`
    //    HONOURS a policy it understands and COERCES one it does not (`executeMcmcRun` runs
    //    `parseOptions`, so the central coercion covers the manifest path too).
    //    ⇒ no reattachMtm-with-nn-attachment chain is reachable from the reference CLI by any route,
    //    so refusing it is NOT a capability loss under D-C and no port is owed.  `nn` is simply outside this flag's
    //    vocabulary — the option spec has said so on BOTH tiers all along
    //    (`choices: ["likelihood","uniform"]`, and the help adds "NNI/NNIA (symmetric) ... keep
    //    their own policies") — so it now falls through to the ordinary vocabulary refusal below.
    //    ⚠ The nn POLICY itself is live natively and always has been: it is what `--weight-nni` /
    //    `--weight-nnia` use (`propose_nni_point` / `enumerate_nni_moves`).  What never existed on
    //    either tier is a WIRE from this flag to it.
    let eff_attach_beta: f64 = match reattach_attach.as_str() {
        "likelihood" => reattach_attach_beta,
        "uniform" => 0.0,
        other => die(format!("--reattach-attach must be likelihood|uniform, got {other}")),
    };
    // A2 `--target-ess`: validate the metric + compute the effective check cadence (TS
    // `essCheckIntervalSamples = max(8, diagnosticInterval||50)`; `essMinSamples ?? 50`).
    if target_ess.is_some() && !matches!(ess_metric.as_str(), "alignment" | "topology" | "mixed" | "logL") {
        die(format!("--ess-metric must be alignment|topology|mixed|logL, got {ess_metric}"));
    }
    let eff_ess_check_interval = diagnostic_interval.max(8);
    // ★ 2026-11-01 — `--target-ess` IMPLIES `--auto-burn-in`, exactly as the TS CLI does.  TS
    // (`ts/cli/evolmoves.ts:967-981`): `autoMode = cfg.auto || targetESS !== undefined`;
    // `useAsdsf = autoMode && !replica && targetESS === undefined`; `autoBurn = (cfg.autoBurnIn ||
    // autoMode) && !useAsdsf` — so `--target-ess` (which forces `useAsdsf = false`) always turns the
    // Geweke cut ON, and TS even prints "Auto burn-in: discarding first N of M thinned records".
    // The native computed `ab_cut` only `if auto_burn_in`, so `--target-ess --trace` wrote 400 rows where
    // TS wrote 380, and `--target-ess --samples` wrote 400 records where TS wrote 380 — which then
    // propagates into `consensus-alignment` / `consensus-tree` / `posterior-predictive`, all of which
    // consume that file.  MEASURED equal after the implication: native `--target-ess 40 --auto-burn-in`
    // was already `cmp`-identical to TS `--target-ess 40`, so this is a pure readout contract — the chain
    // is untouched and `-o` is unaffected.
    //
    // ⚠⚠ BOTH PREMISES OF THE SENTENCE THAT STOOD HERE HAVE EXPIRED, and it is corrected rather
    // than deleted because the gap between what it promised and what the code does is the thing worth
    // reading.  It said: *"`--auto` is refused by name natively, and `--target-ess` is refused under
    // `--replica`, so the `useAsdsf` arm of TS's rule is unreachable here and needs no counterpart."*
    // ✔ `--target-ess` under `--replica` SHIPPED 2026-12-25 (the replica ESS stop), and `--auto` is
    // no longer refused outright — see its narrowed guard above.  So the rule needs its counterpart
    // after all, and `|| auto` is it.
    //
    // ★ THE `|| auto` TERM IS LOAD-BEARING FOR EXACTLY ONE CONFIGURATION, `--replica --auto`:
    //   · `--auto --target-ess N` — already covered by `target_ess.is_some()`;
    //   · `--replica --auto`      — covered by NOTHING else, and ✔ MEASURED to bite: on the reference
    //     at `-n 40 -s 42 --rungs 2 --swap-interval 10` the cut is **19 of 41 rows**, and
    //     `--replica --auto` is BYTE-IDENTICAL to `--replica --auto-burn-in` while DIFFERING from the
    //     no-flag run.  ⛔ An earlier probe of mine at `-n 120` read all three SAME and would have
    //     concluded `--auto` is inert under `--replica`: the Geweke cut is legitimately **0** there, so
    //     the agreement was the zero-cut vacuity trap, not a measurement.
    let auto_burn_in = auto_burn_in || target_ess.is_some() || auto;
    // The TS CLI's "implies --time-tree" auto-implies, as ONE ordered rule table (see
    // `apply_time_tree_implies`): a tree-prior selector, then --strict-clock, then --calibrate/--constraint.
    // Order + the one-note-only behaviour mirror `ts/cli/evolmoves.ts` exactly.
    //
    // ★ **W6.A-15 (2026-11-29): the tree-prior rule used to imply SILENTLY.**  TS prints the selected
    // prior's `impliesTimeTreeMessage`; the native printed nothing, because the Rust descriptor struct
    // did not expose that field — ✔ measured on `--yule` / `--birth-death` / `--fbd`, all three exit 0
    // with an EMPTY native stderr against a one-line TS note.  Not cosmetic: the note is how a user
    // learns their run just became a DATED time-tree analysis, which changes what the output means.
    // W8-7b widened the struct, so the message is now DERIVED from the registry rather than
    // transcribed — the 12 wordings cannot drift from TS, and only the flag→field binding (which clap
    // forces to be named) is local.
    let tree_prior_flag: Option<&str> = if yule { Some("yule") }
        else if birth_death { Some("birthDeath") }
        else if fbd { Some("fbd") }
        else if bdsky { Some("bdsky") }
        else if bdsir { Some("bdsir") }
        else if phydyn { Some("phydyn") }
        else if seir_phydyn { Some("seirPhydyn") }
        else if epiinf { Some("epiinf") }
        else if growth_coalescent_exp { Some("growthCoalescentExp") }
        else if growth_coalescent_logistic { Some("growthCoalescentLogistic") }
        else if bdmm { Some("bdmm") }
        else if masco { Some("masco") }
        else { None };
    // ⚠ An if/else CHAIN is faithful here only because the tree priors are MUTUALLY EXCLUSIVE — TS's
    //    `selectTreePrior` refuses two at once ("both own the tree prior; choose one"), and the native
    //    census refuses the same pairing earlier, so at most one arm can be live.
    let tree_prior_note: String = tree_prior_flag
        .and_then(|fk| {
            evolmoves::cli::plugin_descriptors::all_plugins()
                .into_iter()
                .find(|p| p.flag_key == fk)
                .and_then(|p| p.implies_time_tree_message)
        })
        .unwrap_or_default();
    // ★ A-4: DERIVED from the registry, not re-decided from the flag — the `tree_prior_note` shape
    //   directly above.  `ingest_gaps_as_missing` is declared by exactly one plugin today
    //   (`electric-monk`); deriving it means a second declarer needs no edit here.
    let gaps_as_missing_active: bool = evolmoves::cli::plugin_descriptors::all_plugins()
        .into_iter()
        .filter(|p| p.ingest_gaps_as_missing == Some(true))
        .any(|p| match p.flag_key.as_str() {
            "electricMonk" => electric_monk,
            // ⛔ A declarer with no known flag binding is a SILENT DROP (the issue-#159 class), so it
            //    is a loud refusal rather than a `false`.
            other => die(format!(
                "plugin '{other}' declares ingestGapsAsMissing but the native CLI has no flag binding                  for it — the gaps-as-missing ingest would be silently skipped. Bind it here."
            )),
        });
    // ⛔⛔ TREE-PRIOR OWNERSHIP: a dated run derives branch lengths as `B = ρ·duration`, so an iid
    //    exponential prior on them DOUBLE-COUNTS what the genealogy prior (over durations) and the
    //    clock prior (over rates) already score.  The reference refuses this by name
    //    (`validateTreePriorOwnership`, ts/priors.ts) since 2026-12-15; ✔ MEASURED 2026-12-17, the
    //    native did NOT — `--time-tree --bl-prior-rate 10` exited 0 and wrote a plausible output file
    //    scoring the triple-counted target, where the reference exits 1.  That ownership fix was
    //    TS-only, so this is the native half of it.
    // ⚠ `bl_prior_rate <= 0` is the documented OFF sentinel, so only a POSITIVE rate conflicts.
    if time_tree && bl_prior_rate > 0.0 {
        die("validateTreePriorOwnership failed: multiple terms own the tree prior (exponentialBranchLengthPrior, <genealogy prior>) — at most one term may supply the prior over trees and branch lengths: either ONE genealogy prior (coalescent / Yule / birth-death / FBD / MASCO / ...), or the iid-exponential branch-length prior (--bl-prior-rate), never both.  In a dated (Mode 2) run branch lengths are DERIVED from node times x clock rates, so --bl-prior-rate would double-count them.".to_string());
    }
    let time_tree = apply_time_tree_implies(time_tree, quiet, &[
        (tree_prior_flag.is_some(), tree_prior_note.as_str()),
        (strict_clock, "--strict-clock implies --time-tree."),
        (calibrate.is_some() || constraint.is_some(), "--calibrate / --constraint imply --time-tree."),
        // NB `--date-uncertainty` does NOT auto-imply in TS (its consumption sits inside
        // `if (opts.timeTree)` in run-analysis.ts, so TS silently ignores it without a dated mode) —
        // faithfully NOT listed here.
    ]);
    let text = fs::read_to_string(&input).unwrap_or_else(|e| die(format!("read {input}: {e}")));
    // B1: tree-TOLERANT parse — a Stockholm with NO `#=GF NH` tree line is a TREE-LESS input (the
    // native `mcmc` BioNJ-warm-starts a tree from the aligned rows, port of TS historyFromTreelessInput).
    let (newick_opt, rows) = evolmoves::io::parse_stockholm_min_opt(&text).unwrap_or_else(|e| die(e));
    // ⛔⛔ Taxon identifiers are written VERBATIM into every Newick this run emits (`#=GF NH` in the
    // output history and in each sample), and neither tier's Newick reader supports quoted labels —
    // so a name carrying Newick syntax produces a file that cannot be read back.  ✔ MEASURED
    // 2026-12-18: without this check the native exits 0 on a row named `a:one` and writes
    // `#=GF NH (…,(a:one:0.0011…,d:0.304…)anc_4:…)anc_5;`, and re-reading THAT FILE fails with
    // `parse_tree_and_msa: no branch length for edge (2,5)` — a message about an edge, from a file
    // the tool itself produced.  ✔ Same round-trip failure for `:` `,` `(` `)` `;`.
    // ⚠ UNCONDITIONAL, matching the reference (`build-run.ts` checks every stockholm/fasta ingest
    // before it branches on whether the input carries a tree) — not just the tree-less BioNJ path,
    // because the names are re-emitted either way.
    if let Some(reason) =
        evolmoves::io::taxon_names::first_newick_unsafe_reason(rows.iter().map(|(n, _)| n.as_str()))
    {
        die(reason);
    }
    // TS `--strict-input`: reject an unknown input character instead of decoding it leniently to the
    // full wildcard (`build-run.ts tolerantInput(alphabet, strictInput, …)`).
    let tolerance = if strict_input {
        evolmoves::iupac::InputTolerance::Strict
    } else {
        evolmoves::iupac::InputTolerance::Lenient
    };
    // loadModel (TS build-run.ts): a dense model FILE carries its own indel rates (λ/μ/r) + a #163
    // unit-rate-rescaled Q; `model_indel` is Some for a dense single-char FILE or a C-mixture FILE
    // (both carry insrate/delrate/insextprob — read via read_model_indel_fields), None for a built-in
    // NAME / codon file (codon-file-rates is a named deferral).
    // A3 modelless path (port of TS buildModellessParams): `--alphabet <spec>` with `-m` NOT an explicit
    // FILE routes to the auto-picked built-in matrix + modelless indel {0.01,0.011,0.5} (TS precedence:
    // a `-m` FILE wins; otherwise `--alphabet` wins over a `-m` built-in NAME).
    // ★ A C-mixture profile-mixture `-m` model resolves to a PLACEHOLDER zero generator in the
    // `(alphabet, q, pi)` triple (a profile mixture is C per-class `(Q_c, π_c)` pairs and the triple holds
    // ONE A×A generator), so the real law must arrive as a `CMixtureResident`.  ★★ ALL THREE WAYS TO
    // INSTALL ONE NOW EXIST: `--sample-cmixture` (sampling), `--sample-tkfdp` (cap-2 TKF-DP), and — since
    // the 2026-12-29 lift — the PLAIN chain, which installs the same resident with every mixture move
    // weight zeroed (see the `cmixture_wire` chain).  ⇒ the blanket `require_profile_mixture_owner` refusal
    // that used to stand HERE is gone; what survives is `--gtr`'s seed, which reads the placeholder triple
    // and is refused by name below.
    // ★ 2026-10-28 sweep — `-m` is OPTIONAL (it used to carry `default_value = "jc69"`), so "the user
    // asked for jc69" is now distinguishable from "the user gave no model".  TS's precedence is
    // `if (modelPath) loadModel(modelPath) else buildModellessParams(--alphabet ?? detectAlphabet(input))`,
    // so with NO `-m` the native must auto-detect the alphabet from the input residues and take the
    // MODELLESS path (built-in auto-picked matrix + modelless indel 0.01/0.011/0.5).  With `-m` given the
    // pre-existing resolution (incl. the `--alphabet`-beats-a-built-in-NAME rule) is unchanged.
    let modelless_spec: Option<String> = if model.is_none() {
        Some(match &alphabet_spec {
            Some(spec) => spec.clone(),
            None => {
                let d = evolmoves::io::detect_alphabet_spec(&text).to_string();
                if !quiet {
                    eprintln!("Auto-detected alphabet: {d}");
                }
                d
            }
        })
    } else {
        None
    };
    let model = model.unwrap_or_else(|| "jc69".to_string());
    // ★★ THE PLAIN FIXED PROFILE-MIXTURE CHAIN — `-m <lg-cN.json>` with NO mixture-owner flag.  ONE
    // predicate, read by the composition guard immediately below and by the `cmixture_wire` chain that
    // installs the fixed resident; deriving it twice is how the two would drift.
    // ⚠ It is defined HERE, and not beside the wire, because `--gtr` seeds its block-Gibbs prior from the
    // placeholder generator ~700 lines earlier than the wire is built — a guard placed at the wire exits
    // 101 from inside `gtr_params_from_rate_matrix` instead of 1 from the CLI.  MEASURED, not foreseen: the
    // first version of this guard sat at the wire and `--gtr` still panicked.
    let fixed_profile_mixture = is_profile_mixture_model(&model) && !sample_cmixture && !sample_tkfdp;
    // ★★★ THE PLAIN FIXED PROFILE-MIXTURE CHAIN × A SECOND SUBSTITUTION OWNER — new on 2026-12-29, the
    // day the plain chain was lifted.  Until then `require_profile_mixture_owner` refused every no-owner
    // `-m <mixture>.json` run, so none of these compositions was reachable; lifting the chain makes all of
    // them reachable at once, and ⛔ MEASURED, SIX OF THEM PANIC (exit 101) rather than refuse.
    //
    //   ✔ MEASURED 2026-12-29 on both tiers (mix4.sto × lg-c10.json, -n 6), native probe = this block
    //     lifted:
    //       --gtr                   nat 101 (kernels/block_gibbs.rs:332 "gtr_params_from_rate_matrix:
    //                               non-positive exchangeability sum")   ts 1 (a bare wasm
    //                               `RuntimeError: unreachable`, no message)      => MIRROR
    //       --sample-cat            nat 101 (engine/state.rs:897 mutual exclusion)  ts 0  => GAP
    //       --sample-raser          nat 101 (same assert)                           ts 0  => GAP
    //       --sample-raser-persite  nat 101 (same assert)                           ts 0  => GAP
    //       --partition             nat 101 (same assert)                           ts 0  => GAP
    //       --mixdom/--sample-mixdom nat 101 (same assert)                          ts 0  => GAP
    //     The codon-only owners (--sample-mutsel / --sample-site-omega / --sample-gy-omega /
    //     --branch-omega / --branch-site-omega / --sample-mutsel-sites) already exit 1 cleanly on a
    //     protein mixture: their "requires a codon model" guard fires first, which is the right answer.
    //
    // ⛔⛔ WHY A CLI REFUSAL AND NOT AN ENGINE FIX: `EngineState::new` asserts these owners are mutually
    // exclusive (they all own the substitution generator), and the CAPABILITY_MIRRORS rule says every bit
    // the engine asserts on must have a CLI mirror to `die()` on — otherwise the binary exits 101 carrying
    // a correct message instead of exiting 1.  The reference's semantics here are an OVERRIDE (its
    // `loadModel` makes `params.sub` blocky and the owner's factor plugin then overrides it), which is a
    // different law from "two owners", and reproducing it is its own increment.
    // ⚠ `--gtr` is the one member where the native panics EARLIER than the assert — it seeds its
    // block-Gibbs prior from the PLACEHOLDER ZERO generator in the `(alphabet, q, pi)` triple, which has no
    // positive exchangeability sum.  The reference traps in wasm on the same configuration, so refusing is
    // the better-worded tier rather than a narrowing.
    if fixed_profile_mixture {
        // ★ THE MESSAGE ECHOES `'{model}'` ON PURPOSE, and a golden cell depends on it: this refusal is
        // what `mcmc/narrow-profile-mixture-no-owner` was RE-POINTED to when the plain chain was lifted,
        // and that cell is the W1-3 path-normalisation demo — its whole question is that a rendered
        // ABSOLUTE path is frozen as the ARGV TOKEN that produced it.  A refusal with no path in it makes
        // `a_normalised_cell_verifies_from_a_different_work_dir` pass while proving nothing.
        // ⚠ Echoing the path is also the better message: it names WHICH file tripped the guard.
        const FIXED_MIX_FIX: &str =
            "Run them separately: `mcmc -m <profile-mixture>.json` alone (or composed with a NON-substitution option \
             — --sample-indel / --time-tree / --electric-monk / --sample-mixfrag / --weight-align are each \
             byte-identical native == TS) is the supported fixed-mixture chain.";
        for (flag, active, mirrored, why) in [
            ("--gtr", gtr, true, "--gtr seeds its Holmes-Rubin block-Gibbs prior from the `-m` model's SINGLE dense generator, and a profile mixture resolves to a PLACEHOLDER ZERO one (the triple holds one A×A matrix; the real law arrives as a CMixtureResident). ✔ MEASURED 2026-12-29: with this guard lifted the native PANICS in gtr_params_from_rate_matrix (\"non-positive exchangeability sum (degenerate rate matrix)\", exit 101) and the REFERENCE dies on the same argv with a bare wasm `RuntimeError: unreachable` and no message at all"),
            ("--sample-cat", sample_cat, false, "both own the substitution generator. ✔ MEASURED 2026-12-29: with this guard lifted the native PANICS on the engine's mutual-exclusion assert (engine/state.rs:897, exit 101) while the REFERENCE RUNS at exit 0 — its `loadModel` makes params.sub blocky and the CAT factor plugin then OVERRIDES it, which is an override law rather than two owners"),
            ("--sample-raser", sample_raser, false, "both own the substitution generator. ✔ MEASURED 2026-12-29: with this guard lifted the native PANICS on the engine's mutual-exclusion assert (engine/state.rs:897, exit 101) while the REFERENCE RUNS at exit 0 (override, not co-ownership)"),
            ("--sample-raser-persite", sample_raser_persite, false, "both own the substitution generator. ✔ MEASURED 2026-12-29: with this guard lifted the native PANICS on the engine's mutual-exclusion assert (engine/state.rs:897, exit 101) while the REFERENCE RUNS at exit 0 (override, not co-ownership)"),
            ("--partition", partition.is_some(), false, "both own the substitution generator. ✔ MEASURED 2026-12-29 (with a VALID spec, `--partition 1-5:A` — `--partition 2` is a spec parse error and reads as a refusal if you do not check): with this guard lifted the native PANICS on the engine's mutual-exclusion assert (engine/state.rs:897, exit 101) while the REFERENCE RUNS at exit 0 (override, not co-ownership)"),
            ("--mixdom / --sample-mixdom", mixdom || sample_mixdom, false, "MixDom owns BOTH factors and the fixed profile mixture owns the substitution one. ✔ MEASURED 2026-12-29: with this guard lifted the native PANICS on the engine's mutual-exclusion assert (engine/state.rs:897, exit 101) while the REFERENCE RUNS at exit 0 (override, not co-ownership)"),
        ] {
            if active {
                if mirrored {
                    die(format!(
                        "{flag} with a plain `-m '{model}'` (a C-mixture profile-mixture model, with no --sample-cmixture / --sample-tkfdp) is refused by name: {why}. ⇒ BOTH tiers fail on this composition, so this is a MIRROR rather than a capability this binary lacks, and it is the better-worded tier (one named line against an uncaught wasm trap). {FIXED_MIX_FIX}"
                    ));
                }
                die(format!(
                    "{flag} with a plain `-m '{model}'` (a C-mixture profile-mixture model, with no --sample-cmixture / --sample-tkfdp) is refused by name: {why}. Deferred-by-name. ⛔ This IS funded work under D-C: the REFERENCE RUNS it (exit 0), so this binary is the narrower tier here. {FIXED_MIX_FIX}"
                ));
            }
        }
    }
    let (alphabet, q, pi, model_indel) =
        if let Some(spec) = &modelless_spec {
            let (a, q, pi, ind) = build_modelless_params(spec, fixed_subst.as_deref()).unwrap_or_else(|e| die(e));
            (a, q, pi, Some(ind))
        } else if alphabet_spec.is_some() && !std::path::Path::new(&model).is_file() {
            let (a, q, pi, ind) = build_modelless_params(alphabet_spec.as_deref().unwrap(), fixed_subst.as_deref()).unwrap_or_else(|e| die(e));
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
                evolmoves::io::parse_tree_and_msa_tol(nwk, &rows, &alphabet, '-', tolerance).unwrap_or_else(|e| die(e))
            }
        }
        None => {
            if time_tree {
                die("tree-less input requires a `#=GF NH` tree for a dated (--time-tree) analysis".to_string());
            }
            // ★★ TREE-LESS × `--electric-monk`: BioNJ FIRST on the ORDINARY decode, THEN the
            //    gaps-as-missing re-read — which is the REFERENCE'S OWN composition, not a convenience.
            //    ✔ MEASURED in `ts/evolbrew/build-run.ts`: its tree-less branch runs
            //    `historyFromTreelessInput` (the gaps-as-ABSENT parse, so BioNJ sees biological sequences),
            //    then REPLACES `seqs` with a `parseMSA` of the ORIGINAL rows under the missing-data decoder
            //    and calls `fixedAlignmentHistory`.  Its comment states the reason: *"BioNJ estimates the
            //    guide tree using biological (ungapped) sequences … gap coordinates cannot be recovered
            //    from seqs"* — a gaps-as-missing row has NO gaps left to measure a distance from.
            //    ⇒ feeding the gaps-as-missing decode to BioNJ would build the tree from the wrong
            //    sequences, which runs clean and gives a different tree.
            //
            // ⛔ AND THE NODE IDS MUST BE BioNJ's, which is why this calls the TREE-taking core rather
            //    than rendering the tree to Newick and re-parsing it: `parse_newick` numbers nodes in
            //    TOKEN order, so a round trip renumbers them, and node ids drive every canonical
            //    enumeration an rng-indexed move reads ⇒ a different chain from the same seed.
            //    `fixedAlignmentHistory` spreads `{...h, pairwise, seqLen}`, so the reference keeps
            //    `h.tree` AND `h.nodeName` and discards only the BioNJ pairwise alignment.
            let bionj = build_treeless_bionj_parsed(&rows, &alphabet, &q, &pi, model_indel, seed);
            if electric_monk {
                let mut tree: evolmoves::tree::Tree = Default::default();
                for e in &bionj.history.edges {
                    tree.insert(evolmoves::tree::make_branch_key(e[0], e[1]));
                }
                let bls: rustc_hash::FxHashMap<evolmoves::tree::BranchKey, f64> = bionj
                    .history
                    .branch_length
                    .iter()
                    .map(|&(a, b, len)| (evolmoves::tree::make_branch_key(a, b), len))
                    .collect();
                evolmoves::io::fixed_gaps_as_missing_from_tree(
                    &tree, bionj.node_names, &bls, &rows, &alphabet, '-',
                )
                .unwrap_or_else(|e| die(e))
            } else {
                bionj
            }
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
    // ⛔⛔ THIS RUNS UNCONDITIONALLY, AND THE PLACEMENT IS THE DELIVERABLE.  The first cut put it
    //    beside the `--dates` reader, which is the natural neighbour (same TSV shape, same
    //    `leaf_node_by_name` guard) — and that reader lives INSIDE `let mode2_json = if time_tree`,
    //    so the whole check was DEAD for every run without `--time-tree`.  ✔ MEASURED: five refusal
    //    cases (unknown taxon · 3 columns · no `=` · missing file · an INTERNAL node name) each
    //    exited 0 natively against the reference's exit 1, while the SAME five exited 1 once
    //    `--time-tree` was added — the tell that the code was right and the position was not.
    //    ⚠ It must also sit AFTER the manifest block above, never before: ✔ the reference writes the
    //    manifest and THEN validates, so a bad sidecar still produces a manifest and then exits 1.
    // ★★ F1.6 `--leaf-annotations feature=file` — PORTED 2026-12-24, and what it is FOR is
    //    narrower than the register row claimed.  ✔ RE-MEASURED on the reference: the flag is
    //    CHAIN-INERT (with and without it the TRACE and `-o` are BYTE-IDENTICAL at n=40), and
    //    every consumer demands its OWN sidecar — `--masco` refuses it with "requires
    //    --masco-deme-data", `--trait-ctmc` with "requires --trait-data".  So the generic
    //    channel subsumes NOTHING today; its two reachable effects are the MANIFEST key above
    //    and the VALIDATION below, and those are what is ported.
    //
    // ⛔ It is therefore NOT wired to any term: reproducing the reference means accepting the
    //    flag, checking the sidecars, and recording them — not routing an annotation anywhere.
    //    If a consumer ever reads this channel on either tier, BOTH need revisiting together.
    //
    // ⚠ The per-line rules are `loadLeafAnnotationsTSV`'s, transcribed: strip a trailing `\r`,
    //   SKIP empty and `#`-leading lines, require EXACTLY 2 tab-separated columns, and resolve
    //   the name to a LEAF.  ✔ MEASURED: a sidecar covering only SOME leaves is accepted
    //   (the CLI self-registers each feature with `requiredPerLeaf: false`), so a partial TSV
    //   must NOT be refused.
    for entry in &leaf_annotations {
        let Some((feature, file)) = crate::util::split_leaf_annotation_entry(entry) else {
            // the reference's own wording, verbatim
            die(format!("--leaf-annotations entry '{entry}' must be feature=file"))
        };
        let tsv = fs::read_to_string(file)
            .unwrap_or_else(|e| die(format!("read --leaf-annotations {feature}={file}: {e}")));
        let ctx = format!("--leaf-annotations {feature}={file}");
        for (lineno, raw) in tsv.lines().enumerate() {
            let line = raw.strip_suffix('\r').unwrap_or(raw);
            if line.is_empty() || line.starts_with('#') { continue; }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() != 2 {
                die(format!(
                    "{ctx} line {}: expected exactly 2 tab-separated columns, got {}",
                    lineno + 1, cols.len()
                ));
            }
            // ⚠ `leaf_node_by_name` is the shared guard, and it keeps the TWO failure modes
            //   SEPARABLE — an unknown name and a real INTERNAL node are different mistakes
            //   with different remedies, and the reference likewise raises them from two
            //   different functions.  A bare "not a leaf" for both would send the reader of a
            //   typo'd row looking for a tree problem.
            let _ = leaf_node_by_name(&parsed, cols[0], &ctx);
        }
    }
    // ── `--families`: parse the collection HERE, before anything reads the primary's alphabet
    //    properties.  The histories are carried to `run_families_cli` below; what cannot wait is
    //    `families_extended`, which `NativeRunConfig::extended_obs` and the
    //    `extended_leaf_obs_uncomposed_owner` refusal both have to see (`ingest_families` records
    //    the measurement that forced this ordering).  Empty for every single-family run, so the
    //    bit is `false` and the whole path is byte-identical there by construction.
    let (family_histories, family_names, families_extended) = if families.is_empty() {
        (Vec::new(), Vec::new(), false)
    } else {
        crate::families::ingest_families(&families, &alphabet, tolerance, quiet)
    };
    // Move weights from the CLI (TS defaults: scale 2 / slide 3 / branch 3 / node 3 / align 5 /
    // spr 0 / reattachMtm 4).  TKF92 indel λ=0.05, μ=0.06, r=0.4 (the exact TS default indel rates
    // for a built-in model are reconciled in the full N7 config port).
    const LAMBDA: f64 = 0.05;
    // ★ 2026-10-29 sweep follow-up — THE RESOLVED INITIAL INDEL TRIPLE, DERIVED ONCE.  Three sites
    // needed "the model's (λ, μ, r), falling back to the modelless defaults": the `--indel-kappa-max`
    // support check, the `NativeRunConfig` seed, and the `--sample-indel` λ-prior mean.  Two of the
    // three DERIVED it from `model_indel`; the third RESTATED the modelless constant — and was wrong
    // for every run with a model file.  Now there is one producer, so the next consumer cannot drift.
    //
    // THE BUG THIS CLOSES (owner-INDEPENDENT; a silent wrong answer on a flagship flag under
    // `--reproducible`): `indel_h` read `1.0 / indel_rate_prior_mean.unwrap_or(LAMBDA)` — the
    // modelless 0.05 — while TS `run-analysis.ts:665` reads `opts.indelRatePriorMean ?
    // parseFloat(...) : params.indel.lambda`, i.e. the MODEL's λ.  With `-m lg.json` (insrate 0.01)
    // that is h = 20 native vs h = 100 TS.  `h` enters the indel-rates prior as `ln(h) − h·λ`, so
    // `ln(h)` cancels in the accept delta but `−h·Δλ` does NOT: the rateScale axis (which scales λ)
    // got a prior delta ~0.24 nat wrong at σ=0.3, occasionally FLIPPING an accept.
    // MEASURED (protein-4, lg.json, rateScale axis isolated, DEFAULT weights elsewhere): without
    // `--indel-rate-prior-mean` the trace diverged at iteration 8-17 depending on seed (seeds
    // 1/2/3/7/11 → trace lines 13/14/17/12/9) and 53 of 61 rows differed at seed 11; passing
    // `--indel-rate-prior-mean 0.01` EXPLICITLY to both tiers made the same run byte-identical on
    // `-o` AND `--trace` (61/61 rows).  `-o` alone was SAME in several of these — the sweep's own
    // "`-o` is the wrong instrument" lesson, again.
    // ★ PLAN CORRECTION: the handover attributed this to "a ULP-level seam in the base
    // `indelRateScale` accept assembly (state.rs ~2788)" and to the σ ADAPTATION firing at iteration
    // 99.  Both are wrong.  It is not in the engine at all (the engine-logsub-parity `--sample-indel`
    // gate passes because it builds its own config), and isolating the axis puts the first divergence
    // at iteration 8-17 — long BEFORE any adaptation.  It is CLI config construction.
    let (init_lambda, init_mu, init_r) = (
        model_indel.map(|x| x.0).unwrap_or(LAMBDA),
        model_indel.map(|x| x.1).unwrap_or(0.06),
        model_indel.map(|x| x.2).unwrap_or(0.4),
    );
    // --sample-indel: prior rate h = 1/mean (default mean = the RESOLVED initial λ, matching TS's
    // `params.indel.lambda`); 0 ⇒ the indel move is OFF.
    let indel_h = if sample_indel { 1.0 / indel_rate_prior_mean.unwrap_or(init_lambda) } else { 0.0 };
    // --indel-kappa-max: U(0,k) prior bound on κ=λ/μ.  Validated only under --sample-indel (matching TS
    // run-analysis.ts:620-622, where the check lives inside the indel-sampling setup ⇒ inert without it).
    if sample_indel && !(indel_kappa_max > 0.0 && indel_kappa_max <= 1.0) {
        die(format!("--indel-kappa-max must be in (0, 1], got {indel_kappa_max}"));
    }
    // Folded rate mixture: +Γ (--gamma K, K≥2; α ~ Exp(1), slide σ 0.3) and/or +I (--invariable;
    // p_inv ~ Beta(1,1), slide σ 0.5) — both drawn in a sampleInitial phase, in CLI registration
    // order (gamma BEFORE invariable).  Per-flag α-prior/σ/Beta overrides are a later N5 slice.
    //
    // ★ 2026-11-01 — THE FLAG-PRESENCE / EFFECTIVE-VALUE SPLIT.  `has_gamma` is the EFFECTIVE "a rate
    // mixture is built" bit; `gamma_flag` is "the user passed `--gamma`".  They used to be the SAME
    // expression (`gamma >= 2` from a `default_value_t = 0` arg), which silently DROPPED `--gamma 0` and
    // `--gamma 1` — a run that exits 0 having ignored a model flag.  The reference's test is the raw
    // commander STRING's truthiness (`ts/run-analysis.ts:652 if (opts.gamma)`), so BOTH values are
    // "present" there: `--gamma 0` throws `gammaIidRateMixture: K must be an integer ≥ 1, got 0`, and
    // `--gamma 1` RUNS a legal single-category mixture with a LIVE `gammaIidRateMixture.alphaSlide`
    // (measured 14/16 accepted at 400 iters, so it both consumes rng and shifts the selectMove
    // normaliser — `--gamma 1` diverged native-vs-TS at trace iteration 1, `-o` DIFFERENT).
    //
    // The two consequences are now derived from the two DIFFERENT bits, so neither can be confused again:
    //   * the VALUE guard below refuses K = 0 by name, with the reference's own message;
    //   * `gamma_flag` — not a `>= 2` threshold — IS `has_gamma`, so `--gamma 1` builds the mixture;
    //   * `gamma_flag` feeds the composition CENSUS (`c.gamma`), so every `conflictsWith` owner row, the
    //     `--sample-tkfdp`/`--summed-out-msa`/`--final-target` mixture refusals and the `--rate4site`
    //     claimant check all see the flag the user actually passed.
    //
    // ★ PLAN CORRECTION (2026-11-01).  The first fix attempt REFUSED `--gamma 1` by name, on the premise
    // that "the native rate-mixture wire only builds a mixture at K >= 2".  That premise is FALSE and the
    // refusal would have traded a silent mis-score for a declared narrowing of a configuration the
    // reference supports.  K = 1 is implementable AS-IS, because BOTH tiers collapse it to the
    // single-class peel by their own explicit short-circuits:
    //   * TS `ts/tkf.ts:511` `const isPureGammaK1 = K === 1 && !pInvSlot; if (isPureGammaK1) return p;`
    //     — `tkf92ParamsFromState` returns the BASE dense Q untouched, it does NOT build a 1-block
    //     BlockyRateMatrix (which would have been `Scaled(1.0)`, and ⛔ `Base` is NOT `Scaled(1.0)` —
    //     that recomputes the diagonal as `−Σ_{j≠i} s·Q_ij` and differs at the ULP).
    //   * Rust `MixtureCfg::is_trivial()` is `p_inv <= 0 && gamma_k <= 1` ⇒ `peel_blocks() == 1` ⇒
    //     `log_sub_history_mix` routes to the single-class `log_sub_history` over the SAME base Q, and
    //     `ObsTable::rederive_blocks` sizes the table at that same 1 block.
    //     `yang_gamma_rates(1, α) == vec![1.0]` on both tiers, for every α, so there is nothing to scale.
    // So at K = 1 the LIKELIHOOD is the base likelihood on both tiers, and the only differences from a
    // plain chain are the three things the reference's registration produces and the native now produces
    // too: the `sampleInitial` α draw (one rng), the live `alphaSlide` term-op (code 13 — rng + a shifted
    // `selectMove` normaliser), and the folded Exp(1) α prior.  All three already key off `has_gamma`.
    let gamma_flag = gamma.is_some();
    let gamma = gamma.unwrap_or(0);
    let has_gamma = gamma_flag && gamma >= 1;
    // ★ 2026-11-01 — THE FOUR CROSS-CLASS EFFORT SCALARS, HOISTED.  `w_i = C_class·m_i` (TS
    // run-analysis `classWeightOf` for builtin moves, `termOpClassWeight` for term operators).  They used
    // to be bound ~1600 lines further down, next to the builtin `eff_*` weights, which is why only the
    // three indel slides — the one term-op family wired below that point — ever got scaled.  Bound HERE,
    // before the first owner wire, so every term-op wire can read them and the omission cannot recur.
    //
    // THE CLASS MAP, read off the TS operator declarations (censused: 73 'param', 7 'branchLength',
    // 6 'partition', 1 'topology'):
    //   'param'       → × c_param.  indel λ/μ/r, +Γ α, +I p_inv, GTR exch/freq, GY94 ω/κ, MutSel
    //                   fitness/κ, RASER ν/α, siteNu/siteOmega/mutselSites `.weightGibbs`,
    //                   mutsel-sites fitness, branch-ω, branch-site-ω ω0/ω2, partition rate/freq/exch,
    //                   CAT profile/profileInformed/αZ/ρ, C-mixture weight/profile/exch, TKF-DP
    //                   pottsSlide/αZSlice, MixFrag ext/weight, trait exch/freq/rate/BSSVS, and every
    //                   tree-prior parameter mover.
    //   'branchLength'→ × c_bl.  treeScale / branchSlide / sliceBranch (builtin) + EXACTLY the seven
    //                   Mode-2 movers (nodeHeightSlide, timesScaling, rootHeightSlide, upDown,
    //                   clockRateSlide, clockRateSwap, tipDateSlide) — applied at the `mode2_json` patch.
    //   'topology'    → × c_topo.  Every Mode-1 topology move + `fbd.sampledAncestorToggle`.
    //   'alignment'   → × c_align.  alignBranch / alignNode / alignSubtree.
    //   'partition'   → UNSCALED.  The six `*.reassignGibbs` / `cluster.reassignColumns` ops; there is no
    //                   `--class-weight-partition` lever, so TS's `classWeights['partition'] ?? 1` is 1.
    //   undeclared [] → UNSCALED.  `resampleAncestral` (`effectClass: []` ⇒ TS's `cls === undefined`).
    // Every C = 1 ⇒ `1.0 * w` is bit-identical to `w` in IEEE, so a default run is byte-unchanged BY
    // CONSTRUCTION (`--class-weight-topology` defaults to 3, and that one was already applied).
    let c_align = class_weight_alignment;
    let c_topo = class_weight_topology;
    let c_bl = class_weight_branch_length;
    let c_param = class_weight_param;
    // ★ 2026-10-28 sweep, Pattern 3 — the composition CENSUS now runs BEFORE any model-/alphabet-DERIVED
    // seed or precondition.  It used to run ~130 lines further down, AFTER the `--gtr` exch/freq seed and
    // the codon-alphabet checks, which produced two defects of the SAME ordering mistake:
    //   * `--gtr --sample-cmixture` seeded GTR from the C-mixture loader's PLACEHOLDER ZERO Q and PANICKED
    //     (exit 101, `block_gibbs.rs gtr_params_from_rate_matrix: non-positive exchangeability sum`) where
    //     the correct named refusal — already implemented, and correct for ten other owner pairs — was
    //     waiting below.  (The model-load guard cannot cover it: WITH the owner present the C-mixture model
    //     IS legal, so execution legitimately proceeds past `require_profile_mixture_owner`.)
    //   * `--sample-cmixture --sample-gy-omega` reported "requires a codon model" instead of TS's
    //     "each own the substitution-felsenstein likelihood factor; choose one."
    // The census reads ONLY flags, so hoisting it is behaviour-neutral for every config it already
    // accepted, and turns both of those into the TS-identical refusal.
    // Same flag-presence / effective-value split as `--gamma` (see above): `mss_flag` is "the user passed
    // `--sample-mutsel-sites`" (so the census and the VALUE guard see it even at K=0, matching TS's
    // `if (opts.sampleMutselSites)` on the raw string), `mss_on` is "a MutSel-sites owner is installed".
    // `--sample-mutsel-sites 0` used to exit 0 with the owner silently absent; TS refuses it.
    let mss_flag = sample_mutsel_sites.is_some();
    let sample_mutsel_sites = sample_mutsel_sites.unwrap_or(0);
    let mss_on = sample_mutsel_sites >= 1;
    let branch_omega_on = branch_omega.is_some();
    let bso_on = branch_site_omega.is_some();
    let partition_on = partition.is_some();
    // ★ 2026-10-29 sweep follow-up — THE TWO OWNER-FORCING PREDICATES, HOISTED.  They were defined ~1300
    // lines below, AFTER the `mode2_json` dated-topology weights were written, so the forcing reached the
    // Mode-1 `eff_*` weights but NEVER the Mode-2 dated movers.  TS unions `MODE2_NATIVE_TOPOLOGY_MOVES`
    // into BOTH `FIXED_ALIGNMENT_DISABLED_MOVES` and `FIXED_TOPOLOGY_DISABLED_MOVES`
    // (ts/mcmc-runner.ts:1793/1801), i.e. it ZEROES timeValidSlide/timeValidSlideMtm for these owners and
    // RUNS.  The native instead refused the whole run BY NAME.
    //
    // MEASURED before (`--time-tree --yule --weight-timevalid-slide 1`, 20 iters): `--sample-raser-persite`
    // / `--branch-omega A,B` / `--partition codon` / `--sample-site-omega` all native exit 1 while TS
    // exits 0 printing e.g. "DISABLED alignment/topology move(s) [alignSubtree, alignBranch, alignNode,
    // reattachMtm, timeValidSlide]".  Both `--weight-timevalid-slide` and `-mtm` DEFAULT to 0, so this was
    // unreachable at default move weights — a narrowing, never a wrong answer.
    //
    // Hoisting is behaviour-neutral for the ~1300 lines in between: every input
    // (`branch_omega_on`/`bso_on`/`partition_on`/`mss_on` + the plain owner flags + `electric_monk`) is
    // already bound above, and nothing between the two points writes them.
    let fixed_topology = branch_omega_on || bso_on || partition_on || sample_cat || mixdom || sample_mixdom || sample_raser_persite || sample_site_omega || mss_on || sample_tkfdp || summed_out_msa;
    // ★ 2026-11-01 — `--electric-monk` IS NOT A FIXED-ALIGNMENT OWNER, it is a DELIBERATELY NARROWER set,
    // and conflating the two silently narrowed the dated move surface.  TS has THREE distinct sets
    // (`ts/mcmc-runner.ts`):
    //     FIXED_ALIGNMENT_DISABLED_MOVES  = ALIGNMENT ∪ MODE1_TOPOLOGY ∪ MODE2_NATIVE_TOPOLOGY ∪ {sliceBranch}
    //     FIXED_TOPOLOGY_DISABLED_MOVES   = MODE1_TOPOLOGY ∪ MODE2_NATIVE_TOPOLOGY
    //     ELECTRIC_MONK_DISABLED_MOVES    = ALIGNMENT ∪ REALIGNING_TOPOLOGY ∪ {sliceBranch}
    // and `REALIGNING_TOPOLOGY_MOVES` contains `timeValidSlideMtm` but NOT `timeValidSlide` — its own doc
    // says electric-monk "KEEPS the non-realigning topology moves (pruneGraft/nni/slideNode/timeValidSlide)
    // — a BEAST-style run searches topology".  The native derived BOTH dated weights from one
    // `fixed_topology || fixed_alignment` bool with `electric_monk` folded into `fixed_alignment`, so
    // `--time-tree --electric-monk --weight-timevalid-slide 4` was SILENTLY INERT: byte-identical to the
    // same run without the flag, while TS proposed the move 271-400 times and accepted 9-190 of them
    // (measured at 6/6 configs, seeds 7/11/42 × {--time-tree, --yule, --fbd --dates}, 400-600 iters:
    // `-o` DIFFERENT, 595-600 of 600 trace rows differing).  The `-mtm` sibling was already correct, which
    // is what isolated the defect to the non-MTM mover.
    //
    // So the owner-driven forcing and the electric-monk forcing are now SEPARATE bindings, and each dated
    // mover is derived from the TS set it actually belongs to.  `fixed_alignment` keeps electric-monk (its
    // other ~6 consumers — the Mode-1 align moves, nniAlign/SPRA/slideNodeAlign, sliceBranch — are all in
    // ELECTRIC_MONK_DISABLED_MOVES too, so they are unchanged).
    let fixed_alignment_owner = bso_on || partition_on || sample_raser_persite || sample_site_omega || mss_on || sample_tkfdp;
    let fixed_alignment = fixed_alignment_owner || electric_monk;
    // The EFFECTIVE Mode-2 dated-topology weights.  Identical to the raw flags when no forcing owner and
    // no electric-monk is active, so a plain dated run is byte-unchanged.
    let dated_zeroed_by_owner = fixed_topology || fixed_alignment_owner;
    let eff_tv_slide = if dated_zeroed_by_owner { 0.0 } else { weight_timevalid_slide };
    // timeValidSlideMtm REALIGNS the regrafted subtree ⇒ it IS in ELECTRIC_MONK_DISABLED_MOVES.
    let eff_tv_slide_mtm = if dated_zeroed_by_owner || electric_monk { 0.0 } else { weight_timevalid_slide_mtm };
    // N6 (Ian 2026-10-17): the native mcmc composition reject, descriptor-driven
    // (rust/src/cli/validate_composition.rs), matching the TS mcmc CLI's opts-level checks —
    // selectTreePrior (two-prior) + checkFactorExclusivity (subst/indel single-owner +
    // electric-monk×sample-indel) + findDeclaredOptsConflict (owner × --gamma/--invariable) —
    // with BYTE-IDENTICAL message CONTENT (the Error:/evolmoves: prefix differs by tier).
    // Replaces the earlier ad-hoc per-flag refusals (whose messages diverged from TS).  The
    // full manifest-builder validateComposition (alphabet-mismatch / requiresGroup clock-needs-
    // dated / requiresInput dates) is the launch/import path — DEFERRED-BY-NAME to that port.
    // ★ 2026-10-29 — `active_factor_flags` is hoisted OUT of this block so the `--samples` writer can
    // derive its `#=GF param.unsimulable` payload from the SAME active-plugin census the composition
    // check uses, rather than re-listing the owners a third time.
    let active_factor_flags: Vec<&'static str>;
    {
        use evolmoves::cli::validate_composition::ActiveComposition;
        let mut c = ActiveComposition::default();
        if gtr { c.sub_owners.push("--gtr"); }
        if sample_cmixture { c.sub_owners.push("--sample-cmixture"); }
        // ★ 2026-10-29 — `--sample-tkfdp` MOVED from 3rd to 11th, matching `ts/factor-registry.ts`'s
        // `factorPluginRegistry` order (gtr, c-mixture, goldman-yang, codon-site-omega, raser,
        // raser-persite, branch-omega, branch-site-omega, mutsel, mutsel-sites, **tkfdp**, dynfield,
        // partition-rate, cat, mixdom, mixdom-sampled).  The pairwise exclusivity message names the
        // operands in census order, so with tkfdp 3rd the native printed e.g. "--sample-tkfdp /
        // --sample-raser each own …" where TS prints "--sample-raser / --sample-tkfdp each own …".
        // Decision-identical (both tiers exit 1) but it is exactly the text a message-pinning gate exists
        // to hold, and the shipped exclusivity gate pinned only pairs where gtr precedes tkfdp on both
        // tiers, so the swap was invisible.  Every other entry here was already in registry order.
        if sample_gy_omega { c.sub_owners.push("--sample-gy-omega"); }
        if sample_site_omega { c.sub_owners.push("--sample-site-omega"); }
        if sample_raser { c.sub_owners.push("--sample-raser"); }
        if sample_raser_persite { c.sub_owners.push("--sample-raser-persite"); }
        if branch_omega_on { c.sub_owners.push("--branch-omega"); }
        if bso_on { c.sub_owners.push("--branch-site-omega"); }
        if sample_mutsel { c.sub_owners.push("--sample-mutsel"); }
        if mss_flag { c.sub_owners.push("--sample-mutsel-sites"); } // FLAG, not mss_on — see mss_flag above
        if sample_tkfdp { c.sub_owners.push("--sample-tkfdp"); }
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
        // ★ The CENSUS reads the FLAG, not the effective-mixture bit — see the `gamma_flag` note above.
        // With `has_gamma` here, `--sample-cat --gamma 1` exited 0 and RAN a CAT chain where TS refuses
        // `--sample-cat and --gamma are mutually exclusive`; the same `has_gamma` also gated the
        // `--sample-tkfdp`, `--summed-out-msa` and `--final-target` mixture refusals, so one wrong bit
        // bypassed four independent guards at once.
        c.gamma = gamma_flag;
        c.invariable = invariable;
        c.electric_monk = electric_monk;
        c.sample_indel = sample_indel;
        c.check().unwrap_or_else(|e| die(e));
        // Both factor halves, deduped, preserving each list's registry order (mixdom/sample-mixdom own
        // BOTH and so appear twice).  `unsimulable_factor_flags` re-orders to factorPluginRegistry order.
        let mut flags: Vec<&'static str> = c.sub_owners.clone();
        for f in &c.indel_owners {
            if !flags.contains(f) {
                flags.push(f);
            }
        }
        // `--summed-out-msa` IS a factor plugin (it declares `factorComposition` and installs a
        // `'substitution-felsenstein'` override) but is deliberately absent from the exclusivity census
        // above, because TS leaves its registry `ownsSubstitution` UNSET and the native mirrors that with
        // a bespoke claimant list instead.  It still has to appear in the `param.unsimulable` payload, so
        // it is added HERE rather than to `c.sub_owners` — pushing it there would change which message a
        // doubly-invalid config reports, and those messages are pinned.
        if summed_out_msa && !flags.contains(&"--summed-out-msa") {
            flags.push("--summed-out-msa");
        }
        active_factor_flags = flags;
    }
    // ★ THE PER-FLAG VALUE GUARDS for the two count-valued model flags, placed AFTER the composition
    // census so a doubly-invalid config reports the SAME message TS does (measured: TS answers
    // `--sample-cat --gamma 1` with the exclusivity error, not a +Γ range error).
    //
    // `--gamma 0`: REFUSED with the reference's own message, verbatim (`ts/substmodels/gamma.ts:320`).
    //   TS registers the term (the commander STRING "0" is truthy) and `gammaIidRateMixture` throws on
    //   construction, so the whole run aborts — nothing is sampled on either tier.
    // `--gamma 1`: ACCEPTED and built (see the `has_gamma` note above for why K=1 needs no new mixture
    //   machinery on either tier).  K >= 1 is therefore the native's supported range, same as TS's.
    if gamma_flag && gamma < 1 {
        die(format!("gammaIidRateMixture: K must be an integer ≥ 1, got {gamma}"));
    }
    // ★★ 2026-12-07 — THE FINITE `--max-branch-length` REFUSAL IS **LIFTED**: the reference is FIXED.
    //
    // The refusal that stood here from 2026-11-01 was NOT about the native numerics — the native was
    // the CORRECT tier throughout.  It was about a REFERENCE defect: `ts/mcmc-runner.ts` adopts a
    // `treeScale`/`branchSlide` proposal's recomputed `newLL` INLINE on accept, and the length cap is a
    // POST-acceptance reversion that flipped `accepted` back to false WITHOUT rolling
    // `currentLL`/`currentPrior` back — so after a cap-reverted accept the reference went on scoring
    // every LATER accept against a state it had discarded.  Porting that faithfully would have meant
    // reproducing a reference bug; refusing was the honest third option.
    //
    // ✔ FIXED at the source (owner decision, 2026-12-07 — *"Fix and re-baseline"*): the runner now
    // snapshots `{LL, prior}` before the move and RESTORES them on ANY post-acceptance reversion.  The
    // rollback covers the `isValidHistory` hook too — the same flag flipped for the same reason — so
    // the two share ONE rollback with two triggers and a third reversion cannot reintroduce the defect.
    //
    // ✔ THE DISCRIMINATING EXPERIMENT NOW READS THE OTHER WAY (branchSlide-only, 3 iters, protein-4
    // seed 42, the J2 gate's own argv).  At `--max-branch-length 0.3` every initial branch violates the
    // cap, so all 3 accepts revert.  BEFORE: TS row 1 reported `logL -157.6735765662146`, BIT-IDENTICAL
    // to the cap-999 run where the same move was genuinely ACCEPTED — the signature of keeping a
    // discarded state's score.  AFTER: TS reports `-158.2309320537461` against the free run's
    // `-157.6735765662147`, i.e. the reverted state's own likelihood, and the two tiers agree.
    //
    // ⚠ The SCOPE derivation from the old refusal still holds and is why one predicate was enough:
    // the mis-carry needed a proposal that supplies `newLL` (only `treeScale`/`branchSlide` plus the
    // term-operator arm) AND is then cap-reverted.  Those movers change branch LENGTHS, never
    // `seqLen`, so `--max-internal-seq-len-ratio` and `--max-seq-length` could not newly bind for them.
    // The fix is at the REVERSION, which is shared by every trigger, so it closes the class rather
    // than the instance.
    // `--sample-mutsel-sites 0`: TS's own message, verbatim (`ts/run-analysis.ts:858`).  K >= 1 is
    // supported natively, so only the zero value needs refusing.
    if mss_flag && sample_mutsel_sites < 1 {
        die("--sample-mutsel-sites requires a positive integer number of profiles K, got '0'.".to_string());
    }
    // GTR (--gtr): seed exch/freq (fixed init, NO rng draw) from the -m model Q via
    // gtr_params_from_rate_matrix; the TS-default block-Gibbs config (freq_k=4, freq_s=80, a_pi=1,
    // exch_k=--gtr-block-size, a_rho=b_rho=1).  `--no-gtr-normalize` disables the unit-rate Q normalize.
    let gtr_wire = if gtr {
        let (exch, freq) = gtr_params_from_rate_matrix(&q, &pi);
        Some(GtrModelWire {
            exch, freq, normalize: !no_gtr_normalize,
            w_freq: c_param * weight_gtr_freq, freq_k: 4, freq_s: 80.0, a_pi: 1.0,
            w_exch: c_param * weight_gtr_exch, exch_k: gtr_block_size, a_rho: 1.0, b_rho: 1.0,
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
            w_omega: c_param * weight_gy_omega, w_kappa: c_param * weight_gy_kappa, sample_kappa: sample_gy_kappa, sigma: 0.3,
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
            w_fitness: c_param * weight_mutsel_fitness, w_kappa: c_param * if sample_mutsel_kappa { weight_mutsel_kappa } else { 0.0 },
            fitness_prior_sd: mutsel_fitness_sd, kappa_shape: 2.0, kappa_rate: 1.0,
        })
    } else {
        None
    };
    // T2.2 --final-target: PROPOSE with -m, ACCEPT against a swapped DENSE single-class substitution model
    // (TS makeSubstitutionSwapTarget — only the swap's .sub is used; the indel pair-HMM stays -m's).  The
    // engine sets the TARGET generator q/pi to the swap while the PROPOSAL scorer_q/scorer_pi stay -m (the
    // run_mcmc_native override below, mirroring the GTR-resume q/pi override).  Faithful refusals match TS:
    // validateLikelihoodOverrideOwnership THROWS on a second 'substitution-felsenstein' claim (any sub owner),
    // run-analysis.ts refuses --summed-out-msa, and --gtr/--gamma/--invariable are a v1 by-name defer (the
    // resident q + sub.mix are shared by proposal and target).  --sample-indel composes (indel is orthogonal).
    let final_target_sub: Option<(Vec<f64>, Vec<f64>)> = if let Some(ft) = final_target.as_ref() {
        if summed_out_msa {
            die("--final-target is not supported with --summed-out-msa (TS refuses this combo).".into());
        }
        if sample_gy_omega || sample_raser || sample_raser_persite || sample_mutsel || sample_site_omega || mss_on
            || branch_omega_on || bso_on || partition_on || sample_cat || sample_cmixture || sample_tkfdp
            || mixdom || sample_mixdom {
            // ★ 2026-10-29 MESSAGE CORRECTION (Pattern 8 — a refusal asserting a FALSE fact about the
            // reference tier).  This said, for EVERY owner, "TS validateLikelihoodOverrideOwnership
            // throws".  MEASURED per owner with `--final-target lg.json`: TRUE for --sample-cat /
            // --mixdom / --sample-raser (TS exits 1) and FALSE for exactly --sample-cmixture, which
            // folds into a BLOCKY `params.sub` like GTR rather than installing a factor override, so TS
            // exits 0 and prints "Final target: substitution rescored under 'lg'".
            // The REFUSAL ITSELF IS STILL RIGHT for cmixture, and that was measured too, not assumed:
            // with the guard temporarily lifted and the binary rebuilt, `--sample-cmixture
            // -m lg-c10.json --final-target lg.json` at 40 iterations exits 0 on both tiers and is
            // DIVERGENT on `-o` AND `--trace` — the profile-mixture proposal seam again.  So only the
            // claim about TS is corrected; the composition stays deferred-by-name.
            let ts_throws = !sample_cmixture;
            die(format!(
                "--final-target is not supported with a substitution-owner/sampler plugin (both would claim the substitution factor{}). Drop the plugin.",
                if ts_throws {
                    "; TS validateLikelihoodOverrideOwnership throws"
                } else {
                    "; TS runs this one, but the native composition is a MEASURED native-vs-TS divergence (the profile-mixture proposal seam), so it is deferred-by-name rather than emitting an unreproducible trajectory"
                }
            ));
        }
        // ★★ `--gtr` IS SUPPORTED (2026-12-25).  ✔ MEASURED on the reference, on a FIXED history with every
        //    structural move zeroed: `-m lg --final-target alt` reports EXACTLY `-m alt`'s logL and differs
        //    from `-m lg`'s ⇒ the swap target is BLIND to every sampled substitution parameter
        //    (`makeSubstitutionSwapTarget`'s override takes `_params`).  So the sampled exchangeabilities /
        //    frequencies reach only the PROPOSAL, and the two block-Gibbs moves accept on prior × Hastings
        //    alone.  The engine now routes their E-step, their rebuilt generator and their current-frequency
        //    prior to `scorer_q`/`scorer_pi`, leaving `q`/`pi` as the target.
        //
        // \u{2605}\u{2605} THE RATE MIXTURE IS NOW SUPPORTED (2026-12-27), and the retired blocker above was wrong
        //    about its own unblocker.  It said the two roles "share one observation table" \u{2014} \u{2714} MEASURED
        //    FALSE: `obs_table` and `scorer_table` have been SEPARATE FIELDS since B3, merely holding equal
        //    values, and `resync_obs_tables` can therefore derive the TARGET's at C=1 and the PROPOSAL's at
        //    C=K.  (On a canonical-residue fixture neither is even rebuilt: `rederive_blocks` returns `None`
        //    for the legacy family, whose replication branch serves any C.)
        //
        // \u{26d4} WHAT THE LIFT ACTUALLY NEEDED was the opposite of a table split: TWO HAND-SPELLINGS of the
        //    TARGET's substitution identity, both reading the CHAIN's mixture while their own sibling read
        //    the target space \u{2014} `MoveCtx::sub_factor()` and `apply_score_accept`.  Inert for every shipped
        //    config (the two agreed), a SILENT WRONG ANSWER the moment `--final-target` made them differ:
        //    \u{2714} MEASURED 2.58 nat off the reference after one realign accept with `-o` BYTE-IDENTICAL.
        //    Both now take the space, so the hand-spelling is unrepresentable rather than merely fixed.
        //
        // \u{26d4}\u{26d4} ONE CELL THE LIFT MAKES REACHABLE IS REFUSED, because the REFERENCE is the wrong tier
        //    there.  `sliceBranch` is BLIND to likelihood-factor overrides \u{2014} `sliceBranchMoveProposal` takes
        //    no `TargetConfig` and scores `makePeeledLogSub(history, params.sub, ..)` on the BASE model \u{2014} and
        //    `ts/factor-registry.ts:32-35` states the consequence in its own words: *"a WRONG STATIONARY
        //    LAW, not a rejected proposal"*, which is why `:74` adds `disablesMoves: ['sliceBranch']` to
        //    every `override-single-class` FACTOR PLUGIN.  A `PluggableFinalTarget` is not a plugin, so it
        //    is the one override that rule does not reach.  Under a rate mixture `params.sub` is the
        //    mixture-FOLDED base while the swap target is single-class, so the reference's slice density
        //    and its own target are different laws.
        // \u{2714} MEASURED, with the attribution clean: `--final-target --weight-slice-branch 1` is
        //    BYTE-IDENTICAL cross-tier with NO mixture (35 distinct logL), while BOTH mixture members diverge
        //    once the move FIRES \u{2014} `--invariable` at `--weight-slice-branch` 1 and 8 (30 SliceBranch
        //    proposals on the reference's own table), and `--gamma 4`
        //    DIFFERS BY 40.6 NAT AT ITERATION 1 with `--gamma 4`, freezing the native chain to 2 distinct
        //    values over 120 iterations.  So this is not a pre-existing divergence being inherited \u{2014} it is
        //    a cell that only became reachable when the mixture refusal was lifted.
        // \u{2605} The NATIVE is the correct tier (`slice_branch_move` peels `spaces.target()`, so its slice
        //    density IS its target), which is exactly why it cannot match: reproducing the reference here
        //    would mean sampling a law the reference's own registry documents as wrong.  Refused by name,
        //    like `--beta-power \u{d7} --summed-out-msa`.  \u{26a0} `--weight-slice-branch` DEFAULTS TO 0, so this
        //    narrows an explicit opt-in only, and the shipped `--final-target` surface is untouched.
        if (has_gamma || invariable) && weight_slice_branch > 0.0 {
            die("--final-target with a rate mixture (--gamma / --invariable) is refused when --weight-slice-branch > 0: the reference's sliceBranch is blind to likelihood-factor overrides (sliceBranchMoveProposal scores makePeeledLogSub on the BASE params.sub), so under a mixture its slice density is the mixture-folded base while its own target is the single-class swap model - a wrong stationary law by ts/factor-registry.ts's own reasoning, which disables sliceBranch for every override FACTOR PLUGIN but does not reach a PluggableFinalTarget. MEASURED: byte-identical cross-tier with no mixture and with --invariable, 40.6 nat apart at iteration 1 with --gamma 4. Drop --weight-slice-branch (its default is 0), or drop the rate mixture. Filed as GitHub issue #77.".into());
        }

        // Same placeholder-generator hazard as `-m`: the swap target would be the zero matrix.  (The
        // owner-plugin refusal above already excludes --sample-cmixture/--sample-tkfdp here, so there is no
        // mixture owner that could make it inert ⇒ `false`.)
        require_profile_mixture_owner(ft, "--final-target");
        let (swap_alph, swap_q, swap_pi, _swap_indel) = resolve_model_with_rates(ft).unwrap_or_else(|e| die(e));
        if swap_alph != alphabet {
            die(format!("--final-target alphabet '{}' must match -m alphabet '{}'.", swap_alph.join(""), alphabet.join("")));
        }
        Some((swap_q, swap_pi))
    } else {
        None
    };
    // CO-5c --rate4site: a per-site evolutionary-rate readout (trace-averaged, DB-neutral) over the
    // thinned sampled-History trace.  Native scope = a PLAIN single-class dense Q (base model, incl.
    // --gtr / --sample-gy-omega / --sample-mutsel — all single dense): the engine's base q_row_major
    // IS the Q TS `rate4SitePosterior` reads via `base.sub.getRepresentativeDense()` (`params` is the
    // BASE model; the +Γ/+I fold happens per-sample in `tkf92ParamsFromState`, so `params.sub` stays
    // single-class).  T2.8: the RATE-MIXTURE combos (+Γ / +I / +I+Γ) are now SUPPORTED — the report
    // reads each draw's SAMPLED α off `out.sampled_sub_mix` (TS `resolveGrid` reads `rates.gammaAlpha`
    // off each sample's extra; the engine's resident α is bit-identical).  Under `--gamma` K = the
    // MODEL K and `--rate4site-*` is ignored (TS reads `rates.gammaK`); +I-only uses the fixed
    // `--rate4site-*` grid on base Q, IGNORING p_inv (TS never reads `rates.invariantFraction`), so no
    // per-sample α record is needed there.  A per-COLUMN / compound / domain mixture substitution owner
    // (site-ω / RASER-ν / CAT / C-mixture / TKF-DP / MixDom / partition) makes TS read a blocky-params
    // representative Q + a column-keyed latent the native trace does not carry ⇒ those stay REFUSED
    // (deferred-by-name).
    // ★★ 2026-12-23 — THE REFUSAL IS NARROWED FROM TWELVE OWNERS TO SIX, ON A MEASUREMENT.
    //    ⛔ Its stated reason was HALF WRONG: it said the reference "reads a blocky-params
    //    representative Q + a COLUMN-KEYED LATENT off the sampled extra".  ✔ The representative-Q half
    //    is right (`buildRate4SiteConfig` calls `base.sub.getRepresentativeDense()`), but there is NO
    //    column-keyed latent — `rate4site.ts resolveGrid` reads ONLY `rates.gammaAlpha` /
    //    `rates.gammaK`.  So for an owner that installs a factor OVERRIDE (leaving `params.sub` the base
    //    model) the readout is simply the base-Q computation the native already performs, and refusing
    //    the whole RUN was broader than the register itself said it should be.
    //    ✔ MEASURED cross-tier, all three sidecars, protein-clean4 x seeds 7/42 — these SIX AGREE and
    //    are LIFTED: --sample-cat, --sample-raser, --sample-raser-persite, --partition, --mixdom,
    //    --sample-mixdom (12 of 12 cuts, 3/3 sidecars, zero NaN).
    //    ⚠ These SIX still diverge and stay refused, each for a reason now NAMED rather than guessed:
    //      * --sample-cmixture — `model_spec`'s C-mixture branch can only return a PLACEHOLDER ZERO q
    //        (see its own comment), so `exp(0·t) = I`, every Γ class scores a column alike, and the
    //        per-site posterior is FLAT: the native reports EXACTLY 1.000000 where the reference gives
    //        ~0.9867 (|Δ| up to 0.0133).  A plausible-looking report that carries no information.
    //      * --sample-mutsel-sites — WORSE than a mismatch: the native emits **NaN** at a site where
    //        the reference gives 1.000000.
    //      * --branch-omega / --branch-site-omega — all three sidecars differ on a codon model.
    //      * --sample-site-omega — NOT probed cleanly (every probe hit an unrelated precondition
    //        first), so it is kept refused rather than lifted on an untested assumption.
    //      * --sample-tkfdp — kept, and it is MIRRORED anyway: both tiers refuse it without a
    //        profile-mixture model.
    // ★★★ `--sample-tkfdp` IS SPLIT OUT, because it is no longer UNMEASURED and the measurement INVERTED
    //    the row's expectation.  The shared refusal below says the four per-column owners report a FLAT 1.0
    //    on BOTH tiers — a shared property of the reference design, not a port gap — and recorded
    //    `--sample-tkfdp` as kept only because no fixture let both tiers finish.
    // ✔ MEASURED 2026-12-29 on `dna-c2.json` (the 2-class DNA mixture built for the `--tkfdp-realign` gate,
    //    8-state blocky), 40 iterations, both tiers under 2.1 s:
    //        reference  rate_mean = 0.521141 / 0.525113 / 0.543059 / 0.548597  (INFORMATIVE, 4 distinct)
    //        native     rate_mean = 1.000000 at EVERY site                     (the Γ-grid mean = the PRIOR)
    //    ⚠ And 2 of the 3 sidecars (`-lo`, `-hi`) are BYTE-IDENTICAL, so only the mean is wrong — which is
    //    why an exit-code or file-existence check would have called this composition fine.
    // ⇒ the REFERENCE is informative here and the native is not: a real native gap, counted as a `Port`
    //    row rather than hidden inside a `ReferenceDefect` template.
    if rate4site && sample_tkfdp {
        die("--rate4site with --sample-tkfdp is refused by name: ✔ MEASURED 2026-12-29 on a fixture where BOTH tiers complete in ~2 s (a 2-class DNA mixture, 40 iterations — the budget problem that kept this UNMEASURED is solved, not the gap). The REFERENCE reports INFORMATIVE per-site rates (4 distinct values, 0.521..0.549) while this binary reports the Γ-grid mean 1.000000 at EVERY site, i.e. the PRIOR. ⚠ Two of the three sidecars (-lo/-hi) are BYTE-IDENTICAL, so only the MEAN is wrong and an exit-code check would pass. Deferred-by-name. ⛔ Unlike its four siblings in the shared refusal below, this one is NOT a shared reference property: the reference is the informative tier, so this IS funded work under D-C. Use --rate4site without --sample-tkfdp.".into());
    }
    if rate4site && (sample_site_omega || mss_on || bso_on
        || sample_cmixture) {
        die("--rate4site with --sample-site-omega / --sample-mutsel-sites / --branch-site-omega / \
                     --sample-cmixture is deferred-by-name, and the reason is NOT a cross-tier \
                     divergence: ✔ RE-MEASURED 2026-12-24 on a DISCRIMINATING codon fixture (50 sites, \
                     17 distinct rates under --sample-gy-omega), all three sidecars are BYTE-IDENTICAL \
                     to the reference under every one of these owners — and under all four the readout \
                     is FLAT at EXACTLY 1.0, the Γ-grid mean, i.e. the PRIOR. Both tiers report the same \
                     uninformative number, so this is a SHARED property of the reference design, not a \
                     port gap; a plausible-looking per-site report carrying NO information is strictly \
                     worse than a refusal, which is why it stays one. ⚠ --sample-tkfdp is kept for a \
                     DIFFERENT and weaker reason: it is UNMEASURED — given a profile-mixture model BOTH \
                     tiers exceed a 900 s budget on every fixture tried, so no comparison exists. \
                     ★ --branch-omega was LIFTED in the same pass: it is the one owner here that stays \
                     INFORMATIVE (9 distinct rates, 0.377..2.183) and is byte-identical on all three \
                     sidecars. ★ It IS supported with --sample-cat / --sample-raser[-persite] / --partition / \
                     --mixdom / --sample-mixdom, and a plain or rate-mixture model (--gamma / \
                     --invariable / --gtr / --sample-gy-omega / --sample-mutsel).".into());
    }
    // ★★★ `--samples` v2 SHIPPED 2026-12-25 — the per-draw `#=GF param.<slot>` block, and with it
    //    the LAST of this flag's refusal.  Its history is worth the three lines because the shape
    //    recurs: the guard once named TWENTY-ONE flags on the stated ground that a conservative
    //    over-refuse *"is safe — an explicit refusal, never a wrong file"*.  ✔ MEASURED with it
    //    lifted, SIXTEEN of the 21 were ALREADY byte-identical — an owner whose latent is not in the
    //    reference's CLOSED twelve-slot `SAMPLED_PARAM_SLOTS` writes no param line at all — so for
    //    three quarters of its membership the guard rejected command lines the native served
    //    correctly.  It narrowed to five, and now those five are implemented too.
    //
    //    ⛔ THE CHANNEL IS `capture_sampled_slots()` PER THINNED DRAW, not the `sampled_scalar_params`
    //    row, and that choice is the whole of the port: the scalar row speaks the TRACE COLUMN
    //    vocabulary (`indel.lambda`, `gtr.exch0`, …) while the reference's file speaks SLOT names, so
    //    reusing it would have meant a second hand-maintained mapping between two vocabularies — the
    //    drift class this estate keeps paying for.  The capture walk is the SAME one the checkpoint
    //    uses, so the two cannot disagree about what a slot is called.
    //
    //    ⚠ THE VALUE RENDERING IS `js_number_to_string`, NOT `{}` — the reference writes
    //    `v.toString()`, and a `gtr.frequencies` entry can legitimately fall below 1e-6, which is
    //    exactly the regime where Rust's `Display` and JS's `toString` disagree.  Scoping THIS
    //    increment is what exposed that function being bare `Display`; see its own doc.
    // CO-9 faithfulness: --bmtr-defer-pendant (the Rao-Blackwellised deferred-pendant BMTR variant)
    // and --weight-cat-topology (the CAT tkfdpTopology co-sampling move) are DEFERRED-BY-NAME in the
    // native engine (neither numeric is ported yet).  Refuse with a clear message rather than let a
    // user pass them silently (the flags are now DEFINED so a graceful die() fires, not a clap error).
    // M3b `--bmtr-defer-pendant` is PORTED.  ⛔ Two preconditions the reference enforces and the native
    // must mirror, or the flag is silently inert: the move must be LIVE, and the variant REQUIRES the
    // realigning forward (TS: "batch.deferPendant requires realign:true") — the pendant marginal is a
    // marginal over the pendant ALIGNMENT, so there is nothing to marginalise on the carry-through path.
    if bmtr_defer_pendant && weight_batch_reattach <= 0.0 {
        die("--bmtr-defer-pendant has no effect without --weight-batch-reattach > 0: it is a variant of \
             the batched multiple-try reattachment move, not a move of its own.".into());
    }
    if bmtr_defer_pendant && bmtr_no_realign {
        die("--bmtr-defer-pendant requires the REALIGNING forward and so cannot be combined with \
             --bmtr-no-realign (the reference refuses the same pair: \"batch.deferPendant requires \
             realign:true\"). The deferred weight is the marginal over the pendant ALIGNMENT; with the \
             alignment carried through there is nothing to marginalise.".into());
    }
    // `\secref{cat-topology}` tkfdpTopology is PORTED for the CAT owner.  It is the ONLY topology move
    // compatible with the born-only column-changing repair — the reattachMTM-routed nni/pruneGraft fold
    // the prior into `w_z` and TS THROWS on a repair term there — so it is CAT-gated on both tiers, and
    // without the owner there is no repair to fire and the move would silently degenerate into a plain
    // symmetric nniAlign.  ⛔ Refuse rather than degenerate: a run whose acceptance table reports
    // `tkfdpTopology` while a different move produced the trajectory is the worse failure.
    if weight_cat_topology > 0.0 && !sample_cat {
        die("--weight-cat-topology needs --sample-cat: tkfdpTopology is the DP site-class topology \
             co-sampler, and its forward is scored DECOUPLED so the owner's born-only column repair can \
             re-add the owner's factor. With no CAT owner there is nothing to repair and the move would \
             degenerate into a symmetric nniAlign under another move's name. (The TKF-DP variant of the \
             SAME move is a separate deferral — see --weight-tkfdp-topology.)".into());
    }
    // ★★★ **`-m <codon.json>` WITH NO CODON OWNER IS PORTED (2026-12-28) — the refusal that stood here
    //   claimed *"the standalone fixed-codon-Q native path is not yet ported"*, which was MEASURABLY FALSE.**
    //   ✔ With the guard lifted the chain is BYTE-IDENTICAL to the reference on the per-iteration TRACE
    //   *and* `-o` across 13 of 13 cuts — 4 seeds, 200 iterations, × `--gamma 4` / `--invariable` /
    //   `--sample-indel` / `--time-tree` / two realign-heavy cuts (`--weight-align` 4 and 8, where the
    //   alignment genuinely moves: 4-5 distinct alignment lengths) / `--sample-gy-omega` / the modelless
    //   control.
    //   ★ WHY THERE WAS NOTHING TO PORT: the A3 exemption below already ran a fixed-codon-Q chain for the
    //   MODELLESS path (`build_modelless_params` synthesizes a real GY94 M0 Q), and the codon model loader
    //   already resolves a file to the same `(alphabet, q_row_major, pi)` triple the chain consumes.  The
    //   "standalone fixed-codon-Q path" was not missing — only this guard stood in front of it.
    //   ⚠ `--partition` / `--sample-cat` / `--sample-cmixture` are ANY-alphabet owners, so they satisfied
    //   the old predicate too; nothing about those arms changes.
    //   ⛔ THE `calibrate-weights` SIBLING IS **NOT** LIFTED WITH IT, and that is the measured part: its own
    //   guard cited THIS refusal as the root cause (*"`mcmc -m <codon.json>` refuses it by name too … the
    //   standalone fixed-codon-Q chain is a separate, pre-existing gap"*).  ✔ With BOTH guards lifted the
    //   mcmc chain is byte-identical while `calibrate-weights` still diverges, so the root-causing was
    //   wrong and the two are different blockers — see port-debt I-33.
    // §A2 Electric-Monk gaps-as-missing: the folded rate MIXTURE (+Γ/+I/+I+Γ, incl. on --gtr) is
    // SUPPORTED — the gaps-as-missing obs-table is C·A-expanded (run.rs `obs_expansion_table_csr_mixture`),
    // so the wildcard lights every base state in every rate class (T2.7).  Whether a substitution OWNER
    // also composes is now answered on its `OwnerCaps::composes_with_extended_obs` row and refused
    // below, next to the other capability mirrors — see `gaps_as_missing_uncomposed_owner` / `extended_leaf_obs_uncomposed_owner`.
    // ★ 2026-10-28 sweep — `--electric-monk` + BOTH `--gamma` and `--invariable` (+I+Γ) was REFUSED here
    // with a message asserting "+Γ and +I each compose byte-identically with electric-monk, but the
    // combined +I+Γ C·A missing-leaf peel has a residual native-vs-TS divergence — a knife-edge
    // accept-flip at ~iter 4".  The sweep showed BOTH halves of that claim were wrong, in the SAME
    // direction: the single-axis neighbours were NOT byte-identical either (they diverged from TRACE
    // iteration 5), and the cause was not the C·A peel at all — it was the hardcoded
    // `IndelFactor::Rates` literal in the pInvSlide/alphaSlide term-op arms, which ignored electric
    // monk's resident `ConstantZero` indel factor (see `EngineState::indel_factor`).  With that fixed,
    // +I+Γ is MEASURED byte-identical to the TS CLI: `-o` equal over 150 iterations at seeds 42/7/99,
    // with only the PRE-EXISTING, owner-INDEPENDENT 1-ULP `--invariable` trace-logL canary remaining
    // (it reproduces on a plain `--invariable` chain with no owner, flips no accept, and leaves every
    // state column identical).  So the refusal is LIFTED.  Lesson encoded by the gate that replaces it
    // (`native-cli-combination-matrix.test.ts`): a deferral message that ASSERTS a measured parity fact
    // must be gated by a test that fails when the fact stops holding.
    // RASER (--sample-raser): compound m·A covarion.  base_q/base_pi = the -m model Q/π; ν=1,
    // α=--raser-alpha (fixed init, no rng draw), σ 0.3, Gamma(1,1)/Gamma(2,1) priors (raser.ts defaults).
    // ⛔ REFUSE a degenerate class count before it reaches the eigensolver.
    //
    // ✔ MEASURED: `--raser-classes 0` PANICKED at exit 101 for BOTH owners, from inside nalgebra —
    // "Unable to compute the symmetric tridiagonal decomposition of an empty matrix" — a message
    // naming a linear-algebra routine, four steps from the flag that caused it.  The reference
    // refuses at exit 1 naming the parameter, and unlike `--rate4site-classes` its guard IS
    // reachable from its CLI, so this is simply a missing check rather than a reference defect.
    //
    // ⚠ TWO messages, not one.  The reference guards each owner separately and words them
    // differently (`ts/substmodels/raser.ts:159` vs `raser-persite.ts:186`); a single shared guard
    // would put the wrong function name in front of one of them, and a cross-tier gate pinning the
    // message would then have to be weakened to accommodate it.
    // ⛔ DIRICHLET CONCENTRATIONS: a zero concentration is DEGENERATE, not "off".
    //
    // ✔ MEASURED, both at exit 0 with the frozen-chain signature — ONE distinct logL over 20
    // iterations, a plausible output file, EMPTY stderr — against 15 distinct at the default:
    //   `--sample-raser-persite --raser-persite-conc 0`
    //   `--sample-mutsel-sites 2 --mutsel-sites-conc 0`
    // The reference refuses BOTH at exit 1, and ✔ its guards are REACHABLE (it was RUN, not read:
    // `raser-persite.ts:188` and `mutsel-sites.ts:178`), so this is a missing check rather than a
    // reference defect — the distinction that decided the `--rate4site-classes` fix the other way.
    //
    // ⚠ Their SIBLINGS were already guarded — `--cat-alpha`, `--raser-alpha`, `--partition-conc`,
    // `--site-omega-conc` and the empty ν-grid all refuse — which is exactly why these two survived:
    // a defect surrounded by working guards reads as covered.
    //
    // ⚠ NOT a general rule, and the counterexamples are measured: `--pendant-sigma 0` runs
    // IDENTICALLY on both tiers (4 distinct logL each) and `--bl-prior-rate 0` is the documented OFF
    // sentinel.  A blanket "every scale must be positive" would delete both.
    // ⛔ THE RUN-CONTROL PAIR — not owner-gated, and both were SILENT.  ✔ MEASURED 2026-12-16:
    //     -n 0           native exit 0 (writes an output file from a chain that never ran)
    //                    reference exit 1  `--iterations must be a positive finite integer.`
    //     --thinning 0   native exit 0      reference exit 1  `--thinning must be positive`
    // Their messages are the reference's own, bare and with no `term:` prefix, so they keep their
    // own `if`s rather than being bent into either table's format string.
    //
    // ⚠ BOTH were first probed WRONG and read as already-refused: the probe harness appended the
    // flag to an argv that ALREADY set it, and clap's duplicate-argument error is exit 2 — which
    // looks exactly like a refusal until you read the message.  Same shape as the `-o /dev/null`
    // sidecar trap: an invalid probe does not announce itself.
    if iterations < 1 {
        die("--iterations must be a positive finite integer.".into());
    }
    if thinning < 1 {
        die("--thinning must be positive".into());
    }
    //
    // ⛔ THE COUNT GUARDS ARE A TABLE, for the reason the f64 one is: the census reads THIS TABLE, so
    // a guard written beside it is invisible to the check that would have found the next gap.  The
    // two raser rows below were standalone `if`s and are folded in UNCHANGED (same wording, same
    // order) — byte-neutral for them, and the four INTERVAL rows are the gaps that folding exposed.
    //
    // ✔ MEASURED 2026-12-16, every row, native vs the reference on `protein-clean4.stk` at n=20:
    //     --bdsky-intervals 0      native exit 0 ( 3 distinct logL)  reference exit 1
    //     --bdsir-intervals 0      native exit 0 ( 3)                reference exit 1
    //     --bdmm-intervals 0       native exit 0 ( 4)                reference exit 1
    //     --masco-ne-intervals 0   native exit 0 ( 4)                reference exit 1
    // Each reference refusal names its TERM (`bdskyTerm: intervals must be >= 1, got 0`), so the
    // wording is mirrored and only the `(set via …)` suffix is native — the same shape the f64
    // table already ships.  A zero interval count is not a coarse skyline, it is NO skyline: the
    // per-interval rate vectors are empty and the chain scores a density with no pieces.
    //
    // ⚠ NOT a blanket "every count must be >= 1" rule, and the counterexamples are MEASURED:
    // `--site-omega-classes 0` and `--raser-persite-grid 0` and `--cat-aux-classes 0` all run on
    // BOTH tiers at exit 0 (13 / 14 / 5 distinct logL), and `--pendant-tries 0`,
    // `--slice-steps 0`, `--bmtr-candidates 0`, `--gtr-block-size 0` likewise.  The census below
    // carries those as DECLARED exemptions with their measurements rather than leaving them to a
    // rule that would delete them.
    for (term, param, flag, v, owner_on) in [
        ("raserPrior", "gammaK", "--raser-classes", raser_classes, sample_raser),
        ("buildRaserPerSiteConfig", "gammaK", "--raser-classes", raser_classes, sample_raser_persite),
        ("bdskyTerm", "intervals", "--bdsky-intervals", bdsky_intervals, time_tree && bdsky),
        ("bdsirTerm", "intervals", "--bdsir-intervals", bdsir_intervals, time_tree && bdsir),
        ("bdmmTerm", "intervals", "--bdmm-intervals", bdmm_intervals, time_tree && bdmm),
        ("mascotTerm", "neIntervals", "--masco-ne-intervals", masco_ne_intervals, time_tree && masco),
    ] {
        if owner_on && v < 1 {
            die(format!("{term}: {param} must be >= 1, got {v} (set via {flag})"));
        }
    }
    // ⛔ A PANIC on ordinary input, not a silent wrong answer: ✔ MEASURED, `--adapt-weights
    // --adapt-weights-interval 0` exits **101** natively (the engine divides by the interval) where
    // the reference refuses by name.  Its message is the reference's own, which is NOT the
    // `{term}: {param}` shape the tables use (`moveWeightAdaptInterval must be >= 1; got 0`, with a
    // SEMICOLON), so it keeps its own `if` rather than being bent into a table row whose format
    // string would have to lie about it.
    if adapt_weights && adapt_weights_interval < 1 {
        die(format!("moveWeightAdaptInterval must be >= 1; got {adapt_weights_interval} (set via --adapt-weights-interval)"));
    }
    let raser_wire = if sample_raser {
        Some(RaserModelWire {
            base_q: q.clone(), base_pi: pi.clone(), m: raser_classes,
            nu: 1.0, alpha: raser_alpha, sample_alpha: sample_raser_alpha, sigma: 0.3,
            w_nu: c_param * weight_raser_nu, w_alpha: c_param * if sample_raser_alpha { weight_raser_alpha } else { 0.0 },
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
                    // ⚠ Built by REPEATED DOUBLING, not `powi`: doubling is exact in IEEE-754 (the
                    // exponent increments, the mantissa is untouched), whereas `powi` lowers to
                    // `llvm.powi`, whose expansion into a multiplication chain is an OPTIMISATION
                    // decision and so is neither correctly-rounded nor target-stable.  It happens to
                    // be exact for powers of two, but the seam-guard now bans it (see
                    // `rust/clippy.toml`) rather than leaving a target-dependent primitive reachable
                    // on the strength of one call site's arguments being benign.
                    let mut grid = vec![0.0];
                    let mut v = 0.5;
                    for _ in 0..(g - 1) {
                        grid.push(v);
                        v *= 2.0;
                    }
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
            leaf_names, w_reassign: weight_raser_persite_reassign /* siteNu.reassignGibbs: effectClass 'partition' -> no CLI lever */, w_weight: c_param * weight_raser_persite_weights,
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
            leaf_names, w_reassign: weight_site_omega_reassign /* 'partition' */, w_weight: c_param * weight_site_omega_weights,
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
            sigma_fitness: 0.5, w_reassign: weight_mutsel_sites_reassign /* 'partition' */, w_weight: c_param * weight_mutsel_sites_weights,
            w_fitness: c_param * weight_mutsel_sites_fitness,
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
            fg_set, omega_shape: 1.0, omega_rate: 1.0, sigma: vec![0.3, 0.3], w_omega: c_param * weight_branch_omega,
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
            w_omega0: c_param * weight_branch_site_omega, w_omega2: c_param * weight_branch_site_omega, subsample: 1.0, moving: branch_site_omega_moving,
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
            // ★ 2026-10-29 — A SPARSE base Q makes this an INERT CHAIN, not a model.  `--partition-model
            // unlinked-gtr` seeds every category's exchangeability simplex ρ_k at the base Q's decomposition
            // and then scores it with a Dirichlet(α) density.  For a SPARSE Q that decomposition is a
            // BOUNDARY point — ECM-rest connects only single-nucleotide-change codon pairs, so 1567 of its
            // 1830 exchangeabilities are EXACTLY 0 — and a Dirichlet at the boundary is degenerate.
            //
            // MEASURED: `-m ecm-rest.json --partition codon --partition-model unlinked-gtr` (NO second
            // owner) gave native exit 0, a plausible 448-byte Stockholm, and a trace with exactly ONE
            // distinct (logL, tree_height, total_tree_length) triple across all 20 iterations — the chain
            // sampled NOTHING and rejected everything forever.  TS dies loudly instead: exit 1,
            // "BranchSliding returned NaN logAccept".  A plausible-looking file from a run that sampled
            // nothing is the SAME shape as the non-conforming-`--constraint` defect, which is why it is
            // refused here rather than left to produce output.
            // CONTROL that isolates the premise to SPARSITY, not to partitions or to codons: the same flags
            // on a DENSE Q (`-m lg.json --partition 1-6:A,7-12:B --partition-model unlinked-gtr`) give 13
            // distinct trace triples in 20 iterations and are native == TS byte-identical.
            if let Some(i) = e.iter().position(|&x| x <= 0.0) {
                die(format!(
                    "--partition-model unlinked-gtr needs a base model whose exchangeabilities are all POSITIVE: the -m model's derived exchangeability {i} of {} is {} (a SPARSE rate matrix — e.g. a codon ECM, which connects only single-nucleotide-change codon pairs). Every category's ρ_k would be seeded at the boundary of its Dirichlet prior, so the chain rejects every proposal and samples nothing while still writing a plausible-looking output (TS dies with \"BranchSliding returned NaN logAccept\" instead). Use --partition-model linked-rate, or a dense base model.",
                    e.len(),
                    e[i]
                ));
            }
            (vec![f.clone(); k], vec![e.clone(); k])
        } else {
            (Vec::new(), Vec::new())
        };
        Some(PartitionWire {
            labels, p: p.clone(), q: p, unlinked, base_q: q.clone(), base_pi: pi.clone(),
            freqs, exch, delta: partition_conc, a_freq: partition_freq_conc, a_exch: partition_exch_conc,
            normalize: true, rate_kappa: 500.0, freq_kappa: 300.0, exch_kappa: 300.0,
            w_rate: c_param * weight_partition_rate,
            w_freq: c_param * if unlinked { weight_partition_freq } else { 0.0 },
            w_exch: c_param * if unlinked { weight_partition_exch } else { 0.0 },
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
            w_reassign: weight_cat_reassign /* cat.reassignGibbs: 'partition' */, w_alpha: c_param * weight_cat_alpha, w_profile: c_param * weight_cat_profile,
            w_profile_informed: c_param * weight_cat_profile_informed, profile_informed_conc: None, // None ⇒ a_pi (TS `?? aPi`)
            w_rho: c_param * if cat_gtr { weight_cat_rho } else { 0.0 },
        })
    } else {
        None
    };
    // C-mixture (--sample-cmixture): seed weights/per-class π^(c)/shared ρ from the `-m <lg-cN.json>`
    // profile-mixture model.  ⛔ The `mix.weights` seed is `m.seed_weights()`, NOT `m.weights` — TS
    // `mixtureParamsFromRateMatrix` pushes `blocky.getClassWeight(c)` (the block's recomputed equilibrium
    // mass), which differs from the file's declared weight by 1–3 ULP on 8 of lg-c10's 10 classes and
    // propagated to a trace divergence at iteration 12 (the 2026-10-30 canary).  TKF-DP below deliberately
    // keeps `m.weights` RAW — see `CMixtureLoaded`.  κ's
    // profile_k 4 / profile_s 80 / exch_k 8, Dirichlet/Gamma hyperpriors 1 (cMixtureBlockGibbsPrior
    // defaults).  w_exch default 0 (exch fixed).  normalize on unless --no-cmixture-normalize.
    let cmixture_wire = if sample_cmixture {
        let m = load_cmixture_model_file(&model).unwrap_or_else(|e| {
            die(format!("--sample-cmixture requires a profile-mixture model (-m lg-c10.json etc.): {e}"))
        });
        let seed_w = m.seed_weights();
        Some(CMixtureWire {
            weights: seed_w, frequencies: m.frequencies, exchangeabilities: m.exchangeabilities,
            normalize: !no_cmixture_normalize, a: m.a, alpha_w: 1.0, a_pi: 1.0, a_rho: 1.0, b_rho: 1.0,
            w_weight: c_param * weight_cmixture_weights, w_profile: c_param * weight_cmixture_profiles, w_exch: c_param * weight_cmixture_exch,
            profile_k: 4, profile_s: 80.0, exch_k: 8,
            class_q: Vec::new(), // --sample-cmixture RESAMPLES freq/exch ⇒ rebuild each Q (both tiers round-trip)
        })
    } else if fixed_profile_mixture {
        // ★★ THE PLAIN FIXED PROFILE-MIXTURE CHAIN — `mcmc -m <lg-cN.json>` with NO mixture-owner flag.
        // TS's `loadModel` branches a `mixture` file to `blockyRateMatrixFromJSON`, so the reference runs
        // this configuration as an ORDINARY chain whose `params.sub` is a C·A-state blocky generator and
        // whose mixture parameters never move.  The native reaches the same law by installing the SAME
        // `CMixtureResident` the `--sample-cmixture` owner installs, with every mixture MOVE WEIGHT ZEROED
        // — a fixed resident, not a sampler.
        //
        // ⛔ `weights` is the file's RAW `m.weights`, NOT `m.seed_weights()`, and that was settled by
        // MEASUREMENT rather than by reading: `seed_weights()` renormalises to the Σπ mass and differs
        // from the declared weight by 1–3 ULP on 8 of lg-c10's 10 classes, which surfaces as a trace
        // divergence at iteration 12 (the 2026-10-30 canary).  The `--sample-cmixture` arm above needs the
        // re-derived seed because TS's `mixtureParamsFromRateMatrix` pushes `getClassWeight(c)` into the
        // `mix.weights` SLOT it then samples; a fixed chain seeds no such slot, so the file's own weights
        // are what TS's blocky carries — the same reason the TKF-DP arm below keeps them raw.
        //
        // ⛔ `class_q` is the LOADED raw per-class Q for the same reason TKF-DP needs it: the
        // `extract → build_gtr_q` round-trip is ~1e-15 off for an empirical mixture and that accumulates
        // to a branch-length accept flip.
        //
        // ★ WHY THE REFUSAL THIS REPLACES WAS WRONG, measured not argued.  It said a fixed resident would
        // “fix the TARGET and leave `alignNode` / `alignSubtree` / `reattachMtm` wrong”, because the
        // proposal emission cannot carry per-class (Q_c, π_c).  ✔ All three fire and ACCEPT with counts
        // matching the reference exactly (6/6, 7/11, 7/22 with 7 topology changes): the per-class proposal
        // seam is still inexpressible through `MixtureCfg`, but THE REFERENCE DOES NOT REACH IT ON THIS
        // PATH EITHER, so parity does not require it.  `--sample-cmixture` is the configuration that does,
        // and its divergence stays pinned separately.
        let m = load_cmixture_model_file(&model).unwrap_or_else(|e| {
            die(format!("-m {model} is a profile-mixture model but could not be loaded: {e}"))
        });
        Some(CMixtureWire {
            weights: m.weights, frequencies: m.frequencies, exchangeabilities: m.exchangeabilities,
            normalize: !no_cmixture_normalize, a: m.a, alpha_w: 1.0, a_pi: 1.0, a_rho: 1.0, b_rho: 1.0,
            w_weight: 0.0, w_profile: 0.0, w_exch: 0.0, // FIXED: no mixture move runs
            profile_k: 4, profile_s: 80.0, exch_k: 8,
            class_q: load_cmixture_class_q_raw(&model, "-m (fixed profile mixture)"),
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
        // ★★ `--tkfdp-realign` IS PORTED (I-31, 2026-12-29) — the refusal that stood here is LIFTED.
        //    It keeps **`alignBranch` ALONE** live, which is measured from the reference rather than chosen:
        //    `run-analysis.ts:286-287` reads `const keepAlignBranch = !!opts.tkfdpRealign;` and filters the
        //    disable list with `!(keepAlignBranch && k === 'alignBranch')`.  alignNode / alignSubtree stay
        //    barred by the `tkfdp` OWNER_CAPS row, so asking for either is still a named refusal.
        //    ⇒ the native's scope here is EXACTLY the reference's, not a narrowing of it.
        if weight_tkfdp_topology > 0.0 {
            die("--weight-tkfdp-topology: the TKF-DP half of the tkfdpTopology move is not ported to the \
                 native binary (deferred-by-name); --sample-tkfdp is FIXED-topology. ★ Its CAT sibling IS \
                 ported (--sample-cat --weight-cat-topology, \\secref{cat-topology}) and the two ARE the same \
                 move, but porting one did NOT supply the other: the CAT variant's repair is \
                 cat_column_changing_repair, which exists, while this one needs repair_bookkeeping / \
                 annealed_repair over the cap-2 partition, which do not.".into());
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
        // ★ SHARED with the plain FIXED profile-mixture chain below (`model.rs
        // load_cmixture_class_q_raw`) — both need the LOADED raw Q, and a second hand-spelling of the
        // extraction is the class this estate has paid for nine times in one increment.
        let class_q_raw: Vec<Vec<f64>> = load_cmixture_class_q_raw(&model, "--sample-tkfdp");
        // ⛔ RAW `m.weights` here, NOT `m.seed_weights()`: TKF-DP seeds no `mix.weights` slot — TS
        // `columnCRPCap2Prior` reads `params.sub` (the blocky as loaded) and applies `getClassWeight`
        // itself inside `tkfdp_class_weight`.  Pre-folding here would apply the `Σπ≠1` factor TWICE and
        // break a currently-exact (`--trace --thinning 1`, 0 diff) parity.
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
        let alphaz_w = c_param * if sample_tkfdp_alphaz { weight_tkfdp_alphaz } else { 0.0 }; // cluster.alphaZSlice: 'param'
        // cmixture_json rides as a JSON STRING field (serde escapes it); the engine's X5TkfDp parser does
        // parse_cmixture_json on it.  partition=[] (empty = all singletons).
        Some(serde_json::json!({
            "cmixture_json": cmixture_json,
            "partition": serde_json::Value::Array(Vec::new()),
            "potts_slot": potts_slot,
            // ★ I-31: the pinned-pair realign opt-in rides on the wire (port of TS `opts.pinnedRealign`).
            "pinned_realign": tkfdp_realign,
            "alpha_z": tkfdp_alphaz,
            "sigma_h": tkfdp_sigma_h,
            "subsample_fraction": tkfdp_reassign_subsample,
            "alphaz_weight": alphaz_w,
            "alphaz_shape": 1.0,
            "alphaz_rate": 1.0,
            "leaf_names": leaf_names,
            "w_reassign": weight_tkfdp_reassign, // cluster.reassignColumns: 'partition' -> no CLI lever
            "w_potts": c_param * weight_tkfdp_potts, // cluster.pottsSlide: 'param'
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
        // ★ ENFORCE the mixture validator.  `MixFragMixture::validate()` was a faithful, complete port of
        // TS `validateMixFragMixture` with ZERO callers in the whole crate, so the reader above (two
        // numeric-array checks) was the only gate: a weights-sum-0.7 / ext>=1 / negative-weight file ran
        // to completion natively (exit 0, a DIFFERENT sampled tree) where TS exits 1, and a
        // length-mismatched file PANICKED at exit 101.  The bundled default mixture is hardcoded-valid, so
        // only the file path can trip this — but it is validated unconditionally so the two cannot drift.
        if let Err(e) = (evolmoves::models::mixfrag::MixFragMixture { exts: exts.clone(), weights: weights.clone() }).validate() {
            die(format!("invalid MixFrag mixture: {e}")); // TS run-analysis.ts:716/741 wrapping, verbatim
        }
        let sample = if sample_mixfrag.is_some() {
            Some(MixFragSampleCfg { ext_weight: c_param, weight_weight: c_param, ext_sigma: 0.3, weight_sigma: 0.3, weight_conc: 1.0 })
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
        // ★ 2026-11-01 — the ONE param-class family whose term-op weights are NOT CLI flags: the d3f1
        // wire hardcodes `mixdomFreqGibbs`/`mixdomExchGibbs`/`mixdomNuGibbs`/`mixdomKappaMainGibbs`
        // (all `effectClass: ['param']`) inside `mixdom_d3f1_term_wire`, so there is no CLI-boundary
        // scalar to multiply by C_param.  Every other param-class wire is now scaled (see the `c_param`
        // class map above); this one is refused BY NAME rather than left silently unscaled.
        if c_param != 1.0 {
            die("--class-weight-param with --mixdom/--sample-mixdom: the MixDom term-operator weights are \
                 fixed inside the bundled d3f1 wire (no CLI flag), so the reference's C_param scaling of \
                 its 'param'-class operators cannot be applied at the CLI boundary. Drop \
                 --class-weight-param (or use 1); deferred-by-name.".to_string());
        }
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
            let node = leaf_node_by_name(&parsed, name, &format!("--trait-data {tsv_path}"));
            let idx = states.iter().position(|s| *s == label)
                .unwrap_or_else(|| die(format!("--trait-data {tsv_path}: state {label:?} (taxon {name:?}) is not in --trait-ctmc {states_arg:?}")));
            leaf_trait.push((node as u32, idx));
        }
        let n_exch = d * (d - 1) / 2;
        let mut obj = serde_json::json!({
            "d": d, "leaf_trait": leaf_trait, "poisson_mean": (d - 1) as f64,
            "w_exch": c_param * weight_trait_exch, "w_freq": c_param * weight_trait_freq, "w_rate": c_param * weight_trait_rate, "w_bssvs": c_param * weight_trait_bssvs,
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
    // T1.1 --weight-timevalid-slide[-mtm]: dated Mode-2 topology movers.  Refuse CLEANLY (exit 1, matching
    // TS validateComposition / runMCMC setup) the two illegal compositions, instead of letting the engine's
    // UCLN assert panic: the move is dated-time-tree-only, and it resamples per-branch clock rates ⇒ requires
    // a UCLN (relaxed) clock, not --strict-clock (a single shared rate).
    if weight_timevalid_slide > 0.0 || weight_timevalid_slide_mtm > 0.0 {
        if !time_tree {
            die("--weight-timevalid-slide/--weight-timevalid-slide-mtm require --time-tree (a dated Mode-2 chain)".into());
        }
        if strict_clock {
            die("--weight-timevalid-slide/--weight-timevalid-slide-mtm require a UCLN clock (they resample per-branch rates) — incompatible with --strict-clock".into());
        }
    }
    // Mode-2 (--time-tree): derive the warm-start Mode2Wire (node ages + per-edge clock rates + root
    // + fixed-Ne coalescent + strict|UCLN clock) from the input tree via the shared
    // derive_mode2_wire_from_data (steps A–G; contemporaneous v1 — --dates tip-dating is a later slice).
    // scale_bound 0.1 = the CLI --scale-bound default (= run_mcmc_native's hardcoded logScaleBound).
    /// The five domains the reference uses for this class, with its exact wording.  ⛔ The
    /// message is DERIVED from the variant so a row cannot check one thing and say another —
    /// and so the native's refusal matches the reference's verbatim, which is what lets a
    /// cross-tier gate pin ONE needle instead of two.
    #[derive(Clone, Copy)]
    enum D { PosFinite, Positive, UnitClosed, UnitHalfOpen }
    impl D {
        fn holds(self, v: f64) -> bool {
            match self {
                D::PosFinite => v > 0.0 && v.is_finite(),
                D::Positive => v > 0.0,
                // ⚠ NaN fails every comparison, so it is refused by all four — which is correct:
                // `--clock-mean nan` is exactly the shape that otherwise surfaces three steps
                // away as "produced NaN logAccept".
                D::UnitClosed => (0.0..=1.0).contains(&v),
                D::UnitHalfOpen => v > 0.0 && v <= 1.0,
            }
        }
        fn wording(self) -> &'static str {
            match self {
                D::PosFinite => "positive finite",
                D::Positive => "positive",
                D::UnitClosed => "in [0,1]",
                D::UnitHalfOpen => "in (0,1]",
            }
        }
    }
    // ⛔ THE OWNER-PARAMETER GUARDS RUN UNCONDITIONALLY, and the reason is a measured defect in
    // where the sibling table sits.  ✔ MEASURED: the tree-prior rate guards live inside
    // `let mode2_json: String = if time_tree { ... }`, so they execute ONLY for a dated chain.  That is
    // correct for them — every flag they name implies `--time-tree` — but it means a row added there
    // for a MODE-1 owner never fires: `--sample-cat --cat-alpha 0` still exited 0 with the row in
    // place, because the block it sat in had not run.
    //
    // ⚠ The sibling's census could not see this: it reads `args.rs` FIELD NAMES and says nothing about
    // REACHABILITY.  A guard that is unreachable for the flag it names is indistinguishable, to that
    // census, from one that works — which is why the cross-tier gate spawns the binary rather than
    // reading the table.
    //
    // A zero concentration is DEGENERATE, not "off": the Dirichlet log-density is −∞ at every state,
    // so every proposal rejects and the chain freezes at exit 0 with a plausible output file.
    // ✔ MEASURED: `--sample-cat --cat-alpha 0` gave ONE distinct logL over 300 iterations.
    // Terms, parameters and domains are the reference's, extracted from its own refusal sites.
    // ⛔ EACH ROW IS GATED ON ITS OWNER BEING ACTIVE, and that column is load-bearing.
    //
    // ✔ MEASURED: without it the guard NARROWED — `--cat-alpha 0` with NO `--sample-cat` refused at
    // exit 1 natively while the reference exits 0, because the reference validates inside
    // `catPoissonPrior` and never CALLS it when the owner is off.  A value that cannot reach a
    // sampler is inert, and refusing it breaks a command line the reference accepts.
    //
    // ⚠ The narrowing was introduced EARLIER IN THIS SAME SESSION, when the owner rows were moved
    // out of the `if time_tree` block to fix the opposite defect (they sat in a block that had not
    // run, so `--sample-cat --cat-alpha 0` exited 0 with a frozen chain).  Both failures are the
    // same mistake about SCOPE: a guard's placement decides which configurations it can see, and
    // moving it without a predicate trades one wrong answer for another.
    for (term, param, flag, v, dom, owner_on) in [
        ("catPoissonPrior", "alphaZ", "--cat-alpha", cat_alpha, D::PosFinite, sample_cat),
        ("partitionRatePrior", "dirichletConc", "--partition-conc", partition_conc, D::Positive, partition.is_some()),
        ("partitionRatePrior", "exchConc", "--partition-exch-conc", partition_exch_conc, D::Positive, partition.is_some()),
        ("partitionRatePrior", "freqConc", "--partition-freq-conc", partition_freq_conc, D::Positive, partition.is_some()),
        ("codonSiteOmegaPrior", "dirichletConc", "--site-omega-conc", site_omega_conc, D::Positive, sample_site_omega),
        ("raserPrior", "gammaAlpha", "--raser-alpha", raser_alpha, D::Positive, sample_raser),
        // Folded in from two standalone `if`s written minutes earlier in this session: the census
        // scrapes THIS TABLE, so a guard beside it is invisible to the very check that found the
        // defect.  One mechanism, or the next one hides the same way.
        ("buildRaserPerSiteConfig", "dirichletConc", "--raser-persite-conc", raser_persite_conc, D::Positive, sample_raser_persite),
        ("mutSelSitesPrior", "dirichletConc", "--mutsel-sites-conc", mutsel_sites_conc, D::Positive, mss_on),
        // ✔ MEASURED, all four: native exit 0, reference exit 1.
        //
        // ⚠ TWO KINDS of reference failure, and they want different fixes.  `rate4site` and `bdmm`
        // refuse by NAME, so the native mirrors their wording verbatim.  The two fitness SDs do
        // NOT — the reference dies downstream with "[runMCMC iter 0 move alignNode] move produced
        // NaN logHR" and "BranchSliding returned NaN logAccept", messages that name a MOVE for a
        // defect in a PRIOR SCALE.  There the native is deliberately the better tier: it refuses up
        // front naming the flag, rather than copying a message that sends the reader to the sampler.
        ("buildRate4SiteConfig", "gammaAlpha", "--rate4site-alpha", rate4site_alpha, D::PosFinite, rate4site),
        ("bdmmTerm", "originFreqPriorAlpha", "--bdmm-origin-freq-alpha", bdmm_origin_freq_alpha, D::PosFinite, bdmm && bdmm_origin_freq),
        ("mutSelPrior", "fitnessPriorSd", "--mutsel-fitness-sd", mutsel_fitness_sd, D::Positive, sample_mutsel),
        ("mutSelSitesPrior", "fitnessPriorSd", "--mutsel-sites-fitness-sd", mutsel_sites_fitness_sd, D::Positive, mss_on),
        // ⛔ 2026-12-16 — the TWO `Option<f64>` prior scales.  The census was blind to them BY TYPE:
        // `prior_fields()` matched `: f64,` only, so a prior behind an `Option` could never enter
        // the population no matter what it was called.  ✔ BOTH measured live, native exit 0 against
        // a reference exit 1, and the second is a FROZEN CHAIN — `--sample-indel
        // --indel-rate-prior-mean 0` gives TWO distinct logL over 20 iterations with EMPTY stderr.
        // ⚠ The row names the field with `.unwrap_or(...)` so the census can still read it; the
        // DEFAULT inside is the reference's own fallback, so an absent flag reaches the same value
        // the chain would use and the guard cannot fire on a run that works.
        // ⚠ ONE LINE PER ROW is load-bearing, not style: the census scraper reads the table
        // line-by-line and keeps a line only if it starts `("` AND ends `),`.  A row wrapped across
        // two lines is SKIPPED, so the census would report the field as unguarded while the guard
        // shipped and worked — the scraper's third shape-break, pre-empted here rather than found.
        ("constantCoalescentTermFixedNe", "Ne", "--coalescent-ne", coalescent_ne.unwrap_or(1.0), D::PosFinite, time_tree && coalescent_ne.is_some()),
        ("indelRatesPrior", "priorMean", "--indel-rate-prior-mean", indel_rate_prior_mean.unwrap_or(init_lambda), D::Positive, sample_indel),
        // ⛔ 2026-12-16 — the REMOVAL PROBABILITY sat beside four guarded sampling fractions in the
        // Mode-2 table and was not one of them: ✔ MEASURED, `--fbd --fbd-removal-prob 2` ran
        // natively at exit 0 against the reference's `fbdTerm: removalProb must be in [0,1], got 2`.
        // ⚠ It belongs in the OWNER-GATED table, not beside its neighbours: those rows fire for any
        // `--time-tree` run, which for a flag only `--fbd` reads would refuse a configuration the
        // reference runs — the exact narrowing this table's `owner_on` column exists to prevent.
        // ⬜ Whether the neighbouring rho rows have that narrowing is a SEPARATE measurement, named
        // in debt row I-3 rather than assumed either way here.
        ("fbdTerm", "removalProb", "--fbd-removal-prob", fbd_removal_prob, D::UnitClosed, time_tree && fbd),
        // ⛔ 2026-12-16 — the last two on the group-B list, and they took THREE probes to settle.
        // ✔ MEASURED at `-n 3` on `-m lg-c10.json` WITH a defaults CONTROL: `--tkfdp-sigma-h 0` and
        // `--tkfdp-alphaz 0` both run natively at exit 0 against the reference's
        // `columnCRPCap2Prior: … must be positive finite`.
        // ⚠ The first probe used `-m lg.json`, so BOTH tiers refused the MODEL, not the flag; the
        // second ran at `-n 20` and the native hit a 300 s TIMEOUT (exit 124) — which reads like a
        // hang caused by the flag until the control shows a DEFAULTS chain doing the same.  The
        // control is also what cleared `--tkfdp-pair-cache-max 0`: at `-n 3` BOTH tiers exit 0, so
        // its earlier 124 was the harness, not a gap.
        ("columnCRPCap2Prior", "sigmaH", "--tkfdp-sigma-h", tkfdp_sigma_h, D::PosFinite, sample_tkfdp),
        ("columnCRPCap2Prior", "alphaZ", "--tkfdp-alphaz", tkfdp_alphaz, D::PosFinite, sample_tkfdp),
    ] {
        if owner_on && !dom.holds(v) {
            die(format!("{term}: {param} must be {}, got {v} (set via {flag})", dom.wording()));
        }
    }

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
                let node = leaf_node_by_name(&parsed, name, &format!("--bdmm-deme-data {path}"));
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
                let node = leaf_node_by_name(&parsed, name, &format!("--masco-deme-data {path}"));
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
                let node = leaf_node_by_name(&parsed, name, &format!("--seir-phydyn-deme-data {path}"));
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
        // ★ 2026-11-01 — CROSS-CLASS WEIGHTING FOR THE TREE-PRIOR TERM-OPS.  TS scales EVERY term operator's
        // weight by its PRIMARY declared effect class (`ts/mcmc-runner.ts:4272` `termOpClassWeight` =
        // `classWeights[op.effectClass?.[0]] ?? 1`), and every tree-prior parameter mover declares
        // `effectClass: ['param']` ⇒ × C_param.  The native applied C_param at exactly THREE wires (the
        // indel λ/μ/r slides), so `--class-weight-param` was a PARTIAL NO-OP: every other param-class
        // operator reached the engine unscaled.  MEASURED: `--gamma 4 --class-weight-param 2` diverged
        // native-vs-TS at trace iteration 5 (396/400 rows, `-o` different) and `--gtr
        // --class-weight-param 2` at row 1, while the same flags WITHOUT `--class-weight-param` are
        // byte-identical and `--sample-indel --class-weight-param 2` was already correct (those are the
        // three that were scaled).  C_param = 1 ⇒ `1.0 * w` is bit-identical to `w` in IEEE, so a default
        // run is byte-unchanged BY CONSTRUCTION.
        //
        // The ONE non-`param` operator reachable from this struct is `fbd.sampledAncestorToggle`
        // (`effectClass: ['topology']` ⇒ × C_topology).  The six `*.reassignGibbs` operators declare
        // `effectClass: ['partition']`, for which there is no CLI lever (`classWeights['partition'] ??
        // 1`), so they stay UNSCALED — see the owner wires below.
        let (cp, ct) = (c_param, c_topo);
        let tp_params = TreePriorCliParams {
            yule_lambda_prior, yule_root_prior, yule_weight: cp * weight_yule_lambda,
            bd_diversification_prior, bd_rho: bd_sampling_fraction, bd_root_prior,
            bd_condition_on_survival: true, bd_slide_sigma: 0.3,
            bd_initial_diversification: 1.0, bd_initial_turnover: 0.5,
            bd_diversification_weight: cp * weight_bd_diversification, bd_turnover_weight: cp * weight_bd_turnover,
            growth_ne_hyper_rate: growth_exp_ne_prior, growth_rate_sd,
            growth_slide_sigma: 0.3, growth_initial_ne0: 1.0, growth_initial_rate: 0.0,
            growth_ne0_weight: cp * weight_growth_exp_ne, growth_rate_weight: cp * growth_rate_weight,
            growth_n0_hyper_rate: growth_logistic_n0_prior, growth_k_hyper_rate: growth_logistic_k_prior,
            growth_initial_n0: 1.0, growth_initial_k: 2.0,
            growth_n0_weight: cp * weight_growth_logistic_n0, growth_k_weight: cp * weight_growth_logistic_k,
            // FBD: initial ψ=0.5 is the fbdTerm default; conditionOnSampling=true is baked in the overlay arm.
            fbd_diversification_prior, fbd_serial_rate_prior, fbd_rho: fbd_sampling_fraction, fbd_root_prior,
            fbd_removal_prob, fbd_initial_serial_rate: 0.5,
            fbd_diversification_weight: cp * weight_fbd_diversification, fbd_turnover_weight: cp * weight_fbd_turnover,
            fbd_serial_rate_weight: cp * weight_fbd_serial_rate, fbd_sa_weight: ct * weight_fbd_sa,
            // BDSKY: re_log_mean=0 / initial Re=1 / δ=1 / s=0.5 / σ=0.3 / conditionOnSampling=true are
            // bdskyTerm defaults (registry passes only reSd/deltaPrior/rootPrior/ρ/intervals/changeTimes + weights).
            bdsky_intervals, bdsky_change_times: bdsky_ct, bdsky_rho, bdsky_re_log_mean: 0.0, bdsky_re_log_sd: bdsky_re_sd,
            bdsky_delta_prior, bdsky_root_prior, bdsky_slide_sigma: 0.3,
            bdsky_initial_re: 1.0, bdsky_initial_delta: 1.0, bdsky_initial_s: 0.5, bdsky_condition_on_sampling: true,
            bdsky_re_weight: cp * weight_bdsky_re, bdsky_delta_weight: cp * weight_bdsky_delta, bdsky_s_weight: cp * weight_bdsky_sampling_proportion,
            // BDSIR: nLogMean=ln(N) (det-math, matching TS Util.log); nLogSd=1 / initial R_0=2/δ=1/s=0.5 /
            // σ=0.3 / conditionOnSampling=true are bdsirTerm defaults.  --bdsir-sample-n gate is DEFERRED-BY-NAME
            // (the sampleN N-draw path; the default sampleN=false is the shipped+gated config).
            bdsir_intervals, bdsir_rho, bdsir_population, bdsir_sample_n,
            bdsir_r0_log_mean: bdsir_r0_mean, bdsir_r0_log_sd: bdsir_r0_sd, bdsir_delta_prior,
            bdsir_n_log_mean: bdsir_population.dln(), bdsir_n_log_sd: 1.0, bdsir_root_prior, bdsir_slide_sigma: 0.3,
            bdsir_initial_r0: 2.0, bdsir_initial_delta: 1.0, bdsir_initial_s: 0.5,
            bdsir_r0_weight: cp * weight_bdsir_r0, bdsir_delta_weight: cp * weight_bdsir_delta,
            bdsir_s_weight: cp * weight_bdsir_sampling_proportion, bdsir_n_weight: cp * weight_bdsir_n,
            // PhyDyn: substeps omitted ⇒ -1 ⇒ adaptive phydyn_substeps_for; nLogMean=ln(N) via DetMath;
            // nLogSd=1 (term default; no CLI flag).  R_0/γ/origin initial placeholders are drawn by
            // sample_initial_phydyn (origin via the valid-by-construction growth-floor + bump).
            phydyn_population, phydyn_sample_n, phydyn_substeps: phydyn_substeps.unwrap_or(-1),
            phydyn_r0_log_mean: phydyn_r0_mean, phydyn_r0_log_sd: phydyn_r0_sd,
            phydyn_gamma_prior, phydyn_origin_prior,
            phydyn_n_log_mean: phydyn_population.dln(), phydyn_n_log_sd: 1.0, phydyn_slide_sigma: 0.3,
            phydyn_r0_weight: cp * weight_phydyn_r0, phydyn_gamma_weight: cp * weight_phydyn_gamma,
            phydyn_origin_weight: cp * weight_phydyn_origin, phydyn_n_weight: cp * weight_phydyn_n,
            // EpiInf: substeps omitted via -1? CLI default 100 (the i64 flag's default is 100, not an
            // Option).  slide σ=0.3 (term default; no CLI flag).  R_e/δ/s initial placeholders are drawn
            // by sample_initial_epiinf; origin = root age (NOT sampled, no origin draw).
            epiinf_rho, epiinf_substeps,
            epiinf_re_log_mean: epiinf_re_mean, epiinf_re_log_sd: epiinf_re_sd,
            epiinf_delta_prior, epiinf_root_prior, epiinf_slide_sigma: 0.3,
            epiinf_initial_re: 0.0, epiinf_initial_delta: 0.0, epiinf_initial_s: 0.0,
            epiinf_re_weight: cp * weight_epiinf_re, epiinf_delta_weight: cp * weight_epiinf_delta,
            epiinf_s_weight: cp * weight_epiinf_sampling_proportion,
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
            bdmm_re_weight: cp * weight_bdmm_re, bdmm_delta_weight: cp * weight_bdmm_delta,
            bdmm_s_weight: cp * weight_bdmm_sampling_proportion, bdmm_mig_weight: cp * weight_bdmm_migration,
            bdmm_origin_freq_weight: cp * weight_bdmm_origin_freq,
            // MASCO: nsub=16, ne/mig σ=0.4 are the mascotTerm defaults (the registry passes only
            // priors+weights).  ne0/mig0 pre-tiled above; change_times forwarded (empty ⇒ equidistant/L).
            masco_k,
            masco_ne: masco_ne_vec, masco_migration: masco_mig_vec,
            masco_intervals: if masco { masco_ne_intervals.max(1) } else { 0 },
            masco_change_times: masco_ct,
            masco_leaf_demes,
            masco_ne_hyper_rate: masco_ne_prior, masco_mig_prior_rate: masco_mig_prior,
            masco_nsub: 16, masco_ne_sigma: 0.4, masco_mig_sigma: 0.4,
            masco_ne_weight: cp * weight_masco_ne, masco_mig_weight: cp * weight_masco_migration,
            // SEIR-PhyDyn: substeps omitted ⇒ -1 ⇒ adaptive seir_sir_substeps; R0/γ/origin/mig
            // placeholders drawn by sample_initial_seir (the valid-origin construction).  seir_n = the
            // per-deme fixed population; sample_seir_n opt-in (the sampled-N native gate is deferred-by-name).
            seir_k, seir_n: seir_n_vec, seir_leaf_demes,
            seir_r0_log_mean: seir_phydyn_r0_mean, seir_r0_log_sd: seir_phydyn_r0_sd,
            seir_gamma_prior: seir_phydyn_gamma_prior, seir_origin_prior: seir_phydyn_origin_prior,
            seir_mig_prior: seir_phydyn_mig_prior, seir_sample_n: seir_phydyn_sample_n,
            seir_substeps: seir_phydyn_substeps.unwrap_or(-1),
            seir_r0_weight: cp * weight_seir_phydyn_r0, seir_gamma_weight: cp * weight_seir_phydyn_gamma,
            seir_origin_weight: cp * weight_seir_phydyn_origin, seir_mig_weight: cp * weight_seir_phydyn_mig,
            seir_n_weight: cp * weight_seir_phydyn_n,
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
                    let node = leaf_node_by_name(&parsed, name, &format!("--dates {path}"));
                    let date = evolmoves::io::decimal_year::parse_sampling_date(cols[1])
                        .unwrap_or_else(|e| die(format!("--dates {path} line {}: {e}", lineno + 1)));
                    out.push((node as evolmoves::tree::Node, date));
                }
                out
            }
        };
        // ⛔⛔ MIRROR the reference's CLOCK-TERM VALIDATION, which the native was missing.
        //
        // ✔ MEASURED 2026-12-02: `--time-tree --clock-sd 0` exited 0 natively and ran a COMPLETELY
        // FROZEN chain — 20 iterations, ONE distinct logL — writing a plausible output file, while
        // the reference REFUSES by name (`uclnClockTerm: logSd must be positive finite, got 0`).
        // MECHANISM: `lognormal_log_density` returns `−∞` for `sigma ≤ 0`, so the clock prior is
        // `−∞` at every state and every proposal rejects.  ⇒ an UNFAITHFUL-PERMISSIVE gap of the
        // same class as the `--checkpoint × --adapt-weights` and non-conforming-`--constraint`
        // mirrors: the native accepted what the reference refuses, and produced a file from a chain
        // that could not move.
        //
        // ⚠ The MESSAGE carries the reference's term name (`strictClockTerm` / `uclnClockTerm`)
        // because that is what a user grepping for the TS error will have, and because an exit code
        // cannot say WHICH guard fired.
        {
            let term = if strict_clock { "strictClockTerm" } else { "uclnClockTerm" };
            if let Some(sd) = clock_sd {
                if !(sd > 0.0) || !sd.is_finite() {
                    die(format!("{term}: logSd must be positive finite, got {sd}"));
                }
            }
            if let Some(m) = clock_mean {
                if !m.is_finite() {
                    die(format!("{term}: logMean must be finite, got {m}"));
                }
            }
        }
        // ★★ **W6.B — the POSITIVE-FINITE RATE guards, mirrored from the reference.**
        //
        // ⛔⛔ MEASURED 2026-12-03: the reference carries **46** named `must be positive finite`
        // refusals and the native carried **three**.  They guard term-constructor parameters —
        // Exponential rates, migration-rate priors, Dirichlet concentrations — where a zero or
        // negative value is not "off" but DEGENERATE: the log-density is `−∞` at every state, so the
        // chain FREEZES while exiting 0 and writing a plausible file.
        //
        // ✔ Four confirmed CLI-reachable before this guard, each measured against the reference on a
        // 40-iteration chain: `--bd-root-prior 0` (7 → **2** distinct logL), `--bd-diversification-prior 0`
        // (→ 2), `--yule-lambda-prior 0` (11 → **3**), `--yule-root-prior 0` (→ 3) — all exit 0 with
        // EMPTY stderr, where the reference exits 1 naming the parameter.
        //
        // ⛔⛔ **A BLANKET "every rate must be positive" RULE WOULD BE WRONG, which is why this is a
        // TABLE and not a loop over the `*_prior` fields.**  ✔ MEASURED: `--bl-prior-rate 0` runs
        // correctly and is UNCHANGED from the no-flag chain (11 distinct logL either way) — there `0`
        // is the documented OFF sentinel (`bl_prior_rate <= 0 ⇒ None`).  Refusing it would delete a
        // shipped feature.  Every row here is a parameter the REFERENCE itself refuses.
        //
        // ⚠ The `<term>: <param>` wording is taken VERBATIM from the reference where the reference
        // names that parameter — all 24 of its named rates were enumerated from the TS source, so
        // `kHyperRate` and `rootAgePriorRate` are its spellings and not mine.  A user who grepped the
        // TypeScript error finds the same sentence.  The guard runs BEFORE the wire is derived,
        // because a degenerate rate reaching the wire is what produces the silent freeze.
        //
        // ⚠⚠ **SEVEN ROWS ARE NATIVE-ONLY REFUSALS, and that is a declared widening rather than an
        // accident.**  The reference names a root-age prior only for `yuleTerm`; for crBD, FBD,
        // BDSKY, BDSIR, EpiInf, BDMM and MASCO it has no named check.  ✔ MEASURED on the crBD one:
        // `--bd-root-prior 0` still FAILS in the reference (exit 1) but with
        // `Term operator 'timeTreeMoves.nodeHeightSlide' produced NaN logAccept` — a symptom three
        // steps from the cause.  ⇒ no run that works in the reference is refused here; the native is
        // simply the tier that says WHICH flag is wrong.  ⛔ That asymmetry means a cross-tier gate
        // must pin the native's wording and the reference's SEPARATELY — see
        // `ts/__tests__/native-cli-rate-guards.test.ts`.
        // ⛔ EACH ROW CARRIES ITS DOMAIN, because the degenerate values differ in KIND and the
        // reference's wording differs with them.  ✔ Extracted from the TypeScript source rather than
        // invented: 129 refusal sites of this class exist there, in five domains — "must be positive
        // finite" (62), "must be positive" (33), "must be >= 1" (14), "must be in [0,1]" (7), "must be
        // in (0,1]" (2).  The message is DERIVED from the domain so a row cannot say one thing and
        // check another, and so each matches the reference verbatim.
        //
        // ⛔ WHY THE TABLE GREW BY 23 ROWS.  Its census predicate selected `Cmd::Mcmc` fields by
        // `name.contains("prior")` over text-matched `": f64,"`, which misses TWO whole classes:
        // every `Option<f64>` (the text match fails) and every width/concentration/population/
        // interval/Ne field (the name has no "prior" in it).  ✔ MEASURED: `--bdsky --bdsky-re-sd 0`
        // ran a COMPLETELY FROZEN chain — 0 of 93 term-operator proposals accepted, exit 0, a
        // plausible output file — where the reference exits 1 with
        // "bdskyTerm: rePriorLogSd must be positive, got 0".  Twenty-eight such cells were measured,
        // twelve of them freezing the chain outright.  A zero width is not "off", it is DEGENERATE:
        // the prior's log-density is −∞ at every state, so every proposal rejects.
        for (term, param, flag, v, dom) in [

            ("yuleTerm", "lambdaPriorRate", "--yule-lambda-prior", yule_lambda_prior, D::PosFinite),
            ("yuleTerm", "rootAgePriorRate", "--yule-root-prior", yule_root_prior, D::PosFinite),
            ("birthDeathTerm", "diversificationPriorRate", "--bd-diversification-prior", bd_diversification_prior, D::PosFinite),
            ("birthDeathTerm", "rootAgePriorRate", "--bd-root-prior", bd_root_prior, D::PosFinite),
            ("fbdTerm", "diversificationPriorRate", "--fbd-diversification-prior", fbd_diversification_prior, D::PosFinite),
            ("fbdTerm", "serialRatePriorRate", "--fbd-serial-rate-prior", fbd_serial_rate_prior, D::PosFinite),
            ("fbdTerm", "rootAgePriorRate", "--fbd-root-prior", fbd_root_prior, D::PosFinite),
            ("bdskyTerm", "deltaPriorRate", "--bdsky-delta-prior", bdsky_delta_prior, D::PosFinite),
            ("bdskyTerm", "rootAgePriorRate", "--bdsky-root-prior", bdsky_root_prior, D::PosFinite),
            ("bdsirTerm", "deltaPriorRate", "--bdsir-delta-prior", bdsir_delta_prior, D::PosFinite),
            ("bdsirTerm", "rootAgePriorRate", "--bdsir-root-prior", bdsir_root_prior, D::PosFinite),
            ("epiinfTerm", "deltaPriorRate", "--epiinf-delta-prior", epiinf_delta_prior, D::PosFinite),
            ("epiinfTerm", "rootAgePriorRate", "--epiinf-root-prior", epiinf_root_prior, D::PosFinite),
            ("phydynTerm", "gammaPriorRate", "--phydyn-gamma-prior", phydyn_gamma_prior, D::PosFinite),
            ("phydynTerm", "originPriorRate", "--phydyn-origin-prior", phydyn_origin_prior, D::PosFinite),
            ("seirPhydynTerm", "gammaPriorRate", "--seir-phydyn-gamma-prior", seir_phydyn_gamma_prior, D::PosFinite),
            ("seirPhydynTerm", "originPriorRate", "--seir-phydyn-origin-prior", seir_phydyn_origin_prior, D::PosFinite),
            ("seirPhydynTerm", "migPriorRate", "--seir-phydyn-mig-prior", seir_phydyn_mig_prior, D::PosFinite),
            ("bdmmTerm", "deltaPriorRate", "--bdmm-delta-prior", bdmm_delta_prior, D::PosFinite),
            ("bdmmTerm", "migPriorRate", "--bdmm-mig-prior", bdmm_mig_prior, D::PosFinite),
            ("bdmmTerm", "rootAgePriorRate", "--bdmm-root-prior", bdmm_root_prior, D::PosFinite),
            ("growthCoalescentExpTerm", "neHyperRate", "--growth-exp-ne-prior", growth_exp_ne_prior, D::PosFinite),
            ("growthCoalescentLogisticTerm", "kHyperRate", "--growth-logistic-k-prior", growth_logistic_k_prior, D::PosFinite),
            ("growthCoalescentLogisticTerm", "n0HyperRate", "--growth-logistic-n0-prior", growth_logistic_n0_prior, D::PosFinite),
            ("mascotTerm", "neHyperRate", "--masco-ne-prior", masco_ne_prior, D::PosFinite),
            ("mascotTerm", "migPriorRate", "--masco-mig-prior", masco_mig_prior, D::PosFinite),
            // ── widths: a zero log-SD makes the prior −∞ everywhere ⇒ a frozen chain at exit 0 ──
            ("bdskyTerm", "rePriorLogSd", "--bdsky-re-sd", bdsky_re_sd, D::Positive),
            ("bdsirTerm", "r0PriorLogSd", "--bdsir-r0-sd", bdsir_r0_sd, D::Positive),
            ("epiinfTerm", "rePriorLogSd", "--epiinf-re-sd", epiinf_re_sd, D::Positive),
            ("phydynTerm", "r0PriorLogSd", "--phydyn-r0-sd", phydyn_r0_sd, D::Positive),
            ("seirPhydynTerm", "r0PriorLogSd", "--seir-phydyn-r0-sd", seir_phydyn_r0_sd, D::Positive),
            ("growthCoalescentExpTerm", "growthRateSd", "--growth-exp-rate-sd", growth_exp_rate_sd, D::PosFinite),
            ("growthCoalescentLogisticTerm", "growthRateSd", "--growth-logistic-rate-sd", growth_logistic_rate_sd, D::PosFinite),
            // ⚠ DECLARED NATIVE-ONLY WIDENING: the reference has no guard for this one (measured), so
            // the native is simply the tier that refuses it.  Same posture as the seven root-age rows.
            ("bdmmTerm", "rePriorLogSd", "--bdmm-re-sd", bdmm_re_sd, D::Positive),
            // ── populations ──
            ("bdsirTerm", "populationSize", "--bdsir-population", bdsir_population, D::Positive),
            ("phydynTerm", "populationSize", "--phydyn-population", phydyn_population, D::Positive),
            // ── sampling fractions: note the reference's two DIFFERENT domains ──
            ("birthDeathTerm", "samplingFraction", "--bd-sampling-fraction", bd_sampling_fraction, D::UnitHalfOpen),
            ("fbdTerm", "samplingFraction", "--fbd-sampling-fraction", fbd_sampling_fraction, D::UnitHalfOpen),
            ("bdskyTerm", "samplingFraction", "--bdsky-rho", bdsky_rho, D::UnitClosed),
            ("bdsirTerm", "samplingFraction", "--bdsir-rho", bdsir_rho, D::UnitClosed),
            ("epiinfTerm", "samplingFraction", "--epiinf-rho", epiinf_rho, D::UnitClosed),
            ("bdmmTerm", "samplingFraction", "--bdmm-rho", bdmm_rho, D::UnitClosed),
            // ── concentrations: a zero Dirichlet concentration freezes the chain outright ──
        ] {
            // ⛔⛔ OWNER-GATED, 2026-12-16 — this loop used to fire for ANY `--time-tree` run, so a flag
            // only ONE tree prior reads refused a configuration the reference RUNS.  ✔ MEASURED on
            // three of them: `--time-tree --bdsky-rho 2` / `--fbd-sampling-fraction 2` /
            // `--bdmm-rho 2` with NO owner flag each exited 1 natively against the reference's exit 0
            // — the same narrowing the sibling table's `owner_on` column was added to stop, here
            // across FORTY-TWO rows at once.
            //
            // ★ The predicate is DERIVED from the term name the row already carries, not a 42nd
            // hand-written column: the owner of a tree-prior hyperparameter IS its term, so a row
            // added for a new prior cannot forget its gate ([[hand-maintained-list-drift-class]]).
            // ⛔ An UNKNOWN term name is a hard panic rather than a default of `true` or `false`:
            // `true` restores the narrowing silently and `false` deletes the guard silently, and
            // both failures look exactly like a working table.
            let owner_on = match term {
                "yuleTerm" => yule,
                "birthDeathTerm" => birth_death,
                "fbdTerm" => fbd,
                "bdskyTerm" => bdsky,
                "bdsirTerm" => bdsir,
                "epiinfTerm" => epiinf,
                "phydynTerm" => phydyn,
                "seirPhydynTerm" => seir_phydyn,
                "bdmmTerm" => bdmm,
                "mascotTerm" => masco,
                "growthCoalescentExpTerm" => growth_coalescent_exp,
                "growthCoalescentLogisticTerm" => growth_coalescent_logistic,
                other => panic!("mode-2 guard table: no owner flag is mapped for term {other:?} — \
                                 add it to this match rather than letting the row fire for every \
                                 --time-tree run (a narrowing) or for none (a deleted guard)"),
            };
            if owner_on && !dom.holds(v) {
                die(format!("{term}: {param} must be {}, got {v} (set via {flag})", dom.wording()));
            }
        }
        let base = derive_mode2_wire_from_data(&parsed.history, &leaf_dates, strict_clock, clock_mean, clock_sd, coalescent_ne, 0.1, overlay)
            .unwrap_or_else(|e| die(format!("--time-tree: {e}")));
        // S36 --constraint + --calibrate: inject monophyly_clades (the engine's Inc-17 candidate filter +
        // the −∞-or-0 indicator) + calibration_specs (node-age density) into the derived Mode2Wire JSON.
        // --calibrate BINDS the clade monophyletic too (TS nodeAgeCalibrationTerm's candidateFilter): the
        // filter reads ONLY monophyly_clades, so the calibrated taxa are ALSO added there — the extra 0
        // indicator is harmless (calibration_specs' own −∞-or-0 is the density guard; 0+density=density).
        // Key / within-clade / spec order is irrelevant (the engine PARSES mode2_json; monophyly is a SET
        // test, calibration is additive).  TS Number("")=0 for an empty param ⇒ empty/whitespace→0.0.
        if constraint.is_none() && calibrate.is_none() && date_uncertainty.is_none()
            // ★ the EFFECTIVE dated weights: a forcing owner zeroes them, and this short-circuit must then
            // take the SAME `base` branch a no-dated-weight run takes, or the rebuilt `v` would be
            // re-serialised (key order / float formatting) and could differ byte-wise from `base`.
            && eff_tv_slide == 0.0 && eff_tv_slide_mtm == 0.0
            // ★ and C_branchLength must be 1, else the seven dated branchLength movers need rescaling.
            && c_bl == 1.0 {
            base
        } else {
            // ★ 2026-11-01 — THE ≥2-TAXON ARITY CHECK IS NOW STRUCTURAL, inside `resolve` itself, so a
            // taxon set reaches neither `monophyly_clades` nor `calibration_specs` without one.  It was
            // missing entirely: `--calibrate "A:lognormal:0.5,0.3"` exited 0 (TS: `nodeAgeCalibrationTerm:
            // a calibration needs ≥2 taxa (its MRCA)`) and scored the density at the "MRCA" of a ONE-element
            // set, which FROZE the chain — measured 4 distinct log_likelihood values and 2 distinct
            // tree_height values over 400 iterations, against 92 / 72 for the same fixture without it.
            // (`--constraint A` was benign — a singleton clade is trivially monophyletic — but it is the
            // same missing check, and TS refuses it too.)  The message is per-flag because TS's are, so
            // each caller supplies the one TS prints; a future third consumer of `resolve` cannot omit the
            // check, only choose its wording.
            let resolve = |csv: &str, too_few: String| -> Vec<evolmoves::tree::Node> {
                let v: Vec<evolmoves::tree::Node> = csv.split(',').map(|t| t.trim()).filter(|t| !t.is_empty())
                    .map(|t| leaf_node_by_name(&parsed, t, "--constraint/--calibrate") as evolmoves::tree::Node)
                    .collect();
                if v.len() < 2 {
                    die(too_few);
                }
                v
            };
            let num = |s: &str| -> f64 { let t = s.trim(); if t.is_empty() { 0.0 } else { t.parse::<f64>().unwrap_or(f64::NAN) } };
            let mut monophyly: Vec<Vec<evolmoves::tree::Node>> = Vec::new();
            // ★ 2026-10-28 sweep — the NAMED clades, for the start-of-run conformity check ported below
            // (TS `firstNonConformingClade`, run-analysis.ts:1533).  The native had NO such check, so
            // `--constraint A,C` on a tree where {A,C} is not monophyletic exited 0 and wrote a
            // plausible-looking output from a run in which the unsatisfiable constraint rejected
            // everything, while TS refuses up front.
            let mut conform: Vec<(String, Vec<evolmoves::tree::Node>)> = Vec::new();
            if let Some(spec) = &constraint {
                for grp in spec.split('|').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                    let too_few = format!("--constraint clade '{grp}' needs ≥2 taxa"); // TS run-analysis.ts:1465
                    monophyly.push(resolve(grp, too_few.clone()));
                    conform.push((grp.to_string(), resolve(grp, too_few)));
                }
            }
            let mut cal_specs: Vec<serde_json::Value> = Vec::new();
            if let Some(spec) = &calibrate {
                // --calibrate-correction (Heled-Drummond): the engine SUBTRACTS the coalescent's OWN marginal on
                // the calibrated node age (timetree/dispatch.rs, gated on spec.hd_correction), so the calibration
                // density is the only prior there.  Requires the DEFAULT constant-size coalescent — TS
                // coalescentActive = no tree-prior flag + no MASCO (run-analysis.ts:1428/1458), since the HD
                // marginal uses the fixed coalescent Ne.  (Single-chain only; the function-valued marginal is a
                // --replica-path deferral, which the replica guard already enforces for Mode-2.)
                if calibrate_correction
                    && (yule || birth_death || growth_coalescent_exp || growth_coalescent_logistic || fbd
                        || bdsky || bdsir || phydyn || epiinf || bdmm || masco || seir_phydyn)
                {
                    die("--calibrate-correction currently supports only the default constant-size coalescent tree prior; drop the tree-prior flag or --calibrate-correction.".into());
                }
                // n_leaves = the tree's degree-≤1 count (SAME construction + count as the engine dispatch.rs:945);
                // is_root picks the root marginal when the calibrated taxa are ALL leaves (TS isRoot,
                // run-analysis.ts:1457), else the monophyletic-clade marginal.
                let cal_tree: evolmoves::tree::Tree = parsed.history.edges.iter()
                    .map(|e| evolmoves::tree::make_branch_key(e[0], e[1])).collect();
                let n_leaves = evolmoves::tree::get_tree_nodes(&cal_tree)
                    .iter().filter(|&&nd| evolmoves::tree::degree(nd, &cal_tree) <= 1).count();
                for one in spec.split('|').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                    let f: Vec<&str> = one.split(':').map(|s| s.trim()).collect();
                    let taxa = resolve(f.first().copied().unwrap_or(""),
                        "nodeAgeCalibrationTerm: a calibration needs ≥2 taxa (its MRCA)".to_string()); // TS verbatim
                    let fam = f.get(1).copied().unwrap_or("").to_lowercase();
                    let p: Vec<f64> = f.get(2).copied().unwrap_or("").split(',').map(num).collect();
                    let offset = match f.get(3) { Some(s) if !s.is_empty() => num(s), _ => 0.0 };
                    let needed = if fam == "exponential" || fam == "uniform" { 1 } else { 2 };
                    if p.len() < needed || p[..needed].iter().any(|x| !x.is_finite()) || !offset.is_finite() {
                        die(format!("--calibrate '{one}': family '{fam}' needs {needed} finite parameter(s) (and a finite offset)"));
                    }
                    let mut cw = serde_json::json!({ "taxa": taxa.clone(), "offset": offset, "kind": fam, "hd_correction": calibrate_correction, "is_root": taxa.len() == n_leaves });
                    match fam.as_str() {
                        "lognormal" => { cw["log_mean"] = serde_json::json!(p[0]); cw["log_sd"] = serde_json::json!(p[1]); }
                        "exponential" => { cw["mean"] = serde_json::json!(p[0]); }
                        "gamma" => { cw["shape"] = serde_json::json!(p[0]); cw["rate"] = serde_json::json!(p[1]); }
                        "uniform" => { cw["width"] = serde_json::json!(p[0]); }
                        "normal" => { cw["mean"] = serde_json::json!(p[0]); cw["sd"] = serde_json::json!(p[1]); }
                        _ => die(format!("--calibrate '{one}': unknown family '{fam}' (lognormal|exponential|gamma|uniform|normal)")),
                    }
                    cal_specs.push(cw);
                    conform.push((one.to_string(), taxa.clone())); // a calibration implies monophyly of its taxa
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
                    let node = leaf_node_by_name(&parsed, name, &format!("--date-uncertainty '{raw}'")) as evolmoves::tree::Node;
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
            // T1.1: the Mode-2 dated topology movers (engine codes 54/55, §29 Inc-16).  CLASS-WEIGHTED by
            // C_topology — TS's runner computes `wTVS = weightTimevalidSlide · classWeightOf('timeValidSlide')`
            // (a topology-class move), and the native convention pre-multiplies topology moves by c_topo at
            // the CLI boundary (like `eff_reattach_mtm`), since the engine reads the mode2_json weights as-is.
            // Guarded on non-zero ⇒ default runs are byte-identical (the derived base already carries 0.0).
            // The engine enforces the UCLN-required guard (timetree/state.rs) when these are > 0.
            if eff_tv_slide != 0.0 || eff_tv_slide_mtm != 0.0 {
                v["w_time_valid_slide"] = serde_json::json!(class_weight_topology * eff_tv_slide);
                v["w_time_valid_slide_mtm"] = serde_json::json!(class_weight_topology * eff_tv_slide_mtm);
            }
            if !monophyly.is_empty() { v["monophyly_clades"] = serde_json::json!(monophyly); }
            if !cal_specs.is_empty() { v["calibration_specs"] = serde_json::json!(cal_specs); }
            if !tip_specs.is_empty() {
                v["tip_date_specs"] = serde_json::json!(tip_specs);
                v["tip_date_window_scale"] = serde_json::json!(tip_date_window);
                v["w_tip_date_slide"] = serde_json::json!(c_bl * weight_tip_date); // tipDateSlide: 'branchLength'
            }
            // ★ 2026-11-01 — C_branchLength FOR THE SEVEN DATED MOVERS.  TS's seven `effectClass:
            // ['branchLength']` term operators are EXACTLY `nodeHeightSlide` / `timesScaling` /
            // `rootHeightSlide` / `upDown` / `clockRateSlide` / `clockRateSwap` (ts/timetree/moves.ts) +
            // `tipDateSlide` (ts/timetree/tip-dates.ts), and `termOpClassWeight` scales every one by
            // `classWeights.branchLength`.  The native applied c_bl ONLY to treeScale/branchSlide/
            // sliceBranch — all three of which `--time-tree` forces to 0 — so under `--time-tree` the
            // lever was a COMPLETE no-op on one tier: MEASURED `--time-tree --class-weight-branch-length 2`
            // diverged at trace iteration 3 (398/400 rows, `-o` different), while `--time-tree` alone and
            // Mode-1 `--class-weight-branch-length 2` are both byte-identical.  The set is CLOSED (these
            // seven are the whole `branchLength` census), so this is the complete fix, not a subset.
            // c_bl == 1 short-circuits to the un-patched `base` above ⇒ default runs byte-unchanged.
            if c_bl != 1.0 {
                for k in ["w_node_height", "w_times_scaling", "w_root_height", "w_up_down",
                          "w_clock_rate_slide", "w_clock_rate_swap"] {
                    if let Some(w) = v.get(k).and_then(|x| x.as_f64()) {
                        v[k] = serde_json::json!(c_bl * w);
                    }
                }
                // `w_tip_date_slide` is set above when tip specs exist; scale the derived default too.
                if tip_specs.is_empty() {
                    if let Some(w) = v.get("w_tip_date_slide").and_then(|x| x.as_f64()) {
                        v["w_tip_date_slide"] = serde_json::json!(c_bl * w);
                    }
                }
            }
            // Start-of-run conformity (TS `firstNonConformingClade` + its refusal, verbatim message
            // content): a constrained/calibrated clade that is NOT monophyletic in the STARTING tree makes
            // the constraint unsatisfiable, so the chain would reject every topology proposal and emit a
            // never-moved "result".  Checked under the DATED root (the Mode-2 root, read off the derived
            // wire — NOT the max-id root, which can differ).
            if !conform.is_empty() {
                let root = v["root"].as_u64().unwrap_or(0) as evolmoves::tree::Node;
                let tree: evolmoves::tree::Tree = parsed.history.edges.iter()
                    .map(|e| evolmoves::tree::make_branch_key(e[0], e[1])).collect();
                let dir = evolmoves::tree::directed_topology(&tree, root);
                for (name, taxa) in &conform {
                    if !evolmoves::engine::is_monophyletic_clade(taxa, &dir, &tree) {
                        die(format!("the initial tree does not make constrained/calibrated clade '{name}' monophyletic; supply a conforming starting tree."));
                    }
                }
            }
            serde_json::to_string(&v).expect("re-serialize mode2_json")
        }
    } else {
        // `--strict-clock` / `--constraint` / `--calibrate` can no longer reach here: each AUTO-IMPLIES
        // `--time-tree` above (`apply_time_tree_implies`, matching the TS CLI), so this branch is the
        // genuinely Mode-1 case and emits an empty Mode2Wire.
        String::new()
    };
    // Cluster E — `--time-tree` × the owner-of-BOTH-factors terms (MixDom / summed-out-MSA).  The ENGINE
    // has outgrown its old blanket `assert!(mode2.is_none())` refusals (deleted): `log_prior_full` folds
    // `mixdom_prior` then `mode2_log_prior_onto` in CLI order, the dated movers seed from
    // `param_prior_const`, and the ψ / ancestral reconcile is BRANCH-keyed while a dated move changes
    // lengths, not the branch set — so the engine runs the composition.  But the TS REFERENCE cannot:
    // `--time-tree --mixdom` / `--sample-mixdom` throws `withIndelOrdering(mixdom): the 'indel.ordering'
    // slot is unset` and `--time-tree --summed-out-msa` throws `withAncestralSeqs(...): the
    // 'ancestral.sequences' slot is unset` (ts/indel-ordering.ts / ts/ancestral-target.ts).  The Mode-2 ×
    // auto-seeded-plugin clash fix at `ts/mcmc-runner.ts:3951-3977` re-seeds a term whose DECLARED
    // `stateSchema` slots are missing, but the wrapper-owned slot is not covered — a TS-side bug.
    // Running natively would therefore emit a trajectory the reference cannot produce, so the native CLI
    // refuses BY NAME at the faithfulness boundary (exit 1 + a clear message) rather than panicking inside
    // the engine (exit 101) as it used to.  Lift this once the TS slot-seeding bug is fixed.
    if time_tree && (mixdom || sample_mixdom) {
        die("--time-tree × --mixdom/--sample-mixdom: the TypeScript reference currently throws here (\"withIndelOrdering(mixdom): the 'indel.ordering' slot is unset\" — the Mode-2 partial-resumeExtra pre-seed does not re-seed the wrapper-owned slot), so a native run could not be reproduced. Refused by name until that is fixed; the engine itself supports the composition.".to_string());
    }
    if time_tree && summed_out_msa {
        die("--time-tree × --summed-out-msa: the TypeScript reference currently throws here (\"withAncestralSeqs(...): the 'ancestral.sequences' slot is unset\" — the Mode-2 partial-resumeExtra pre-seed does not re-seed the wrapper-owned slot), so a native run could not be reproduced. Refused by name until that is fixed; the engine itself supports the composition.".to_string());
    }
    // ★ 2026-11-01 — the MASCO × trait-CTMC leaf-annotation COLLISION, ported from the TS CLI
    // (`ts/cli/evolmoves.ts:883`).  The two compose — different factors — but they must read DISTINCT
    // leaf-annotation kinds, because MASCO owns 'phylogeography.deme' (the deme structuring the
    // genealogy) and `mergeLeafAnnotations` would otherwise silently overwrite it per leaf.  The native
    // happens to read its two data sets from SEPARATE files, so it has no internal collision — but it
    // still produced a run the reference refuses, which is the faithfulness violation.
    //
    // ⛔ NOTE THE INVERSION this closes: of the two branches, the native REFUSED the one TS RUNS
    // (`--trait-kind trait.host`, refused above at the `--trait-kind` guard as deferred-by-name) and RAN
    // the one TS REFUSES (the default kind).  Both halves should be decided together, and both sit
    // related to the `--time-tree × --trait-ctmc` refusal BELOW: MASCO auto-implies `--time-tree`, so
    // both guards match a `--masco --trait-ctmc` command line.  This one is placed FIRST because TS
    // places it first — its masco×trait check (`:883`) runs BEFORE the `activeTreePrior` block (`:886`)
    // that sets `opts.timeTree` — so a doubly-invalid config reports the message the reference reports.
    if masco && !trait_json.is_empty() && trait_kind == "phylogeography.deme" {
        die("--masco and --trait-ctmc both default to the 'phylogeography.deme' leaf annotation. MASCO owns that (the deme structuring the genealogy); give the trait CTMC a DISTINCT annotation with --trait-kind <key> (e.g. --trait-kind trait.host) so the two read separate per-leaf data.".to_string());
    }
    // ★ 2026-11-01 — THE THIRD SIBLING OF THE TWO ABOVE, which was MISSING: the native ran 400 dated
    // trait iterations and wrote `-o` + a 401-row trace while the TS CLI exits 1 on an UNCAUGHT
    // `TypeError: Cannot read properties of undefined (reading 'value')` at
    // `ts/phylogeo/trait-ctmc.ts:315 readRate` ← `traitFactor` ← `buildAnalysisConfig`
    // (`ts/run-analysis.ts:1612`).  Same root cause as its two siblings — the Mode-2 arm of the #164
    // initial-folded-logL block adopts `resumeExtra` VERBATIM, which carries only the `tree.*` slots, so
    // the trait term's `trait.rate` slot is missing and the bare `!` in `readRate` dereferences
    // undefined.  It was MISSED by the sweep that found the other two because its symptom is a
    // TypeError, not a thrown "the '<slot>' slot is unset" message, so no grep for that wording found it
    // (and `doc/findings/owner-composition-sweep-2026-10-28.md:346` records it under a heading that
    // claims "the native side is handled" — for this item it was not).  Reproduces with `-q` too (the
    // logL is computed outside the `if (!quiet)`).  Fires for every dated selector, since they all
    // auto-imply `--time-tree`.
    //
    // ⛔ LIFTING THIS NEEDS TWO FIXES, NOT ONE.  Even with the TS block repaired the tiers would still
    // diverge: `rust/src/engine/state.rs` pushes the trait term-ops (104-107) AFTER the Mode-2 block
    // (18-24, 34), while TS registers `traitCTMC` (run-analysis.ts:1240) BEFORE the tree
    // prior / clock / timeTreeMoves / timeTreeRateMoves (1388-1404) — the term-op push-ORDER class fixed
    // for tkfdp in c84f1608.  The engine comment at that push site asserts trait's "pool position is
    // exact" on the premise that trait is the SOLE term family, which this refusal is what enforces.
    // So: fix the TS seed, move the trait push block ahead of the Mode-2 block, THEN lift.
    if time_tree && !trait_json.is_empty() {
        die("--time-tree × --trait-ctmc: the TypeScript reference currently CRASHES here (an uncaught \"TypeError: Cannot read properties of undefined (reading 'value')\" in ts/phylogeo/trait-ctmc.ts readRate — the Mode-2 partial-resumeExtra pre-seed leaves the trait term's 'trait.rate' slot unset), so a native run could not be reproduced. Refused by name, like --time-tree × --mixdom and × --summed-out-msa. Lifting it needs BOTH the TS seed fix AND moving the engine's trait term-op push ahead of the Mode-2 block (TS registers traitCTMC before the tree prior).".to_string());
    }
    // Cluster H — `--sample-mutsel-sites` now AUTO-ZEROES its align/topology/sliceBranch moves (it joins
    // `fixed_alignment` + `fixed_topology` below), exactly like its structural sibling
    // `--sample-site-omega`.  It used to be a loud named refusal here, on the explicit premise that
    // "TS has NO disable block for mutsel-sites, so silently zeroing would make the native produce a
    // trajectory TS CANNOT produce".  That premise was a TS DEFECT, and this batch fixed it: TS now has
    // the `FIXED_ALIGNMENT_DISABLED_MOVES` block (`run-analysis.ts`, the sibling of the site-omega one),
    // because its `site.mutselClass` latent is column-keyed and it declares no `onHistoryProposed`
    // repair hook — a realign silently re-seated every born column to profile 0 (a wrong but FINITE
    // likelihood; reproduced as an accepted "Subtree realignment 1 / 2").  With TS zeroing them, keeping
    // the refusal here would make the NATIVE refuse a configuration TS runs cleanly, so the faithful
    // behaviour is now to mirror the zeroing.
    // ★ BATCH G — `--weight-slice-branch > 0` × ANY factor owner: MIRROR TS's ZEROING, do not refuse
    // and do not panic.
    //
    // ★ PLAN CORRECTION to B2-e, which put a `die()` here on the premise that "TS deliberately KEEPS
    // sliceBranch live" for `summed-out`.  That premise was true when it was written and is now STALE:
    // Cluster H gave every `override-single-class` factor owner a DERIVED `disablesMoves:
    // ['sliceBranch']` (`ts/factor-registry.ts deriveFactorComposition`, consequence (b)) and
    // `ts/run-analysis.ts` gained the GENERIC descriptor-driven applicator that acts on it.  MEASURED:
    // `--summed-out-msa --weight-slice-branch 1` on TS prints "--summed-out-msa: DISABLED move(s)
    // [sliceBranch]" and its output is BYTE-IDENTICAL to the same run without the flag — i.e. TS zeroes
    // it and continues at exit 0.  Refusing is therefore the native refusing a configuration the
    // reference runs cleanly.
    //
    // And the hole was much wider than `summed-out`.  MEASURED native-vs-TS at `--weight-slice-branch 1`:
    //   --sample-cat     native PANIC 101 / TS exit 0      --mixdom              native PANIC 101 / TS exit 0
    //   --sample-raser   native PANIC 101 / TS exit 0      --sample-raser-persite native 0 / TS 0 (ok)
    // Only the owners that happen to route through `fixed_alignment` were safe, because that is the only
    // thing `eff_slice_branch` consulted.  The three that keep the alignment live hit the engine's
    // `OWNER_CAPS` assert as a raw panic.
    //
    // THE FIX IS ONE DERIVED PREDICATE, not another per-owner conjunction: every row in `OWNER_CAPS`
    // declares `allows_slice_branch: false`, so "an owner is resident" is exactly "sliceBranch must be
    // zero".  `owner_flags` below is the single place the owner booleans are enumerated, and it is shared
    // with the `--summed-out-msa` substitution-claimant refusal — so adding an owner means adding one row
    // there, not remembering two sites.  The note mirrors TS's wording closely enough to be recognisable
    // while staying in the native's own "note:" idiom (the refusal-message pins are unaffected).
    //
    // The ENGINE assert stays as the backstop for direct-engine / wasm callers, which have no CLI to
    // zero the weight for them.
    // 14 entries for the 15 `OWNER_CAPS` rows: `branch-site-omega` and `branch-site-omega-moving` are
    // two capability rows reached through the SAME flag pair, so `bso_on` covers both (VERIFIED: the
    // moving variant × `--weight-slice-branch 1` exits 0, emits the note, and does not panic).
    let owner_flags: [(&str, bool); 14] = [
        ("--sample-cmixture", sample_cmixture),
        ("--sample-cat", sample_cat),
        ("--sample-raser", sample_raser),
        ("--sample-raser-persite", sample_raser_persite),
        ("--sample-site-omega", sample_site_omega),
        ("--sample-mutsel", mutsel_wire.is_some()),
        ("--sample-mutsel-sites", mss_on),
        ("--sample-gy-omega", gy94_wire.is_some()),
        ("--branch-omega", branch_omega_on),
        ("--branch-site-omega", bso_on),
        ("--partition", partition_on),
        ("--sample-tkfdp", sample_tkfdp),
        ("--mixdom", mixdom || sample_mixdom),
        ("--summed-out-msa", summed_out_msa),
    ];
    let slice_branch_owner: Option<&str> = owner_flags.iter().find(|(_, on)| *on).map(|(f, _)| *f);
    if weight_slice_branch > 0.0 {
        if let Some(f) = slice_branch_owner {
            eprintln!(
                "note: {f}: DISABLED move(s) [sliceBranch] — this plugin supplies its own likelihood factor, which that move does not score."
            );
        }
    }
    // ★ BATCH G — `--summed-out-msa` × ANY OTHER CLAIMANT OF THE SUBSTITUTION FACTOR.  One refusal for
    // what used to be one instance (`--sample-cmixture`, B3 step 5) plus five unfixed siblings the B3
    // comment here listed as "reported, not fixed".  Batch G measured every one of them native-vs-TS; the
    // table below is the evidence, and TWO of the six were SILENT WRONG ANSWERS (both tiers exit 0 and the
    // output Stockholms differ), which is strictly worse than a panic:
    //
    //   composition                        native      TS        verdict
    //   --summed-out-msa --sample-cmixture  refused     —         (already refused, B3 step 5)
    //   --summed-out-msa --gtr              exit 0      exit 0    ✔ W6.A-2 FIXED — byte-identical, refusal LIFTED
    //   --summed-out-msa --invariable       exit 0      exit 0    ★ SILENT DIVERGE (byte 31, line 2)
    //   --summed-out-msa --gamma 4          PANIC 101   exit 0    state.rs:594 assert, no CLI mirror
    //   --summed-out-msa --sample-indel     PANIC 101   exit 0    state.rs:595 assert, no CLI mirror
    //   --summed-out-msa --sample-cat       exit 0 RUNS exit 1    native emits a trajectory TS REFUSES
    //   --summed-out-msa --sample-raser     PANIC 101   exit 1    native panics where TS refuses cleanly
    //
    // ★ TWO PLAN CORRECTIONS to the B3 comment this replaces.  (1) It claimed "`-m lg.json
    // --summed-out-msa` CRASHES the TS tier outright".  It DOES NOT: measured byte-identical native == TS
    // (lg.json, protein-4, 20 iters).  That claim is RETRACTED.  (2) It deferred the fix on the premise
    // that "whether `summed-out` should declare `ownsSubstitution` is the open TS-side modelling
    // question".  Measurement settles it the other way: flipping TS `ownsSubstitution: true` would make
    // `checkFactorExclusivity` newly refuse `--summed-out-msa --gtr`, and `ts/ancestral-target.ts`'s
    // `seqOverride` READS `p.sub` (`ell` → `logServiceA(full, p, …)`; `drawAncestralSeqs(…, p.sub, …)`),
    // so a FOLDED generator composes correctly by construction and must keep composing.  TS's own
    // override-collision check (`validateLikelihoodOverrideOwnership`, which is what refuses cat/raser
    // above) operates on the override MAPS, not on the registry boolean — so `ownsSubstitution` is NOT
    // drift, and the Cluster-H derivation deliberately must not reach summed-out through it.
    //
    // ROOT SHAPE (a class, not an instance): `summed-out` installs a `'substitution-felsenstein'` override
    // (`ancestral-target.ts:167`) while declaring `owns_substitution: false` in `OWNER_CAPS`, so the
    // substitution-owner mutual-exclusion census does not separate it from a real owner, and BOTH claim
    // the factor.  The engine's own `summed-out` asserts (`needs_trivial_mix` + `owns_indel`) DO fire for
    // the mixture / base-indel cases, but only as a raw `assert!` — exit 101 — because, unlike
    // `mutsel-sites` and `summed-out × sliceBranch`, they had no CLI mirror.  All of it is one refusal now.
    //
    // The claimant list is kept as ONE array rather than seven conjunctions so adding a substitution owner
    // means adding a row, not remembering this site.  It covers the three distinct claimant kinds: a
    // declared OWNER (`OWNER_CAPS.owns_substitution` rows), a FOLDED generator (`--gtr` — not an owner row,
    // folds into `params.sub`), and a FOLDED RATE MIXTURE (`--gamma`/`--invariable`).
    //
    // ⚠ `--invariable` is keyed on the FLAG, not on the engine's runtime `sub.mix.is_trivial()`, because
    // the `--invariable` seed is `p_inv = 0` which `MixtureCfg::is_trivial()` reports as trivial.  That is
    // still the right key — but the TABLE ROW ABOVE IS NOW STALE and is corrected here rather than
    // rewritten in place (it is the historical evidence that motivated the refusal).  ★ RE-MEASURED
    // 2026-10-29 with this refusal temporarily lifted and the binary rebuilt: `--summed-out-msa
    // --invariable` is **PANIC 101 at state.rs:613**, not a silent divergence, because Pattern 5 made
    // `mix_structurally_present` key off the STRUCTURE flags (`has_invariable`/`has_gamma`) instead of the
    // numeric value — so the construction-window disagreement the row describes no longer exists and
    // `--invariable` now behaves exactly like its `--gamma` sibling.  `--gtr` IS still a live silent
    // divergence (re-measured: both tiers exit 0, `-o` differs at byte 32, 31 of 41 trace rows differ,
    // first at trace iteration 10); `--gamma`/`--sample-indel` are still PANIC-101-at-construction.
    //
    // ★ WHICH TIER IS WRONG, per composition (the faithfulness question the refusals turn on):
    //   --gtr                   ✔ W6.A-2 RESOLVED (D-L option (ii), owner 2026-11-22: fix the SCORING,
    //                           do NOT flip the declaration).  TWO defects, both native-side, both now
    //                           fixed; the composition is byte-identical and the refusal is LIFTED.
    //                           (1) the §A7 ancestral term-op was pooled LAST while the reference
    //                           registers it FIRST (`ts/run-analysis.ts:632` before the GTR push at
    //                           `:650`) — the pool order IS the selectMove order; (2) `summed_out_ell`
    //                           evaluated the P_seq half at the LIVE q/pi, where the reference freezes it
    //                           at the BASE equilibrium at construction.  ⛔ The old reading — "NEITHER
    //                           tier is provably right … the ancestral density reads the FOLDED
    //                           params.sub" — was wrong twice over: the reference was right throughout,
    //                           and reading `params.sub` is exactly what makes a folded generator COMPOSE
    //                           (CLAUDE.md's Batch-G analysis, which the owner upheld).
    //   --gamma / --invariable  TS is the SUPERSET: its per-branch pairwise factorisation under a mixture
    //                           is a documented APPROXIMATION (exact only for single-class reversible
    //                           TKF92 — see CLAUDE.md F2.9), and the engine has no mixture ancestral
    //                           density at all.  A real PORT GAP, declared.
    //   --sample-indel          TS is the SUPERSET and is meaningful (λ/μ/r are live in `summed_out_ell`).
    //                           A real PORT GAP in the indel-slide ARM, declared.
    /// The `--summed-out-msa × --sample-indel` reason — a REFERENCE DEFECT (GitHub #78), not a deferral.
    const SUMMED_OUT_INDEL_WHY: &str = "\u{26d4}\u{26d4} THE REFERENCE'S TARGET IS STALE-CACHED HERE, which is a DIFFERENT and stronger blocker than the one this entry used to carry. The old reason read *\"the engine's indel-slide arm scores via `engine_likelihood`, not `summed_out_ell`, so new_ll \u{2212} cur_ll would mix two targets\"* \u{2014} \u{2714} TRUE, and FIXED on 2026-12-28 (the arm now routes through `chain_target`, which hands \u{3bb}/\u{3bc}/r to `summed_out_target`). \u{26d4} With that fixed the composition RUNS natively at exit 0 and still DIVERGES on the per-iteration trace in 6 of 6 cross-tier cuts, with `-o` IDENTICAL in every one. \u{2714} LOCALISED, not guessed: all five structural move counts agree EXACTLY cross-tier (alignBranch 4/5, alignNode 2/7, alignSubtree 7/10, branchSlide 12/12, treeScale 5/6) while the TERM-OP counts do not \u{2014} native 17/20 against the reference's 12/20 \u{2014} i.e. the same proposals with a different accept ratio, and the first differing trace row moves the logL by ONE ULP with the alignment length and tree UNCHANGED. \u{2605}\u{2605} THE MECHANISM IS A REFERENCE CACHE WHOSE KEY OMITS A DEPENDENCY. `withAncestralSeqs` memoises the alignment auxiliary per `cacheFor(p)` keyed on `p.sub` IDENTITY (`ts/ancestral-target.ts:139`); an indel-rate slide changes `p.indel` and NOT `p.sub`, so the cache is reused \u{2014} and `AlignmentAuxiliaryForwardCache` FREEZES `this.params` at construction and keys its entries on `(neutral, t, x, y)` with NO params at all (`ts/alignment-auxiliary.ts:143,185,194`). \u{21d2} the reference scores P(align|seqs) at the INITIAL \u{3bb}/\u{3bc}/r for the whole run, so its target never responds to the rates it is sampling and the move is accepted on the prior alone. \u{26d4} Matching that means reproducing a stale-cache TARGET, i.e. sampling a law the reference does not intend \u{2014} the `--beta-power \u{d7} --summed-out-msa` precedent. Refused by name instead, and the native's target-aware arm is KEPT (it is correct and byte-neutral for every reachable config). Filed upstream as GitHub #78. Run --sample-indel without --summed-out-msa; the two are byte-identical native == TS separately.";

    // ★★ W6.B `--summed-out-msa × OWNER` — RE-MEASURED ON BOTH TIERS 2026-12-26, and the row INVERTS.
    // It was ONE templated `C::Port` row over sixteen entries, i.e. sixteen capability gaps.  ✔ The
    // measurement says FOUR are gaps and TWELVE entries (thirteen flags — one covers both MixDom forms)
    // are MIRRORS, and — the part that matters — the mirror is LOAD-BEARING rather than redundant.
    //
    //   REFERENCE (npx tsx ts/cli/evolmoves.ts, -n 6, control run FIRST for every member):
    //     11 members  REFUSE  — `validateLikelihoodOverrideOwnership` throws
    //                           "Likelihood factor 'substitution-felsenstein' has overrides registered
    //                           by multiple terms (summedOutFixedPairHMM, <owner>)", as an UNCAUGHT
    //                           Node exception with a 5-frame stack trace and a `Node.js v20` footer.
    //     --mixdom / --sample-mixdom  REFUSE too (and natively a DIFFERENT guard fires first: the
    //                           `owns_indel` exclusivity check, since MixDom claims BOTH factors).
    //     --sample-cmixture / --gamma / --invariable / --sample-indel   RUN, exit 0.
    //
    //   NATIVE, with THIS loop lifted (probe binary, same argv):
    //     --sample-cat / --sample-site-omega / --sample-mutsel / --sample-mutsel-sites /
    //     --sample-gy-omega / --branch-omega / --branch-site-omega / --partition / --sample-tkfdp
    //                           RUN AT EXIT 0.  ⛔⛔ So for NINE of the eleven mirrored members this
    //                           guard is the ONLY thing stopping the native emitting a trajectory the
    //                           reference cannot produce.  Deleting it because "the reference refuses
    //                           anyway" would be the defect, not the cleanup.
    //     --sample-raser        PANICS (felsenstein_probspace.rs: "observed symbol 40 is outside the
    //                           observation table (covers 0..20)")
    //     --sample-raser-persite PANICS (the m·A compound obs-table coherence assert)
    //     --sample-cmixture     PANICS (align/moves.rs:744, NaN acceptance ratio)
    //
    // ⇒ the die is SPLIT so the refusal states which of the two it is, and the register gets one row per
    // class instead of calling thirteen mirrors "funded work".  ⚠ The reference's refusal is an uncaught
    // throw and the native's is one named line, so this is the `--weight-timevalid-slide` shape: both
    // tiers refuse and the native is the better one.
    // ★★ **`--beta-power != 1` IS THE *OTHER* ROUTE TO A TEMPERED SUMMED-OUT TARGET, and it
    //    reaches the SAME reference defect as a hot `--replica` rung** — so it is refused on the
    //    same ground rather than left to produce a quietly different chain.  β enters as
    //    `T_sub = 1/β` on BOTH tiers, and the reference's alignment auxiliary stops being a
    //    conditional probability at `T_sub != 1`: `ts/ancestral-target.ts`'s
    //    `AlignmentAuxiliaryForwardCache` is keyed on `params.sub` IDENTITY and captures the params
    //    object that built it, while `TKF92JointPairHMM` tempers its substitution emissions by
    //    `T_sub` (`ts/tkf.ts:1264-1276`) — so a tempered numerator is divided by an untempered
    //    normaliser.  ✔ MEASURED on the reference at `--beta-power 0.5`: ONE cache build at the
    //    untempered initial evaluation, then `log q(a|x,y) = +60.22` for every later call, against
    //    `+2.8e-14` from a normaliser recomputed with the live params.  GitHub issue #76.
    //    ⚠ THIS IS A NEW NARROWING of a composition both tiers previously RAN, and it is taken on
    //    the measured ground that the reference's answer is not a probability — the
    //    `marginal-likelihood --bmtr-defer-pendant` (issue #72) disposition.  β = 1 is untouched.
    if summed_out_msa && beta_power != 1.0 {
        die(format!(
            "--beta-power {beta_power} is refused with --summed-out-msa: at any T_sub != 1 the REFERENCE's alignment auxiliary is not normalised — `logServiceA` divides a TEMPERED numerator by a normaliser memoised against the first (untempered) params object, measured at `log q(a|x,y) = +60.22` where a log-conditional must be ≤ 0 (GitHub issue #76). Reproducing it would mean reproducing a value that depends on which params object reached a memo first. Deferred-by-name. Use --beta-power 1 (the default), which is byte-identical native == TS."));
    }
    if summed_out_msa {
        const SUB_CLAIMANT_FIX: &str =
            "Run them separately: --summed-out-msa alone (or composed with a NON-substitution option) is byte-identical native == TS.";
        // ★★★ `--sample-indel` HAS ITS OWN REFUSAL, OUTSIDE THE TEMPLATED LOOP, because it is the one
        //   member that is NEITHER a mirror NOR funded work.  ⛔ Leaving it in the loop appended the
        //   template's *"IS funded work under D-C"* sentence to a REFERENCE DEFECT — a refusal that
        //   contradicted itself in its own last clause, which is exactly the class the help-string audit
        //   earlier the same day was about.  The D-9 deferral census caught the symptom (this file's
        //   marker count fell 39 → 38 when the reason stopped being a deferral) and the contradiction
        //   was found while explaining the drop.
        if sample_indel {
            die(format!(
                "--summed-out-msa × --sample-indel is refused by name: {SUMMED_OUT_INDEL_WHY}"
            ));
        }
        // (flag, active, MIRRORED?, why)
        for (flag, active, mirrored, why) in [
            ("--sample-cmixture", sample_cmixture, false, "both claim the substitution factor. \u{2605}\u{2605} RE-MEASURED 2026-12-27 and the recorded SYMPTOM is GONE: this said 'the native PANICS at engine/align/moves.rs:744 (exit 101) while the reference runs CLEAN', itself a 2026-12-25 correction of an earlier claim. \u{2714} With the guard lifted the native now RUNS \u{2014} exit 0, a written trace, 7 distinct logL at n=20 and 19 at n=60 \u{2014} so an intervening increment closed the panic (the B3 proposal-space work and the nine-site target-factor fix are the candidates; which one is NOT established). \u{26d4} What survives is a WRONG VALUE, not a crash: cross-tier the two tiers differ at TRACE ROW 1 by 85.10 nat (native -239.018 vs reference -324.118) with tree height, total tree length AND alignment length ALL IDENTICAL \u{2014} the carried-likelihood signature, at the INITIAL state, so the disagreement is about the TARGET itself and not about any move. \u{26a0} The mechanism is a HYPOTHESIS, not a measurement: `summed_out_ell` and `summed_out_aux_total_mode` both take a single `(q, pi)`, and a C-mixture's loader returns a PLACEHOLDER ZERO q, while the reference folds the mixture into `params.sub` as a BLOCKY matrix (cmixture is `folded-exclusive`, so TS's override-ownership check never fires). \u{26d4} The obvious fix \u{2014} pass the blocky generator \u{2014} is barred by this project's own rule that a BlockyRateMatrix stays SPARSE (never assemble the full (C\u{b7}A)\u{b2} exp), so the auxiliary would need PER-CLASS handling. That is plausibly new machinery rather than a rethread, which would make this row L rather than M; re-size it only after measuring, never on this reading"),
            ("-m <profile-mixture>.json (the plain FIXED chain, no owner flag)", fixed_profile_mixture, false, "both claim the substitution factor — the FIXED profile-mixture resident owns it exactly as the sampling owner does. ✔ MEASURED 2026-12-29, with this guard lifted: the native PANICS at engine/align/moves.rs:852 ('NaN logAccept (kernel bug)') while the REFERENCE RUNS at exit 0 and reports a `summedOutFixedPairHMM.resampleAncestral 4/6` acceptance row, so this is a real capability gap and not a mirror. ⚠ The mechanism is the SAME HYPOTHESIS recorded for `--sample-cmixture` one row above and is labelled as one: `summed_out_ell` / `summed_out_aux_total_mode` each take a single `(q, pi)` and a profile mixture's loader returns a PLACEHOLDER ZERO q, so the auxiliary has no generator to score with — a NaN rather than the 85-nat wrong value the sampling owner produces, because the fixed path reaches the auxiliary at a different point. ⛔ The obvious fix is barred by the same rule: a BlockyRateMatrix stays SPARSE, so the auxiliary needs PER-CLASS handling. ★ This entry is NEW on 2026-12-29 because the plain chain was lifted that day; before then `require_profile_mixture_owner` refused it first and the composition was unreachable"),
            ("--sample-cat", sample_cat, true, "both claim the substitution factor. ✔ MEASURED 2026-12-26: with this guard lifted the native RUNS at exit 0, so the refusal is what stops it emitting a trajectory the reference cannot produce"),
            ("--sample-raser", sample_raser, true, "both claim the substitution factor. ✔ MEASURED 2026-12-26: with this guard lifted the native PANICS at kernels/felsenstein_probspace.rs ('observed symbol 40 is outside the observation table (covers 0..20)') — an incoherent (generator, table) pair, i.e. the native fails WORSE than the reference and the guard is the only clean exit"),
            ("--sample-raser-persite", sample_raser_persite, true, "both claim the substitution factor. ✔ MEASURED 2026-12-26: with this guard lifted the native PANICS at the m·A compound obs-table coherence assert"),
            ("--sample-site-omega", sample_site_omega, true, "both claim the substitution factor. ✔ MEASURED 2026-12-26: with this guard lifted the native RUNS at exit 0"),
            ("--sample-mutsel", mutsel_wire.is_some(), true, "both claim the substitution factor. ✔ MEASURED 2026-12-26: with this guard lifted the native RUNS at exit 0"),
            ("--sample-mutsel-sites", mss_on, true, "both claim the substitution factor. ✔ MEASURED 2026-12-26: with this guard lifted the native RUNS at exit 0"),
            ("--sample-gy-omega", gy94_wire.is_some(), true, "both claim the substitution factor. ✔ MEASURED 2026-12-26: with this guard lifted the native RUNS at exit 0"),
            ("--branch-omega", branch_omega_on, true, "both claim the substitution factor. ✔ MEASURED 2026-12-26: with this guard lifted the native RUNS at exit 0"),
            ("--branch-site-omega", bso_on, true, "both claim the substitution factor. ✔ MEASURED 2026-12-26: with this guard lifted the native RUNS at exit 0"),
            ("--partition", partition_on, true, "both claim the substitution factor. ✔ MEASURED 2026-12-26: with this guard lifted the native RUNS at exit 0"),
            ("--sample-tkfdp", sample_tkfdp, true, "both claim the substitution factor. ✔ MEASURED 2026-12-26: with this guard lifted the native RUNS at exit 0"),
            ("--mixdom", mixdom || sample_mixdom, true, "both claim the substitution AND indel factors. ⚠ This arm is UNREACHABLE in practice and is kept for completeness: the `owns_indel` exclusivity check fires FIRST natively (MixDom claims the indel factor too), so a user sees that message, not this one"),
            ("--gamma", has_gamma, false, "the summed-out per-branch pairwise factorisation is single-class v1; a mixture ancestral density is deferred-by-name (the engine's `needs_trivial_mix` row asserts this at construction, previously as exit 101). ✔ MEASURED 2026-12-26: the reference RUNS it at exit 0, so this is a real capability gap"),
            ("--invariable", invariable, false, "the summed-out per-branch pairwise factorisation is single-class v1; a mixture ancestral density is deferred-by-name (the engine's `needs_trivial_mix` row asserts this at construction, previously as exit 101). ✔ MEASURED 2026-12-26: the reference RUNS it at exit 0, so this is a real capability gap"),
        ] {
            if active {
                if mirrored {
                    die(format!(
                        "--summed-out-msa × {flag} is refused by name: {why}. ✔ MEASURED 2026-12-26: the REFERENCE REFUSES this composition too — `validateLikelihoodOverrideOwnership` throws \"Likelihood factor 'substitution-felsenstein' has overrides registered by multiple terms\" — so this is a MIRROR, not a capability this binary lacks, and it is the better-worded tier (one named line against an uncaught Node stack trace). ⛔ The refusal is LOAD-BEARING, not decorative: with it lifted this binary RUNS most of these compositions at exit 0, i.e. it would emit a trajectory the reference cannot produce. {SUB_CLAIMANT_FIX}"
                    ));
                }
                die(format!(
                    "--summed-out-msa × {flag} is refused by name: {why}. Deferred-by-name. ⛔ Unlike its mirrored siblings this one IS funded work under D-C: the REFERENCE RUNS it (MEASURED 2026-12-26, exit 0), so this binary is the narrower tier here. {SUB_CLAIMANT_FIX}"
                ));
            }
        }
    }
    // ★ B2-d — `--sample-tkfdp` × a folded rate mixture (`--gamma K≥2` / `--invariable`).  TKF-DP owns the
    // substitution factor and its cap-2 site classes ARE the mixture, so a composed +Γ/+I double-counts.
    // Measured: `--sample-tkfdp` alone completes, and adding `--gamma 4` DOES NOT TERMINATE (>90 s at 5
    // iterations) on either tier.  The engine now refuses via the new `tkfdp` OWNER_CAPS row
    // (`needs_trivial_mix`); this is the clean exit-1 form of that assert.  TS declares no `conflictsWith`
    // for tkfdp, so this is the engine's own scope limit (named), not a TS mirror.
    if sample_tkfdp && (has_gamma || invariable) {
        die("--sample-tkfdp × --gamma/--invariable: TKF-DP owns the substitution factor and its cap-2 site classes ARE the mixture, so a folded +Γ/+I rate mixture would double-count (and does not terminate). Deferred-by-name. Drop --gamma/--invariable, or use a rate mixture without --sample-tkfdp.".to_string());
    }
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
    // (`fixed_topology` is bound ABOVE, before the mode2 wire — see the hoist note.)
    // Mode-2 (--time-tree) reparameterizes branch lengths as (node age × clock rate) ⇒ the Mode-1
    // branch-length + topology moves are INVALID (they write branchLength directly / don't re-key the
    // dated state); zero treeScale/branchSlide/pruneGraft/reattachMtm (the native Mode-1 move subset) —
    // the dated moves ride inside the Mode2Wire.  Alignment moves STAY (topology/length-preserving).
    // Cross-class effort weighting w_i = C_class·m_i — `c_align`/`c_topo`/`c_bl`/`c_param` are bound
    // near the top of this function (they are read by the owner/tree-prior term-op wires above); see the
    // CLASS MAP comment there.
    let eff_reattach_mtm = c_topo * if fixed_topology || electric_monk || time_tree { 0.0 } else { weight_spra_pendant_mtm };
    let eff_prune_graft = c_topo * if fixed_topology || time_tree { 0.0 } else { weight_spr };
    // S35 BMTR (batchReattachMTM, MT=116): a Mode-1 topology move — off in Mode-2 / fixed-topology /
    // Electric-Monk (like reattachMtm).  bmtr_reach 0 ⇒ ∞ (TS convention, whole reduced tree).
    let eff_batch_reattach = c_topo * if fixed_topology || electric_monk || time_tree { 0.0 } else { weight_batch_reattach };
    let bmtr_reach_eff = if bmtr_reach > 0.0 { bmtr_reach } else { f64::INFINITY };
    // ★★ S30 `--forward-memory-budget` — PORTED 2026-12-22, and the refusal that stood here is LIFTED.
    //
    // ⛔⛔ ITS STATED REASON WAS FALSE, and a shipped test had been proving the opposite: it said
    //    *"the linear-strip traceback's RNG order is not reproduced"*, while
    //    `ts/wasm/__test__/smide-linspace-wasm-parity.test.ts` (17/17 green) asserts in as many words
    //    that a seeded WASM traceback gives the EXACT SAME path + logProb as the TS
    //    `smideForwardTracebackLinearSpace`, drawing the two rngs IN LOCKSTEP.
    //
    // ★ WHAT THE PORT ACTUALLY NEEDED, once the real blocker was read off the reference: a finite
    //   budget is a different forward OBJECT, not a different traceback — `LinearSpaceBackedForward`
    //   THROWS on any interior (M/I/D) read — so the align kernel branches to the linear-space
    //   forward + traceback pair and never materialises the matrix.  ⚠ The reverse density is
    //   unaffected: `logAlignNodesProb` passes `scalarOnly: true` and reads only the normaliser.
    // ⚠ RUN-SCOPED, mirroring `mcmc-runner.ts`'s `setForwardMemoryBudget` + `finally` restore, rather
    //   than threaded through `align_nodes`' fourteen call sites — the reference's own shape.
    let eff_tree_scale = c_bl * if time_tree { 0.0 } else { weight_scale };
    let eff_branch_slide = c_bl * if time_tree { 0.0 } else { weight_slide };
    if (fixed_topology || electric_monk) && (weight_spra_pendant_mtm > 0.0 || (fixed_topology && weight_spr > 0.0)) {
        if !quiet {
            eprintln!("note: the active owner disables topology move(s) (reattachMtm{})", if fixed_topology { " + pruneGraft" } else { "" });
        }
    }
    // branch-site-ω / partition / C-mixture are fixed-ALIGNMENT; Electric Monk also disables realigning
    // (align) moves.  branch-ω + CAT keep alignment.
    // S34 RASER per-site: FIXED-alignment (column-keyed z) AND fixed-topology ⇒ zeroes all alignment +
    // topology + sliceBranch (= TS FIXED_ALIGNMENT_DISABLED_MOVES), keeps treeScale/branchSlide + its Gibbs.
    // Cluster I: `--sample-site-omega` joins BOTH lists for the SAME reason and with the SAME TS
    // precedent (`run-analysis.ts` siteOmegaDisabled = FIXED_ALIGNMENT_DISABLED_MOVES, zeroed + logged).
    // Before this, a DEFAULT `--sample-site-omega` run carried the default reattachMtm/alignBranch/
    // alignNode weights into the engine and hit a raw PANIC (exit 101) where TS zeroes them and runs.
    // `--sample-mutsel-sites` JOINS both lists as of Cluster H (see the comment where its old refusal
    // stood): TS gained the matching `FIXED_ALIGNMENT_DISABLED_MOVES` block, so mirroring the zeroing is
    // now the faithful behaviour and the bespoke refusal would wrongly reject a config TS runs.
    // (`fixed_alignment` is bound ABOVE, before the mode2 wire — see the hoist note.)
    // S38 (--branch-site-omega-moving): co-sample the alignment via alignBranch + alignNode (the born-only
    // column repair) — matches TS `bsKeepAlign = {alignBranch, alignNode}` (run-analysis.ts:394).  alignSubtree
    // stays OFF (the pre-existing gapped-codon AlignSubtree rewind crash; engine guard in engine/state.rs `EngineState` setup,
    // admits moving ⇒ alignBranch+alignNode only).  Topology stays fixed (fixed_topology includes bso_on).
    let bs_moving = bso_on && branch_site_omega_moving;
    // ★★ I-31: TKF-DP cap-2 PINNED-PAIR realign keeps **`alignBranch` ALONE** live, and the asymmetry with
    //    `bs_moving` just below (which keeps alignBranch AND alignNode) is MEASURED from the reference
    //    rather than chosen: `run-analysis.ts:286-287` is
    //        const keepAlignBranch = !!opts.tkfdpRealign;
    //        ... tkfdpDisabled.filter((k) => !(keepAlignBranch && k === 'alignBranch') && ...)
    //    i.e. exactly ONE move comes off the disable list.  ⇒ the native's scope is the reference's.
    // ⚠⚠ IT MUST SIT BEFORE THE `fixed_alignment` ARM, and the first version of this wiring did not:
    //    `--sample-tkfdp` sets `fixed_alignment`, so that arm zeroed the weight first and the engine arm —
    //    though reachable — never saw a nonzero alignBranch.  ✔ MEASURED: a `--tkfdp-realign` run printed
    //    "the active owner disables the realigning moves" and was indistinguishable from one without the
    //    flag.  A capability can be fully wired in the engine and still inert because the CLI zeroed its
    //    weight upstream.
    let tkfdp_pinned_realign = sample_tkfdp && tkfdp_realign;
    let (eff_align_branch, eff_align_node, eff_align_subtree) = if tkfdp_pinned_realign {
        if (weight_node > 0.0 || weight_align > 0.0) && !quiet {
            eprintln!("note: --tkfdp-realign keeps alignBranch live (the pinned-pair span); alignNode/alignSubtree stay disabled, as on the reference");
        }
        (c_align * weight_branch, 0.0, 0.0)
    } else if bs_moving {
        (c_align * weight_branch, c_align * weight_node, 0.0)
    } else if fixed_alignment {
        if weight_branch > 0.0 || weight_node > 0.0 || weight_align > 0.0 {
            if !quiet {
                eprintln!("note: the active owner disables the realigning moves (alignBranch/alignNode/alignSubtree); branch-length scaling stays");
            }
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
    // ★ BATCH G: `slice_branch_owner.is_some()` is the DERIVED owner-zeroing (see the long note above
    // the `owner_flags` table).  It subsumes the `fixed_alignment` term for every owner and additionally
    // covers the three that keep the alignment live (cat / raser / mixdom), which used to reach the
    // engine's `OWNER_CAPS` assert as a raw exit-101 panic while TS zeroed the move and ran.
    let eff_slice_branch = c_bl
        * if time_tree || fixed_alignment || slice_branch_owner.is_some() { 0.0 } else { weight_slice_branch };
    // ── #188 — the GRACEFUL CLI MIRROR of the engine's `total > 0.0` move-selection guard, for the half
    // of TS's predicate the CLI can decide with CERTAINTY and without restating the term-operator pool.
    //
    // TS refuses a non-positive-or-NaN move-weight total in the runner (`mcmc-runner.ts`:4318-4323,
    // `if (!(totalWeight > 0)) throw "...at least one move weight must be > 0 and none may be NaN"`).
    // The native engine now asserts the same predicate at the one site that computes the normalizer
    // (`engine/state.rs`, the `let total` binding) — that is the authoritative, drift-proof guard, since
    // `total` is `builtins + Σ(term-op pool)` and only the engine holds the pool.  The CLI deliberately
    // does NOT restate that sum: the ~87 term-op weights are wired at ~87 separate sites, and a
    // hand-maintained second copy of the normalizer is precisely the drift class this project keeps
    // killing (it would also go WRONG in the unsound direction — refusing a run the engine accepts).
    //
    // What the CLI CAN decide with certainty is NON-FINITENESS, because a single NaN addend poisons the
    // whole sum no matter what the rest of the pool contains: if any effective BUILTIN weight or any
    // C_class share is NaN then `total` is NaN, full stop.  That is worth mirroring here rather than
    // leaving to the assert, because the NaN route is the one that does NOT currently fail loudly —
    // MEASURED, `--weight-scale nan --sample-indel` exited 0 having spent 40/40 iterations on the
    // fall-through term-op with zero builtins proposed (a NaN `sel` makes every prefix comparison false,
    // and a non-empty pool let the fall-through `unwrap` succeed), where TS exits 1.
    //
    // ±∞ is deliberately NOT refused: TS's `!(totalWeight > 0)` is FALSE for `+∞`, so TS runs it, and
    // refusing here would be a narrowing of the reference rather than a mirror of it.
    //
    // ⚠ SCOPE — the CLASS shares are deliberately NOT screened here, and that is a MEASURED decision,
    // not an omission.  TS does not refuse a non-finite `--class-weight-*`; it DROPS it to 1 through an
    // explicit `Number.isFinite` filter (`run-analysis.ts`:1637), measured on the TS CLI as exit 0 with
    // a normal chain.  Refusing it would make the native stricter than the reference, so instead the
    // four shares are normalised to 1 where they are bound (see the `finite_or_one` note up there) —
    // after which they CANNOT be non-finite and there is nothing left for this screen to catch.
    //
    // A NaN on a term-op-only weight flag (e.g. `--weight-gtr-freq nan`) is NOT visible here and falls
    // to the engine assert, which names the condition and the fix.
    {
        // The effective builtin weights, as fed to the engine (every one is `C_class · m_i`, so this
        // also catches a NaN raw weight on any builtin flag).
        let builtins = [
            ("--weight-align", eff_align_subtree), ("--weight-branch", eff_align_branch),
            ("--weight-node", eff_align_node), ("--weight-spra", eff_spra),
            ("--weight-spr", eff_prune_graft), ("--weight-nnia", eff_nnia), ("--weight-nni", eff_nni),
            ("--weight-scale", eff_tree_scale), ("--weight-slide", eff_branch_slide),
            ("--weight-slice-branch", eff_slice_branch), ("--weight-slide-node", eff_slide_node),
            ("--weight-slide-node-align", eff_slide_node_align),
            ("--weight-spra-pendant-mtm", eff_reattach_mtm),
            ("--weight-batch-reattach", eff_batch_reattach),
            ("--weight-timevalid-slide-mtm", eff_tv_slide_mtm), ("--weight-timevalid-slide", eff_tv_slide),
        ];
        if let Some((flag, _)) = builtins.into_iter().find(|&(_, w)| w.is_nan()) {
            die(format!(
                "{flag} is NaN: total move weight must be a positive finite number and no move weight \
                 may be NaN (a NaN weight poisons the move-selection normalizer, so no move can be \
                 drawn).  Pass a finite value."
            ));
        }
    }
    // T2.6 / B3: RASER (global ν/α) × EVERY topology mover (Mode-1 reattachMtm / pruneGraft / nni /
    // nniAlign / SPRA / slideNode / slideNodeAlign / batchReattach AND Mode-2 dated topology) is wired.
    // The realign proposal peels the base-A `scorer_table` — the DUAL of the m·A weight table — plus the
    // Class-E RASER owner-prior fold.  NOTHING is refused for this owner any more:
    //   * `batchReattach` was lifted in B3 step 2 (both of B2-a's panics were ONE obs-table crossing at the
    //     two call sites Cluster D's newtype did not reach; a `ProposalSpace` made it a compile error);
    //   * Mode-2 dated topology is lifted in B3 step 5.  Its blocker was a one-ULP derived-branch-length
    //     difference recorded as RASER's, which it is NOT — it reproduces on a PLAIN `--time-tree` chain
    //     with no owner (`time_valid_slide_move`'s accept arm re-derived every branch length from
    //     (times, rates), which TS does not do).  Fixed in the engine; see that arm.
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
        // ★★ 2026-12-23 — THE TABLE IS NOW TS's `mwInitial`, IN TS's ORDER.  It tracked only nine
        //    moves, and `parse_adapt` iterates it to build `active`, so the ORDER here IS the
        //    reference's `mwInitial` iteration order and the per-class grouping below is TS's
        //    `mwByClass` insertion order.  The nine were already TS's order RESTRICTED to them; the
        //    eight added here are inserted at their own `mwInitial` positions, so the restriction
        //    property still holds and a future addition has one obviously-right place to go.
        //    ⚠ `alignBranchFull` / `alignNodeFull` sit between `alignNode` and `pruneGraftAlign` in
        //    TS's list and are deliberately ABSENT: MEASURED unreachable (`?? 0`, no CLI flag on
        //    either tier) ⇒ `mwActive` always filters them out ⇒ they can never enter a class total.
        let tracked: [(u8, f64, f64, f64); 17] = [
            (7, weight_align, c_align, eff_align_subtree),               // alignSubtree
            (5, weight_branch, c_align, eff_align_branch),               // alignBranch
            (6, weight_node, c_align, eff_align_node),                   // alignNode
            (95, weight_spra, c_topo, eff_spra),                         // pruneGraftAlign
            (8, weight_spr, c_topo, eff_prune_graft),                    // pruneGraft
            (11, weight_nnia, c_topo, eff_nnia),                         // nniAlign
            (10, weight_nni, c_topo, eff_nni),                           // nni
            (118, weight_cat_topology, c_topo, c_topo * weight_cat_topology), // tkfdpTopology (CAT half)
            (0, weight_scale, c_bl, eff_tree_scale),                     // treeScale
            (1, weight_slide, c_bl, eff_branch_slide),                   // branchSlide
            (98, weight_slice_branch, c_bl, eff_slice_branch),           // sliceBranch
            (96, weight_slide_node, c_topo, eff_slide_node),             // slideNode
            (97, weight_slide_node_align, c_topo, eff_slide_node_align), // slideNodeAlign
            (9, weight_spra_pendant_mtm, c_topo, eff_reattach_mtm),      // reattachMtm
            (116, weight_batch_reattach, c_topo, eff_batch_reattach),    // batchReattach
            // ★★ THE DATED PAIR — TRACKED 2026-12-25, at their own `mwInitial` positions (LAST, Mtm
            //    before slide).  ⚠ Unlike every Mode-1 row above, `eff_tv_*` is the OWNER-ZEROED RAW and
            //    is NOT already C-multiplied — the C is applied where the mode2 wire is written
            //    (`w_time_valid_slide = class_weight_topology * eff_tv_slide`), so the EFFECTIVE column
            //    has to multiply it here too or the controller's class totals would be off by C.
            (54, weight_timevalid_slide_mtm, c_topo, c_topo * eff_tv_slide_mtm), // timeValidSlideMtm
            (55, weight_timevalid_slide, c_topo, c_topo * eff_tv_slide),         // timeValidSlide
        ];
        // ★ 2026-11-01 — THE UNTRACKED-MOVE REFUSAL.  TS's `mwInitial` (mcmc-runner.ts:4347) lists
        // NINETEEN move types and `reweightMovesByESJD` renormalises WITHIN EACH CLASS over the full
        // active membership, so a nonzero weight on a move the native's 9-entry `tracked` table omits
        // makes the per-class denominators diverge from TS at the FIRST adapt interval.  MEASURED (500
        // iters, `--adapt-weights --adapt-weights-interval 100`): `--weight-slide-node 2` diverges at
        // trace iteration 114, `--weight-spra 2` at 104, `--weight-slice-branch 2` at 101,
        // `--weight-batch-reattach 2` at 127 — each `-o` DIFFERENT, each non-vacuous (TS reports e.g.
        // "SlideNode 15/63" and "Adapted move-mix weights: SlideNode 9.1% → 5.5%").  WITHOUT
        // `--adapt-weights` all four are byte-identical, and `--adapt-weights` at DEFAULT weights is
        // byte-identical (every untracked move defaults to weight 0) — which is exactly why no existing
        // gate saw this.
        //
        // Extending the table needs `engine/adapt.rs adapt_move_class` + `parse_adapt`'s selection order
        // to carry the missing codes — a real increment.  Until then the combination is refused BY NAME.
        // The predicate is DERIVED from the EFFECTIVE weights the run will actually use (so a move the
        // owner/Mode-2 forcing already zeroed does not trip it) and is checked against the SAME `tracked`
        // table, so the two cannot drift: adding a code to `tracked` removes it from this list.
        // ⚠ WHAT REMAINS REFUSED, and it is a WIRE boundary rather than an oversight: the two DATED
        // topology movers are Mode-2 builtins carried on the `mode2_json` wire, not in the engine's
        // Mode-1 `x5` weight set that `EngineState::new` hands to `parse_adapt`.  Adapting them needs
        // the Mode-2 weights to reach that array, which is a different increment.  ★ The TKF-DP half
        // of `tkfdpTopology` needs no row here: `--weight-tkfdp-topology > 0` is already refused
        // upstream by its own port row, so only the CAT half can be nonzero at code 118.
        // ★★ THE UNTRACKED-MOVE REFUSAL IS RETIRED (2026-12-25) — `tracked` is now TS's full
        //    REACHABLE `mwInitial`, so there is no move left for it to name.  It stood on a true
        //    mechanism (the dated pair's weights are carried on the `mode2_json` wire, not in the
        //    Mode-1 `x5` set) and the fix is to cross that boundary: `EngineState::new` reads them off
        //    the parsed `Mode2State` into the `parse_adapt` array, `adapt_move_class` files them as
        //    TOPOLOGY (the registry's answer, EVALUATED), and `set_move_weight` writes the re-tuned
        //    weight back to the Mode-2 state the selection actually reads.
        //    ⚠ `alignBranchFull` / `alignNodeFull` remain the only `mwInitial` members absent, and they
        //    are MEASURED UNREACHABLE (`?? 0`, no CLI flag on either tier) ⇒ `mwActive` always filters
        //    them out ⇒ they can never enter a class total.  So "the table is the reference's full
        //    membership" is true of every move either tier can propose.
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
    // --indel-kappa-max: refuse an inconsistent config where the model's INITIAL κ=λ/μ already violates the
    // U(0,k) bound (the start state is out of support ⇒ −∞ prior).  TS NaN-crashes on this config (a
    // pre-existing robustness gap — ts/moves/core-moves.ts branchSlide hits (finite)−(−∞) before any κ-slide
    // can move κ into support); the native refuses cleanly, faithful to TS's support-rejection INTENT and
    // more robust.  Valid configs (κ_init < k) run byte-identically to TS.  Raise k, or adjust λ/μ.
    if sample_indel {
        let kappa_init = if init_mu > 0.0 { init_lambda / init_mu } else { f64::INFINITY };
        if kappa_init >= indel_kappa_max {
            die(format!(
                "--indel-kappa-max {indel_kappa_max}: the model's initial indel ratio κ=λ/μ={kappa_init:.6} \
                 is already ≥ the U(0,{indel_kappa_max}) prior bound, so the initial state is out of support. \
                 Raise --indel-kappa-max above {kappa_init:.6}, or lower λ relative to μ."
            ));
        }
    }
    let align_aux_uniform = summed_out_msa && align_aux.as_str() == "uniform";
    // `--nn-log-trajectories` preconditions, both the reference's (`ts/cli/evolmoves.ts:989,999`).
    //
    // ⛔ REFUSE on a multi-chain path: the logger has no per-chain sink, so a replica or
    // multi-family run would either write nothing or MIX trajectories across chains, and a
    // zero-row file is indistinguishable from a working one.
    // ⚠ The reference's third disjunct, its multi-chain ASDSF stop (`useAsdsf`), is UNREACHABLE
    // here — bare `--auto` is refused natively, `--auto --target-ess` and `--replica --auto` both
    // leave it false — so the two that remain are the two that can fire.
    if nn_log_trajectories.is_some() && (replica || !families.is_empty()) {
        die("--nn-log-trajectories is single-chain only — not compatible with --replica or \
             --families. Use --target-ess for a single-chain hands-free stop."
            .to_string());
    }
    // ⚠ WARN, not refuse — the reference's choice, and the right one: the uniform policy has no
    // per-candidate selection logits, so the run is legitimate and simply records nothing.  Saying
    // so beats a silently empty file.
    if nn_log_trajectories.is_some() && reattach_attach.as_str() == "uniform" && !quiet {
        eprintln!(
            "Warning: --nn-log-trajectories with --reattach-attach uniform records NO rows \
             (only the likelihood-weighted attachment policy has per-candidate selection logits to log)."
        );
    }
    let record_attach_selections = nn_log_trajectories.is_some();
    let record_move_obs = diagnostics_json.is_some();
    let mut cfg = NativeRunConfig {
        record_attach_selections,
        record_move_obs,
        // loadModel: a dense model file's own λ/μ/r (TS params.indel); else the built-in defaults.
        lambda: init_lambda, mu: init_mu, r: init_r, seed, n: iterations,
        w_tree_scale: eff_tree_scale, w_branch_slide: eff_branch_slide, w_align_branch: eff_align_branch,
        w_align_node: eff_align_node, w_align_subtree: eff_align_subtree, w_prune_graft: eff_prune_graft,
        w_reattach_mtm: eff_reattach_mtm,
        reattach_attach_beta: eff_attach_beta,
        w_nni: eff_nni, w_nni_align: eff_nnia, subtree_expansion_prob: expansion_prob,
        w_prune_graft_align: eff_spra, w_slice_branch: eff_slice_branch,
        w_slide_node: eff_slide_node, w_slide_node_align: eff_slide_node_align,
        // S30 envelopes + S31 move-tuning + S35 BMTR (defaults = TS options-spec ⇒ byte-identical).
        band_width, local_envelope, minimal_realign_envelope,
        forward_memory_budget: if forward_memory_budget.is_finite() { Some(forward_memory_budget) } else { None },
        time_grid: time_grid.clone(),
        realign_only_when_necessary: !no_realign_only_when_necessary, // TS --no-realign-only-when-necessary negation
        realign_branch_pick: realign_branch_pick.clone(),
        scale_bound, max_internal_seq_len_ratio, max_seq_length, max_branch_length,
        pendant_tries, pendant_sigma, slide_reach, slide_decay, slice_width, slice_steps,
        w_batch_reattach: eff_batch_reattach,
        // `\secref{cat-topology}` tkfdpTopology.  TS zeroes it with the rest of the CAT-disabled topology
        // set and then RE-ENABLES it from this flag (`run-analysis.ts`, `if (wCatTopo > 0)
        // moveWeights.tkfdpTopology = wCatTopo`), so the forcing above does not reach it and the flag is
        // the only thing that turns it on.  Refused above unless --sample-cat.
        //
        // ⛔⛔ `c_topo` IS LOAD-BEARING AND ITS ABSENCE IS INVISIBLE TO EVERY VALUE-LEVEL CHECK.
        // tkfdpTopology is a TOPOLOGY-class move, so the reference's `classWeightOf('tkfdpTopology')`
        // multiplies it by `--class-weight-topology`, which DEFAULTS TO 3 — the native convention is to
        // pre-multiply at the config boundary.  ✔ MEASURED without it: the move proposed 24 of 120
        // iterations (= 4/(4+11+2+3), its raw share) where the reference selects it ~47 times
        // (= 12/(12+11+2+3)), so the two tiers drew DIFFERENT MOVES and every later draw was re-mapped.
        // The move body was correct throughout; the divergence was entirely in the selection weight.
        w_tkfdp_topology: c_topo * weight_cat_topology,
        bmtr_defer_pendant,
        bmtr_candidates, bmtr_external: bmtr_external.clone(),
        bmtr_reach: bmtr_reach_eff, bmtr_realign: !bmtr_no_realign, bmtr_beta: reattach_attach_beta,
        indel_prior_h: indel_h, indel_kappa_max, w_indel_kappa: c_param * weight_indel_kappa, w_indel_rate: c_param * weight_indel_rate,
        w_indel_r: c_param * weight_indel_r, bl_prior_rate,
        beta_power, // F4.4 betaPower (--beta-power, default 1.0 ⇒ untempered); the chain targets p(D|θ)^β·p(θ)
        temperature_sub: 1.0, temperature_indel: 1.0, // C2b: untempered single-chain template (the --replica driver clones this + overrides per rung)
        final_target_sub, // T2.2 --final-target: the dense swap TARGET q/pi (None ⇒ byte-identical plain -m run)
        summed_out_model: summed_out_model_code,
        align_aux_uniform, // CO-5 S40 --summed-out-msa (None ⇒ byte-identical)
        w_resample_ancestral: if summed_out_msa { 1.0 } else { 0.0 }, // the resampleAncestral MH op weight (TS term default 1)
        // §A2 INC-4: the standalone ancestral onHistoryProposed hook is NOT a CLI flag on either tier
        // (the reference reaches it only by composing the term in a library driver), so the native CLI
        // leaves it off.  The field exists so the capability has a config-boundary entry point at all.
        ancestral_onhp: false, record_state_keys: false, // W5-18: a test-tier instrument; the CLI never records lumped keys
        record_proposals: false, // W5-57: likewise a test-tier instrument; the CLI never records proposals
        adapt_json, // CO-5 S37 --adapt-weights (empty ⇒ absent ⇒ byte-identical)
        has_gamma, gamma_k: gamma, w_gamma_alpha: c_param * weight_gamma_alpha, gamma_alpha_sigma: 0.3, gamma_alpha_prior_rate: 1.0,
        has_invariable: invariable, w_pinv: c_param * weight_pinv, p_inv_sigma: 0.5, beta_a: 1.0, beta_b: 1.0,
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
        record_trace: trace.is_some() || rate4site || sample_histories.is_some() || samples.is_some() || auto_burn_in,
        thinning,
        burn_in,
        // A2 --target-ess single-chain ESS stop (None ⇒ full -n, byte-identical).
        target_ess,
        ess_metric: ess_metric.clone(),
        ess_check_interval: eff_ess_check_interval,
        ess_min_samples: 50, // TS runMCMC essMinSamples ?? 50 (run-analysis exposes no flag)
        // §A2 gaps-as-missing ⇒ run_mcmc_native builds the IUPAC obs-table from `alphabet`.
        // ★ PORT-DEBT **A-4 (ingestGapsAsMissing) CLOSED (2026-12-21)**: this read `electric_monk`,
        // re-deciding from the FLAG what the plugin registry already DECLARES.  The reference derives
        // it (`ingestGapsAsMissingActive(opts)`, `ts/evolbrew/build-run.ts`), so the hardcoding was a
        // native-only second source of truth: a SECOND plugin declaring `ingestGapsAsMissing` would be
        // honoured there and silently ignored here.  ⚠ Byte-neutral TODAY by construction — ✔ MEASURED,
        // `electric-monk` is the ONLY declarer, so the derived set is exactly `{electric_monk}` — which
        // is precisely why it was safe to fix before a second declarer made it a wrong answer.
        gaps_as_missing: gaps_as_missing_active,
        // ★ 2026-10-28 sweep — an IUPAC degenerate code (or a leniently-decoded unknown character) in the
        // input now decodes to an EXTENDED-alphabet index (it used to drop the whole row ⇒ a silent
        // zero-homology MSA), so the peel needs the matching CSR expansion table.  False for
        // canonical-residue input ⇒ the legacy empty table ⇒ byte-identical.
        // ⛔⛔ The UNION over the collection, not the primary's bit.  ✔ MEASURED: a clean primary
        // plus a `--families` member carrying one IUPAC `X` installed the LEGACY identity table
        // while that family's parse emitted an EXTENDED index, so the leaf fill addressed a row the
        // table has no entry for and the chain hit `NaN logAccept` — exit 101, where the reference
        // runs the same input at exit 0.  Swapping the two files is clean, because the IUPAC table
        // is a strict WIDENING of the identity one; that asymmetry is what identified the mechanism.
        // ★ The families are parsed ABOVE rather than inside the driver precisely so this bit can
        // reach `extended_leaf_obs_uncomposed_owner` below — widening only the driver's own table
        // would leave that capability refusal reading the primary alone.
        // ⛔ NOT CLI-reachable: the branch-length-bin projection is a FLUX-GATE instrument, not a
        //    chain-defining option — it changes only what the lumped-state TRACE records.  Exposing
        //    a flag would put a readout knob in the manifest's binding surface for no user.
        state_key_branch_bin_edges: Vec::new(),
        extended_obs: parsed.uses_extended || families_extended,
        alphabet: alphabet.clone(),
        // §I3 — set by the resume path below; None/0 ⇒ a fresh run (byte-identical).
        resume_rng_hex: None,
        resume_iter: 0,
        // §I3b — set by the `--sample-indel` / `--gamma`/`--invariable` / `--gtr` resume path below.
        resume_indel_sigma: None,
        resume_indel_window: None,
        resume_sub_mix: None,
        resume_gtr: None,
        resume_extra: None,
        resume_adapt: None,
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
    // mutsel-sites via recompute_cur_ll) + MixDom (resume_mixdom) are all resumable.  Still refused:
    // partition / C-mixture / MixFrag / trait / electric-monk, plus (Batch C) the three owners with NO
    // restore path at all — RASER-per-site / TKF-DP / summed-out-MSA.
    // Mode-2 (--time-tree) is resumable for the SIMPLE tree priors (coalescent / yule / birth-death /
    // growth / FBD / BDSKY / BDSIR / PhyDyn / EpiInf): `Mode2ResumeState` round-trips their drifted,
    // all-finite state (ages + clock rates + root + FBD-SA set + sampled scalars/vectors), and their
    // slides carry an isBurnIn guard ⇒ no σ-adaptation at burnIn=0 to carry.  Still refused: --partition
    // / C-mixture / MixFrag / trait / electric-monk / --sample-raser-persite / --sample-tkfdp /
    // --summed-out-msa, AND the STRUCTURED Mode-2 priors --bdmm / --masco / --seir-phydyn (whose per-deme sampled params are NOT captured and whose slides DO adapt at iter 99
    // — deferred-by-name).  (Mode-2 × a substitution OWNER or trait mis-scores under the folded/owner
    // rescore and stays refused via those terms.)
    // ★ The OWNER half of this predicate is DERIVED from the engine's declarative capability table
    // (`OWNER_CAPS.captured_in_snapshot`) instead of being a hand-maintained list of owner names.  The
    // hand list had drifted: it ADMITTED `--sample-raser-persite`, `--sample-tkfdp` and `--summed-out-msa`,
    // none of which has a `resume_*` restore path at all — so a resume silently re-initialised the ν-class
    // z-map + weights / the cap-2 partition + Potts H + α_Z / the ancestral overlay while continuing the
    // rng stream, i.e. continued a DIFFERENT chain than the one checkpointed (and the run-identity
    // fingerprint below does not mention those flags either, so the mismatch was invisible).  Adding an
    // owner now forces an answer on its row; this site needs no edit.
    // ★ 2026-10-28 sweep — the OWNER-CAPABILITY refusals the engine asserts on, MIRRORED here as a
    // graceful `die()` (exit 1 with the row's own message) instead of an engine `panic!` (exit 101).
    // DERIVED from `OWNER_CAPS` (the same table `EngineState::new` checks), so a `false` capability bit
    // cannot exist without its CLI mirror.  Measured instance: `--sample-cmixture --time-tree
    // --weight-timevalid-slide 5` exited 101 carrying an already-correctly-worded deferral.
    if let Some(msg) = evolmoves::engine::owner_caps_refusal(&cfg) {
        die(msg.to_string());
    }
    // ★ 2026-10-29 — `--electric-monk` gaps-as-missing × a substitution OWNER, DERIVED from
    // `OwnerCaps::composes_with_extended_obs` instead of the 13-term hand OR-list that used to sit up
    // near the other electric-monk checks.  That list had drifted BOTH WAYS: it OMITTED
    // `--sample-raser-persite`, so the composition reached the kernel and PANICKED (exit 101,
    // "Felsenstein leaf fill: observed symbol 14 is outside the observation table (covers 0..4)") while
    // every sibling owner got a graceful exit 1 — and it REFUSED `--sample-cat` and `--partition`, which
    // MEASURE byte-identical native == TS on `-o` AND `--trace`, gapped AND gapless, so those two are now
    // ALLOWED (their per-class generator is a single A×A Q, not a C·A replication).
    //
    // ⚠ STILL DELIBERATELY OVER-BROAD, DECLARED (see the row doc): `--sample-raser` /
    // `--sample-raser-persite` are byte-identical native == TS on GAPLESS input, and fail only when the
    // fixed alignment actually contains a gap.  Narrowing to "a gap was decoded" needs the
    // gaps-as-missing parse to report whether it emitted a wildcard — a named follow-up.
    // ★ 2026-10-29 — TWO PRODUCERS of extended observation indices, TWO DERIVED GUARDS.  Both install
    // the same `ObsTable::iupac`, so one shared bit looked right — but merging them NARROWED a passing
    // config: `native-cli-tkfdp`'s fixture uses `*` internal-node placeholder rows, which set
    // `uses_extended`, and `--sample-tkfdp` works there while being correctly refused under
    // `--electric-monk`.  The row doc records the measurement for each.
    if cfg.gaps_as_missing {
        if let Some(flag) = evolmoves::engine::gaps_as_missing_uncomposed_owner(&cfg) {
            die(format!(
                "--electric-monk gaps-as-missing wildcards composed with {flag} is deferred-by-name: that owner's substitution peel runs over an m·A COMPOUND alphabet (the RASER \
             rate-class ⊗ residue tensor), and the extended observation table is built over the BASE \
             alphabet, so the Felsenstein leaf fill would index outside it. ✔ MEASURED: lifting this \
             guard on a GAPPED fixture PANICS, and the reference crashes on the same input \
             (`BranchSliding returned NaN logAccept` at iteration 0) while running clean without \
             --electric-monk ⇒ the composition is broken on BOTH tiers and the native is the better \
             one. ⛔ A PROFILE mixture is NOT covered by this reason: B3's `rederive_blocks` derives \
             the table at `peel_blocks()`, so --sample-cmixture is byte-identical and is NOT refused. --electric-monk composes with a single-class model, --gtr, the folded rate mixture (--gamma / --invariable), --sample-cat and --partition."
            ));
        }
    }
    // ⚠ Captured HERE, before `cfg` is moved into the run, because the `--rate4site` readout
    //   below must build the SAME obs table the engine does — `gaps_as_missing || extended_obs`.
    let r4s_extended_obs: bool = cfg.extended_obs;
    if cfg.extended_obs {
        if let Some(flag) = evolmoves::engine::extended_leaf_obs_uncomposed_owner(&cfg) {
            die(format!(
                "an EXTENDED observed residue in the input (an IUPAC degenerate code, or a `*` placeholder) composed with {flag} is deferred-by-name: that owner's substitution peel runs over the m·A COMPOUND alphabet while the observation table is built over the BASE alphabet, so the Felsenstein leaf fill would index outside it (it previously PANICKED). Use canonical residues with this owner, or drop the owner."
            ));
        }
    }
    // ★★ PORTED 2026-12-27 (port-debt I-21) — this guard's MEMBERSHIP IS NOW EMPTY and the block is
    //    unreachable from every shipped configuration.  `--trait-ctmc` composes with `--mixdom`,
    //    `--sample-mixdom` and `--summed-out-msa`, byte-identically to the reference on 10 cross-tier
    //    cuts, so the sentence this used to print is FALSE for every owner.
    // ⛔ It is KEPT rather than deleted because it is the graceful CLI mirror of a LIVE engine assert
    //    (`check_owner_caps` still reads `composes_with_trait`), and a future both-factor owner whose
    //    target genuinely cannot carry the additive trait term must be refused by name rather than
    //    emitting a trajectory the reference cannot produce.  The empty membership is PINNED by
    //    `declared_trait_composition_matches_the_target_shapes`, so setting a row `false` again is a
    //    visible, measured decision.
    // ✔ The guard that now protects the SHAPE of the defect is
    //    `every_both_factor_owner_has_an_arm_in_chain_target`: a both-factor owner with no dispatch arm
    //    falls through to `engine_likelihood`, and the first accepted term-op outside its two factors
    //    then CLOBBERS `cur_ll` with the base additive sum — which is exactly what I-21 measured.
if !cfg.trait_json.is_empty() {
        if let Some(flag) = evolmoves::engine::trait_uncomposed_owner(&cfg) {
            die(format!(
                "--trait-ctmc composed with {flag} is refused: that owner REPLACES both likelihood factors and its carried target cannot carry the additive trait term, so the trait factor would be silently dropped from the carried likelihood and then overwritten by the trait parameter moves. NOTE: no owner is in this class today — the composition is PORTED for --mixdom / --sample-mixdom / --summed-out-msa (port-debt I-21); this guard exists so a FUTURE both-factor owner must declare composes_with_trait deliberately."
            ));
        }
    }
    let uncarried_resume_owner = evolmoves::engine::resume_uncarried_owner(&cfg);
    // ★ 2026-10-28 sweep — `--checkpoint/--resume × --adapt-weights` was UNFAITHFUL IN THE PERMISSIVE
    // DIRECTION: the native exited 0 with EMPTY stderr where the TS CLI refuses BY NAME.  And the refusal
    // is substantively RIGHT, not merely mirrored: `snapshot.rs Snapshot` has NO adapt field and
    // `NativeRunConfig` has no `resume_adapt`, so a resumed `--adapt-weights` chain would restart from the
    // TEMPLATE weights while the rng stream continues — i.e. not the chain that was checkpointed, exactly
    // the failure mode TS names.  Message is TS's verbatim.
    //
    // ⛔ PLAN CORRECTION (2026-10-29): the sibling item "`--checkpoint × --time-tree` is unfaithful-permissive,
    // mirror the TS refusal" is WRONG TO ACT ON.  The native Mode-2 checkpoint/resume is a SHIPPED,
    // DELIBERATELY GATED capability — `ts/__tests__/native-cli-resume-mode2.test.ts` ("C1 (I3b slice)")
    // proves straight == resume byte-identically for the constant coalescent AND the Yule prior, because
    // `Snapshot.mode2` captures the WHOLE drifted `Mode2State` (ages + clock rates + root + sampled prior
    // params).  Adding a refusal here would DELETE shipped, tested functionality to match a TS limitation —
    // a silent scope reduction.  The faithful-direction question is "should TS lift ITS refusal?", not
    // "should the native add one".  Recorded as a deliberate native SUPERSET.
    if (checkpoint.is_some() || resume.is_some()) && adapt_weights {
        die("--checkpoint / --resume is not compatible with --adapt-weights (move-weight adaptation is iteration-index-dependent, so a resumed run would not be bit-identical). This is a named deferred extension.".to_string());
    }
    // ★ 2026-11-01 — the SIBLING of the `--adapt-weights` refusal above, which was missing.  TS refuses
    // the same pair (`ts/cli/evolmoves.ts:1375`) for a reason that applies identically here: an
    // early-stop criterion makes the run length NON-DETERMINISTIC, so "resume for N more iterations"
    // does not define a chain.  `--auto` is already refused by name unconditionally, so only
    // `--target-ess` needs adding; the message is TS's, verbatim.  Measured before: native exit 0 where
    // TS exits 1.  (NB `target_ess` is also on the fingerprint DENY list — it is a per-invocation
    // control, exactly as TS treats it — so without this refusal a resume could silently change it.)
    if (checkpoint.is_some() || resume.is_some()) && target_ess.is_some() {
        die("--checkpoint / --resume is not compatible with --auto / --target-ess (their early-stop makes the run length non-deterministic).".to_string());
    }
    // ★★ W6.B `--checkpoint`/`--resume` MODEL COVERAGE — RE-MEASURED 2026-12-26 and NARROWED from
    // SEVEN refused members to FOUR.  Two things were wrong with what stood here.
    //
    // ⛔⛔ (1) THE MESSAGE NAMED `--partition` AND C-MIXTURE AS UNSUPPORTED, AND BOTH HAD BEEN
    // SUPPORTED FOR DAYS.  Phase 3's ADAPTATION CHANNEL flipped `captured_in_snapshot` to `true` for
    // `partition` / `cmixture` / `tkfdp` and the sentence a user reads was never moved — a Pattern-8
    // claim in the one place a reader cannot check against the code.  ⇒ the hand-maintained SUPPORTED
    // LIST is GONE: the message is now DERIVED from the conjunct that actually fires, so there is no
    // second list left to drift from the predicate.
    //
    // ⛔⛔ (2) THREE OF THE SEVEN MEMBERS WERE REFUSED FOR A BLOCKER THE GENERIC CHANNELS HAD ALREADY
    // DISCHARGED.  ✔ MEASURED with the guard lifted, at TWO cut points (straight-200 vs 100+100 AND
    // straight-400 vs 150+250), comparing `-o` AND the WHOLE checkpoint file:
    //
    //     --mixfrag (FIXED mixture)   SAME / SAME   ⇒ LIFTED (configuration rebuilt from argv, not state)
    //     --trait-ctmc                SAME / SAME   ⇒ LIFTED (`trait_model` is a checkpoint resident with
    //                                                BOTH a `sampled` and an `adapt` group; `trait.rate`
    //                                                moved 0.6843 → 4.3965 across the cut and the resumed
    //                                                chain reproduced it to the digit, so it is not vacuous)
    //     --electric-monk             SAME / SAME   ⇒ LIFTED (an indel-factor override owning no sampled
    //                                                slot; with realign + topology disabled the only
    //                                                drifting state is `history.branch_length`, which the
    //                                                snapshot already carries)
    //     --sample-mixfrag            SAME / DIFFERS ⇒ KEPT — see the reason on its arm below
    //
    // ★★ AND THE CUT POINT IS THE WHOLE FINDING FOR `--sample-mixfrag`: at 100+100 it is byte-identical
    // and at 150+250 it diverges, because the sampled mixture has not moved far enough at the earlier cut
    // for the missing carry to express itself.  ⇒ a resume gate written at ONE arbitrary cut can be GREEN
    // against a completely absent carry — the [[check-the-move-actually-fired]] trap relocated from the
    // move WEIGHT to the CUT POINT.
    //
    // ⚠ Lifting `--trait-ctmc` and `--electric-monk` makes the native a deliberate SUPERSET, which is the
    // disposition this file already records for `--checkpoint × --time-tree`: ✔ MEASURED, the REFERENCE
    // accepts both flags with `--checkpoint`, writes a checkpoint, exits 0 — and then DIES on `--resume`
    // with an uncaught Node exception (`traitCTMCTerm: no 'phylogeography.deme' leaf annotations on this
    // history`, and `CIGAR for child 0 (id A): child length 11 ≠ stored 10`).  Refusing what this tier does
    // correctly, to match a tier that writes an unresumable checkpoint at exit 0, would be a narrowing with
    // nothing behind it.
    // ★ `--sample-mixfrag` LIFTED 2026-12-26 — it was the LAST member of this refusal and the one
    //   row 16 of the W6.B burn-down sized S with the recipe written out.  The gap was STRUCTURAL,
    //   not arithmetic: MixFrag's state lived as FOUR loose `EngineState` fields, so there was no
    //   resident for `declare_checkpoint_residents!` to NAME, `capture_sampled_slots()` carried
    //   nothing for it, and a resume restarted the mixture from the start value while the rng stream
    //   continued.  `MixFragResident` (sampled / adapt / cfg) closes it; the slot is the reference's
    //   own `mixfrag.mixture`, packed `[r_1..r_F, w_1..w_F]` exactly as `mixtureToSlot` does.
    let resume_blocker: Option<(&'static str, &'static str)> =
        if masco || seir_phydyn {
            Some((if masco { "--masco" } else { "--seir-phydyn" },
                "a STRUCTURED dated tree prior. \u{2714} MEASURED with the guard lifted: the run completes on both legs and the resumed chain DIVERGES \u{2014} `mode2.node_times` (and, for --seir-phydyn, `clock_rates`) differ by up to 2.5e-2 / 3.7%, FAR above a ULP, while `rng_hex` is IDENTICAL, so the same draw count was consumed and the values diverged. \u{26a0} The reference refuses this pairing too (`--checkpoint / --resume does not yet support --time-tree`), so nothing is lost; the SIMPLE dated tree priors ARE supported and gated"))
        } else if bdmm {
            Some(("--bdmm",
                "a STRUCTURED dated tree prior. \u{26a0} Its straight-vs-resume comparison came back SAME and that evidence is VACUOUS, which is why the refusal stands: MEASURED, no `bdmm_*` field appears anywhere in the checkpoint and every tree-prior parameter in `mode2` is FROZEN across the cut, so what agreed was the DATED-TREE carry and not a BDMM-parameter carry. The reference refuses this pairing too"))
        } else if let Some(f) = uncarried_resume_owner {
            Some((f, "its latent state is not captured in the checkpoint snapshot, so a resume would silently restart it from the initial value"))
        } else {
            None
        };
    let resume_requested = checkpoint.is_some() || resume.is_some();
    if let Some((flag, why)) = resume_blocker.filter(|_| resume_requested) {
        die(format!("--checkpoint/--resume is refused for {flag}: {why}. THE REFERENCE REFUSES IT TOO, by name (`--checkpoint / --resume does not yet support --time-tree / dated tree priors`), so this is a MIRRORED refusal and NOT a capability this port is missing - MEASURED 2026-12-26 for all three surviving members. Every other model this binary runs IS resumable, including --mixfrag, --sample-mixfrag, --trait-ctmc, --electric-monk, --partition, --sample-cmixture, --sample-tkfdp, --sample-raser-persite and --time-tree with a SIMPLE tree prior."));
    }
    // (The run-identity fingerprint `run_fp` is DERIVED at the top of this function — see
    // `mcmc_run_fingerprint` — from the parsed `Cmd::Mcmc` minus a DENY list of per-invocation
    // controls, instead of the hand-written ALLOW-LIST `format!` that used to sit here.)
    // --resume: reload the snapshot, validate the fingerprint, and continue from its History + rng + iter.
    let parsed = if let Some(resume_path) = &resume {
        let txt = fs::read_to_string(resume_path).unwrap_or_else(|e| die(format!("--resume read {resume_path}: {e}")));
        let snap: Snapshot = serde_json::from_str(&txt).unwrap_or_else(|e| die(format!("--resume {resume_path}: corrupt snapshot ({e})")));
        // ★ W6.D-3 — the FORMAT check runs FIRST, before the fingerprint comparison below.
        //
        // ⛔ The ORDER is the deliverable, not the check.  A checkpoint from a build whose format moved
        //    will generally ALSO fail the fingerprint (it is the canonicalised deny-filtered
        //    `Cmd::Mcmc`, so any clap-surface change moves it), and whichever check runs first owns the
        //    diagnosis — so a version check placed after it is dead code for exactly the population it
        //    was written for, and the user is told "written for a different model/seed/weights", which
        //    is false.  Pinned by `rust/tests/resume_snapshot_version.rs`, which doctors BOTH fields and
        //    asserts the VERSION message wins.
        if let Some(msg) = crate::snapshot::snapshot_format_error(snap.version, resume_path) {
            die(msg);
        }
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
        // §I3b `--sample-cat` resume: restore the drifted DP state (run_mcmc_native re-scores via SubFactor::Cat).
        // ★ the GENERIC slot channel — carried as the serialised payload and routed back by NAME.
        cfg.resume_extra = snap.extra.as_ref().map(|v| v.to_string());
        cfg.resume_adapt = snap.adapt.as_ref().map(|v| v.to_string());
        // §I3b `--sample-raser` / `--sample-mutsel` resume: restore the drifted (ν,α) / (fitness,κ).
        // §I3b per-column OWNER resumes (run_mcmc_native re-scores via recompute_cur_ll).
        // §I3b `--mixdom`/`--sample-mixdom` resume (run_mcmc_native re-scores via the ordered forward).
        cfg.resume_mixdom = snap.mixdom.clone();
        // §I3b `--time-tree` resume: restore the DRIFTED dated state (ages/rates/root/SA-set + simple-prior
        // params) into the EngineState::new-built Mode2State; run_mcmc_native then re-derives branch lengths
        // from the restored ages/rates + re-scores (the Inf config fields come from the fresh construction).
        cfg.resume_mode2 = snap.mode2.clone();
        // A resumed History carries already-DECODED residue indices; `extended_obs` is set from the
        // original parse above (cfg is built before this branch), so the obs-table is unchanged.
        ParsedTreeMsa { history: snap.history, node_names: snap.node_names, uses_extended: parsed.uses_extended }
    } else {
        parsed
    };
    // ── OUTPUT RENDERING (TS `historyToStockholm(outputHistory, ext.alphabet)` + the
    // `--electric-monk` `restoreFixedLeafRows` fix-up).  TS ALWAYS renders against the EXTENDED observed
    // alphabet (base ++ IUPAC degenerate codes ++ wildcard), whose base prefix IS `alphabet` — so for
    // canonical-residue input this is byte-identical, and for degenerate input a decoded `N`/`X` prints as
    // `N`/`X` instead of the generic `*`.  Under gaps-as-missing every leaf row is then REPLACED by its
    // original input row (a fixed gap is a wildcard OBSERVATION internally and would otherwise print as a
    // residue, in the model alphabet's case).  ★ 2026-10-28 sweep: the native tier had neither half.
    let out_alphabet: Vec<String> = evolmoves::iupac::extended_observed_alphabet(&alphabet).alphabet;
    let fixed_leaf_rows: Option<rustc_hash::FxHashMap<String, String>> = if electric_monk {
        Some(rows.iter().map(|(n, r)| (n.clone(), r.clone())).collect())
    } else {
        None
    };
    let render = |data: &evolmoves::engine::HistoryData, gf: &[(String, String)]| -> String {
        let s = history_to_stockholm(data, &out_alphabet, &parsed.node_names, '-', '*', gf);
        match &fixed_leaf_rows {
            Some(m) => evolmoves::io::restore_fixed_leaf_rows(&s, m),
            None => s,
        }
    };
    // C2b: replica exchange (MC³) — intercept BEFORE the single-chain run.  Base-TKF92 v1 only;
    // the driver borrows `cfg` as the per-rung TEMPLATE (cloned per rung-block), so return early
    // before the single-chain path consumes `cfg`.
    if replica {
        if rungs == 0 { die("--rungs must be ≥ 1".into()); }
        if checkpoint.is_some() || resume.is_some() {
            // ⛔ MIRRORED, not a narrowing — ✔ MEASURED 2026-12-21: the reference refuses the SAME
            //    pairing ("--checkpoint / --resume is single-chain only (not --replica)"), so this is
            //    faithfulness rather than a port gap.  The old wording ("C2b v1; deferred-by-name")
            //    read as a native-only limitation and had the row classed `port`.
            die("--checkpoint / --resume is single-chain only (not --replica). The reference refuses the same pairing; a replica checkpoint would have to carry EVERY rung's state plus the swap rng, which neither tier does.".into());
        }
        // ★★ W6.B `--replica` × `--target-ess` — PORTED 2026-12-25, and the refusal that stood here
        //   asserted a FALSE fact about the other tier.  It read: *"the ESS stop has to interrupt a run
        //   mid-flight, but the replica driver advances in --swap-interval blocks, so stopping inside one
        //   leaves the rungs un-swapped"*.  ✔ The reference does no such thing: `ts/replica-mcmc.ts` puts
        //   the check in the OUTER swap loop AFTER the swap attempts, its own comment says *"Checked after
        //   each swap block"*, and the CLI prints that to the user — *"(checked after each swap block;
        //   still capped by -n / --max-seconds)"*.  MEASURED: a reference run at `--swap-interval 10`
        //   stops at iteration **60**, a block boundary.  See `replica::ReplicaEssStop`.
        //
        //   ⚠ `--target-ess` IMPLIES `--auto-burn-in` (the `auto_burn_in || target_ess.is_some()`
        //   rule above, ported from TS `autoBurn = (cfg.autoBurnIn || autoMode) && !useAsdsf`), so
        //   lifting this refusal alone would have made EVERY `--target-ess` replica run die on the
        //   `--auto-burn-in` refusal below instead — one refusal hiding behind another.  That member is
        //   lifted in the same change, and on its own merits: ✔ MEASURED, the reference HONOURS
        //   `--replica --auto-burn-in`, printing *"Auto burn-in: discarding first 3 of 60 thinned
        //   records (post-cut chain starts at iteration 4)"* and writing 57 trace rows from iteration 4
        //   against the no-flag control's 60 from iteration 1.  So classing it a NATIVE-ONLY readout
        //   *"with no reference behaviour under --replica"* was measurably false.
        let replica_ess_stop = target_ess.map(|t| crate::replica::ReplicaEssStop {
            target: t,
            // TS `essMetric: targetESS !== undefined ? essMetric : undefined` → `?? 'alignment'`; the
            // native clap default for `--ess-metric` is the same `"alignment"`, so this is the CLI value.
            metric: ess_metric.clone(),
            // TS `essCheckIntervalSamples: targetESS !== undefined ? diagnosticInterval : undefined`.
            check_interval: diagnostic_interval,
            // TS `config.essMinSamples ?? 50` — the reference exposes no CLI flag for it.
            min_samples: 50,
        });
        // ★ 2026-11-01 — THE REST OF THE READOUT FLAGS, which were SILENTLY DROPPED.  The `--replica`
        // branch writes `-o` and `return`s BEFORE every readout writer, so `--samples` (a TS flag TS DOES
        // honour under `--replica`, from the cold rung — measured: TS writes 200 lines / 20 records with
        // `#=GF NH` + `#=GF logL`, the native wrote NO FILE AT ALL and exited 0) plus the native-only
        // `--sample-histories` / `--move-stats` / `--trajectory-hash` / `--auto-burn-in` all vanished with
        // no diagnostic.  `run_replica_native` returns only the cold rung's FINAL HISTORY, not its thinned
        // trace, so emitting them needs the replica driver to surface a per-rung trace — a real increment.
        // Until then they are refused BY NAME rather than ignored.  (`--rate4site` writes nothing under
        // `--replica` on EITHER tier, so it is deliberately not in this list.)
        // ★ `--samples` is PORTED (2026-12-21) — the cold rung's `sampled_histories` now survive the
        //   driver, and ✔ the reference HONOURS it under `--replica` (measured: 40 lines at -n 40),
        //   so it was a D-C gap.  The rest stay refused: all three are NATIVE-ONLY flags with no
        //   reference behaviour to match, so porting them would be adding capability rather than
        //   restoring it — and `--trajectory-hash` additionally cannot just be concatenated, since a
        //   per-move running digest over N blocks is not the digest of one N-iteration chain.
        let dropped_readouts: Vec<&str> = [
            ("--sample-histories", sample_histories.is_some()),
            ("--move-stats", move_stats.is_some()),
            ("--trajectory-hash", trajectory_hash.is_some()),
            // ⛔ `--auto-burn-in` was HERE, classed "NATIVE-ONLY … with no reference behaviour under
            //    --replica".  ✔ MEASURED FALSE (2026-12-25) — see the note at the `--target-ess` port
            //    above.  It is a spec flag the reference honours on this path, so it was a D-C gap.
        ].iter().filter(|(_, on)| *on).map(|(f, _)| *f).collect();
        if !dropped_readouts.is_empty() {
            die(format!("--replica does not support {} (these are NATIVE-ONLY readouts with no reference behaviour under --replica, and --trajectory-hash additionally cannot be concatenated across swap blocks — a per-move running digest over N blocks is not the digest of one N-iteration chain; deferred-by-name). --trace, --samples, --target-ess and --auto-burn-in ARE supported.",
                dropped_readouts.join("/")));
        }
        // ⚠ TWO CO-7 PARAGRAPHS STOOD HERE AND BOTH HAD EXPIRED.  They enumerated the deferred
        // families — *"+Γ/+I, Mode-2, the per-column OWNER models …, electric-monk, MixFrag,
        // trait"* and *"result-level T_sub owner tempering is deferred"* — and by 2026-12-26 the
        // rate mixture had long since been carried, the owner arms HAD gained their tempering, and
        // eleven of the listed owners were measured byte-identical to the reference under a real
        // swap ladder.  A list of what is deferred is the thing that rots first; the one below is
        // DERIVED from the conjunct that fires, and the capability table it reads is itself a
        // checked census.
        // ★ The OWNER half is DERIVED from the engine's declarative capability table
        // (`OWNER_CAPS.carried_across_replica_blocks`) instead of a hand-maintained list of owner names.
        // The hand list had drifted: it OMITTED `--sample-raser-persite`, `--sample-tkfdp` and
        // `--summed-out-msa`, whose latent state is not in `RungCarry` — each inter-swap block rebuilds the
        // run config from the template, so the ν-class z-map + weights / the cap-2 partition + Potts H +
        // α_Z / the ancestral overlay silently RESET to their initial values at every swap interval (and the
        // summed-out overlay is re-DRAWN from the block's fresh rng, which TS does not do ⇒ a full
        // move-SELECTION desync from block 2 onward).  Adding an owner now forces an answer on its row.
        let uncarried_replica_owner = evolmoves::engine::replica_uncarried_owner(&cfg);
        // ★★ W6.B `--replica` MODEL COVERAGE — RE-MEASURED 2026-12-26 and NARROWED from TWELVE
        // refused members to FOUR.  The recorded blocker was *"its latent state is not carried
        // across an inter-swap block boundary, so it would silently reset at every swap interval"*.
        // ✔ MEASURED native-vs-reference with the guard lifted, MATCHED argv,
        // `--rungs 3 --swap-interval 10 -n 40` (FOUR swap blocks), comparing the per-iteration TRACE
        // as well as `-o`, with each owner's own movers accepted on the cold rung:
        //
        //     cat / partition / cmixture / site-nu / site-omega / branch-omega /
        //     branch-site-omega (± moving) / mutsel-sites   → byte-identical on BOTH layers
        //     --mixfrag (FIXED) / --electric-monk / --trait-ctmc  → byte-identical on BOTH layers
        //     --sample-mixfrag  → TRACE DIFFERS (and `-o` is SAME — the blind layer, again)
        //     --mixdom          → DIFFERS at iteration 11, the first past the first swap block
        //
        // ★★ BOTH SURVIVORS WERE THEN LIFTED THE SAME DAY, so the only member left is `--time-tree`.
        // `--sample-mixfrag` fell out of giving MixFrag a checkpoint resident (same channel, see
        // below).  `--mixdom` took FOUR fixes, and the row's recorded candidate mechanism named ONE
        // of them: (1) the ordered-forward post-restore was gated on the BESPOKE `resume_mixdom`
        // channel, so a `RungCarry` block fell through to `recompute_cur_ll()` — base TKF92 on the
        // DECOUPLED q/pi, which IS the 0.830894 nats; (2) the supplied-ψ PRE-INSTALL was gated the
        // same way, so `EngineState::new` burned SamplePaths draws seeding a ψ the restore replaced,
        // re-phasing the move stream; (3) the swap criterion's untempered components were the base
        // fold + base indel where the reference's overrides make them `orderedLogZ` and 0 — INVISIBLE
        // to the trace, since a differing swap at the LAST boundary moves only `-o`; (4) MixDom's
        // target was scored UNTEMPERED at every accept site, because it is not a `SubFactor` arm and
        // the 2026-12-25 owner-arm tempering fix therefore did not reach it.
        //
        // ⚠ TWO of the nine needed a BITING CUT before their green meant anything: at the DEFAULT
        // weights `--branch-omega`'s only slide fired ONCE and AFTER the last boundary, so ω sat at
        // its SEED at every boundary the run crossed — and "silently reset to seed" is a NO-OP under
        // exactly that condition.  Re-run at `--weight-branch-omega 8` (20 accepted ω moves, swaps
        // at 25%) it is still byte-identical.  ★ Likewise `--trait-ctmc` at the default weights moved
        // its latent twice; at `--weight-trait-{rate,exch,freq} 6` over 120 iterations it moves 40
        // times and still agrees.  *A green whose subject never moved is not evidence.*
        //
        // ★★ AND THESE CUTS ARE THE CROSS-TIER EVIDENCE THE OWNER-ARM TEMPERING FIX COULD NOT BUY
        // FOR ITSELF.  A rung at `temperature_sub != 1` scores the owner's substitution factor
        // through its `SubFactor` arm, and those nine arms only gained `temper_logsub` on
        // 2026-12-25 — shipped byte-neutral, with its own reachability guard, and with NO cross-tier
        // replica evidence, because the single owner it fenced (`--sample-tkfdp`) costs 742 s to
        // gate.  Byte-identity here, WITH swaps accepted, is that evidence at 1-2 s per cut.
        // ★★ `--time-tree` LIFTED <DATE> — the row's stated blocker was *"the native --replica
        //    driver is Mode-1 only; carrying the dated tree state … is its own increment"*, and
        //    re-measuring it found every piece already built but one field.  `MoveChainOut` already
        //    emits `final_mode2`, `NativeRunConfig` already takes `resume_mode2`, and `run.rs`'s
        //    restore already re-derives the Mode-2 DERIVED branch lengths from the restored
        //    (ages, rates) and re-scores `cur_ll` — that is the `--resume` path, shared verbatim.
        //    What was missing is a `RungCarry.mode2` twin, because `Mode2State` is NOT a checkpoint
        //    resident (the macro names FIELD GROUPS and it is a flat 216-field struct), so the
        //    generic `extra` channel carries nothing for it.  `carries.swap(c, c+1)` exchanges the
        //    whole struct, so the dated state rides an accepted swap for free.
        //    \u{26d4}\u{26d4} THE STRUCTURED DATED PRIORS KEEP A REFUSAL, AND IT IS THE SAME TRANSPORT LIMIT
        //    THE RESUME PATH ALREADY NAMES.  `Mode2ResumeState`'s own doc records it: the simple
        //    priors' slides carry an `isBurnIn` guard \u{21d2} no adaptation at burnIn=0 \u{21d2} no drift to
        //    carry, while BDMM / MASCO / SEIR-PhyDyn slides DO adapt at iteration 99 and that
        //    adaptation is NOT in the wire.  A replica block is run with a fresh seed at iteration
        //    0, so a `--swap-interval` of 100 or more reaches the adapt boundary and the native
        //    would silently reset a width the reference carries.  \u{2714} And the same transport was
        //    MEASURED to diverge on the resume cut (`mode2.node_times` / `clock_rates` off by up to
        //    2.5e-2 / 3.7% with `rng_hex` IDENTICAL), which is the stronger evidence of the two.
        //    \u{26d4}\u{26d4} THE STRUCTURED DATED PRIORS KEEP A REFUSAL, BUT ONLY WHERE IT IS REACHABLE \u{2014} and
        //    the predicate is DERIVED from the adaptation rule, not chosen.  `Mode2ResumeState` does
        //    not carry the BDMM / MASCO / SEIR-PhyDyn slide ADAPTATION (the SIMPLE priors' slides
        //    have an `isBurnIn` guard, so at `burn_in = 0` they never adapt and have no drift to
        //    carry \u{2014} which is why they are supported here unconditionally).  `EngineState::step`
        //    adapts at `(iter + 1) % 100 == 0`, and a replica BLOCK runs from iteration 0, so a
        //    block reaches that boundary iff its length is \u{2265} 100.  The first block's length is
        //    `min(swap_interval, iterations)`.
        //    \u{2714} MEASURED, and the boundary is EXACT rather than inferred: `--masco --replica` is
        //    byte-identical on the TRACE *and* `-o` at `--swap-interval` 10 and 99, and DIFFERS at
        //    100 (first differing row 118) and at 120 (row 245 \u{2014} just past the SECOND boundary,
        //    which is where a \u{03c3} adapted inside block 1 first has to cross).  `--bdmm` is likewise
        //    byte-identical at the default interval.
        //    \u{26a0} So the refusal this increment FIRST wrote \u{2014} a blanket one on the three priors \u{2014} was
        //    OVER-BROAD by measurement: it refused a configuration both tiers agree on.  \u{2b1c} The fix
        //    that would retire even the narrow form is NAMED: carry those priors' adapt windows in
        //    `Mode2ResumeState` (a wire-format change, its own increment).
        let block_reaches_adapt_boundary = swap_interval.min(iterations) >= 100;
        let replica_blocker: Option<(&'static str, &'static str)> = if (masco || seir_phydyn || bdmm) && block_reaches_adapt_boundary {
            Some((if masco { "--masco" } else if seir_phydyn { "--seir-phydyn" } else { "--bdmm" },
                "a STRUCTURED dated tree prior AT A SWAP INTERVAL THAT REACHES THE ADAPTATION BOUNDARY. Its slides adapt at `(iter+1) % 100 == 0`, a replica block runs from iteration 0, and `Mode2ResumeState` \u{2014} the wire the inter-swap carry rides \u{2014} does not carry that adaptation, so the width would silently reset at the boundary. \u{2714} MEASURED: byte-identical to the reference at --swap-interval 10 and 99, DIFFERS at 100. \u{26a0} This is NOT a blanket refusal: re-run with min(--swap-interval, --iterations) < 100 and this composition is supported, as every SIMPLE dated tree prior is at any interval. Deferred-by-name"))
        // ★ `--sample-mixfrag` LIFTED 2026-12-26, as a SIDE EFFECT of giving MixFrag a checkpoint
        //   resident — and that is the point rather than luck: `RungCarry.extra` and `Snapshot.extra`
        //   are the SAME `capture_sampled_slots()` channel, so the ONE missing resident was the ONE
        //   blocker for BOTH carries.  The refusal that stood here said the mixture "has no RESIDENT,
        //   so it is absent from `RungCarry.extra` and resets at every swap-block boundary" — true
        //   when written, and closed by the resident rather than by any replica-side work.
        //   ✔ MEASURED at `--rungs 3 --swap-interval 10 -n 200` (20 swap blocks): byte-identical to
        //   the reference on the per-iteration TRACE *and* `-o`, with BOTH slides firing and
        //   accepting (`mixfragExtSlide` 5/6, `mixfragWeightSlide` 7/7) and swaps at 30 % — i.e. NOT
        //   saturated, so a rejected swap is reachable and the carry is genuinely exercised.
        // ★★ **`--summed-out-msa` IS REFUSED ON A MEASURED *REFERENCE* DEFECT, NOT ON A MISSING
        //    CARRY — and the carry WAS built, which is why this arm has to sit ahead of the generic
        //    one.**  Its ancestral overlay now rides `RungCarry.extra` exactly as every other
        //    resident does (`carried_across_replica_blocks` is `true`), the overlay is pre-installed
        //    before `EngineState::new` so no block burns a draw on it, `cur_ll` is re-scored through
        //    `summed_out_target` after a restore, the swap energies take the both-factor arm, and
        //    `ell` is tempered at every accept site.  ✔ With all five in place the two tiers are
        //    byte-identical on the TRACE *and* `-o` at `--hot-temp 1.0` (every rung at `T = 1`) and
        //    on THREE of the FIVE tempered cuts (⚠ not "four of six": one of the six cuts IS the
        //    untempered one).
        //
        //    ⛔⛔ WHAT REMAINS IS NOT OURS.  `ts/ancestral-target.ts`'s `logServiceA` divides a
        //    TEMPERED numerator by an UNTEMPERED normaliser on every hot rung, so the alignment
        //    auxiliary stops being a conditional probability: `AlignmentAuxiliaryForwardCache` is
        //    keyed on `params.sub` IDENTITY and captures the `params` object that built it, while
        //    `TKF92JointPairHMM` tempers its substitution EMISSIONS by `T_sub`
        //    (`ts/tkf.ts:1264-1276`).  Tempering does not change `params.sub`, so one cache — built
        //    by the first (untempered) evaluation — serves every rung.
        //    ✔ MEASURED by instrumenting the reference (`--rungs 3 --hot-temp 4`, ONE cache build at
        //    `tSub=undefined`, then 44 evaluations at `tSub=2` and 40 at `tSub=4`): the hot rungs
        //    report `log q(a|x,y)` of **+89.66** and **+103.80** where a recomputed normaliser gives
        //    **+1.4e-14** and **−0.0038**.  A log-CONDITIONAL above zero is not a rounding
        //    question; the reference's own doc (`ts/alignment-auxiliary.ts:216`) states the value is
        //    *"normalized over alignments"*.
        //    ⇒ matching it would mean reproducing a quantity that depends on WHICH `params` object
        //    reached a memo first, so the native refuses instead — the `marginal-likelihood
        //    --bmtr-defer-pendant` (issue #72) disposition, one owner over.  GitHub issue #76.
        //    ⚠ A SECOND, SMALLER item is named rather than hidden: even a FIXED reference would
        //    temper the auxiliary's emissions, and `summed_out_aux_total` builds its pair HMM at
        //    `T = 1`.  That is a real port gap — it is simply not measurable while the reference's
        //    own value is ill-formed.
        } else if summed_out_msa {
            Some(("--summed-out-msa",
                "the REFERENCE's alignment auxiliary is not normalised on a tempered rung — `logServiceA` divides a tempered numerator by a normaliser memoised against the first (untempered) params object, measured at `log q(a|x,y) = +103.80` where a log-conditional must be ≤ 0 (GitHub issue #76). The native's own carry, pre-install, swap energies and target tempering are all in place and agree byte-for-byte at --hot-temp 1.0; what is refused is reproducing an ill-formed reference value"))
        } else if let Some(f) = uncarried_replica_owner {
            Some((f, "its latent state is not carried across an inter-swap block boundary, so it would silently reset at every swap interval"))
        } else {
            None
        };
        if let Some((flag, why)) = replica_blocker {
            die(format!("--replica is refused for {flag}: {why}. Deferred-by-name. Every other model this binary runs IS supported under --replica, including the per-column owners (--sample-cat / --partition / --sample-cmixture / --sample-raser-persite / --sample-site-omega / --branch-omega / --branch-site-omega / --sample-mutsel-sites), both MixDom forms (--mixdom / --sample-mixdom), --mixfrag / --sample-mixfrag, --electric-monk and --trait-ctmc."));
        }
        // ★ The TS `replicaConfig` (ts/cli/evolmoves.ts) does NOT pass `reattachAttach`/`reattachAttachBeta`,
        // so each rung's `runMCMC` falls to the kernel DEFAULT = UNIFORM attach (mcmc-runner.ts:4123 needs
        // an explicit `'likelihood'`).  The single-chain CLI cfg this `cfg` was built as DOES set the A1
        // default likelihood β=0.1 — so for the replica rungs reset it to uniform to match TS.
        cfg.reattach_attach_beta = 0.0;
        // ★ 2026-10-28 sweep — TS NORMALISES the swap interval up to the thinning stride (a block shorter
        // than the stride records no samples), and prints a note; the native did neither, so a copied TS
        // `--replica --swap-interval N --thinning M>N` command line ran a DIFFERENT chain while both tiers
        // exited 0.  PROVEN by md5: TS(swap5) == TS(swap10) == native(swap10) ≠ native(swap5).  Reproduces
        // with no owner ⇒ a flag-normalisation gap, not a tempering/carry defect.
        let swap_interval = if swap_interval < thinning {
            if !quiet {
                eprintln!("Note: --swap-interval {swap_interval} < --thinning {thinning}; bumping swap interval to {thinning} (blocks shorter than the thinning stride record no samples).");
            }
            thinning
        } else {
            swap_interval
        };
        let cold = run_replica_native(
            &parsed.history, &q, &pi, &cfg, rungs, hot_temp, swap_interval, indel_temper_fraction, iterations, seed,
            adapt_ladder, replica_ess_stop,
        );
        let sto = render(&cold.final_history, &[]);
        fs::write(&output, sto).unwrap_or_else(|e| die(format!("write {output}: {e}")));
        // ★ `--auto-burn-in` (and therefore `--target-ess`, which implies it) — the post-run slice.
        //   Port of TS `abCut = Math.min(autoBurnIn(allLL).burnIn, allLL.length)` with `prevRecs` empty
        //   (`--resume` is refused under `--replica` on BOTH tiers, so the combined-trace branch of
        //   TS's rule is unreachable here).  The CHAIN is untouched — this drops records from the
        //   readouts only, exactly as the single-chain path does.
        //   ⚠ The kept rows keep their ORIGINAL iteration labels: ✔ MEASURED on the reference, a cut
        //   of 3 at thinning 1 yields rows numbered 4..60, NOT a renumbered 1..57 — TS writes
        //   `(i + 1) * thinning + burnIn` for `i` from `abCut`, i.e. the label is a function of the
        //   record's own index in the UNCUT array.
        let ab_cut: usize = if auto_burn_in {
            evolmoves::analysis::trace_diag::auto_burn_in(&cold.log_likelihood_thinned)
                .min(cold.log_likelihood_thinned.len())
        } else {
            0
        };
        // ★ W6.B `--replica` × READOUTS — the cold rung's trace and samples, written through the SAME
        //   renderers the single-chain path uses, so a divergence can only come from the DATA and not
        //   from a second copy of the formatting.
        if let Some(trace_path) = &trace {
            let mut t = String::new();
            for i in ab_cut..cold.thinned_iters.len() {
                    // ⛔⛔ THE THREE FLOAT COLUMNS GO THROUGH `js_number_to_string`, NOT `{}`.
                    //    TS writes this row as `[iter, ll, th, ttl, …].join('\t')`, i.e. `String(x)` =
                    //    `Number.prototype.toString()`, which uses EXPONENT notation below 1e-6 and at/above
                    //    1e21 where Rust's `Display` never does.  ✔ `alignment_length` is a `usize`, so it is
                    //    unaffected and is deliberately left on `{}`.  ⚠ This is reachable, not theoretical:
                    //    this project has MEASURED tree heights of 2.458e13 AND 3.3e32 under the no-prior
                    //    length runaway, and 3.3e32 is past the 1e21 boundary.
                t.push_str(&format!(
                    "{}\t{}\t{}\t{}\t{}\t0\t0\t0\n",
                    // ⛔⛔ THE REFERENCE RE-NUMBERS ON A GLOBAL GRID, and the per-block offsets are
                    //    WRONG even though they look more truthful.  ✔ MEASURED at
                    //    `--swap-interval 5 --thinning 2`: TS writes iterations 2,4,6,8,…,32 while the
                    //    per-block offsets give 2,4,7,9,12,… — the VALUE columns are byte-identical in
                    //    both, so only the numbering differs.  TS assembles the cold chain's records at
                    //    the END (its own comment: *"the cold chain's records are only assembled at the
                    //    end"*) and numbers them sequentially, so record i IS iteration (i+1)·thinning.
                    //    ⚠ The two agree whenever `swap_interval` is a multiple of `thinning`, which is
                    //    why `--swap-interval 10` and `20` matched while `5` did not — a gate that only
                    //    tried the aligned case would have passed on the wrong numbering.
                    (i + 1) * thinning,
                    js_num(cold.log_likelihood_thinned[i]),
                    js_num(cold.thinned_tree_height[i]),
                    js_num(cold.thinned_total_tree_length[i]),
                    cold.thinned_alignment_length[i],
                ));
            }
            write_or_append_trace(trace_path, &trace_header, &t, resume_append_trace);
        }
        if let Some(s_path) = &samples {
            let unsimulable_payload =
                evolmoves::cli::plugin_descriptors::unsimulable_factor_flags(&active_factor_flags).join(",");
            let mut blob = String::new();
            for (i, rec) in cold.sampled_histories.iter().enumerate().skip(ab_cut) {
                let data = rec.to_history_data();
                let ll = cold.log_likelihood_thinned.get(i).copied().unwrap_or(f64::NAN);
                let mut gf: Vec<(String, String)> =
                    vec![("logL".to_string(), evolmoves::io::newick::js_number_to_string(ll))];
                if let Some(row) = cold.sampled_param_slots.get(i) {
                    gf.extend(sample_param_gf_fields(row));
                }
                if !unsimulable_payload.is_empty() {
                    gf.push(("param.unsimulable".to_string(), unsimulable_payload.clone()));
                }
                blob.push_str(&render(&data, &gf));
                if !blob.ends_with('\n') { blob.push('\n'); }
            }
            fs::write(s_path, &blob).unwrap_or_else(|e| die(format!("write {s_path}: {e}")));
        }
        return;
    }
    // ★ W2-1 — dump the RESOLVED engine question (endgame Phase B, track B-1).
    //
    // ⛔ Written HERE, from the SAME `cfg`/`q`/`pi`/`parsed.history` values the very next line passes to
    // `run_mcmc_native`, so the dump cannot describe a different question than the run performs.  Dumping
    // from a re-derived config would be the Pattern-8 shape this repo keeps finding: an artifact that
    // asserts a fact about a run it did not actually observe.
    //
    // ⚠ `cfg` is MOVED into `run_mcmc_native`, so the dump must precede it; serialising a clone instead
    // would be one more place for the two to drift.
    if let Some(dump_path) = &dump_engine_config {
        let payload = serde_json::json!({
            "history": &parsed.history,
            "q_row_major": &q,
            "pi": &pi,
            "config": &cfg,
        });
        let text = serde_json::to_string_pretty(&payload)
            .unwrap_or_else(|e| die(format!("--dump-engine-config serialize: {e}")));
        fs::write(dump_path, text)
            .unwrap_or_else(|e| die(format!("--dump-engine-config write {dump_path}: {e}")));
    }
    let resume_start_iter = cfg.resume_iter;
    // S3 (W6.B) — `--max-seconds`, wired HERE and deliberately nowhere deeper.
    //
    // ⛔ THE ROW'S SIZING PRESCRIBED "one clock read per iteration in the runner loop"; that is exactly
    // what the KERNEL-CLOCK FIREWALL forbids.  `ts/run-controls.ts` states the rule and
    // `ts/__tests__/kernel-firewall-guard.test.ts` enforces it: a clock inside the chain is a hidden
    // host-dependent input, so a wall-clock-limited run would stop at a different iteration on a
    // different machine and the trajectory would stop being reproducible from (manifest, checkpoint).
    // The reference obeys it by converting the budget into a `shouldStop` predicate at the BOUNDARY
    // (`run-analysis.ts:1783` `wallClockShouldStop`), and the engine only ever asks "should I stop?".
    // This is the same shape: the `Instant` lives in the `[[bin]]`, the engine takes a predicate.
    //
    // ⚠ Consequently the iteration count is DATA-dependent, not reproducible — which is a property of
    // the flag, identical on both tiers, not of this port.
    let deadline = max_seconds.map(|secs| (std::time::Instant::now(), secs));
    let stop_fn = deadline.map(|(t0, secs)| move || t0.elapsed().as_secs_f64() >= secs);
    // F-1 `--families`: N families on the FIXED `-m` parameters, each sampling its own tree +
    // alignment.  The coupled case was refused far above, so reaching here means they are genuinely
    // independent.  ⛔ Returns EARLY: the per-family outputs are `<base>.fam<f>.sto` (the reference's
    // own naming), which is a different shape from the single-family writer below.
    if !families.is_empty() {
        // ★ Mode B (`--shared-tree`): ONE tree across the collection with per-family rate multipliers.
        //   A DIFFERENT SAMPLER, not a flag on the mode-a cuts — which is why it dispatches here
        //   rather than threading a bool into `run_families_cli`.
        if shared_tree {
            crate::sharedtree::run_shared_tree_cli(
                &family_histories, &family_names, &parsed.history, &parsed.node_names, &q, &pi,
                &cfg, &out_alphabet, st_topology_moves, shared_topology_beta.unwrap_or(0.0), st_topology_mtm,
                Some(output.as_str()), quiet,
            );
            return;
        }
        crate::families::run_families_cli(
            &family_histories, &family_names, &parsed.history, &parsed.node_names, &q, &pi, &cfg,
            &out_alphabet, Some(output.as_str()), quiet,
            // COUPLED ⟺ any canonical shared slot is SAMPLED — DERIVED from the ONE registry the
            // note, the `LinkageSpec` and the suppression also read.
            // ⛔⛔ IT USED TO BE `sample_indel || gtr`, a FOURTH hand ladder over the same flags, and
            //    that is exactly how `--sample-mixfrag` came to run as N INDEPENDENT families while
            //    the reference POOLED `mixfrag.mixture` — the same defect the `--gtr` half of this
            //    very expression was added to fix.  Adding a shared parameter must not require
            //    remembering this line, so it no longer names any flag.
            !crate::families::global_slots(&cfg).is_empty(),
        );
        return;
    }
    // `--diagnostics-json`: the BOUNDARY owns the clock.  The engine calls `None` before each move
    // and `Some(code)` after; everything about time is computed HERE, so `rust/src/engine/` stays
    // free of `Instant::now` (the kernel-clock firewall) and still works on the wasm target, where
    // std has no monotonic clock.  ⚠ Milliseconds as INTEGERS, because the reference sums
    // `Date.now()` differences and a sub-millisecond move legitimately contributes 0 there too.
    let wall_t0 = std::cell::Cell::new(std::time::Instant::now());
    let wall_acc: std::cell::RefCell<std::collections::BTreeMap<u8, (u128, usize)>> =
        std::cell::RefCell::new(Default::default());
    let on_move = |mt: Option<u8>| match mt {
        None => wall_t0.set(std::time::Instant::now()),
        Some(code) => {
            let dt = wall_t0.get().elapsed().as_millis();
            let mut m = wall_acc.borrow_mut();
            let e = m.entry(code).or_insert((0u128, 0usize));
            e.0 += dt;
            e.1 += 1;
        }
    };
    let on_move_ref: Option<&dyn Fn(Option<u8>)> =
        if record_move_obs { Some(&on_move) } else { None };
    let out = evolmoves::engine::run_mcmc_native_observed(
        &parsed.history, &q, &pi, cfg, stop_fn.as_ref().map(|f| f as &dyn Fn() -> bool), on_move_ref,
    );
    // INC-O0b cross-engine trajectory-hash gate: fold the per-move trace + final MT state into a
    // deterministic FNV-1a digest (the SAME shared helper the wasm engine_run_mcmc_native_trajectory_hash
    // export uses), so the gate can prove native == wasm per-move.  Default-off ⇒ byte-neutral.
    if let Some(th_path) = &trajectory_hash {
        let hex = evolmoves::engine::trajectory_fnv1a(&out);
        fs::write(th_path, hex).unwrap_or_else(|e| die(format!("write {th_path}: {e}")));
    }
    // --move-stats: the per-move-type acceptance counters as a deterministic TSV.  On a successful run
    // this binary prints NOTHING, so without this there is no NATIVE surface on which "did this config
    // actually exercise the move it claims to?" can be re-measured — today every gate reads that off the
    // TS CLI's acceptance table, a reference that disappears with TS.  `summarize_acceptance` reduces the
    // per-move trace the engine always records (BTreeMap ⇒ sorted ⇒ order-deterministic).
    // Default-off ⇒ byte-neutral.
    if let Some(ms_path) = &move_stats {
        let tsv = evolmoves::runner::render_acceptance_tsv(
            &evolmoves::runner::summarize_acceptance(&out.trace),
        );
        fs::write(ms_path, tsv).unwrap_or_else(|e| die(format!("write {ms_path}: {e}")));
    }
    let final_data = out.final_history.to_history_data();
    let sto = render(&final_data, &[]);
    fs::write(&output, sto).unwrap_or_else(|e| die(format!("write {output}: {e}")));
    // INC-O0d-3 --sample-histories: concatenate every thinned post-burn-in sampled History as
    // a multi-record Stockholm (one `//`-terminated block per draw).  record_trace was forced
    // on above; a flux harness lumps each block to (topology ⊕ alignment) and checks DB.
    if let Some(sh_path) = &sample_histories {
        let mut blob = String::new();
        for rec in &out.sampled_histories {
            let data = rec.to_history_data();
            blob.push_str(&render(&data, &[]));
            if !blob.ends_with('\n') { blob.push('\n'); }
        }
        fs::write(sh_path, &blob).unwrap_or_else(|e| die(format!("write {sh_path}: {e}")));
    }
    // --auto-burn-in: detect the burn-in cut post-hoc via Geweke over the thinned logL trace; the pre-cut
    // records are DROPPED from --samples / --trace / --rate4site (the chain is unchanged — a post-run slice).
    // Port of TS cli `autoBurnIn(result.logLikelihoodThinned) → abCut` (ts/cli/evolmoves.ts:1722-1726; the
    // parallel sampled_histories / log_likelihood_thinned / thinned_iters arrays share this index).  NOT
    // applied to --sample-histories (a native-only raw DB-reproof dump, not a TS concept).
    let ab_cut: usize = if auto_burn_in {
        let cut = evolmoves::analysis::trace_diag::auto_burn_in(&out.log_likelihood_thinned)
            .min(out.log_likelihood_thinned.len());
        if !quiet {
            eprintln!(
                "Auto burn-in: discarding first {cut} of {} thinned records.",
                out.log_likelihood_thinned.len()
            );
        }
        cut
    } else {
        0
    };
    // T1.2 --samples: the thinned post-burn-in posterior trace consumed by consensus-alignment /
    // consensus-tree / posterior-predictive.  Same multi-record Stockholm as --sample-histories but each
    // record carries a `#=GF logL <ll>` (TS sampleRecordGF; the per-draw `#=GF param.<slot>` GFs are v2 —
    // sampled-param runs are refused above).  TS passes the RAW sampled history (no suppressDegree2), matching
    // the --sample-histories serialization; `js_number_to_string` = TS `Number.toString` (the -o-proven JS
    // formatter), so the logL value is byte-identical.  --auto-burn-in slices from `ab_cut`.
    if let Some(s_path) = &samples {
        let unsimulable_payload =
            evolmoves::cli::plugin_descriptors::unsimulable_factor_flags(&active_factor_flags).join(",");
        let mut blob = String::new();
        for (i, rec) in out.sampled_histories.iter().enumerate() {
            if i < ab_cut { continue; }
            let data = rec.to_history_data();
            let ll = out.log_likelihood_thinned.get(i).copied().unwrap_or(f64::NAN);
            // TS `sampleRecordGF` order: `logL`, then the per-draw `param.<slot>` fields (v2 — a
            // sampled-param run is refused above), then `param.unsimulable`.  The unsimulable marker is
            // NOT cosmetic: TS `posterior-predictive` REFUSES a trace carrying it, so omitting it (as
            // the native did — zero `unsimulable` hits in rust/src/) silently dropped that guard.
            let mut gf: Vec<(String, String)> =
                vec![("logL".to_string(), evolmoves::io::newick::js_number_to_string(ll))];
            if let Some(row) = out.sampled_param_slots.get(i) {
                gf.extend(sample_param_gf_fields(row));
            }
            if !unsimulable_payload.is_empty() {
                gf.push(("param.unsimulable".to_string(), unsimulable_payload.clone()));
            }
            blob.push_str(&render(&data, &gf));
            if !blob.ends_with('\n') { blob.push('\n'); }
        }
        fs::write(s_path, &blob).unwrap_or_else(|e| die(format!("write {s_path}: {e}")));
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
        let r4s_start = ab_cut.min(out.sampled_histories.len());
        // T2.8 grid resolution (TS `resolveGrid`): under `--gamma` the rate grid uses the MODEL K and
        // each draw's SAMPLED α (`rates.gammaK` / `rates.gammaAlpha` off the extra ⇒ --rate4site-* is
        // IGNORED); +I-only / no mixture uses the fixed `--rate4site-classes/-alpha` grid on base Q
        // (TS never reads `rates.invariantFraction`, so p_inv has no effect on the readout).
        // ⛔ REFUSE a degenerate class count rather than panic — or silently substitute one.
        //
        // ✔ MEASURED: `--rate4site --rate4site-classes 0` PANICKED natively (exit 101,
        // `readouts.rs rate4site_band` indexing `grid[0]` on an empty grid) while the reference
        // exited 0.  ⚠ But mirroring the reference is NOT the fix: ✔ its K=0 output is
        // BIT-IDENTICAL to its K=4 output (site-0 rate 0.302822 both, against K=1's 1.000000), i.e.
        // it silently falls back to the DEFAULT and never reaches its own guard — so a user asking
        // for 0 gets a report computed at 4 with nothing saying so.
        //
        // The reference's guard EXISTS and is the right behaviour; it is simply unreachable from its
        // CLI (`ts/substmodels/rate4site.ts`: "buildRate4SiteConfig: gammaK must be an integer ≥ 1").
        // Its wording is reused verbatim so both tiers name the same cause when it is made reachable.
        if !has_gamma && rate4site_classes < 1 {
            die(format!(
                "buildRate4SiteConfig: gammaK must be an integer ≥ 1, got {rate4site_classes} (set via --rate4site-classes)"
            ));
        }
        let gamma_k_eff = if has_gamma { gamma } else { rate4site_classes };
        let alphas: Vec<f64> = out.sampled_sub_mix[r4s_start..].iter().map(|&(a, _)| a).collect();
        let (mean_tsv, lo_tsv, hi_tsv) = evolmoves::engine::engine_rate4site_report(
            &out.sampled_histories[r4s_start..], &q, &pi, gamma_k_eff, rate4site_alpha,
            if has_gamma { Some(&alphas) } else { None },
            // ⚠ BOTH bits, exactly as `run_mcmc_native` builds its own table: the gaps-as-missing
            //   wildcard AND an extended leaf index.  Passing only the first made the readout emit
            //   NaN on any input carrying a degenerate residue — see `engine_rate4site_report`.
            &alphabet, electric_monk, r4s_extended_obs, &leaf_names,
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
        if !quiet {
            eprintln!("note: --snapshot-interval {snapshot_interval} requests periodic mid-run snapshots, which are deferred-by-name in the native binary — only a single end-of-run snapshot is written to the --checkpoint file (resume works from it).");
        }
    }
    if let Some(cp_path) = &checkpoint {
        let total_iter = resume_start_iter + iterations;
        let rng_hex = evolmoves::numerics::rng::MersenneTwister::from_state(&out.final_rng_state.0, out.final_rng_state.1).save_state_hex();
        let snap = Snapshot {
            // ★ W6.D-3 — stamp the format version.  Written UNCONDITIONALLY (not
            // `skip_serializing_if`): a snapshot that omits the field is indistinguishable from a
            // pre-versioning one, so omitting it at the default would make the field unable to
            // describe the very files this build produces.
            version: crate::snapshot::SNAPSHOT_VERSION,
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
            // ★★ the GENERIC slot channel: every resident's SAMPLED state, by reference slot name.
            extra: out.final_extra.clone(),
            adapt: out.final_adapt.as_ref().and_then(|t| serde_json::from_str(t).ok()),
            // §I3b — capture the drifted RASER (ν,α) / MutSel (fitness,κ) (None otherwise).
            // §I3b — capture the per-column OWNER drifted state (None otherwise).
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
        // --auto-burn-in slices the trace from `ab_cut` (TS rewrites the live file trimmed to the post-cut
        // records, keeping each row's TRUE iteration number — thinned_iters[i]+1; ts/cli/evolmoves.ts:1758-1764).
        for i in ab_cut.min(out.thinned_iters.len())..out.thinned_iters.len() {
            // ⛔ Same JS-rendering contract as the replica writer above: `String(x)` for the three
            //   f64 columns, `{}` for the usize count.  See `js_number_to_string`'s own doc.
            t.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t0\t0\t0\n",
                // ⛔⛔ PORT-DEBT I-25 CLOSED 2026-12-28 — a RESUMED trace must CONTINUE the numbering, and
                //    the native restarted it.  ✔ MEASURED against the reference on the 4-taxon DNA fixture:
                //      thinning 1   reference 1..40 continuous      native was 1..20,1..20
                //      thinning 2   reference 2,4,..,20 then 22,24,..,40
                //    ★ The thinning-2 cut is what PINS THE FORMULA: at thinning 1 several candidate
                //    offsets give the same 1..40, so a gate built only on thinning 1 could not tell
                //    `resume_start_iter + idx + 1` from a plain running counter.
                //    ⚠ The offset belongs HERE, in the readout, and NOT in the engine's iteration counter:
                //    the engine's iteration number feeds the adaptation boundary (the iter-99 sigma-adapt),
                //    so re-basing it would move the CHAIN, where re-basing the label cannot.  The trace is a
                //    readout; `resume_start_iter` is 0 on a non-resume run, so this is inert there.
                //    ★ The blocker recorded for I-25 was STALE: it said "every TS oracle run on this fixture
                //    crashed on an unrelated CIGAR defect", which was FIXTURE-SPECIFIC — TS `--resume --trace`
                //    completes on `inputs/bd1882e6b0b1e11b/dna.sto` at exit 0.
                resume_start_iter + out.thinned_iters[i] + 1,
                js_num(out.log_likelihood_thinned[i]),
                js_num(out.thinned_tree_height[i]),
                js_num(out.thinned_total_tree_length[i]),
                out.thinned_alignment_length[i],
            ));
        }
        write_or_append_trace(&trace_path, &trace_header, &t, resume_append_trace);
    }
    write_nn_trajectories(nn_log_trajectories.as_deref(), quiet, &out.attach_selections);
    // FAITHFUL-NOT-OPTIMAL (R-8): `-q` SUPPRESSES THE FILE ENTIRELY, because the reference's write
    // sits INSIDE its `if (!quiet)` acceptance-report block (`ts/cli/evolmoves.ts:1936,2030`).
    // ⚠ That is suboptimal and we match it anyway: a user who passed `--diagnostics-json` asked for
    // a file, and `-q` is about STDERR noise — silently writing nothing is the issue-#159 silent-drop
    // class pointed the other way.  Queued for the post-retirement reform sweep rather than fixed
    // here, since diverging would make a `-q` run differ from the reference in a user-visible file.
    if !quiet {
        write_diagnostics_json(diagnostics_json.as_deref(), &out, &wall_acc.borrow());
    }
}

/// `--diagnostics-json` — the reference's post-run move profile
/// (`ts/cli/evolmoves.ts:2030`), emitted with `JSON.stringify(…, null, 2)`'s 2-space indent.
///
/// ⛔ THE KEY AND ROW ORDERS ARE THE REFERENCE'S, not choices: it builds an object literal and
/// iterates its hand-written `moveNames`, so both orders ARE the emitted file.  See
/// `runner::diagnostics_move_order`.
///
/// ⛔ THE FLOATS GO THROUGH `js_number_to_string` because `JSON.stringify` uses
/// `Number.prototype.toString` — and `sumEsjd` is an unbounded squared log-target jump, i.e. exactly
/// the regime where Rust's `Display` and JS's `toString` diverge.
///
/// ⚠ FOUR FIELDS ARE WALL CLOCK (`totalMs`, `acceptsPerSec`, `esjdPerSec`, `rfJumpPerSec`) and so
/// are NOT cross-tier comparable — the gate pins their SHAPE and compares the rest, the treatment
/// `marginal-likelihood`'s `elapsedSec` already gets.
fn write_diagnostics_json(
    path: Option<&str>,
    out: &evolmoves::engine::MoveChainOut,
    wall: &std::collections::BTreeMap<u8, (u128, usize)>,
) {
    let Some(path) = path else { return };
    let num = |v: f64| {
        if v.is_finite() { evolmoves::io::newick::js_number_to_string(v) } else { "null".to_string() }
    };
    let obs: std::collections::BTreeMap<u8, (f64, f64, usize)> =
        out.move_obs.iter().map(|(c, e, r, t)| (*c, (*e, *r, *t))).collect();
    let mut rows: Vec<String> = Vec::new();
    for code in evolmoves::runner::diagnostics_move_order() {
        let Some(name) = evolmoves::runner::builtin_move_name(*code) else { continue };
        let Some([acc, prop]) = out.acceptance.builtin.get(name).copied() else { continue };
        if prop == 0 {
            continue; // the reference's own skip
        }
        let (sum_ms, _n) = wall.get(code).copied().unwrap_or((0, 0));
        let sec = sum_ms as f64 / 1000.0;
        let (sum_esjd, sum_rf, topo) = obs.get(code).copied().unwrap_or((0.0, 0.0, 0));
        let per = |x: f64| if sec > 0.0 { x / sec } else { 0.0 };
        let mut r = String::from("    {\n");
        r.push_str(&format!("      \"type\": \"{name}\",\n"));
        r.push_str(&format!("      \"proposed\": {prop},\n"));
        r.push_str(&format!("      \"accepted\": {acc},\n"));
        r.push_str(&format!("      \"acceptRate\": {},\n", num(acc as f64 / prop as f64)));
        r.push_str(&format!("      \"totalMs\": {sum_ms},\n"));
        r.push_str(&format!("      \"acceptsPerSec\": {},\n", num(per(acc as f64))));
        r.push_str(&format!("      \"sumEsjd\": {},\n", num(sum_esjd)));
        r.push_str(&format!("      \"esjdPerSec\": {},\n", num(per(sum_esjd))));
        r.push_str(&format!("      \"topoChanges\": {topo},\n"));
        r.push_str(&format!("      \"sumRfJump\": {},\n", num(sum_rf)));
        r.push_str(&format!("      \"rfJumpPerSec\": {}\n", num(per(sum_rf))));
        r.push_str("    }");
        rows.push(r);
    }
    let final_ll = out.log_likelihoods.last().copied().unwrap_or(f64::NAN);
    let mut body = String::from("{\n");
    body.push_str(&format!("  \"samples\": {},\n", out.log_likelihood_thinned.len()));
    body.push_str(&format!("  \"iterations\": {},\n", out.log_likelihoods.len()));
    body.push_str(&format!("  \"finalLogLikelihood\": {},\n", num(final_ll)));
    body.push_str(&format!("  \"stopReason\": \"{}\",\n", out.stopped_reason.as_deref().unwrap_or("iterations")));
    body.push_str("  \"moves\": [\n");
    body.push_str(&rows.join(",\n"));
    body.push_str("\n  ]\n}");
    fs::write(path, body).unwrap_or_else(|e| die(format!("write {path}: {e}")));
}

/// `--nn-log-trajectories` (EvolBrew 0D) — one versioned JSONL row per recorded FORWARD attachment
/// selection, the port of `ts/nn-trajectory-logger.ts makeTrajectoryLogger`.
///
/// ⛔ THE KEY ORDER IS THE REFERENCE'S INSERTION ORDER, not a choice: it builds a `TrajectoryRow`
/// object literal and `JSON.stringify`s it, so the order IS the emitted order and a different one is
/// a different file even when every value agrees.
///
/// ⛔ THE FLOATS GO THROUGH `js_number_to_string` BECAUSE `JSON.stringify` USES
/// `Number.prototype.toString`.  A `logWs` entry is an unbounded log-weight and a `logHR` can be
/// anything the chain produces, so this is exactly the regime where Rust's `Display` and JS's
/// `toString` diverge (below `1e-6`, at or above `1e21`) — the defect measured in `io/newick.rs`
/// earlier today, which is why that function exists.
///
/// ⚠ `logHR` is typed `number | null` by the reference and a NON-FINITE value serialises as
/// `null` (`JSON.stringify(-Infinity)` is `"null"`), so a structural reject agrees on both tiers.
/// Re-encode a Rust `BranchKey` into the REFERENCE's packing, for a file the reference also writes.
///
/// ⛔⛔ THE TWO TIERS PACK IT DIFFERENTLY AND BOTH ARE CORRECT — a BranchKey is an INTERNAL
/// representation, not a wire format.  Rust is `(lo as u64) << 32 | hi` (`tree.rs make_branch_key`);
/// TS is `lo * 2^26 + hi` (`ts/tree.ts makeBranchKey`), because a JS `number` is an f64 and a
/// 32-bit shift would carry the key past the exact-integer range.  ✔ MEASURED: the same edge (3,5)
/// is `12884901893` natively and `201326597` on the reference.
///
/// ⚠ SO ANY FILE THAT EMITS A BranchKey OWES THIS CONVERSION.  Nothing warns: the native number is
/// perfectly well-formed, and an offline replay reading it would silently join on a branch that does
/// not exist.
#[inline]
fn ts_branch_key(b: evolmoves::tree::BranchKey) -> u64 {
    let (lo, hi) = evolmoves::tree::parse_branch(b);
    (lo as u64) * 67_108_864 + hi as u64 // 2^26, `ts/tree.ts NODE_MAX`
}

fn write_nn_trajectories(
    path: Option<&str>, quiet: bool,
    #[allow(clippy::type_complexity)] rows: &[(usize, u8, bool, f64, u32, u32, Vec<u64>, Vec<f64>, usize)],
) {
    let Some(path) = path else { return };
    let num = |v: f64| {
        if v.is_finite() { evolmoves::io::newick::js_number_to_string(v) } else { "null".to_string() }
    };
    let mut s = String::new();
    for (iter, mt, accepted, log_hr, j, x, cands, log_ws, chosen) in rows {
        let name = evolmoves::runner::builtin_move_name(*mt).unwrap_or_else(|| {
            die(format!(
                "--nn-log-trajectories: move code {mt} has no name in `runner::builtin_move_name`, so the \
                 row could not be labelled.  The recorder's declared census \
                 (`engine::topology::attach::attach_rows_move_types`) and that table have drifted."
            ))
        });
        s.push_str(&format!(
            "{{\"v\":1,\"featureSchema\":1,\"iter\":{iter},\"moveType\":\"{name}\",\"accepted\":{accepted},\
             \"logHR\":{},\"j\":{j},\"x\":{x},\"candBranches\":[{}],\"logWs\":[{}],\"chosenIdx\":{chosen}}}\n",
            num(*log_hr),
            cands.iter().map(|b| ts_branch_key(*b).to_string()).collect::<Vec<_>>().join(","),
            log_ws.iter().map(|w| num(*w)).collect::<Vec<_>>().join(","),
        ));
    }
    fs::write(path, s).unwrap_or_else(|e| die(format!("write {path}: {e}")));
    if !quiet {
        eprintln!("Wrote {} attachment-selection trajectory rows to {path}", rows.len());
    }
}


/// `--samples` v2 — the reference's per-draw `#=GF param.<slot>` fields for ONE thinned draw.
///
/// ★ The VALUE rendering is `v.toString()` space-joined (`ts/postproc/sample-params.ts
/// sampleParamGFFields`), so each element goes through `js_number_to_string`, NOT `{}`.  That
/// distinction is not cosmetic here: a `gtr.frequencies` entry can legitimately fall below 1e-6,
/// which is exactly the regime where Rust's `Display` and JS's `toString` disagree.
fn sample_param_gf_fields(row: &[(String, Vec<f64>)]) -> Vec<(String, String)> {
    row.iter()
        .map(|(slot, xs)| {
            (
                format!("param.{slot}"),
                xs.iter()
                    .map(|v| evolmoves::io::newick::js_number_to_string(*v))
                    .collect::<Vec<_>>()
                    .join(" "),
            )
        })
        .collect()
}

/// Per-invocation controls EXCLUDED from the `--checkpoint` / `--resume` run-identity fingerprint.
///
/// ★ THIS IS A DENY LIST, AND THAT DIRECTION IS THE WHOLE POINT.  The fingerprint used to be a
/// hand-written ALLOW-LIST `format!` string naming 121 of the `Cmd::Mcmc` variant's 382 fields, so a
/// resume silently continued a DIFFERENT chain whenever a chain-defining flag the string had never been
/// taught about changed.  Three such holes were measured (2026-11-01 guard audit):
///   * `--branch-site-omega-moving` — added on the resume, re-enabling alignBranch/alignNode, so the
///     resumed chain had a materially different MOVE SURFACE and the fingerprint check PASSED.
///   * every Mode-2 hyperparameter / sidecar / constraint — `--yule-lambda-prior 1` checkpointed then
///     resumed at 50, `--coalescent-ne 0.1`→10, `--clock-sd 0.3`→2.0, `--dates` added or swapped,
///     `--constraint`/`--calibrate` added, `--weight-timevalid-slide` added (which ADDS a dated
///     topology mover): all exit 0.
///   * `--pendant-sigma`, `--weight-batch-reattach`, `--thinning`, `--burn-in`, `--band-width`,
///     `--final-target`, and the INPUT ALIGNMENT ITSELF — a resume against a completely different
///     alignment exited 0.
/// TS is immune to the whole class because its `manifestDigest` is taken over `opts` minus its own
/// 17-key DENY set (`ts/cli/evolmoves.ts:1381`), so every option it has never heard of is INCLUDED.
/// This list mirrors those 17 one-for-one (`version` has no `Cmd` field — clap handles `-V` itself),
/// plus the three NATIVE-ONLY output sinks, which are the same class as TS's `trace`/`samples`/`output`.
///
/// Adding a flag to `Cmd::Mcmc` therefore requires NO edit here: it is fingerprinted by default.  The
/// only way to exclude one is to name it, and `deny_list_names_live_fields` asserts every name here is
/// a real field, so a rename cannot silently turn an exclusion into a no-op (the failure direction of a
/// typo is the SAFE one — the field stays in the fingerprint — but a silent no-op is still a lie).
const FINGERPRINT_DENY: [&str; 19] = [
    // TS's 17, minus `version`:
    "checkpoint", "resume", "snapshot_interval", "iterations", "max_seconds",
    "output", "trace", "samples", "manifest", "diagnostics_json", "nn_log_trajectories",
    "quiet", "family_workers", "rung_concurrency", "target_ess", "auto",
    // Native-only output sinks (TS has no counterpart; same class as its `trace`/`samples`/`output`):
    "trajectory_hash", "move_stats", "sample_histories",
];

/// The `--checkpoint`/`--resume` run-identity fingerprint, DERIVED from the parsed command.
///
/// Serialises the whole `Cmd` (hence the load-bearing `Serialize` derive on it), takes the `Mcmc`
/// variant's object, removes [`FINGERPRINT_DENY`], and canonicalises the remainder.  `serde_json` is
/// built with `preserve_order`, so the map iterates in struct-field-declaration order — deterministic
/// across invocations of the same binary, which is all a fingerprint needs.
///
/// NOT a sha256 and deliberately not TS-byte-compatible: cross-tier checkpoint interop (the TS-exact
/// `manifestDigest`) stays DEFERRED-BY-NAME.  What changed is COVERAGE, not the digest format.
fn mcmc_run_fingerprint(cmd: &Cmd) -> String {
    let mut v = serde_json::to_value(cmd)
        .unwrap_or_else(|e| die(format!("internal: run-identity fingerprint serialize: {e}")));
    let obj = v.get_mut("Mcmc").and_then(|x| x.as_object_mut())
        .unwrap_or_else(|| die("internal: run-identity fingerprint expects the Mcmc variant".to_string()));
    for k in FINGERPRINT_DENY {
        obj.remove(k);
    }
    serde_json::to_string(obj)
        .unwrap_or_else(|e| die(format!("internal: run-identity fingerprint render: {e}")))
}

#[cfg(test)]
mod fingerprint_tests {
    use super::*;
    use clap::Parser;

    fn fp(extra: &[&str]) -> String {
        // `--input`/`--output`/`--seed` are clap-REQUIRED, so the base argv supplies each one ONLY when
        // the case does not override it (clap rejects a repeated single-value arg as a conflict).
        let mut argv: Vec<&str> = vec!["evolmoves", "mcmc"];
        if !extra.contains(&"--input") && !extra.contains(&"-i") { argv.extend(["--input", "in.sto"]); }
        if !extra.contains(&"--output") && !extra.contains(&"-o") { argv.extend(["--output", "out.sto"]); }
        if !extra.contains(&"--seed") && !extra.contains(&"-s") { argv.extend(["--seed", "42"]); }
        argv.extend_from_slice(extra);
        let cli = crate::args::Cli::try_parse_from(argv).expect("parse");
        mcmc_run_fingerprint(&cli.cmd)
    }

    /// Every DENY name must be a LIVE field of `Cmd::Mcmc`.  A renamed or removed field would otherwise
    /// leave a dead exclusion that silently does nothing.
    #[test]
    fn deny_list_names_live_fields() {
        let cli = crate::args::Cli::try_parse_from(
            ["evolmoves", "mcmc", "--input", "in.sto", "--output", "out.sto", "--seed", "42"]).unwrap();
        let v = serde_json::to_value(&cli.cmd).unwrap();
        let obj = v.get("Mcmc").and_then(|x| x.as_object()).expect("Mcmc variant");
        for k in FINGERPRINT_DENY {
            assert!(obj.contains_key(k), "FINGERPRINT_DENY names {k}, which is not a Cmd::Mcmc field");
        }
    }

    /// A per-invocation control must NOT move the fingerprint (else a legitimate resume is refused).
    #[test]
    fn per_invocation_controls_do_not_move_the_fingerprint() {
        let base = fp(&[]);
        for extra in [
            vec!["--iterations", "999"], vec!["-o", "other.sto"], vec!["--trace", "t.tsv"],
            vec!["--samples", "s.sto"], vec!["--quiet"], vec!["--snapshot-interval", "7"],
            vec!["--max-seconds", "5"], vec!["--manifest", "m.json"],
            vec!["--trajectory-hash", "h.txt"], vec!["--move-stats", "ms.tsv"],
            vec!["--sample-histories", "sh.sto"],
        ] {
            assert_eq!(base, fp(&extra), "{extra:?} must be fingerprint-neutral");
        }
    }

    /// ★ The regression guard for the three MEASURED holes.  Each of these changes the chain, so each
    /// MUST move the fingerprint — the old allow-list string covered none of them.  The pre-existing
    /// `native-cli-resume-mode2.test.ts` fingerprint cell only ever flipped a tree-prior BOOLEAN
    /// (`--time-tree` → `--yule`), which the allow-list DID carry, so it passed while every
    /// parameter-level mismatch sailed through: that is the gate blindness this replaces.
    #[test]
    fn chain_defining_flags_move_the_fingerprint() {
        let base = fp(&[]);
        let cases: Vec<Vec<&str>> = vec![
            // Hole 1 — the owner move-surface flag.
            vec!["-m", "x.json", "--branch-site-omega", "A,B", "--branch-site-omega-moving"],
            vec!["--final-target", "wag"],
            // Hole 2 — Mode-2 hyperparameters, sidecars and constraints (NOT ONE was covered).
            vec!["--yule", "--yule-lambda-prior", "50"],
            vec!["--yule", "--yule-root-prior", "40"],
            vec!["--fbd", "--fbd-serial-rate-prior", "60"],
            vec!["--time-tree", "--coalescent-ne", "10"],
            vec!["--time-tree", "--clock-sd", "2.0"],
            vec!["--time-tree", "--weight-timevalid-slide", "5"],
            vec!["--dates", "d.tsv"],
            vec!["--constraint", "A,B"],
            vec!["--calibrate", "A,B:lognormal:0.5,0.3"],
            // Hole 3 — the general tail, including the INPUT ALIGNMENT.
            vec!["--pendant-sigma", "0.5"],
            vec!["--weight-batch-reattach", "3"],
            vec!["--thinning", "7"],
            vec!["--burn-in", "50"],
            vec!["--band-width", "5"],
            vec!["--input", "OTHER.sto"],
        ];
        for extra in cases {
            assert_ne!(base, fp(&extra), "{extra:?} is chain-defining and MUST move the fingerprint");
        }
    }
}

/// ★★ **W6.B — the rate-guard CENSUS: the table cannot silently miss a flag.**
///
/// ⛔ A hand-written list of 25 flags is exactly the shape this repo has recorded going stale over
/// and over ([[hand-maintained-list-drift-class]]) — and the failure mode here is the silent one: a
/// NEW `*_prior` flag added without a guard row reintroduces the frozen-chain defect for that
/// parameter, with no error anywhere.  ⇒ the population is DERIVED from `args.rs`'s own field list
/// and compared to the table as SETS, so a new flag fails this test until it is dispositioned.
#[cfg(test)]
mod rate_guard_census {
    /// Every `f64` field on `Cmd::Mcmc` that SCALES A PRIOR, read out of the clap source.
    ///
    /// ⛔ WIDENED 2026-12-16, because the old population was NARROWER THAN THE DEFECT CLASS and two
    /// live defects sat in the gap.  It matched only names containing `prior`; a Dirichlet
    /// CONCENTRATION is not called a prior, so `--raser-persite-conc 0` and `--mutsel-sites-conc 0`
    /// were invisible to a census whose own failure message is about a "DEGENERATE prior and a
    /// silently frozen chain" — which is exactly what they produced (✔ MEASURED: exit 0, ONE
    /// distinct logL over 20 iterations, empty stderr, against 13 and 15 distinct at the default).
    ///
    /// ⚠ Their SIBLINGS were all guarded — `--cat-alpha`, `--raser-alpha`, `--partition-conc`,
    /// `--site-omega-conc`, the empty ν-grid — which is why these two survived: a defect surrounded
    /// by working guards reads as covered.
    ///
    /// ⚠ `weight_*` is EXCLUDED deliberately, not by oversight: a move weight of zero legally turns
    /// that move off, so it is a different class with the opposite default.
    fn prior_fields() -> Vec<String> {
        let src = include_str!("../args.rs");
        let mut out: Vec<String> = Vec::new();
        // ⛔ SCOPED TO THE `Mcmc` VARIANT.  The doc said "on `Cmd::Mcmc`" while the scrape read the
        // WHOLE file, so fields of OTHER subcommands entered the population: ✔ `mcmc_alpha` is a
        // `MarginalLikelihood` field (`args.rs:1518` opens that variant, the field is at :1535) and
        // was reported as an unguarded `mcmc` prior.  A census that names a flag the subcommand does
        // not have sends the next reader to add a guard for an argument that cannot be passed.
        let mut in_mcmc = false;
        for line in src.lines() {
            if line.starts_with("    Mcmc {") {
                in_mcmc = true;
                continue;
            }
            // Any other variant header at the same indentation ends the `Mcmc` block.
            if in_mcmc
                && line.starts_with("    ")
                && !line.starts_with("     ")
                && line.trim_end().ends_with('{')
                && line.trim_start().chars().next().is_some_and(|c| c.is_ascii_uppercase())
            {
                break;
            }
            if !in_mcmc {
                continue;
            }
            let t = line.trim();
            // ⛔ WIDENED AGAIN 2026-12-16, and the gap was a TYPE not a name: the scrape matched
            // `: f64,` only, so a prior scale behind an `Option` could never enter the population
            // whatever it was called.  ✔ TWO live defects sat there — `--coalescent-ne 0` (native
            // exit 0, 4 distinct logL; reference exit 1) and `--indel-rate-prior-mean 0` (native
            // exit 0, TWO distinct logL — a frozen chain — against reference exit 1).  The census's
            // own failure message is about "a DEGENERATE prior and a silently frozen chain", which
            // is literally what the second one produced while the census could not see it.
            let Some(name) = t.strip_suffix(": f64,").or_else(|| t.strip_suffix(": Option<f64>,")) else { continue };
            if name.contains(' ') || name.starts_with("weight_") {
                continue;
            }
            // ⚠ THE NAME RULE HAS NOW FAILED TWICE, and the entries record both: `_conc` was added
            // when two Dirichlet CONCENTRATIONS turned out not to be called "prior", and `_ne` is
            // added here because a FIXED population size is a prior hyperparameter under a name
            // that contains none of the other three (✔ `--coalescent-ne 0` measured: native exit 0
            // with 4 distinct logL, reference exit 1).  A name rule cannot be proved complete; what
            // it can do is grow on evidence, which is why each clause cites its defect.
            if name.contains("prior")
                || name.ends_with("_conc")
                || name.ends_with("_alpha")
                || name.ends_with("_sd")
                || name.ends_with("_ne")
            {
                out.push(name.to_string());
            }
        }
        out.sort();
        out.dedup();
        out
    }

    /// The flags the guard covers, derived from the guard block's own source text — so the census
    /// reads what SHIPS rather than a second copy of the list.
    fn guarded_flags() -> Vec<String> {
        // ⛔ Parses BOTH guard loops by their header, and takes the FIELD by POSITION.
        //
        // ✔ MEASURED: the previous version split the source on the literal
        // "must be positive finite, got {v} (set via {flag})" and read the variable with
        // `rsplit(',').nth(1)`.  Both broke the moment the rows gained a DOMAIN column — the message
        // became `must be {}, got ...` (derived from the domain, so a row cannot check one thing and
        // say another) and `nth(1)` started returning `D::PosFinite`.  The census then reported all
        // twenty-six ALREADY-GUARDED flags as unguarded.  A scraper keyed on a SHAPE breaks when the
        // shape changes; keying on the loop header and the field's position is the narrowest contract
        // that survives adding a column.
        //
        // ⚠ There are TWO loops and both must be read.  The tree-prior one sits inside
        // `let mode2_json = if time_tree { ... }` — correct for it, since every flag it names implies
        // `--time-tree` — but that placement is exactly why the OWNER rows had to move out: ✔ MEASURED,
        // `--sample-cat --cat-alpha 0` still exited 0 with its row in that block, because the block
        // had not run.  A census over field NAMES cannot see reachability; only spawning the binary can.
        let src = include_str!("mcmc.rs");
        let mut out = Vec::new();
        let mut rest = src;
        // ⛔ The needle OMITS the closing paren ON PURPOSE.  ✔ It used to read
        // "for (term, param, flag, v, dom) in [" and BROKE THE DAY A COLUMN WAS ADDED — the owner
        // loop became `(term, param, flag, v, dom, owner_on)`, the scraper matched only the OTHER
        // loop, and the census reported eight ALREADY-GUARDED flags as unguarded.  That is the
        // second time this scraper has broken on a shape change, and the comment below already
        // said so.  Matching the stable PREFIX is what makes "survives adding a column" true
        // rather than merely intended.
        while let Some(i) = rest.find("for (term, param, flag, v, dom") {
            let after = &rest[i..];
            let close = after.find("\n    ] {").or_else(|| after.find("\n        ] {")).unwrap_or(after.len());
            for line in after[..close].lines() {
                let t = line.trim();
                if !t.starts_with("(\"") || !t.ends_with("),") {
                    continue;
                }
                // ("term", "param", "--flag", FIELD, D::Domain),
                let parts: Vec<&str> = t.trim_end_matches("),").split(',').collect();
                if parts.len() >= 5 {
                    // ⚠ An `Option` row names its field as `field.unwrap_or(default)` so the
                    // EFFECTIVE value is what the domain is checked against; the census compares
                    // FIELD NAMES, so take the part before the first `.`.  Harmless for a plain
                    // field name, and it is what lets an `Option<f64>` prior be covered at all.
                    let field = parts[3].trim();
                    out.push(field.split('.').next().unwrap_or(field).to_string());
                }
            }
            rest = &after[close.max(1)..];
        }
        out.sort();
        out.dedup();
        // ⛔ NON-VACUITY: a scraper that matches nothing would report every flag as unguarded, which
        // is what just happened.  The guard tables are never empty.
        assert!(
            out.len() >= 25,
            "the guard-table scraper found only {} row(s) — it is broken, not the code",
            out.len()
        );
        out
    }

    /// ⛔ **Fields deliberately NOT guarded, each with the measurement that justifies it.**  An entry
    /// here is a visible edit in a reviewed diff; the alternative — a field quietly absent from both
    /// lists — is how the defect returns.
    const DECLARED_UNGUARDED: &[(&str, &str)] = &[
        ("bl_prior_rate",
         "✔ MEASURED: 0 is the documented OFF sentinel (`bl_prior_rate <= 0 ⇒ None`) and runs \
          correctly — 11 distinct logL, IDENTICAL to the no-flag chain.  Guarding it would delete a \
          shipped feature.  This single row is why the guard is a TABLE and not a loop."),
        // ⛔ The cap>2 DYNFIELD family is OMITTED from the port by STANDING OWNER DIRECTIVE, and
        // `--sample-dynfield` plus its 25 siblings are REFUSED BY NAME at the top of this handler.
        // Their scales entered this population only when it widened to `Option<f64>`; guarding a
        // flag whose feature cannot be switched on would be a guard nothing can reach.
        ("dyn_dynfield_arch_conc",
         "✔ UNREACHABLE: the archetype-DP concentration is read only on the `--sample-dynfield` path, \
          and that flag plus its 25 siblings are REFUSED BY NAME at the top of this handler (the \
          cap>2 family is omitted from the port by STANDING OWNER DIRECTIVE, not by oversight).  A \
          guard here could never fire, and writing one would imply the feature is reachable."),
        ("dyn_dynfield_field_rate_alpha",
         "✔ UNREACHABLE for the same reason as `dyn_dynfield_arch_conc`: the per-CLUSTER field-flip \
          Γ shape belongs to the cap>2 dynfield likelihood, whose entry flag is refused by name.  It \
          entered this population only when the scrape widened to `Option<f64>`."),
        ("dyn_dynfield_site_rate_alpha",
         "✔ UNREACHABLE for the same reason: the per-SITE substitution-rate Γ shape is the sibling of \
          the field-rate one above, read on the same refused cap>2 path.  Listed separately rather \
          than as one wildcard row so that porting dynfield later must revisit each by name."),
    ];

    /// ⛔ Fields guarded by a STANDALONE `if` rather than a table row — each pinned by a NEEDLE the
    /// census asserts still occurs in this file, so parking a field here cannot hide a guard that
    /// was later deleted.  (Without the needle this list would be an unchecked free pass, which is
    /// the failure mode a declaration list invites.)
    const GUARDED_OUTSIDE_THE_TABLE: &[(&str, &str, &str)] = &[
        ("clock_sd", "logSd must be positive finite",
         "✔ Guarded since the `--clock-sd 0` frozen-chain repair, but the guard's TERM NAME is \
          conditional (strictClockTerm vs uclnClockTerm) and it shares its block with a FINITENESS \
          check on clock_mean, so it does not fit the table's single-domain row shape."),
    ];

    #[test]
    fn every_prior_rate_flag_is_guarded_or_declared() {
        let fields = prior_fields();
        // ⛔ NON-VACUITY: if the scrape stopped matching, both sets would be empty and the comparison
        //    below would pass while checking nothing — the failure mode a source scrape invites.
        assert!(fields.len() >= 20, "only {} prior fields scraped from args.rs — the scrape broke", fields.len());
        let guarded = guarded_flags();
        assert!(guarded.len() >= 20, "only {} guarded fields scraped — the guard block moved", guarded.len());

        let declared: Vec<&str> = DECLARED_UNGUARDED.iter().map(|(f, _)| *f).collect();
        // ⛔ A field may also be guarded by a standalone `if`; its NEEDLE must still be in the file,
        // so the escape cannot outlive the guard it points at.
        let src_self = include_str!("mcmc.rs");
        let elsewhere: Vec<&str> = GUARDED_OUTSIDE_THE_TABLE.iter().map(|(f, _, _)| *f).collect();
        for (f, needle, _) in GUARDED_OUTSIDE_THE_TABLE {
            assert!(
                src_self.contains(needle),
                "GUARDED_OUTSIDE_THE_TABLE claims `{f}` is guarded by a check matching {needle:?}, \
                 and that text is GONE from this file — either the guard was deleted (restore it, or \
                 move the field to a table row) or it was reworded (update the needle)."
            );
        }
        let missing: Vec<&String> = fields
            .iter()
            .filter(|f| !guarded.contains(f) && !declared.contains(&f.as_str()) && !elsewhere.contains(&f.as_str()))
            .collect();
        assert!(
            missing.is_empty(),
            "these prior-rate flags are neither guarded nor declared: {missing:?} — a zero or NaN \
             there gives a DEGENERATE prior and a silently frozen chain.  Add a guard row, or declare \
             it in DECLARED_UNGUARDED with the measurement that justifies it."
        );

        // ...and the declaration list must not OUTLIVE its subject.
        let stale: Vec<&str> = declared.iter().copied().chain(elsewhere.iter().copied())
            .filter(|d| !fields.iter().any(|f| f == d)).collect();
        assert!(stale.is_empty(), "a declaration names fields that no longer exist: {stale:?}");
        for (f, why) in DECLARED_UNGUARDED {
            assert!(why.len() > 80, "the declaration for {f} is a placeholder, not a reason");
        }
        // ⛔ The SAME bar for the other escape list — otherwise the cheaper one becomes the one
        // everybody uses.  ✔ This check fired on its own first use: three dynfield rows above
        // shipped with a 58-character reason and the test named them.
        for (f, _, why) in GUARDED_OUTSIDE_THE_TABLE {
            assert!(why.len() > 80, "the declaration for {f} is a placeholder, not a reason");
        }
    }
}

#[cfg(test)]
mod descriptor_key_census {
    //! ★★ **PORT-DEBT A-4 — the four `OWNER_CAPS`-adjacent descriptor keys, now CHECKED.**
    //!
    //! The register's row: *"`requiresLeafAnnotations`, `requiresBinaryTree`, `ingestGapsAsMissing`,
    //! `impliesTimeTreeMessage` — each measured to agree cross-tier today; each is a drift site."*
    //! ⚠ That measurement was from W8-7b (2026-11-29).  ✔ RE-MEASURED 2026-12-21, and the four are
    //! NOT one population — they are in three different states, which is why only one was derived:
    //!
    //! | key | state |
    //! |---|---|
    //! | `impliesTimeTreeMessage` | already DERIVED (4 readers; W8-4 wired it) |
    //! | `ingestGapsAsMissing` | ✔ DERIVED here — was `gaps_as_missing: electric_monk` |
    //! | `requiresLeafAnnotations` | still hand-written per flag; pinned below |
    //! | `requiresBinaryTree` | ✔ MEASURED **INERT on BOTH tiers**; pinned below |
    //!
    //! ⛔ **`requiresBinaryTree` is not a drift site, and the measurement is what settles it.** On a
    //! trifurcating fixture BOTH tiers refuse with the SAME sentence — *"input tree is not binary:
    //! node '*1' has degree 4 > 3 (multifurcations are not supported)"* — and they refuse it with **no
    //! `--masco` present at all**, so the check is UNCONDITIONAL and shared at ingest rather than
    //! keyed on the declaration. ⇒ deriving it would change nothing; what is owed is saying so, here,
    //! so the next reader does not re-derive it.
    use evolmoves::cli::plugin_descriptors::all_plugins;

    /// Every plugin declaring `ingestGapsAsMissing`, and the native flag that must drive it.
    /// ⛔ The production derivation `die()`s on an UNBOUND declarer rather than defaulting to
    /// `false` — a silently skipped gaps-as-missing ingest is the issue-#159 silent-drop class.
    const GAPS_AS_MISSING_BINDINGS: &[(&str, &str)] = &[("electric-monk", "electricMonk")];

    /// Every plugin declaring `requiresLeafAnnotations`, and the native sidecar flag that supplies
    /// them.  ⚠ STILL HAND-WRITTEN per flag in the arms above; this census is the counterweight.
    const LEAF_ANNOTATION_BINDINGS: &[(&str, &str)] = &[
        ("seir-phydyn-tree-prior", "--seir-phydyn-deme-data"),
        ("bdmm-tree-prior", "--bdmm-deme-data"),
        ("masco-tree-prior", "--masco-deme-data"),
        ("trait-ctmc", "--trait-data"),
    ];

    #[test]
    fn every_gaps_as_missing_declarer_has_a_native_flag_binding() {
        let declared: Vec<String> = all_plugins()
            .into_iter()
            .filter(|p| p.ingest_gaps_as_missing == Some(true))
            .map(|p| p.name.clone())
            .collect();
        let bound: Vec<String> = GAPS_AS_MISSING_BINDINGS.iter().map(|(n, _)| (*n).to_string()).collect();
        assert_eq!(
            declared, bound,
            "the ingestGapsAsMissing declarers moved.  The production derivation die()s on an unbound \
             declarer, so add the flag binding there AND here in the same change."
        );
        // Non-vacuity: a census over an EMPTY declared set would pass trivially.
        assert!(!declared.is_empty(), "no plugin declares ingestGapsAsMissing — the key has gone");
    }

    #[test]
    fn every_leaf_annotation_declarer_has_a_sidecar_flag_the_cli_requires() {
        let declared: Vec<String> = all_plugins()
            .into_iter()
            .filter(|p| p.requires_leaf_annotations.as_ref().is_some_and(|v| !v.is_empty()))
            .map(|p| p.name.clone())
            .collect();
        let bound: Vec<String> = LEAF_ANNOTATION_BINDINGS.iter().map(|(n, _)| (*n).to_string()).collect();
        assert_eq!(
            declared, bound,
            "the requiresLeafAnnotations declarers moved.  Each one needs a hand-written sidecar \
             requirement in the arms above (it is NOT derived from the descriptor), so a new declarer \
             without one would run with its per-leaf data silently absent."
        );
        // ⛔ The flag each is bound to must actually EXIST in this file's refusals, or the binding is
        //    a claim about code that is not there.
        let src = include_str!("mcmc.rs");
        for (name, flag) in LEAF_ANNOTATION_BINDINGS {
            assert!(
                src.contains(flag),
                "{name} declares requiresLeafAnnotations and is bound to {flag}, but that flag does \
                 not appear in this file — the hand-written requirement is missing"
            );
        }
    }

    #[test]
    fn requires_binary_tree_is_declared_but_inert_on_both_tiers() {
        // ✔ MEASURED 2026-12-21: a trifurcating tree is refused by BOTH tiers with the same sentence
        //   and with NO --masco present, so the ingest check is unconditional and the declaration
        //   drives nothing.  This pins the premise, so the day the check becomes conditional — or a
        //   declarer appears that the unconditional check would NOT catch — someone has to revisit it.
        let declared: Vec<String> = all_plugins()
            .into_iter()
            .filter(|p| p.requires_binary_tree == Some(true))
            .map(|p| p.name.clone())
            .collect();
        assert_eq!(
            declared,
            vec!["seir-phydyn-tree-prior", "bdmm-tree-prior", "masco-tree-prior"],
            "the requiresBinaryTree declarers moved; re-measure whether the UNCONDITIONAL ingest check \
             still covers every one of them before treating this key as inert"
        );
        // The unconditional check must still be the thing that enforces it.
        let io_src = include_str!("../../../io/mod.rs");
        assert!(
            io_src.contains("multifurcations are not supported"),
            "the unconditional ingest binary-tree check has moved or been reworded — requiresBinaryTree \
             is only inert BECAUSE that check fires for every run"
        );
    }
}
