//! ★★ **W2-6 — the WASM EXPORT CENSUS: every numeric export has a DECLARED oracle.**
//!
//! W2-2 gave the wasm tier an oracle for the ENGINE CHAIN: one trajectory digest per golden cell,
//! native vs wasm. This census answers the question that immediately follows — **what does that cover,
//! and what does it not?** — for the whole export surface, so the answer cannot quietly go stale.
//!
//! ⛔ **This is the hand-maintained-list-drift defence applied to the harness's OWN coverage claim.**
//! Precedents: `the_cli_mirror_covers_every_capability_assert`, `every_golden_family_has_a_cargo_gate_file`.
//! A new export added later with no entry here would be an un-oracled numeric surface that nothing names.
//!
//! ## The population, and why THIS one
//! ⚠ The plan row's "167 `pub fn`" is NOT reproducible from any grep and was replaced by a NAMED
//! population. ✔ Measured in `rust/src/wasm_api.rs`: **181** `pub fn` (any), **134** `^pub fn`
//! (top-level free functions), **159** `#[wasm_bindgen` attributes, **79** `^pub fn engine_`; and
//! `rust/pkg/evolmoves.d.ts` carries **134** `export function` — which is why 134 and "167" were
//! conflated. ⇒ the census asserts over the **134 top-level `pub fn`**: exactly the set that becomes a
//! `.d.ts` export, i.e. the surface a caller can reach.
//!
//! ## The five coverage classes — the class IS the disposition
//! Each class says WHERE the export's numeric answer is asserted after the TS kernel is deleted. Four of
//! the five need no per-row prose, for the same reason the refusal register's self-disposing classes do
//! not: a per-row paraphrase of "the chain exercises this" sixty-four times is placeholder text.
//!
//! | class | n | where its answer is asserted |
//! |---|---|---|
//! | `chain` | 64 | on the path of at least one digest-bearing `mcmc` golden cell ⇒ **W2-2 covers it** |
//! | `needs-cell` | 29 | a chain WOULD cover it, but no digest-bearing cell exercises that owner ⇒ the fix is a new CELL (W3.A), not a new oracle |
//! | `needs-probe` | 26 | not reachable from any chain ⇒ needs its own probe (W2-3) or the absolute tier (W4) |
//! | `io` | 10 | text in / text out, no numeric question ⇒ W2-4's `io` golden family |
//! | `none-needed` | 5 | a dump, handle, or provenance fingerprint — no numeric answer to assert |
//!
//! ## ★ THE CENSUS'S ACTUAL FINDING
//! **The four digest-bearing `mcmc` cells exercise base TKF92, +Γ4, GTR and GY94-codon — so 29
//! owner-specific numeric exports are NOT covered by W2-2 today.** They are not un-oracle-able; they need
//! a golden cell that turns that owner on. That is a concrete work-list for W3.A, derived rather than
//! guessed.
//!
//! ⚠ **And the `needs-probe` bucket is not a residue — it has structure worth reading.** The chain runs
//! the FULL envelope, so the **banded / local / linear-space** `smide_*` variants are never on its path;
//! likewise the FSA warm-start aligner (`init`, not a chain), the stepping-stone marginal likelihood, and
//! the post-run readouts. These are precisely the suites W5 and W2-3 are for.
//!
//! ## ⛔ TWO HONEST LIMITS, stated because a census that overclaims is worse than none
//! **(1) This asserts that every export has a DECLARED oracle — not that the oracle has been PROVEN to
//! cover it.** `chain` is a reading of the call path, not a measured per-export assertion.
//!
//! **(2) Chain coverage covers the COMPUTATION, not the WRAPPER.** A `#[wasm_bindgen]` export is a thin
//! shim over a Rust fn the chain also calls; a bug in the SHIM (argument order, a units or layout
//! conversion) moves no trajectory digest and is invisible here. ⇒ `chain` must not be read as "this
//! export is tested".
//!
//! ★ Which is also why W2-3's probes are NOT made redundant by W2-2, and the census does not claim they
//! are: **a chain digest proves AGREEMENT; a probe LOCALISES a disagreement.** Five of W2-3's seven named
//! probes sit in the `chain` class here, and should still be built.

/// One export and where its numeric answer is asserted.
struct Export {
    name: &'static str,
    class: &'static str,
    /// The declared return type — the signal that separates a numeric answer from a text one.
    ret: &'static str,
}

/// ✔ Generated from `rust/src/wasm_api.rs` on 2026-11-27 and classified by reading the names, the return
/// types, and which owners the digest-bearing cells turn on.
const EXPORTS: &[Export] = &[

    Export { name: "detgemm_fingerprint", class: "none-needed", ret: "-> String" },
    Export { name: "det_exp", class: "chain", ret: "-> f64" },
    Export { name: "det_ln", class: "chain", ret: "-> f64" },
    Export { name: "det_ln_1p", class: "chain", ret: "-> f64" },
    Export { name: "det_exp_m1", class: "chain", ret: "-> f64" },
    Export { name: "det_powf", class: "chain", ret: "-> f64" },
    Export { name: "det_log2", class: "chain", ret: "-> f64" },
    Export { name: "det_log10", class: "chain", ret: "-> f64" },
    Export { name: "det_sin", class: "chain", ret: "-> f64" },
    Export { name: "det_cos", class: "chain", ret: "-> f64" },
    Export { name: "det_tan", class: "chain", ret: "-> f64" },
    Export { name: "det_asin", class: "chain", ret: "-> f64" },
    Export { name: "det_acos", class: "chain", ret: "-> f64" },
    Export { name: "det_atan", class: "chain", ret: "-> f64" },
    Export { name: "det_atan2", class: "chain", ret: "-> f64" },
    Export { name: "det_sinh", class: "chain", ret: "-> f64" },
    Export { name: "det_cosh", class: "chain", ret: "-> f64" },
    Export { name: "det_tanh", class: "chain", ret: "-> f64" },
    Export { name: "det_asinh", class: "chain", ret: "-> f64" },
    Export { name: "det_acosh", class: "chain", ret: "-> f64" },
    Export { name: "det_atanh", class: "chain", ret: "-> f64" },
    Export { name: "det_cbrt", class: "chain", ret: "-> f64" },
    Export { name: "det_hypot", class: "chain", ret: "-> f64" },
    Export { name: "smide_log_forward_full", class: "needs-probe", ret: "-> f64" },
    Export { name: "dense_reversible_exp_wasm", class: "chain", ret: "-> Option<DenseReversibleExpWasm>" },
    Export { name: "smide_forward_full_wasm", class: "needs-probe", ret: "-> Option<SmideForwardMatrixWasm>" },
    Export { name: "smide_probspace_forward_full_wasm", class: "needs-probe", ret: "-> Option<SmideProbspaceForwardMatrixWasm>" },
    Export { name: "smide_forward_local_wasm", class: "needs-probe", ret: "-> Option<SmideForwardMatrixWasm>" },
    Export { name: "smide_probspace_forward_banded_wasm", class: "needs-probe", ret: "-> Option<SmideProbspaceForwardMatrixWasm>" },
    Export { name: "smide_probspace_forward_local_wasm", class: "needs-probe", ret: "-> Option<SmideProbspaceForwardMatrixWasm>" },
    Export { name: "smide_linspace_forward_full_wasm", class: "needs-probe", ret: "-> Option<SmideLinSpaceForwardWasm>" },
    Export { name: "smide_probspace_linspace_forward_full_wasm", class: "needs-probe", ret: "-> Option<SmideLinSpaceProbspaceForwardWasm>" },
    Export { name: "smide_linspace_forward_banded_wasm", class: "needs-probe", ret: "-> Option<SmideLinSpaceForwardWasm>" },
    Export { name: "smide_linspace_forward_local_wasm", class: "needs-probe", ret: "-> Option<SmideLinSpaceForwardWasm>" },
    Export { name: "felsenstein_column_log_prob", class: "chain", ret: "-> f64" },
    Export { name: "pair_column_log_prob_wasm", class: "chain", ret: "-> f64" },
    Export { name: "felsenstein_batch_columns_log_prob", class: "chain", ret: "-> Vec<f64>" },
    Export { name: "felsenstein_batch_columns_log_profile", class: "chain", ret: "-> Vec<f64>" },
    Export { name: "felsenstein_batch_updown", class: "chain", ret: "-> Vec<f64>" },
    Export { name: "engine_log_sub", class: "chain", ret: "-> f64" },
    Export { name: "engine_trait_loglik", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_parse_tree_and_msa", class: "io", ret: "-> String" },
    Export { name: "engine_suppress_degree2_nodes", class: "io", ret: "-> String" },
    Export { name: "engine_simulate_history", class: "needs-probe", ret: "-> String" },
    Export { name: "engine_history_to_stockholm", class: "io", ret: "-> String" },
    Export { name: "engine_run_mcmc_minimal", class: "chain", ret: "-> String" },
    Export { name: "engine_run_mcmc_minimal_gamma", class: "chain", ret: "-> String" },
    Export { name: "engine_run_mcmc_minimal_mix", class: "chain", ret: "-> String" },
    Export { name: "engine_run_mcmc_native", class: "chain", ret: "-> String" },
    Export { name: "engine_run_mcmc_native_trajectory_hash", class: "chain", ret: "-> String" },
    Export { name: "engine_derive_mode2_wire", class: "none-needed", ret: "-> String" },
    Export { name: "engine_builtin_protein_matrix", class: "io", ret: "-> String" },
    Export { name: "engine_load_model_dense", class: "io", ret: "-> String" },
    Export { name: "engine_newick_ordered_edges", class: "io", ret: "-> String" },
    Export { name: "engine_branch_site_repair_probe", class: "needs-cell", ret: "-> String" },
    Export { name: "engine_log_sub_invariable", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_log_sub_gamma", class: "chain", ret: "-> f64" },
    Export { name: "engine_parse_newick", class: "io", ret: "-> String" },
    Export { name: "engine_newick_roundtrip", class: "io", ret: "-> String" },
    Export { name: "engine_parse_sampling_date", class: "io", ret: "-> String" },
    Export { name: "engine_decode_stockholm_annotations", class: "io", ret: "-> String" },
    Export { name: "engine_felsenstein_params_dbg", class: "none-needed", ret: "-> String" },
    Export { name: "expm_pade13_json", class: "needs-probe", ret: "-> String" },
    Export { name: "engine_log_history_root_pswm_dbg", class: "none-needed", ret: "-> String" },
    Export { name: "engine_build_gtr_q", class: "chain", ret: "-> Vec<f64>" },
    Export { name: "engine_sample_dirichlet", class: "chain", ret: "-> Vec<f64>" },
    Export { name: "engine_sample_gamma_block", class: "chain", ret: "-> Vec<f64>" },
    Export { name: "engine_log_history_root_pswm_mix", class: "needs-cell", ret: "-> String" },
    Export { name: "engine_holmes_rubin_estep_flat", class: "chain", ret: "-> Vec<f64>" },
    Export { name: "engine_holmes_rubin_estep_gtrmix", class: "chain", ret: "-> Vec<f64>" },
    Export { name: "engine_carried_clv_score_edge", class: "chain", ret: "-> f64" },
    Export { name: "engine_carried_clv_score_edge_mix", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_log_indel", class: "chain", ret: "-> f64" },
    Export { name: "engine_log_gap_prob", class: "chain", ret: "-> f64" },
    Export { name: "engine_branch_slide_chain", class: "chain", ret: "-> String" },
    Export { name: "engine_move_chain", class: "chain", ret: "-> String" },
    Export { name: "engine_build_gy94_q", class: "chain", ret: "-> String" },
    Export { name: "engine_trace_stop_ess_logl", class: "needs-probe", ret: "-> String" },
    Export { name: "stepping_stone_ladder", class: "needs-probe", ret: "-> String" },
    Export { name: "stepping_stone_estimate", class: "needs-probe", ret: "-> String" },
    Export { name: "engine_mixfrag_indel_score", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_raser_logsub", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_summed_out_ell", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_log_ancestral_seqs_prob", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_mutsel_logsub", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_tkfdp_sub_logl", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_tkfdp_log_prior", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_rate4site", class: "needs-probe", ret: "-> String" },
    Export { name: "engine_mutsel_sites_logsub", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_cat_logsub", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_partition_logsub", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_mixdom_forward_logz", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_mixdom_forward_logz_ordered", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_mixdom_segment_posteriors_ordered", class: "needs-cell", ret: "-> String" },
    Export { name: "engine_mixdom_param_prior", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_mixdom_estep_ordered", class: "needs-cell", ret: "-> String" },
    Export { name: "engine_cmixture_logsub", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_sym_eig_full", class: "chain", ret: "-> Vec<f64>" },
    Export { name: "engine_cmixture_estep_diag", class: "needs-cell", ret: "-> String" },
    Export { name: "engine_site_omega_logsub", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_site_nu_logsub", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_branch_omega_logsub", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_branch_site_omega_logsub", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_site_omega_logsub_map", class: "needs-cell", ret: "-> f64" },
    Export { name: "engine_column_coords_keys", class: "none-needed", ret: "-> String" },
    Export { name: "engine_log_history_root_pswm", class: "chain", ret: "-> String" },
    Export { name: "engine_align_nodes", class: "chain", ret: "-> String" },
    Export { name: "engine_triad_elim", class: "chain", ret: "-> Vec<f64>" },
    Export { name: "engine_triad_forward_traceback", class: "chain", ret: "-> String" },
    Export { name: "engine_triad_restore", class: "chain", ret: "-> String" },
    Export { name: "engine_sample_midpoint", class: "chain", ret: "-> String" },
    Export { name: "engine_log_sampled_midpoint_path_prob", class: "chain", ret: "-> f64" },
    Export { name: "engine_sample_subtree", class: "chain", ret: "-> String" },
    Export { name: "engine_log_normal_multiplier", class: "chain", ret: "-> String" },
    Export { name: "engine_propose_attachment_point", class: "chain", ret: "-> String" },
    Export { name: "engine_prune_graft_forward", class: "chain", ret: "-> String" },
    Export { name: "engine_prune_graft_align_forward", class: "chain", ret: "-> String" },
    Export { name: "engine_sample_paths", class: "chain", ret: "-> String" },
    Export { name: "engine_log_sampled_paths_prob", class: "chain", ret: "-> f64" },
    Export { name: "engine_log_align_nodes_prob", class: "chain", ret: "-> f64" },
    Export { name: "engine_handle_new", class: "chain", ret: "-> Option<EngineHandle>" },
    Export { name: "fsa_pair_posteriors_wasm", class: "needs-probe", ret: "-> Option<FsaPairPosteriorsResultWasm>" },
    Export { name: "fsa_pair_fb_logz_wasm", class: "needs-probe", ret: "-> f64" },
    Export { name: "fsa_pair_fb_linear_space_wasm", class: "needs-probe", ret: "-> Option<FsaPairFbResultWasm>" },
    Export { name: "fsa_pair_viterbi_wasm", class: "needs-probe", ret: "-> Option<FsaPairViterbiResultWasm>" },
    Export { name: "fsa_pair_viterbi_linear_space_wasm", class: "needs-probe", ret: "-> Option<FsaPairViterbiResultWasm>" },
    Export { name: "fsa_newton_log_tau_wasm", class: "needs-probe", ret: "-> f64" },
    Export { name: "fsa_distances_from_msa_wasm", class: "needs-probe", ret: "-> Vec<f64>" },
    Export { name: "fsa_bionj_wasm", class: "needs-probe", ret: "-> Option<FsaBionjResultWasm>" },
    Export { name: "fsa_fitch_presence_wasm", class: "needs-probe", ret: "-> Vec<u8>" },
    Export { name: "fsa_amap_wasm", class: "needs-probe", ret: "-> Option<FsaAmapResultWasm>" },
    Export { name: "holmes_rubin_estep", class: "chain", ret: "-> Vec<f64>" },
    Export { name: "mixdom_forward_log_z_wasm", class: "needs-cell", ret: "-> f64" },
    Export { name: "dynfield_mm_block_log_lik_wasm", class: "needs-cell", ret: "-> f64" },
];

/// The five classes, and the count the docs above state. ⛔ Hand-written literals, re-derived by the
/// test — the `STATED_COUNTS` discipline this repo uses elsewhere, for the same measured reason: a
/// count computed from the data always agrees with itself, so a reclassification would move the
/// number with no diff and no failure.
const STATED: &[(&str, usize)] = &[
    ("chain", 64),
    ("needs-cell", 29),
    ("needs-probe", 26),
    ("io", 10),
    ("none-needed", 5),
];

/// The live population: every top-level `pub fn` in `wasm_api.rs`.
///
/// ⚠ Derived from the SOURCE, not from a committed list — that is the whole mechanism. A list of names
/// maintained by hand beside the file it describes is the drift this census exists to prevent.
fn live_exports() -> Vec<String> {
    const SRC: &str = include_str!("../src/wasm_api.rs");
    SRC.lines()
        .filter_map(|l| l.strip_prefix("pub fn "))
        .filter_map(|r| r.split(['(', '<', ' ']).next())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}

#[test]
fn every_wasm_export_has_a_declared_oracle() {
    let live = live_exports();
    // ⛔ NON-VACUITY FIRST: if the `pub fn` scan ever stopped matching, both set comparisons below would
    //    pass with two empty lists and the census would read as complete while covering nothing.
    assert!(live.len() >= 120, "the export scan found only {} exports — the needle has drifted", live.len());

    let declared: Vec<String> = EXPORTS.iter().map(|e| e.name.to_string()).collect();
    let missing: Vec<&String> = live.iter().filter(|n| !declared.contains(n)).collect();
    let stale: Vec<&String> = declared.iter().filter(|n| !live.contains(n)).collect();

    assert!(
        missing.is_empty(),
        "{} wasm export(s) have NO declared oracle:\n  {}\n\
         An export with no entry is an un-oracled numeric surface that nothing names — which is exactly \
         what this census exists to prevent. Add a row naming where its answer is asserted after the TS \
         kernel is deleted: `chain` (a digest-bearing mcmc cell exercises it), `needs-cell` (a chain \
         would cover it, but no cell turns that owner on), `needs-probe` (not chain-reachable), `io` \
         (text in/out), or `none-needed` (a dump or handle).",
        missing.len(),
        missing.iter().map(|s| s.as_str()).collect::<Vec<_>>().join("\n  ")
    );
    assert!(
        stale.is_empty(),
        "{} census row(s) name an export that no longer exists:\n  {}\n\
         Either it was renamed (re-point the row) or removed (delete it — and if its class was \
         `needs-probe` or `needs-cell`, check whether that work-list item can be closed).",
        stale.len(),
        stale.iter().map(|s| s.as_str()).collect::<Vec<_>>().join("\n  ")
    );
}

#[test]
fn the_class_counts_are_what_the_docs_state() {
    for (class, want) in STATED {
        let got = EXPORTS.iter().filter(|e| e.class == *class).count();
        assert_eq!(
            got, *want,
            "class `{class}` holds {got} exports, the docs state {want}. Not automatically wrong — but \
             the counts ARE the census's finding (how much W2-2 covers, and what work remains), so move \
             the literal deliberately."
        );
    }
    // Every row's class must be one of the five, or a typo'd value would fall out of every count a
    // reader makes from this file.
    let known: Vec<&str> = STATED.iter().map(|(k, _)| *k).collect();
    for e in EXPORTS {
        assert!(known.contains(&e.class), "{}: unknown class `{}`", e.name, e.class);
    }
    assert_eq!(
        EXPORTS.len(),
        STATED.iter().map(|(_, n)| n).sum::<usize>(),
        "the per-class counts do not sum to the row count — a row is classified outside the five"
    );
}

/// ★ The census's FINDING, asserted as a shape so it cannot silently invert.
///
/// ⚠ Pinned as inequalities, not equalities: rows are expected to move from `needs-cell` to `chain` as
/// W3.A adds cells — that is the work-list burning down, and an exact pin would turn every legitimate
/// closure red. What must not change silently is the SHAPE.
#[test]
fn the_coverage_shape_holds() {
    let n = |c: &str| EXPORTS.iter().filter(|e| e.class == c).count();
    // W2-2 must cover a substantial share — if `chain` collapsed, the wasm oracle would be covering
    // almost nothing while this file still listed every export.
    assert!(n("chain") > n("needs-probe"), "chain coverage fell below the un-probed surface");
    assert!(n("chain") >= 40, "chain coverage collapsed to {}", n("chain"));
    // And there must still BE a work-list — if these emptied without the cells/probes being built, a
    // reclassification happened rather than work.
    assert!(n("needs-cell") + n("needs-probe") > 0, "the work-list emptied; was work done, or rows reclassified?");
    // Numeric exports must dominate: this is a census of NUMERIC surfaces, and if `io`/`none-needed`
    // ever outnumbered them the population predicate has drifted to the wrong file.
    assert!(n("io") + n("none-needed") < n("chain"), "the census has drifted to a non-numeric population");
}
