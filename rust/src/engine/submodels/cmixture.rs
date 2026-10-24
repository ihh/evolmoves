//! C-mixture (fixed site-class profile mixture, LG+C) likelihood, prior, E-step.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

// ============================================================================
// C-mixture (immutable site-class PROFILE mixture, LG+C) — likelihood + prior + block-Gibbs moves.  Port of
// ts/substmodels/cmixture.ts.  Scored via the profile-mixture augmented peel (per-class Q_c=ρ·π^c, per-class
// π^c root), == TS computeLogSub on the folded BlockyRateMatrix.
// ============================================================================

/// C-mixture profile-mixture log-sub — port of `computeLogSub(BlockyRateMatrix)` for the folded C-mixture
/// `sub`: `Σ_col log Σ_c w_c·f_c(col)` over the C class generators (the C-block augmented peel, marginalised
/// per column).
pub(crate) fn cmixture_log_sub_h(h: &History, rs: &CMixtureResident, table: &ObsTable) -> f64 {
    if h.tree.is_empty() || rs.weights.is_empty() {
        return 0.0;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let class_q = rs.class_qs();
    let (params, branch) = build_felsenstein_params_profile_mixture(h, root, &class_q, &rs.frequencies, &rs.weights, table);
    let aug = rs.c() * rs.a;
    let n_nodes = params.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, aug);
    let mut total = 0.0f64;
    for col in &msa {
        let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        total += column_log_prob_probspace(&params, &branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

/// C-mixture prior — port of `cMixtureBlockGibbsPrior.logProb`: `logDir(w;α_w) + Σ_c logDir(π^(c);a_π) + Σ_e
/// logGammaPdf(ρ_e;a_ρ,b_ρ)` in exactly that order (weights, then per-class freq c-ascending, then exch
/// e-ascending).  The exch prior is on the RAW ρ values (Gamma, scale-free) — NOT a normalised simplex.
pub(crate) fn cmixture_log_prior(rs: &CMixtureResident) -> f64 {
    let c = rs.c();
    let mut lp = crate::kernels::block_gibbs::log_dirichlet_density(&rs.weights, &vec![rs.alpha_w; c]);
    let a_vec = vec![rs.a_pi; rs.a];
    for ci in 0..c {
        lp += crate::kernels::block_gibbs::log_dirichlet_density(&rs.frequencies[ci], &a_vec);
    }
    for &x in &rs.exchangeabilities {
        lp += crate::kernels::block_gibbs::log_gamma_pdf(x, rs.a_rho, rs.b_rho);
    }
    lp
}

/// Value-gate entry (C-mixture): the profile-mixture log-sub for a serialized HistoryData + a hand-built
/// CMixtureResident, for a bit-identity check vs TS `computeLogSub(mixtureRateMatrixFromSlots(...))`.
pub fn cmixture_logsub_from_data(d: &HistoryData, rs: &CMixtureResident) -> f64 {
    cmixture_log_sub_h(&History::from_data(d), rs, &ObsTable::default())
}


/// Diagnostic value-export: the C-mixture E-step's per-class `ti` (flattened `C·A`) + `class_mass`,
/// for a bit-identity check of the per-class-π Holmes–Rubin E-step vs TS `holmesRubinMixtureEStep`.
pub fn cmixture_estep_diag_from_data(d: &HistoryData, rs: &CMixtureResident) -> (Vec<f64>, Vec<f64>) {
    let h = History::from_data(d);
    let (_log_l, per_class, class_mass) = cmixture_estep(rs, &h);
    let ti_flat: Vec<f64> = per_class.iter().flat_map(|p| p.ti.iter().copied()).collect();
    (ti_flat, class_mass)
}


/// The C-mixture data-informed block-Gibbs E-step — the per-class-π Holmes–Rubin mixture E-step over the
/// profile mixture (TS `holmesRubinMixtureEStep(h, blocky)`, `blocky` = the folded
/// `mixtureRateMatrixFromSlots`).  Each class `c` contributes `Q_c=build_gtr_q(ρ,π^(c))` + `π^(c)` +
/// `w_c`; the CSR tree/MSA packing is IDENTICAL to `engine_holmes_rubin_estep_gtrmix` (choose_root_hr
/// orientation for parents, canonical_root for BuildMSA) so the responsibility weighting is bit-identical.
/// Returns `(log_l, per_class {ti,nij,root_occ}, class_mass {n_c})`.
pub(crate) fn cmixture_estep(
    rs: &CMixtureResident,
    h: &History,
) -> (f64, Vec<crate::kernels::holmes_rubin::HrResult>, Vec<f64>) {
    let a = rs.a;
    let class_q = rs.class_qs();
    let nodes = get_tree_nodes(&h.tree);
    let n_nodes = (nodes.iter().copied().max().unwrap_or(0) as usize) + 1;
    let root_hr = choose_root_hr(&h.tree);
    let dir_hr = directed_topology(&h.tree, root_hr);
    let mut parent_of = vec![-1i32; n_nodes];
    for (&c, &p) in &dir_hr.parent {
        parent_of[c as usize] = p as i32;
    }
    let mut branch_len = vec![0.0f64; n_nodes];
    for c in 0..n_nodes {
        if parent_of[c] >= 0 {
            let bk = make_branch_key(parent_of[c] as Node, c as Node);
            branch_len[c] = *h.branch_length.get(&bk).unwrap_or(&0.0);
        }
    }
    let root_c = canonical_root(&h.tree);
    let dir_c = directed_topology(&h.tree, root_c);
    let post_c = postorder(&h.tree, root_c);
    let msa = build_msa(h, root_c, &dir_c, &post_c);
    let mut col_offsets = vec![0u32];
    let mut col_nodes: Vec<u32> = Vec::new();
    let mut res_offsets = vec![0u32];
    let mut res_nodes: Vec<u32> = Vec::new();
    let mut res_obs: Vec<i32> = Vec::new();
    for col in &msa {
        for &(n, _pos) in col {
            col_nodes.push(n as u32);
        }
        col_offsets.push(col_nodes.len() as u32);
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    res_nodes.push(n as u32);
                    res_obs.push(seq[pos] as i32);
                }
            }
        }
        res_offsets.push(res_nodes.len() as u32);
    }
    let n_columns = msa.len();
    // Class weight = TS `BlockyRateMatrix.getClassWeight(c)` = Σ_i (weights[c]·π^(c)_i) — the block's total
    // weighted-equilibrium mass recomputed from the stored eqmProbs, NOT the raw weights[c].  For π^(c)
    // summing to ~1 these differ by ~1 ULP (the FP sum), which the TS E-step's `prepClass` uses as `logW`;
    // matching it bit-for-bit is what the C-mixture `mixProfileGibbs` logHR needs (the weight shifts
    // `terms`→`logZmix`→`γ_c`; `ti`/`nij` cancel it, which masked it in the GTR/+Γ gates — see
    // doc/findings/rust-port-cmixture-estep-eigensolve-1ulp-2026-09-30.md).  Accumulated in i-order (`0 + …`)
    // to match TS `let w=0; for i: w += eqmProbs[c·A+i]` (eqmProbs[c·A+i] = weights[c]·π^(c)_i, mult-first).
    let class_w: Vec<f64> = (0..rs.c())
        .map(|k| {
            let w = rs.weights[k];
            let mut s = 0.0f64;
            for &p in &rs.frequencies[k] {
                s += w * p;
            }
            s
        })
        .collect();
    crate::kernels::holmes_rubin::holmes_rubin_mixture_estep(
        a, &class_q, &class_w, &rs.frequencies, n_nodes, &parent_of, &branch_len, &col_offsets,
        &col_nodes, &res_offsets, &res_nodes, &res_obs, n_columns,
    )
}

// ---------------------------------------------------------------------------
// P2 slice 1b — MT19937-driven branch-length-slide chain, run ENTIRELY in the
// Rust engine (RNG + move + full target logL + accept), so the boundary is
// crossed ONCE for the whole chain.  Port of ts BranchSliding (ts/mcmc.ts) + the
// runner's `branchSlide` accept (ts/moves/core-moves.ts).
// ---------------------------------------------------------------------------
