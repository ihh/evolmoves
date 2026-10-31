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

/// Port of TS `BlockyRateMatrix.getClassWeight(c)` (`ts/submat.ts`) — the block's total weighted-equilibrium
/// mass `Σ_i eqmProbs[c·A+i]`, where the constructor stored `eqmProbs[c·A+i] = w_c·π^(c)_i`.
///
/// ⛔ THE ASSOCIATION IS LOAD-BEARING: accumulate MULTIPLY-FIRST (`s += w*π_i`) in ascending `i` order from
/// `0.0`, exactly as TS does (`let w=0; for i: w += eqmProbs[c·A+i]`).  `w * Σ_i π_i` (sum-then-multiply) is
/// a DIFFERENT f64 — measured, it disagrees with TS on 4 of the 10 `lg-c10.json` classes, and the raw `w_c`
/// disagrees on 8 of 10 (1–3 ULP), because an empirical profile's `rootprob` sums to 0.9999999999999997…
/// 1.0000000000000007 in f64, not exactly 1.
///
/// ⚠ APPLY IT EXACTLY ONCE PER CONSUMER, where TS applies it.  TS reaches this value by two routes that must
/// NOT be composed: (a) `mixtureParamsFromRateMatrix` SEEDS the `mix.weights` slot with it, and the E-step
/// then recomputes it off the re-folded blocky — so the `--sample-cmixture` seed is pre-folded (see
/// `rust/src/bin/evolmoves/model.rs CMixtureLoaded::seed_weights`); (b) TKF-DP never seeds a slot at all —
/// `columnCRPCap2Prior` reads `params.sub` (the model file as loaded) — so its wire weights stay RAW and the
/// single application happens here, in `tkfdp_class_weight`.  Seeding the (a) value into the (b) path would
/// apply the `Σπ≠1` factor TWICE.
///
/// History: `doc/findings/rust-port-cmixture-estep-eigensolve-1ulp-2026-09-30.md` fixed the E-step site;
/// `doc/findings/rust-port-cmixture-class-weight-seed-1ulp-2026-10-30.md` fixed the CLI seed site and
/// collapsed the four hand-written copies of this three-line fold onto this one function.
pub fn class_weight(w: f64, pi: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for &p in pi {
        s += w * p;
    }
    s
}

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
    // Cluster C: this WAS a verbatim copy of `log_sub_history_mixture`'s per-column loop; both now share
    // `peel_columns_sum`.  (The `aug` assert records the invariant the old local `aug` encoded.)
    debug_assert_eq!(params.alphabet_size, rs.c() * rs.a);
    peel_columns_sum(h, root, &dir, &msa, &params, &branch)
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
    // Class weight = TS `BlockyRateMatrix.getClassWeight(c)` — the block's total weighted-equilibrium mass
    // recomputed from the stored eqmProbs, NOT the raw weights[c].  For π^(c) summing to ~1 these differ by
    // ~1 ULP (the FP sum), which the TS E-step's `prepClass` uses as `logW`; matching it bit-for-bit is what
    // the C-mixture `mixProfileGibbs` logHR needs (the weight shifts `terms`→`logZmix`→`γ_c`; `ti`/`nij`
    // cancel it, which masked it in the GTR/+Γ gates — see
    // doc/findings/rust-port-cmixture-estep-eigensolve-1ulp-2026-09-30.md).  The i-order/mult-first fold
    // lives once, in [`class_weight`].
    let class_w: Vec<f64> = (0..rs.c()).map(|k| class_weight(rs.weights[k], &rs.frequencies[k])).collect();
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

#[cfg(test)]
mod class_weight_tests {
    use super::class_weight;

    /// ★ The association of [`class_weight`] is LOAD-BEARING, not a style choice.  Three f64s that are
    /// all "the block's equilibrium mass" and are NOT the same number: the raw declared weight, the
    /// mult-first fold `Σ_i (w·π_i)` that TS `BlockyRateMatrix.getClassWeight` computes, and the
    /// sum-then-multiply `w · Σ_i π_i` that a careless port writes instead.
    ///
    /// `w` is `lg-c10.json` class 1's declared `weight`; π is a 20-component profile obtained the way a
    /// real one is — an arbitrary positive vector divided by its own f64 sum — which lands at
    /// `Σ_i π_i = 1.0000000000000004`, the same off-by-ULP condition every empirical profile in
    /// `lg-c10.json` exhibits (that file's classes sum to 0.9999999999999997…1.0000000000000007).  On
    /// this fixture the three candidates are THREE DISTINCT f64s, so the test cannot pass by accident.
    /// Measured against the live TS seeder, mult-first matches `mixtureParamsFromRateMatrix` on 10 of 10
    /// lg-c10 classes while the raw weight matches 2 and sum-then-multiply matches 4 — see
    /// `doc/findings/rust-port-cmixture-class-weight-seed-1ulp-2026-10-30.md`.
    #[test]
    fn class_weight_is_mult_first_and_differs_from_the_two_near_misses() {
        // A π whose ascending f64 sum is NOT exactly 1.0 (the empirical-profile condition).
        let a = 20usize;
        let unnorm: Vec<f64> = (0..a).map(|i| 1.0 + (i as f64) * 0.23).collect();
        let total: f64 = {
            let mut s = 0.0f64;
            for &x in &unnorm {
                s += x;
            }
            s
        };
        let pi: Vec<f64> = unnorm.iter().map(|&x| x / total).collect();
        let sum_pi: f64 = {
            let mut s = 0.0f64;
            for &p in &pi {
                s += p;
            }
            s
        };
        assert_ne!(sum_pi, 1.0, "fixture must have Σπ ≠ 1.0 in f64, else the test is vacuous");

        let w = 0.0874372454863316f64; // lg-c10 class 1's declared weight
        let mult_first = class_weight(w, &pi);
        let sum_then_mul = w * sum_pi;

        // (1) the fold is the mult-first one, bit-for-bit.
        let mut want = 0.0f64;
        for &p in &pi {
            want += w * p;
        }
        assert_eq!(mult_first.to_bits(), want.to_bits());

        // (2) it is NOT the raw weight, and NOT sum-then-multiply.  Both differ only in the last bits,
        // which is exactly why `-o`-only gates could not see the defect.
        assert_ne!(mult_first.to_bits(), w.to_bits(), "must not collapse to the raw weight");
        assert_ne!(
            mult_first.to_bits(),
            sum_then_mul.to_bits(),
            "w·Σπ is a DIFFERENT f64 from Σ(w·π) — the parenthesisation is the fix"
        );
        // ...yet all three are the same quantity to ~1e-16, so only bit comparison can tell them apart.
        assert!((mult_first - w).abs() < 1e-15);
        assert!((mult_first - sum_then_mul).abs() < 1e-15);
    }

    /// The degenerate reductions TS also satisfies: an exactly-normalised π returns the weight itself,
    /// and an empty class has zero mass.
    #[test]
    fn class_weight_reduces_on_an_exactly_normalised_pi() {
        assert_eq!(class_weight(0.25, &[0.5, 0.5]).to_bits(), 0.25f64.to_bits());
        assert_eq!(class_weight(0.25, &[]).to_bits(), 0.0f64.to_bits());
    }
}
