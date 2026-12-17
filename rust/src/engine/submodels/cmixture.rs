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
    if h.tree.is_empty() || rs.sampled.weights.is_empty() {
        return 0.0;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let class_q = rs.class_qs();
    let (params, branch) = build_felsenstein_params_profile_mixture(h, root, &class_q, &rs.sampled.frequencies, &rs.sampled.weights, table);
    // Cluster C: this WAS a verbatim copy of `log_sub_history_mixture`'s per-column loop; both now share
    // `peel_columns_sum`.  (The `aug` assert records the invariant the old local `aug` encoded.)
    debug_assert_eq!(params.alphabet_size, rs.c() * rs.cfg.a);
    peel_columns_sum(h, root, &dir, &msa, &params, &branch)
}

/// C-mixture prior — port of `cMixtureBlockGibbsPrior.logProb`: `logDir(w;α_w) + Σ_c logDir(π^(c);a_π) + Σ_e
/// logGammaPdf(ρ_e;a_ρ,b_ρ)` in exactly that order (weights, then per-class freq c-ascending, then exch
/// e-ascending).  The exch prior is on the RAW ρ values (Gamma, scale-free) — NOT a normalised simplex.
pub(crate) fn cmixture_log_prior(rs: &CMixtureResident) -> f64 {
    let c = rs.c();
    let mut lp = crate::kernels::block_gibbs::log_dirichlet_density(&rs.sampled.weights, &vec![rs.prior.alpha_w; c]);
    let a_vec = vec![rs.prior.a_pi; rs.cfg.a];
    for ci in 0..c {
        lp += crate::kernels::block_gibbs::log_dirichlet_density(&rs.sampled.frequencies[ci], &a_vec);
    }
    for &x in &rs.sampled.exchangeabilities {
        lp += crate::kernels::block_gibbs::log_gamma_pdf(x, rs.prior.a_rho, rs.prior.b_rho);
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
    let a = rs.cfg.a;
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
    let class_w: Vec<f64> = (0..rs.c()).map(|k| class_weight(rs.sampled.weights[k], &rs.sampled.frequencies[k])).collect();
    crate::kernels::holmes_rubin::holmes_rubin_mixture_estep(
        a, &class_q, &class_w, &rs.sampled.frequencies, n_nodes, &parent_of, &branch_len, &col_offsets,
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
    use super::*;
    use crate::engine::{History, HistoryData, PairwiseData};
    use crate::engine::submodels::config::CMixtureResident;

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

    // ========================================================================
    // ★★ W12 port of `ts/__tests__/substmodels-cmixture-ops.test.ts` — the C-mixture's folded
    // likelihood and its prior.
    // ========================================================================

    fn cmix_fixture() -> HistoryData {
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

    fn resident(weights: Vec<f64>, freqs: Vec<Vec<f64>>, exch: Vec<f64>) -> CMixtureResident {
        CMixtureResident {
            sampled: CMixtureSampled { weights: weights, frequencies: freqs, exchangeabilities: exch },
            adapt: CMixtureAdapt { profile_k: 1, profile_s: 8.0, profile_n_adapt: 0, profile_last_tput: 0.0, profile_k_dir: 1, exch_k: 1, profile_win: (0, 0), exch_win: (0, 0) },
            prior: CMixturePrior { alpha_w: 1.0, a_pi: 1.0, a_rho: 1.0, b_rho: 1.0 },
            cfg: CMixtureCfg { normalize: true, a: 4, w_weight: 0.0, w_profile: 0.0, w_exch: 0.0, class_q_raw: Vec::new() },
        }
    }

    /// **ONE class collapses the C-mixture peel to the ordinary single-class one.**
    ///
    /// ⛔ The C-mixture is a PROFILE mixture — per-class `(Q_c, π^(c))` — peeled over the augmented
    /// `C·A` alphabet. At `C = 1` the augmentation is the identity, so the answer must be the plain
    /// `engine_log_sub` over that class's generator. If it were not, every reduction the C-mixture's
    /// align/topology widening rests on would be resting on nothing.
    #[test]
    fn a_single_class_cmixture_peel_equals_the_ordinary_one() {
        let d = cmix_fixture();
        let h = History::from_data(&d);
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
        let q = crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true);
        let rs = resident(vec![1.0], vec![pi.clone()], exch);
        let got = cmixture_log_sub_h(&h, &rs, &ObsTable::default());
        let want = crate::engine::engine_log_sub(&d, &q, &pi, &ObsTable::default());
        assert!(want.is_finite(), "the single-class reference is not finite");
        assert!((got - want).abs() < 1e-9, "C=1 mixture {got} != plain {want}");
    }

    /// **TWO IDENTICAL classes are also the single-class answer — whatever the weights.**
    ///
    /// ⛔ A sharper reduction than `C = 1`, because it actually EXERCISES the mixture: the per-column
    /// `log Σ_c w_c f_c` has two live terms whose `f_c` coincide, so it collapses only if the weights
    /// are normalised and the marginalisation is per COLUMN rather than per history. ⚠ A mixture
    /// marginalised at the wrong level would still be finite, still respond to the weights, and be
    /// wrong by a Jensen gap that no single-class test can see.
    #[test]
    fn two_identical_classes_collapse_to_one_whatever_the_weights() {
        let d = cmix_fixture();
        let h = History::from_data(&d);
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
        let one = cmixture_log_sub_h(&h, &resident(vec![1.0], vec![pi.clone()], exch.clone()), &ObsTable::default());
        for w in [vec![0.5, 0.5], vec![0.9, 0.1], vec![0.01, 0.99]] {
            let two = cmixture_log_sub_h(
                &h, &resident(w.clone(), vec![pi.clone(), pi.clone()], exch.clone()), &ObsTable::default(),
            );
            assert!((two - one).abs() < 1e-9, "weights {w:?}: {two} != {one}");
        }
        // ⛔ NON-VACUITY: two DIFFERENT classes must give a different answer, or the collapse above is
        //    a statement about a mixture that is never really mixing.
        let pi2 = vec![0.1, 0.4, 0.4, 0.1];
        let diff = cmixture_log_sub_h(
            &h, &resident(vec![0.5, 0.5], vec![pi.clone(), pi2], exch), &ObsTable::default(),
        );
        assert!(diff.is_finite() && (diff - one).abs() > 1e-6, "two distinct classes scored as one");
    }

    /// **The prior is Dirichlet(weights) + Dirichlet(each π) + Gamma(each ρ), and refuses out of
    /// support.**
    ///
    /// ⚠⚠ **THE ρ HALF USES THE UNGUARDED `log_gamma_pdf`, AND THAT IS FAITHFUL — measured, after my
    /// first assertion claimed the opposite.** I asserted that a zero exchangeability must LOWER the
    /// prior; it scores **`+inf`** at `shape < 1`. ✔ But the reference does the same:
    /// `ts/substmodels/cmixture.ts:334` is `logGammaPdf(x, aRho, bRho)` — the UNGUARDED spelling, one
    /// of the eleven TS sites that take it (W12-15's two-copy finding). So the Rust is a correct port
    /// of a reference edge case, not a defect of its own.
    ///
    /// ⛔ And it is **NOT REACHABLE from the CLI today**, measured rather than assumed: `a_rho` is
    /// hard-coded to `1.0` at the `--sample-cmixture` wire (`commands/mcmc.rs`), where the density is
    /// NaN rather than `+inf`; and it would additionally need an exactly-zero exchangeability, which
    /// `lg-c10.json` does not have (0 of 380 entries). ⇒ pinned as the SHARED behaviour it is, with the
    /// reachability recorded, rather than "fixed" into a divergence from the reference.
    #[test]
    fn the_cmixture_prior_sums_its_three_families_and_refuses_non_positive_parameters() {
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
        let rs = resident(vec![0.6, 0.4], vec![pi.clone(), pi.clone()], exch.clone());
        let lp = cmixture_log_prior(&rs);
        assert!(lp.is_finite(), "a valid C-mixture prior is {lp}");

        // It is a SUM over the three families: recompute it from the parts.
        let want = crate::kernels::block_gibbs::log_dirichlet_density(&rs.sampled.weights, &vec![1.0; 2])
            + crate::kernels::block_gibbs::log_dirichlet_density(&pi, &vec![1.0; 4]) * 2.0
            + exch.iter().map(|&x| crate::kernels::block_gibbs::log_gamma_pdf(x, 1.0, 1.0)).sum::<f64>();
        assert!((lp - want).abs() < 1e-12, "prior {lp} != reassembled {want}");

        // The SHARED edge case, pinned as a checked fact (see the doc comment above).
        let mut bad_exch = exch.clone();
        bad_exch[0] = 0.0;
        let mut bad = resident(vec![0.6, 0.4], vec![pi.clone(), pi.clone()], bad_exch);
        bad.prior.a_rho = 0.5;
        assert_eq!(
            cmixture_log_prior(&bad), f64::INFINITY,
            "the unguarded ρ density no longer gives +inf at shape<1, x=0 — if that was deliberate, the \
             reference (ts/substmodels/cmixture.ts logGammaPdf) must move with it"
        );
        // ⛔ The CLI's own shape is 1.0, where the same input is NaN, not +inf — a different wrong
        //    answer, and the one actually reachable if an exactly-zero exchangeability ever appeared.
        bad.prior.a_rho = 1.0;
        assert!(cmixture_log_prior(&bad).is_nan(), "at shape 1.0 a zero exchangeability is no longer NaN");
        // ⚠ And at a POSITIVE exchangeability the prior is ordinary and finite, so the two pins above
        //   are about the BOUNDARY rather than about the density being broken everywhere.
        assert!(cmixture_log_prior(&rs).is_finite());
    }
}

/// ★★ **W12 — `substmodels-cmixture-ops.test.ts`'s ACTUAL subject: the three block-Gibbs
/// OPERATORS and their slot contracts.**
///
/// ⛔⛔ **The first port of this row asserted something else entirely.**  It carried the mixture's
/// likelihood REDUCTIONS and its prior — both worth having, and neither in the reference suite —
/// while the suite's own content is the operator set: their default weights, and the fact that each
/// one moves ITS slot and leaves the other two alone.  `grep` found `mixWeightGibbs` /
/// `mixProfileGibbs` / `mixExchGibbs` only in production code, with no test anywhere.  Found by the
/// 2026-12-06 port-faithfulness audit (debt row H-2).
///
/// ★ **The SLOT-ISOLATION contract is the load-bearing half**, and it is a correctness property,
/// not tidiness: these three moves share one resident, so an arm that wrote through to a
/// neighbouring slot would silently couple two conditionals and the chain would no longer be a
/// Gibbs sweep over the factorisation its DB argument assumes.  ⚠ The reference asserts this by
/// object identity on the untouched slots; here it is asserted BITWISE over the traced values,
/// which is the same claim on a sampler that cannot hand back the caller's object.
#[cfg(test)]
mod operator_contract_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};

    /// 4 taxa × 10 DNA columns — enough signal for the E-step the two data-informed arms consume.
    fn data() -> HistoryData {
        let rows: [[u32; 10]; 4] = [
            [0, 1, 2, 3, 0, 1, 2, 3, 0, 1],
            [0, 1, 2, 0, 0, 1, 2, 3, 1, 1],
            [0, 3, 2, 3, 0, 1, 0, 3, 0, 2],
            [1, 1, 2, 3, 0, 1, 2, 0, 0, 1],
        ];
        let m: Vec<[usize; 2]> = (0..10).map(|i| [i, i]).collect();
        let bl = [(0u32, 4u32, 0.20), (1, 4, 0.25), (2, 5, 0.18), (3, 5, 0.30), (4, 6, 0.15), (5, 6, 0.22)];
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: bl.to_vec(),
            seq_len: (0..7).map(|k| (k, 10)).collect(),
            seqs: (0..4).map(|i| (i as u32, rows[i as usize].to_vec())).collect(),
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: m.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: m.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: m.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: m.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: m.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: m },
            ],
        }
    }

    fn two_class_wire(
        w_weight: f64,
        w_profile: f64,
        w_exch: f64,
    ) -> crate::engine::submodels::config::CMixtureWire {
        crate::engine::submodels::config::CMixtureWire {
            weights: vec![0.5, 0.5],
            frequencies: vec![
                vec![0.40, 0.20, 0.25, 0.15],
                vec![0.10, 0.35, 0.30, 0.25],
            ],
            exchangeabilities: vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7],
            normalize: true,
            a: 4,
            alpha_w: 1.0,
            a_pi: 1.0,
            a_rho: 1.0,
            b_rho: 1.0,
            w_weight,
            w_profile,
            w_exch,
            profile_k: 1,
            profile_s: 8.0,
            exch_k: 1,
            class_q: Vec::new(),
        }
    }

    /// Run a short chain with exactly one of the three arms live, and return the traced
    /// `(weights, per-class frequencies, exchangeabilities)` series.
    #[allow(clippy::type_complexity)]
    fn run_one(w_weight: f64, w_profile: f64, w_exch: f64) -> (Vec<Vec<f64>>, Vec<String>) {
        let rs = two_class_wire(w_weight, w_profile, w_exch);
        let pi = vec![0.25; 4];
        let q = crate::kernels::block_gibbs::build_gtr_q(&[1.0; 6], &pi, true);
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05;
        c.mu = 0.06;
        c.r = 0.4;
        c.seed = 20261206;
        c.n = 4_000;
        c.thinning = 20;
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
        c.subtree_expansion_prob = 0.5;
        c.reattach_attach_beta = 0.1;
        c.record_trace = true;
        c.cmixture = Some(rs);
        let out = run_mcmc_native(&data(), &q, &pi, c);
        (out.sampled_scalar_params.clone(), out.scalar_param_names.clone())
    }

    fn col(rows: &[Vec<f64>], names: &[String], want: &str) -> Vec<f64> {
        let i = names
            .iter()
            .position(|n| n == want)
            .unwrap_or_else(|| panic!("no `{want}` in the scalar-param schema: {names:?}"));
        rows.iter().map(|r| r[i]).collect()
    }

    fn moved(v: &[f64]) -> bool {
        v.iter().any(|x| x.to_bits() != v[0].to_bits())
    }

    /// ⛔ **THE DOCUMENTED DEFAULT WEIGHTS ARE 1 / 1 / 0** — `mixExchGibbs` is OFF by default.
    ///
    /// ⚠ That zero is a real decision, not an oversight: the exchangeabilities are SHARED across
    /// classes, so sampling them coupled to the per-class profiles mixes badly, and the reference
    /// ships the arm available-but-silent.  A port that defaulted it ON would run a different
    /// sampler from every documented invocation while every likelihood reduction stayed green.
    #[test]
    fn the_three_operators_carry_the_documented_default_weights() {
        let src = include_str!("../../bin/evolmoves/args.rs");
        for (flag, want) in [
            ("weight-cmixture-weights", "1.0"),
            ("weight-cmixture-profiles", "1.0"),
            ("weight-cmixture-exch", "0.0"),
        ] {
            let needle = format!("long = \"{flag}\", default_value_t = {want}");
            assert!(
                src.contains(&needle),
                "`--{flag}` no longer defaults to {want}; the reference pins the C-mixture operator \
                 weights at 1 / 1 / 0 (weights / profiles / exch)"
            );
        }
    }

    /// ★★ **SLOT ISOLATION: each arm moves its own slot and leaves the other two BITWISE unchanged.**
    #[test]
    fn each_block_gibbs_arm_moves_only_its_own_slot() {
        // (label, weights, which slot must move)
        let cases: [(&str, (f64, f64, f64), &str); 3] = [
            ("mixWeightGibbs", (1.0, 0.0, 0.0), "weights"),
            ("mixProfileGibbs", (0.0, 1.0, 0.0), "profiles"),
            ("mixExchGibbs", (0.0, 0.0, 1.0), "exch"),
        ];
        for (label, (ww, wp, we), owns) in cases {
            let (rows, names) = run_one(ww, wp, we);
            assert!(rows.len() > 10, "{label}: only {} thinned samples", rows.len());

            let w0 = col(&rows, &names, "cmixture.weight0");
            let f00 = col(&rows, &names, "cmixture.freq0_0");
            let e0 = col(&rows, &names, "cmixture.exch0");

            let (mw, mf, me) = (moved(&w0), moved(&f00), moved(&e0));
            // ⛔ NON-VACUITY: the arm under test must actually have fired.  An arm that never
            //    proposed would satisfy every "unchanged" clause below perfectly.
            let own_moved = match owns {
                "weights" => mw,
                "profiles" => mf,
                _ => me,
            };
            assert!(own_moved, "{label}: its OWN slot never moved — the arm did not fire");

            for (other, did) in [("weights", mw), ("profiles", mf), ("exch", me)] {
                if other == owns {
                    continue;
                }
                assert!(
                    !did,
                    "{label} moved the `{other}` slot as well as its own. These three arms share one \
                     resident, so writing through to a neighbouring slot couples two conditionals \
                     and the sweep is no longer Gibbs over the factorisation its DB argument assumes."
                );
            }
        }
    }

    /// The simplex/positivity invariants the reference asserts per operator, on the traced values.
    #[test]
    fn every_arm_keeps_its_slot_in_bounds() {
        for (ww, wp, we) in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)] {
            let (rows, names) = run_one(ww, wp, we);
            for r in &rows {
                let g = |n: &str| r[names.iter().position(|x| x == n).unwrap()];
                let wsum = g("cmixture.weight0") + g("cmixture.weight1");
                assert!((wsum - 1.0).abs() < 1e-9, "class weights sum to {wsum}, not 1");
                for k in 0..2 {
                    let s: f64 = (0..4).map(|a| g(&format!("cmixture.freq{k}_{a}"))).sum();
                    assert!((s - 1.0).abs() < 1e-9, "class {k} profile sums to {s}, not 1");
                    for a in 0..4 {
                        assert!(g(&format!("cmixture.freq{k}_{a}")) > 0.0, "class {k} has a zero entry");
                    }
                }
                for i in 0..6 {
                    assert!(g(&format!("cmixture.exch{i}")) > 0.0, "exchangeability {i} is not positive");
                }
            }
        }
    }
}
