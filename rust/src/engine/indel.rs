//! The indel likelihood: gap probabilities, `engine_log_indel`, MixFrag indel score.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// `log` probability of `i` deletions + `j` insertions between pair-HMM states
/// `xs → ys`, summed over indel orderings — port of `ts/hmm.ts logGapProb`.
/// `logt` is the 5×5 SMIDE log-transition; `i_st`/`d_st` the insert/delete states.
/// Per-matrix precomputation for [`log_gap_prob`] — the 9 `exp` + 9 `ln` that function performed on
/// EVERY call, hoisted out of the per-pair loop in [`log_pair_align_gap_prob`].
///
/// ⛔ **`lrt` is the ROUND-TRIPPED log `ln(exp(logt))`, NOT `logt`.**  Those differ by up to 1 ULP, and
/// the round trip is what the shipped code computes (`l_t` logs the LINEAR value whenever it is normal,
/// falling back to `logt` only on underflow).  Reproducing the round trip is precisely what makes this
/// hoist BIT-IDENTICAL; substituting `logt` would silently re-baseline every indel likelihood — the
/// lossy-round-trip class this repo has been bitten by three times (the `sqrt(pi)` peel, the MixDom
/// `exch` seed, the `+I` zero generator).
///
/// ✔ MEASURED (callgrind, BB12029, reattachMtm K=1): `log_gap_prob` was called ~27,300 times per
/// topology attempt and performed ~491,600 `libm` calls doing nothing but changing representation —
/// 91 % of ALL transcendental cost and ~10 % of the whole attempt.  In a gapless stretch of matches the
/// `i == 0 && j == 0` early return uses exactly ONE of the 18 values it computed.
#[derive(Clone, Copy)]
pub(crate) struct GapTables {
    lin: [[f64; 5]; 5],
    lrt: [[f64; 5]; 5],
}

impl GapTables {
    pub(crate) fn new(logt: &[[f64; 5]; 5]) -> Self {
        let mut lin = [[0.0f64; 5]; 5];
        let mut lrt = [[0.0f64; 5]; 5];
        for u in 0..5 {
            for v in 0..5 {
                let x = logt[u][v].dexp();
                lin[u][v] = x;
                lrt[u][v] = if x > 0.0 { x.dln() } else { logt[u][v] };
            }
        }
        Self { lin, lrt }
    }
}

/// Thin wrapper preserving the pre-hoist signature (the wasm validation entry + the unit tests call
/// this).  Builds a one-shot table, so it is bit-identical to the old body by construction.
pub(crate) fn log_gap_prob(logt: &[[f64; 5]; 5], xs: usize, ys: usize, i_st: usize, d_st: usize, i: usize, j: usize) -> f64 {
    log_gap_prob_tab(&GapTables::new(logt), xs, ys, i_st, d_st, i, j)
}

pub(crate) fn log_gap_prob_tab(tab: &GapTables, xs: usize, ys: usize, i_st: usize, d_st: usize, i: usize, j: usize) -> f64 {
    let a = tab.lin[xs][ys];
    let b = tab.lin[xs][i_st];
    let c = tab.lin[xs][d_st];
    let f = tab.lin[i_st][ys];
    let g = tab.lin[i_st][i_st];
    let h = tab.lin[i_st][d_st];
    let p = tab.lin[d_st][ys];
    let q = tab.lin[d_st][i_st];
    let r = tab.lin[d_st][d_st];
    let gr = g * r;
    let z = if gr > 0.0 { h * q / gr } else { 0.0 };
    // Underflow guard (issue #48 / PR #61), ported bit-identically from ts/hmm.ts logGapProb.  The
    // prefactors are products of transition probabilities formed in LINEAR space; at extreme branch
    // lengths a product can underflow to 0 (log → −∞) though every factor's log is finite — then the
    // gap prob reads −∞ while a single path is finite, and the caller's H-R goes finite−(−∞)=+∞→NaN.
    // Each product is logged directly while it is a NORMAL float (bit-identical to the old code on
    // every non-degenerate input); otherwise assembled as the left-to-right sum of its factors' logs,
    // read from the log matrix wherever the linear value underflowed.  f64::MIN_POSITIVE == the TS
    // MIN_NORMAL_DOUBLE 2.2250738585072014e-308 — subnormal products take the log-sum path too.
    // `l_t` is now precomputed in `GapTables::lrt` (identical values, computed once per matrix).
    let la = tab.lrt[xs][ys];
    let lb = tab.lrt[xs][i_st];
    let lc = tab.lrt[xs][d_st];
    let lf = tab.lrt[i_st][ys];
    let lg = tab.lrt[i_st][i_st];
    let lh = tab.lrt[i_st][d_st];
    let lp = tab.lrt[d_st][ys];
    let lq = tab.lrt[d_st][i_st];
    let lr = tab.lrt[d_st][d_st];
    // Each product P: ln(P) while P >= MIN_POSITIVE, else the sum of its factor logs (left-to-right).
    let log_prod = |prod: f64, logs: &[f64]| -> f64 {
        if prod >= f64::MIN_POSITIVE { prod.dln() } else { logs.iter().sum() }
    };
    // k·log(x) is exactly 0 when k == 0 — never 0·(−∞) = NaN when x underflowed.
    let pow = |k: i64, logx: f64| -> f64 { if k == 0 { 0.0 } else { k as f64 * logx } };
    if i == 0 {
        return if j == 0 { la } else { log_prod(b * f, &[lb, lf]) + pow(j as i64 - 1, lg) };
    } else if j == 0 {
        return log_prod(c * p, &[lc, lp]) + pow(i as i64 - 1, lr);
    }
    let (ii, jj) = (i as i64, j as i64);
    let log_z = z.dln();
    let cross = b * h * p + c * q * f;
    let log_cross = if cross >= f64::MIN_POSITIVE { cross.dln() } else { log_sum_exp(&[lb + lh + lp, lc + lq + lf]) };
    let t1 = if j > 1 {
        log_hypergeom_2f1(1 - ii, 2 - jj, 2, z)
            + log_prod(z * (j as f64 - 1.0) * b * r * f, &[log_z, (j as f64 - 1.0).dln(), lb, lr, lf])
    } else {
        NEG_INF
    };
    let t2 = log_hypergeom_2f1(1 - ii, 1 - jj, 1, z) + log_cross;
    let t3 = if i > 1 {
        log_hypergeom_2f1(2 - ii, 1 - jj, 2, z)
            + log_prod(z * (i as f64 - 1.0) * c * g * p, &[log_z, (i as f64 - 1.0).dln(), lc, lg, lp])
    } else {
        NEG_INF
    };
    pow(jj - 1, lg) + pow(ii - 1, lr) + log_sum_exp(&[t1, t2, t3])
}

/// Validation entry (issue #48 / PR #61 parity): `log_gap_prob` on a caller-supplied 5×5 log-transition
/// matrix (row-major flat, 25 f64), for a bit-check vs TS `logGapProb` in the underflow regime.
pub fn engine_log_gap_prob(logt_flat: &[f64], xs: usize, ys: usize, i_st: usize, d_st: usize, i: usize, j: usize) -> f64 {
    let mut logt = [[0.0f64; 5]; 5];
    for (u, row) in logt.iter_mut().enumerate() {
        for (v, cell) in row.iter_mut().enumerate() {
            *cell = logt_flat.get(u * 5 + v).copied().unwrap_or(NEG_INF);
        }
    }
    log_gap_prob(&logt, xs, ys, i_st, d_st, i, j)
}

/// `log P(gap pattern of a pairwise alignment)` under the pair-HMM — port of
/// `ts/hmm.ts logPairAlignGapProb`.  `pairs` are `[xPos, yPos]` sorted by xPos
/// (`lenX` = ancestor/x length, `lenY` = descendant/y length).
pub(crate) fn log_pair_align_gap_prob(logt: &[[f64; 5]; 5], pairs: &[[usize; 2]], len_x: usize, len_y: usize) -> f64 {
    const ST_S: usize = 0;
    const ST_M: usize = 1;
    const ST_I: usize = 2;
    const ST_D: usize = 3;
    const ST_E: usize = 4;
    // ★ PARITY: build the exp/ln tables ONCE per branch alignment, not once per residue pair.
    let tab = GapTables::new(logt);
    let mut log_prob = 0.0f64;
    let mut prev_x: i64 = -1;
    let mut prev_y: i64 = -1;
    let mut prev_state = ST_S;
    for pr in pairs {
        let (x, y) = (pr[0] as i64, pr[1] as i64);
        let gap_x = (x - (prev_x + 1)) as usize;
        let gap_y = (y - (prev_y + 1)) as usize;
        log_prob += log_gap_prob_tab(&tab, prev_state, ST_M, ST_I, ST_D, gap_x, gap_y);
        prev_x = x;
        prev_y = y;
        prev_state = ST_M;
    }
    let fgx = (len_x as i64 - (prev_x + 1)) as usize;
    let fgy = (len_y as i64 - (prev_y + 1)) as usize;
    log_prob += log_gap_prob_tab(&tab, prev_state, ST_E, ST_I, ST_D, fgx, fgy);
    log_prob
}

/// The indel half of the target log-likelihood — the Rust port of `ts/mcmc.ts`
/// `computeLogIndel` for base TKF92 (`T_indel = 1`):
///   `Σ_branch logPairAlignGapProb  −  Σ_node (degree(n)−1)·marginalLength(L_n)`.
/// `lambda`/`mu`/`r` are the TKF92 indel parameters.  Matches `computeLogIndel`
/// to ~1e-9 (same joint-transition build, same gap-prob 2F1, same libm).
pub fn engine_log_indel(d: &HistoryData, lambda: f64, mu: f64, r: f64) -> f64 {
    log_indel_history(&History::from_data(d), lambda, mu, r, 1.0)
}

/// `logIndel` on an already-built `History` (chain reuse).  `temp_indel` is the C2a MC³ indel-axis
/// temperature `T_indel` (1.0 ⇒ untempered): each TKF92 joint transition is scaled `×1/T_indel`
/// PER-TRANSITION (woven into `tkf92_joint_log_transition`) and the `(deg−1)` marginal-length prob
/// RESULT-LEVEL (`tkf92_root_length_log_prob`).  Mirrors `ts/mcmc.ts computeLogIndel` under a
/// `temperatureIndel` surface (per-transition pair-HMM + `tkf92MarginalLengthLogProb(…, T_indel)`).
pub(crate) fn log_indel_history(h: &(impl HistoryRead + ?Sized), lambda: f64, mu: f64, r: f64, temp_indel: f64) -> f64 {
    let tree = h.edges();
    if tree.is_empty() {
        return 0.0;
    }
    let mut log_indel = 0.0f64;
    // Per-branch alignment gap probability, in CANONICAL branch-key order (content-derived,
    // resume-safe, tier-matched) — NOT `FxHashMap` iteration order, which is arbitrary (and not
    // stable across hashbrown/rustc), so the order-dependent `logIndel` sum would diverge from TS
    // by ~f64 round-off.  TS `computeLogIndel` sorts the same packed BranchKeys.
    let mut branch_keys: Vec<BranchKey> = h.pairwise_keys();
    branch_keys.sort_unstable();
    for bk in branch_keys {
        let canon = h.pairwise(bk).unwrap_or(&[]);
        let (lo, hi) = parse_branch(bk);
        let len = h.branch_length(bk);
        let logt = tkf92_joint_log_transition(lambda, mu, r, len, temp_indel);
        let lx = h.seq_len(lo);
        let ly = h.seq_len(hi);
        log_indel += log_pair_align_gap_prob(&logt, canon, lx, ly);
    }
    // Per-node marginal-length correction: −(degree−1)·marginalLength(L_n), in CANONICAL
    // node-id order (same rationale — `FxHashSet` order is arbitrary).
    let mut nodes: Vec<Node> = get_tree_nodes(&tree).into_iter().collect();
    nodes.sort_unstable();
    for n in nodes {
        let deg = degree(n, &tree);
        if deg <= 1 {
            continue;
        }
        let ln = h.seq_len(n);
        log_indel -= (deg as f64 - 1.0) * tkf92_root_length_log_prob(ln, lambda, mu, r, temp_indel);
    }
    log_indel
}

/// §A0 Seam-1b Inc 2 — the MixFrag indel score (`--mixfrag`, the `IndelOverride` numeric core) on an
/// already-built History.  The SAME per-branch-gap − per-node-marginal assembly as `log_indel_history`
/// (identical canonical ascending BranchKey / node-id order — bit-critical), with the MixFrag mixture
/// kernels (`mixfrag_pair_trans_log` + `log_mixfrag_pair_gap_prob` + `mixfrag_marginal_length_log_prob`)
/// swapped in for the base TKF92 ones.  UNTEMPERED — the framework applies `1/T_indel` result-level.
pub(crate) fn mixfrag_indel_score(h: &(impl HistoryRead + ?Sized), lambda: f64, mu: f64, mix: &crate::models::mixfrag::MixFragMixture) -> f64 {
    let tree = h.edges();
    if tree.is_empty() {
        return 0.0;
    }
    let mut log_indel = 0.0f64;
    let mut branch_keys: Vec<BranchKey> = h.pairwise_keys();
    branch_keys.sort_unstable();
    for bk in branch_keys {
        let canon = h.pairwise(bk).unwrap_or(&[]);
        let (lo, hi) = parse_branch(bk);
        let len = h.branch_length(bk);
        let mat = crate::models::mixfrag::mixfrag_pair_trans_log(lambda, mu, len, mix);
        let lx = h.seq_len(lo);
        let ly = h.seq_len(hi);
        log_indel += crate::models::mixfrag::log_mixfrag_pair_gap_prob(&mat, canon, lx, ly);
    }
    let mut nodes: Vec<Node> = get_tree_nodes(&tree).into_iter().collect();
    nodes.sort_unstable();
    for n in nodes {
        let deg = degree(n, &tree);
        if deg <= 1 {
            continue;
        }
        let ln = h.seq_len(n);
        log_indel -= (deg as f64 - 1.0) * crate::models::mixfrag::mixfrag_marginal_length_log_prob(ln, lambda, mu, mix);
    }
    log_indel
}

/// Value-gate entry (§A0 Inc 2a): the MixFrag indel score from a serialized HistoryData + the mixture
/// (exts/weights), for a direct bit-identity check vs TS `mixfragIndelScore`.
pub fn mixfrag_indel_score_from_data(d: &HistoryData, lambda: f64, mu: f64, exts: &[f64], weights: &[f64]) -> f64 {
    let mix = crate::models::mixfrag::MixFragMixture { exts: exts.to_vec(), weights: weights.to_vec() };
    mixfrag_indel_score(&History::from_data(d), lambda, mu, &mix)
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/_anc_desc_heuristic_bias.test.ts`.
//
// ✔ MEASURED: `log_pair_align_gap_prob` has **ZERO test callers** repo-wide — only four production
// sites (`summed_out.rs`, this file's `engine_log_indel`, and two in `align/kernels.rs`). It is the
// function that turns a pairwise alignment into its indel log-probability, i.e. half of every
// `logIndel` the sampler computes.
//
// ⚠ **Only TWO of the suite's five blocks assert anything** — the other three are `console.log`
// quantifications of heuristic bias (hence the `_diag_` prefix), the same assert-nothing shape W5-6
// catalogued in the statistical tier. Of the two, the first asserts only FINITENESS (its own comment
// says "the value of Δ is the diagnostic itself"). So the suite's one real property is
// direction-invariance, and that is what is ported.
// ============================================================================
#[cfg(test)]
mod anc_desc_direction_tests {
    use super::*;
    use crate::kernels::tkf92::tkf92_joint_log_transition;

    /// **TS block: "`logPairAlignGapProb` is direction-invariant (by TKF reversibility)".**
    ///
    /// ⛔ The indel likelihood must not depend on which endpoint of a branch is called the ancestor.
    /// The TKF92 joint pair HMM is reversible, so swapping (ancestor, descendant) — which swaps every
    /// I with every D — must leave the gap probability unchanged. ★ This is what makes the engine's
    /// ROOT PLACEMENT free: `canonical_root` picks an arbitrary node, and if this invariant failed the
    /// likelihood would depend on that arbitrary choice.
    #[test]
    fn the_pair_alignment_gap_probability_is_invariant_under_swapping_ancestor_and_descendant() {
        let (lambda, mu, r) = (0.03f64, 0.04f64, 0.45f64);
        let pairs: Vec<[usize; 2]> = vec![[0, 0], [1, 1]];

        for &t in &[0.05f64, 0.25, 1.0, 3.0] {
            let logt = tkf92_joint_log_transition(lambda, mu, r, t, 1.0);
            // Same matched pairs; only the two sequence LENGTHS swap, which turns the 2 unmatched
            // X-positions into 2 unmatched Y-positions — every D becomes an I.
            let long_anc = log_pair_align_gap_prob(&logt, &pairs, 4, 2);
            let short_anc = log_pair_align_gap_prob(&logt, &pairs, 2, 4);
            assert!(long_anc.is_finite() && short_anc.is_finite(), "non-finite at t={t}");
            assert!(
                (long_anc - short_anc).abs() < 1e-10,
                "direction-SENSITIVE at t={t}: anc=long {long_anc} vs anc=short {short_anc} (Δ {:e}) — \
                 the indel likelihood would then depend on the arbitrary root placement",
                long_anc - short_anc
            );
        }

        // ⛔ NON-VACUITY: the two orientations must be a REAL swap, not two names for one computation.
        //    A gap probability that ignored its length arguments would satisfy the loop above
        //    perfectly, so assert the quantity MOVES when the alignment genuinely changes.
        let logt = tkf92_joint_log_transition(lambda, mu, r, 0.25, 1.0);
        let base = log_pair_align_gap_prob(&logt, &pairs, 4, 2);
        let wider = log_pair_align_gap_prob(&logt, &pairs, 7, 2);
        let fewer = log_pair_align_gap_prob(&logt, &[[0usize, 0]], 4, 2);
        assert!((base - wider).abs() > 1e-6, "lengthening the ancestor did not change the gap prob");
        assert!((base - fewer).abs() > 1e-6, "dropping a matched pair did not change the gap prob");
        // …and more unmatched residues must be LESS probable, not merely different.
        assert!(wider < base, "a longer unaligned stretch scored higher ({wider} vs {base})");
    }

    /// **TS block 1, which asserts only finiteness** — its own comment says *"the value of Δ is the
    /// diagnostic itself"*. ⛔⛔ **And porting it exposed that the block's TITLE and the obvious
    /// alternative are BOTH wrong about this matrix. Measured, the truth is more interesting than
    /// either.**
    ///
    /// The title says *"logPathTransProb differs under anc/desc swap on asymmetric I-only vs D-only
    /// paths"*. I ported that, and it FAILED: the all-D path `S M M D D E` and its all-I mirror score
    /// **−8.741835999964210 vs −8.741835999964211**, equal to one ULP. So I wrote the opposite — that
    /// the joint matrix is I/D-SYMMETRIC — and that failed too, by **0.693** at `t = 0.05`.
    ///
    /// ✔ WHAT IS ACTUALLY TRUE, entry by entry at λ=0.03, μ=0.04, r=0.45, t=0.05:
    ///
    /// | pair | Δ |
    /// |---|---|
    /// | `S→I` vs `S→D`, `M→I` vs `M→D`, `I→M` vs `D→M`, `I→E` vs `D→E` | ±0.00075 |
    /// | `I→I` vs `D→D` | 0 |
    /// | **`I→D` vs `D→I`** | **0.6928** |
    ///
    /// ⇒ the matrix is **not** I/D-symmetric. The small ±0.00075 is the genuine λ≠μ asymmetry; the
    /// large one is STRUCTURAL — TKF92 does not treat an insert-then-delete run as equivalent to a
    /// delete-then-insert run, because the two would otherwise double-count the same indel ordering.
    ///
    /// ★ And the all-D/all-I agreement is an **exact CANCELLATION specific to that path shape**, not a
    /// symmetry: `S M M D D E` uses `M→D` (−0.00075 vs its mirror) and `D→E` (+0.00075), with `D→D`
    /// equal to `I→I`, so the two deltas annihilate. A path that crosses `I→D` does NOT cancel. All
    /// three facts are asserted below, so neither wrong reading can be re-derived from this file.
    #[test]
    fn the_insert_delete_asymmetry_is_structural_and_the_suites_fixture_cancels_it_by_accident() {
        // SMIDE indices: S=0, M=1, I=2, D=3, E=4.
        let (lambda, mu, r) = (0.03f64, 0.04f64, 0.45f64);
        for &t in &[0.05f64, 0.25, 1.0, 3.0] {
            let logt = tkf92_joint_log_transition(lambda, mu, r, t, 1.0);

            // (1) The STRUCTURAL asymmetry: I→D and D→I are substantially different.
            let (id, di) = (logt[2][3], logt[3][2]);
            assert!(id.is_finite() && di.is_finite(), "t={t}: I→D / D→I non-finite");
            assert!(
                (id - di).abs() > 0.1,
                "t={t}: I→D {id} and D→I {di} agree to {} — TKF92 would then be double-counting the \
                 two orderings of an adjacent insert/delete pair",
                (id - di).abs()
            );

            // (2) The SMALL asymmetry everywhere else is the λ≠μ one, not zero.
            let small = (logt[1][2] - logt[1][3]).abs();
            assert!(small > 1e-6, "t={t}: M→I and M→D agree exactly — λ≠μ is not reaching the matrix");
            // ⚠ A RELATIVE bound, not an absolute one: my first version used , derived from
            //    t = 0.05 alone, and it failed at t = 1 where the λ≠μ effect has grown to 0.0149. The
            //    claim worth making is that the two asymmetries are on DIFFERENT SCALES, which is
            //    t-independent; a fixed threshold is just the t = 0.05 value in disguise.
            assert!(
                small < 0.1 * (id - di).abs(),
                "t={t}: the λ≠μ asymmetry ({small}) is no longer an order below the structural one                  ({}) — the two are not separable here",
                (id - di).abs()
            );
            assert!((logt[2][2] - logt[3][3]).abs() < 1e-12, "t={t}: I→I and D→D differ");

            // (3) The suite's fixture: all-D and all-I agree, by cancellation.
            let d = log_path_trans_prob(&logt, &[0u8, 1, 1, 3, 3, 4]);
            let i = log_path_trans_prob(&logt, &[0u8, 1, 1, 2, 2, 4]);
            assert!(d.is_finite() && i.is_finite(), "t={t}: a path density is non-finite: {d} / {i}");
            assert!((d - i).abs() < 1e-12, "t={t}: all-D {d} vs all-I {i} — the cancellation broke");
            // …and the cancellation is EXHIBITED, not merely observed: the two deltas that annihilate.
            let a = logt[1][3] - logt[1][2]; // M→D vs M→I
            let b = logt[3][4] - logt[2][4]; // D→E vs I→E
            assert!((a + b).abs() < 1e-12, "t={t}: the M-exit and E-entry deltas no longer cancel ({a} + {b})");

            // (4) ⛔ A path that CROSSES the structural asymmetry does NOT cancel — which is what makes
            //     the agreement in (3) a property of the fixture rather than of the model.
            let idp = log_path_trans_prob(&logt, &[0u8, 1, 2, 3, 1, 4]); // S M I D M E
            let dip = log_path_trans_prob(&logt, &[0u8, 1, 3, 2, 1, 4]); // S M D I M E
            assert!(idp.is_finite() && dip.is_finite(), "t={t}: mixed path non-finite");
            assert!(
                (idp - dip).abs() > 0.1,
                "t={t}: the I→D and D→I paths agree ({idp} vs {dip}) — then the structural asymmetry in \
                 (1) is not reaching a path density"
            );
        }
    }

}

// ============================================================================
// ★★ W12 port of `ts/__tests__/fbd-sa-likelihood.test.ts` — the DEGREE-2 SAMPLED-ANCESTOR
// likelihood (`\secref{fbdsa}`).
//
// A sampled ancestor is a DEGREE-2 node (one parent + one child) whose sequence is OBSERVED, pinned
// exactly like a leaf's.  ★ Both of the suite's load-bearing assertions port directly and cheaply,
// because each is a HAND-ASSEMBLED reference INDEPENDENT of the code under test — which is the
// property that makes them worth porting at all (a test that re-spells the implementation proves
// only that the implementation is deterministic).
//
// ⚠ Fixture: `R(4)` unobserved root (degree 2) — `F(1)` the SAMPLED ANCESTOR (degree 2, observed) —
// `C(0)` and `D(2)` leaves.  Every sequence is length 1 ⇒ one all-matched column, NO indel degree of
// freedom, so the SA likelihood is exercised without alignment ambiguity.
// ============================================================================
#[cfg(test)]
mod sampled_ancestor_likelihood_tests {
    use super::*;
    use crate::engine::likelihood::engine_log_sub;

    const C: Node = 0;
    const F: Node = 1;
    const D: Node = 2;
    const R: Node = 4;
    const RES_C: u32 = 0;
    const RES_F: u32 = 1;
    const RES_D: u32 = 2;
    const L_RF: f64 = 0.15;
    const L_FC: f64 = 0.22;
    const L_RD: f64 = 0.3;
    const LAMBDA: f64 = 0.03;
    const MU: f64 = 0.035;
    const R_FRAG: f64 = 0.4;

    fn sa_history() -> HistoryData {
        HistoryData {
            edges: vec![[R as u32, F as u32], [F as u32, C as u32], [R as u32, D as u32]],
            branch_length: vec![(R as u32, F as u32, L_RF), (F as u32, C as u32, L_FC), (R as u32, D as u32, L_RD)],
            seq_len: vec![(C as u32, 1), (F as u32, 1), (R as u32, 1), (D as u32, 1)],
            seqs: vec![(C as u32, vec![RES_C]), (F as u32, vec![RES_F]), (D as u32, vec![RES_D])],
            pairwise: vec![
                PairwiseData { lo: F as u32, hi: R as u32, pairs: vec![[0, 0]] },
                PairwiseData { lo: C as u32, hi: F as u32, pairs: vec![[0, 0]] },
                PairwiseData { lo: D as u32, hi: R as u32, pairs: vec![[0, 0]] },
            ],
        }
    }

    /// A reversible DNA generator with DISTINCT off-diagonals (a JC-like matrix would make the
    /// d-separation factorisation below true for the wrong reason — every path equally likely).
    fn dna() -> (Vec<f64>, Vec<f64>) {
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        let exch = vec![1.0, 3.0, 0.7, 1.4, 2.6, 0.9];
        (crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true), pi)
    }

    /// `ln exp(Q·ℓ)` as a dense row-major `a×a`, assembled here rather than taken from the peel's
    /// own precompute, so the reference shares no bookkeeping with the code under test.
    fn log_p(q: &[f64], pi: &[f64], ell: f64) -> Vec<f64> {
        let a = pi.len();
        let m = nalgebra::DMatrix::from_row_slice(a, a, q);
        let rev = crate::numerics::matexp::ReversibleExp::new(&m, pi);
        let lm = rev.log_exp_at(ell);
        let mut out = vec![0.0f64; a * a];
        for i in 0..a {
            for j in 0..a {
                out[i * a + j] = lm[(i, j)];
            }
        }
        out
    }

    /// **The SA's OBSERVED residue d-separates the tree, so the column likelihood FACTORISES — and
    /// that closed form is an INDEPENDENT check on the peel.**
    ///
    /// ```text
    /// logSub = log P_FC(F→C)                        [the subtree below the SA]
    ///        + log Σ_r π_r · P_RF(r→F) · P_RD(r→D)  [the rest, with the SA pinned]
    /// ```
    ///
    /// ⛔ A peel that treated the SA as a fully-summed INTERNAL node — forgetting that its residue is
    /// observed — returns a finite, larger, perfectly plausible number.  Nothing downstream can tell
    /// the difference, which is why the reference has to be assembled by hand.
    #[test]
    fn the_degree_two_sampled_ancestor_likelihood_factorises_at_its_observed_residue() {
        let d = sa_history();
        let (q, pi) = dna();
        let a = pi.len();
        let p_rf = log_p(&q, &pi, L_RF);
        let p_fc = log_p(&q, &pi, L_FC);
        let p_rd = log_p(&q, &pi, L_RD);

        let below = p_fc[RES_F as usize * a + RES_C as usize];
        let terms: Vec<f64> = (0..a)
            .map(|r| pi[r].ln() + p_rf[r * a + RES_F as usize] + p_rd[r * a + RES_D as usize])
            .collect();
        let want = below + crate::numerics::math::log_sum_exp(&terms);

        let got = engine_log_sub(&d, &q, &pi, &ObsTable::default());
        assert!(got.is_finite(), "the SA column likelihood is {got}");
        assert!((got - want).abs() < 1e-11, "peel {got} vs the d-separation factorisation {want}");

        // ⛔ NON-VACUITY: the SUMMED-OUT reading (the SA treated as an ordinary internal node) must be
        //    a DIFFERENT number, or the test passes against the very bug it exists to catch.
        let summed: Vec<f64> = (0..a)
            .map(|f| {
                let inner: Vec<f64> = (0..a)
                    .map(|r| pi[r].ln() + p_rf[r * a + f] + p_rd[r * a + RES_D as usize])
                    .collect();
                p_fc[f * a + RES_C as usize] + crate::numerics::math::log_sum_exp(&inner)
            })
            .collect();
        let summed_out = crate::numerics::math::log_sum_exp(&summed);
        assert!(
            (summed_out - want).abs() > 0.5,
            "summing the SA out gives {summed_out} against the pinned {want} — only {} nats apart, so \
             the fixture cannot discriminate",
            (summed_out - want).abs()
        );
    }

    /// **The indel factor reconstructs from the documented per-branch + degree-generic node formula,
    /// with the SA contributing exactly ONE marginal-length correction.**
    ///
    /// ```text
    /// logIndel = Σ_branches logPairAlignGapProb − Σ_nodes (deg−1)·marginalLength(L_n)
    /// ```
    ///
    /// ★ The point is that `(deg−1)` is DEGREE-GENERIC: the degree-2 SA gets `1`, exactly like the
    /// degree-2 root, with no special case anywhere.  ⛔ A formula written as "internal nodes get
    /// `deg−1`, leaves get 0" via a LEAF PREDICATE rather than the degree would mis-score the SA —
    /// and this project's standing rule is that a leaf is degree 1, not "a node with an observed
    /// sequence", which is precisely what an SA violates.
    #[test]
    fn the_indel_factor_gives_the_sampled_ancestor_a_degree_two_correction() {
        let d = sa_history();
        let h = History::from_data(&d);
        let got = log_indel_history(&h, LAMBDA, MU, R_FRAG, 1.0);

        let mut want = 0.0f64;
        for &(lo, hi, ell) in &[(F, R, L_RF), (C, F, L_FC), (D, R, L_RD)] {
            let logt = crate::kernels::tkf92::tkf92_joint_log_transition(LAMBDA, MU, R_FRAG, ell, 1.0);
            want += log_pair_align_gap_prob(&logt, &[[0usize, 0usize]], 1, 1);
            let _ = (lo, hi);
        }
        let mut corr = 0.0f64;
        for &n in &[C, F, R, D] {
            let deg = degree(n, &h.tree);
            if deg <= 1 {
                continue;
            }
            corr += (deg as f64 - 1.0)
                * crate::kernels::tkf92::tkf92_root_length_log_prob(1, LAMBDA, MU, R_FRAG, 1.0);
        }
        want -= corr;

        assert!(got.is_finite(), "the SA indel factor is {got}");
        assert!((got - want).abs() < 1e-11, "indel {got} vs the hand-assembled {want}");
        // The structural facts the formula rests on, asserted so the reconstruction above is not
        // quietly computing something else.
        assert_eq!(degree(F, &h.tree), 2, "the sampled ancestor is not degree 2");
        assert_eq!(degree(R, &h.tree), 2, "the root is not degree 2");
        assert_eq!(degree(C, &h.tree), 1, "C is not a leaf");
        // ⛔ NON-VACUITY: the SA's correction must be a NON-ZERO term, or "(deg−1) = 1" is untested.
        let one_node = crate::kernels::tkf92::tkf92_root_length_log_prob(1, LAMBDA, MU, R_FRAG, 1.0);
        assert!(one_node.abs() > 1e-6, "the marginal-length correction is {one_node} — too small to see");
    }

    /// **✔ PORT-DEBT A-1 — THE DUPLICATION IS NOW MERGED (2026-12-21); this test survives as the
    /// INDEPENDENT spelling the shared helper is checked against.**
    ///
    /// ⛔ WHAT IT FOUND, and why it existed: `log_sub_history` used to carry its OWN INLINE COPY of
    /// `column_peel_inputs`.  ✔ MEASURED — perturbing the shared helper to drop observed INTERNAL nodes
    /// from `leaf_residues`, the exact defect the factorisation test above exists to catch, left that
    /// test **GREEN**, because the production loop re-spelled the same five lines and never called the
    /// helper.  ⚠ Same shape as the `tkfdp_log_prior` / `tkfdp_block_sizes` duplication found earlier
    /// in this burn-down, and the same lesson: **when a perturbation does not bite, suspect a second
    /// copy before you weaken the test.**
    ///
    /// ★ The merge was gated on the two things that made it a *behaviour-risk* refactor rather than a
    /// tidy-up, and BOTH came back clean: **14 configurations byte-identical** against the pre-change
    /// binary on `-o` AND the full `--trace --thinning 1`, and the instruction counter
    /// (`npm run test:perf`) reporting an IMPROVEMENT, not a regression — **−2.833 % Ir on protein8,
    /// −14.342 % on dna4**.  ⇒ the hot-path objection the row recorded was real to raise and did not
    /// survive measurement.
    ///
    /// ⚠ WHAT THIS TEST IS NOW: the loop below is a TRANSCRIPTION of the retired inline spelling, so it
    /// is an independent second derivation of the same quantity rather than a copy of live code.  That
    /// is the shape worth keeping — a census comparing a function to ITSELF would pass whatever it
    /// computed.
    #[test]
    fn the_inline_column_peel_inputs_copy_agrees_with_the_shared_helper() {
        let d = sa_history();
        let h = History::from_data(&d);
        let tree = h.edges();
        let root = canonical_root(&tree);
        let dir = directed_topology(&tree, root);
        let post = crate::tree::postorder_from_dir(&dir, root);
        let msa = build_msa(&h, root, &dir, &post);
        assert!(!msa.is_empty(), "the fixture has no MSA columns");
        for col in &msa {
            // The SHARED helper.
            let (nodes_a, res_a, sroot_a) = crate::engine::likelihood::column_peel_inputs(&h, col, root, &dir);
            // The INLINE spelling, transcribed from `log_sub_history`'s loop.
            let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
            let nodes_b: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
            let mut res_b: Vec<(Node, u8)> = Vec::new();
            for &(n, pos) in col {
                if let Some(seq) = h.seq(n) {
                    if pos < seq.len() {
                        res_b.push((n, seq[pos] as u8));
                    }
                }
            }
            let sroot_b = crate::engine::likelihood::subtree_root(&present, root, &dir);
            assert_eq!(nodes_a, nodes_b, "the two column-node derivations disagree");
            assert_eq!(res_a, res_b, "the two leaf-residue derivations disagree");
            assert_eq!(sroot_a, sroot_b, "the two subtree-root derivations disagree");
        }
        // ⛔ NON-VACUITY: the SA must be IN the residue list, or "they agree" is about an empty set.
        let (_, res, _) = crate::engine::likelihood::column_peel_inputs(&h, &msa[0], root, &dir);
        assert!(res.iter().any(|&(n, _)| n == F), "the sampled ancestor is not in the residue list");
        assert_eq!(res.len(), 3, "expected all three observed nodes, got {}", res.len());
    }

    /// **A NO-SA history is unaffected: every node is a leaf or a fully-summed internal node.**
    ///
    /// ⚠ The leaf⟺degree-1 relaxation that admits an SA must be INERT when there is no SA.  ⛔ The
    /// check is that the ordinary 4-leaf likelihood is finite AND that no degree-2 observed node
    /// exists to be mis-scored — the complement of the fixture above, so the two tests together say
    /// the SA handling is reached exactly when an SA is present.
    #[test]
    fn a_history_without_a_sampled_ancestor_has_no_observed_internal_node() {
        let ung: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
        let d = HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.15), (1, 4, 0.2), (2, 5, 0.12), (3, 5, 0.25), (4, 6, 0.1), (5, 6, 0.08)],
            seq_len: (0..7).map(|k| (k, 4)).collect(),
            seqs: vec![
                (0, vec![0, 1, 2, 3]), (1, vec![0, 2, 2, 3]), (2, vec![1, 1, 2, 3]), (3, vec![0, 1, 3, 3]),
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: ung.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: ung },
            ],
        };
        let h = History::from_data(&d);
        let (q, pi) = dna();
        assert!(engine_log_sub(&d, &q, &pi, &ObsTable::default()).is_finite());
        // No node is BOTH observed and degree ≥ 2.
        for n in get_tree_nodes(&h.tree) {
            if h.seqs.contains_key(&n) {
                assert_eq!(degree(n, &h.tree), 1, "node {n} is observed with degree {}", degree(n, &h.tree));
            }
        }
        // ...whereas the SA fixture HAS one — the contrast that makes the assertion mean something.
        let sa = History::from_data(&sa_history());
        assert!(
            sa.seqs.contains_key(&F) && degree(F, &sa.tree) == 2,
            "the SA fixture no longer carries an observed degree-2 node"
        );
    }
}

/// ★★★ **W5-45 — `_stat_makeTKFLogLikelihood_vs_boss`: the target assembly against an EXACT,
/// INDEPENDENTLY GENERATED log-partition function.**
///
/// ⚠⚠ **The reference computes the comparison and never makes it.**  Its only `expect` is
/// `expect(true).toBe(true)` (line 235); both oracle values are hardcoded and the Δs are printed.
/// So this is not a translation — the assertion is DECIDED here.
///
/// # ★★ Why this is the strongest instrument in the W5 estate
///
/// Every differential gate in this repo compares two tiers that share the engine, and a golden cell
/// freezes whatever the engine said.  Here the right answer comes from **Machine Boss**, a separate
/// program: `experiments/oracle/fixtures/cases/marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json`
/// carries `log_z_exact = -9.619516084976244` with `log_z_exact_oracle: "boss-codegen-rust"`.  The
/// engine's own `engine_log_indel + engine_log_sub`, summed over the enumerated history space, must
/// reproduce it.  ⇒ a defect SHARED by the TypeScript and the Rust tiers — the class every
/// differential gate is blind to BY CONSTRUCTION — is visible here.
///
/// # ⛔ The sum is over HISTORIES, not MSAs, and the deduplication is the subtle part
///
/// EvolMoves' `History` does not record indel ORDER, so every MSA that differs only in where an
/// internal-only column sits maps to the SAME history.  Counting those separately over-counts `Z`.
/// ⇒ each enumerated column assignment is reduced to its canonical key — per-node sequence lengths
/// plus the sorted per-branch pair lists — and each distinct key contributes exactly once.
///
/// # ⛔⛔ THE SUM IS NECESSARILY TRUNCATED, and that is what sets the assertion's shape
///
/// An internal node's sequence length is unbounded (an internal-only MSA column lengthens `P` or `R`
/// without touching a leaf), so the history space is INFINITE and any enumeration is a partial sum.
/// A partial sum of positive terms is a strict LOWER BOUND on `Z`, so the right assertions are
/// derivation-free: the enumeration must never EXCEED the oracle, and the gap must SHRINK as the
/// column budget grows.  ⇒ no truncation tolerance is chosen; the headline is Aitken's Δ², which
/// recovers the LIMIT of a geometrically-convergent sequence and so carries no truncation error at
/// all.  ✔ MEASURED:
///
/// ```text
///   max_cols   unique histories   log_z          gap to Boss
///   3                      766   -9.623850950     4.335e-3
///   4                    8 924   -9.619960954     4.449e-4   (/9.74)
///   5                   70 498   -9.619596393     8.031e-5   (/5.54)
///   6                  445 916   -9.619531057     1.497e-5   (/5.36)
///   Aitken D^2                   -9.619516790     7.055e-7
/// ```
///
/// # ✔ PROVEN TO BITE TWICE, on two DIFFERENT assertions — which is the point of having both
///
/// - `(deg - 1)` written as `deg` in the per-node root-length correction ⇒ the partial sum lands
///   **4.50 nats ABOVE** the exact `log_z`, and the no-tolerance upper bound fires first, naming the
///   measure rather than the convergence.
/// - the same correction scaled by **0.999** — a 0.1 % model perturbation ⇒ the sequence converges to
///   a DIFFERENT limit, so the apparent gap stops shrinking (1.54x instead of 9.74x) and the
///   geometric-decay assertion fires.  ⛔ The upper bound does NOT catch this one, and the
///   extrapolation alone would have had to tell 6.8e-3 from 7.1e-7; the decay check is what localises
///   it as "the limit is wrong", not "the budget is too small".
#[cfg(test)]
mod boss_log_z_tests {
    use super::*;
    use crate::engine::{HistoryData, PairwiseData};

    // The fixture's own parameters, transcribed.
    const LAMBDA: f64 = 0.08;
    const MU: f64 = 0.11;
    const R_FRAG: f64 = 0.37;
    /// `log_z_exact` from the committed Machine-Boss oracle, to every digit it carries.
    const LOG_Z_BOSS: f64 = -9.619516084976244;

    // `((A:0.25,B:0.55)P:0.12,C:0.80)R` — A = 0, B = 1, C = 2, P = 3, R = 4.
    const EDGES: [[u32; 2]; 4] = [[0, 3], [1, 3], [2, 4], [3, 4]];
    const BL: [(u32, u32, f64); 4] = [(0, 3, 0.25), (1, 3, 0.55), (2, 4, 0.80), (3, 4, 0.12)];

    /// `A = '01'`, `B = '10'`, `C = '1'` on a binary alphabet.
    fn leaf_seq(node: u32) -> Vec<u32> {
        match node {
            0 => vec![0, 1],
            1 => vec![1, 0],
            _ => vec![1],
        }
    }

    /// Build the history implied by one column assignment: `occ[n]` is the ascending list of MSA
    /// columns at which node `n` carries a residue.  Sequence lengths are the occupancy counts and a
    /// branch's pair list is the columns the two endpoints share, in each one's own coordinates —
    /// which is exactly what `parseTreeAndMSA` derives from an MSA.
    fn history_of(occ: &[Vec<usize>; 5]) -> HistoryData {
        let rank = |n: usize, col: usize| -> usize { occ[n].iter().position(|&c| c == col).unwrap() };
        HistoryData {
            edges: EDGES.to_vec(),
            branch_length: BL.to_vec(),
            seq_len: (0..5).map(|n| (n as u32, occ[n].len())).collect(),
            seqs: (0..3).map(|n| (n as u32, leaf_seq(n as u32))).collect(),
            pairwise: EDGES
                .iter()
                .map(|&[a, b]| {
                    let (lo, hi) = (a.min(b) as usize, a.max(b) as usize);
                    let pairs: Vec<[usize; 2]> = occ[lo]
                        .iter()
                        .filter(|c| occ[hi].contains(c))
                        .map(|&c| [rank(lo, c), rank(hi, c)])
                        .collect();
                    PairwiseData { lo: lo as u32, hi: hi as u32, pairs }
                })
                .collect(),
        }
    }

    /// The canonical history key — per-node lengths + sorted per-branch pair lists.  ⛔ This is the
    /// deduplication: two column assignments differing only in WHERE an internal-only column sits
    /// produce the same key and must contribute once.
    fn canon_key(d: &HistoryData) -> String {
        let lens: Vec<String> = d.seq_len.iter().map(|(n, l)| format!("{n}={l}")).collect();
        let mut pw: Vec<String> = d
            .pairwise
            .iter()
            .map(|p| {
                let mut ps: Vec<String> = p.pairs.iter().map(|q| format!("{}-{}", q[0], q[1])).collect();
                ps.sort();
                format!("{}_{}:{}", p.lo, p.hi, ps.join(","))
            })
            .collect();
        pw.sort();
        format!("L[{}]|P[{}]", lens.join(","), pw.join(";"))
    }

    /// Every `k`-subset of `0..n`, ascending.
    fn k_subsets(n: usize, k: usize) -> Vec<Vec<usize>> {
        let mut out = Vec::new();
        if k > n { return out; }
        let mut idx: Vec<usize> = (0..k).collect();
        loop {
            out.push(idx.clone());
            let mut i = k;
            loop {
                if i == 0 { return out; }
                i -= 1;
                if idx[i] != i + n - k { break; }
                if i == 0 { return out; }
            }
            idx[i] += 1;
            for j in i + 1..k { idx[j] = idx[j - 1] + 1; }
        }
    }

    /// `(log_z, n_unique)` over every history reachable with at most `max_cols` MSA columns.
    fn enumerate_log_z(max_cols: usize, q: &[f64], pi: &[f64]) -> (f64, usize) {
        let table = ObsTable::default();
        let mut seen: std::collections::HashMap<String, f64> = Default::default();
        for total in 2..=max_cols {
            for a_cols in k_subsets(total, 2) {
                for b_cols in k_subsets(total, 2) {
                    for c_cols in k_subsets(total, 1) {
                        for p_pat in 0u32..(1 << total) {
                            for r_pat in 0u32..(1 << total) {
                                let bits = |pat: u32| -> Vec<usize> {
                                    (0..total).filter(|k| pat & (1 << k) != 0).collect()
                                };
                                let occ: [Vec<usize>; 5] =
                                    [a_cols.clone(), b_cols.clone(), c_cols.clone(), bits(p_pat), bits(r_pat)];
                                // Every column must carry at least one residue, or it is not a column.
                                if (0..total).any(|k| occ.iter().all(|o| !o.contains(&k))) {
                                    continue;
                                }
                                let d = history_of(&occ);
                                let key = canon_key(&d);
                                if seen.contains_key(&key) { continue; }
                                let lp = engine_log_indel(&d, LAMBDA, MU, R_FRAG)
                                    + crate::engine::engine_log_sub(&d, q, pi, &table);
                                if lp.is_finite() { seen.insert(key, lp); }
                            }
                        }
                    }
                }
            }
        }
        let vals: Vec<f64> = seen.values().copied().collect();
        let mx = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = vals.iter().map(|v| (v - mx).exp()).sum();
        (mx + sum.ln(), seen.len())
    }

    /// ★★ The engine's OWN per-cell marginal, split by whether a history lies in the
    /// `(|P|, |R|) = (2, 2)` slice — the internal-length region a realign-only chain occupies.
    ///
    /// Returns `(full, slice, slice_mass, n_histories)`: the normalised per-cell law over ALL
    /// histories, the per-cell law CONDITIONED on the slice (renormalised), the slice's share of the
    /// posterior, and how many distinct histories the budget reached.
    ///
    /// ⛔ This is the engine scoring its OWN target — it shares no code with Machine Boss — so
    /// `full` agreeing with the committed oracle is an independent check of the target, and `slice`
    /// is then a DERIVED reference rather than a transcript.
    fn engine_cell_law(
        max_cols: usize,
        q: &[f64],
        pi: &[f64],
    ) -> (
        std::collections::BTreeMap<String, f64>,
        std::collections::BTreeMap<String, f64>,
        f64,
        usize,
    ) {
        use crate::analysis::state_lumping::alignment_key;
        let table = ObsTable::default();
        let leaf_order: Vec<(crate::tree::Node, usize)> = vec![(0, 0), (1, 1), (2, 2)];
        let mut seen: std::collections::HashMap<String, (String, bool, f64)> = Default::default();
        for total in 2..=max_cols {
            for a_cols in k_subsets(total, 2) {
                for b_cols in k_subsets(total, 2) {
                    for c_cols in k_subsets(total, 1) {
                        for p_pat in 0u32..(1 << total) {
                            for r_pat in 0u32..(1 << total) {
                                let bits = |pat: u32| -> Vec<usize> {
                                    (0..total).filter(|k| pat & (1 << k) != 0).collect()
                                };
                                let occ: [Vec<usize>; 5] = [
                                    a_cols.clone(), b_cols.clone(), c_cols.clone(),
                                    bits(p_pat), bits(r_pat),
                                ];
                                if (0..total).any(|k| occ.iter().all(|o| !o.contains(&k))) {
                                    continue;
                                }
                                let d = history_of(&occ);
                                let key = canon_key(&d);
                                if seen.contains_key(&key) { continue; }
                                let lp = engine_log_indel(&d, LAMBDA, MU, R_FRAG)
                                    + crate::engine::engine_log_sub(&d, q, pi, &table);
                                if lp.is_finite() {
                                    let cell =
                                        alignment_key(&crate::engine::History::from_data(&d), &leaf_order);
                                    let in_slice = occ[3].len() == 2 && occ[4].len() == 2;
                                    seen.insert(key, (cell, in_slice, lp));
                                }
                            }
                        }
                    }
                }
            }
        }
        let lse = |xs: &[f64]| {
            let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if !m.is_finite() { return f64::NEG_INFINITY; }
            m + xs.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
        };
        let mut all: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
        let mut sl: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
        for (_, (cell, in_slice, lp)) in &seen {
            all.entry(cell.clone()).or_default().push(*lp);
            if *in_slice { sl.entry(cell.clone()).or_default().push(*lp); }
        }
        let tot = lse(&all.values().map(|v| lse(v)).collect::<Vec<_>>());
        let stot = lse(&sl.values().map(|v| lse(v)).collect::<Vec<_>>());
        let full = all.iter().map(|(k, v)| (k.clone(), (lse(v) - tot).exp())).collect();
        let slice = sl.iter().map(|(k, v)| (k.clone(), (lse(v) - stot).exp())).collect();
        ((full), (slice), (stot - tot).exp(), seen.len())
    }

    /// ★★★ **W5-56 — `_ultrastat_db_3leaf_Kinf`: the chain is detailed-balanced, samples its own
    /// target EXACTLY, and is still 8× wrong on four cells — because a fifth of the posterior is
    /// unreachable.**
    ///
    /// ⛔ The reference ASSERTS NOTHING (`expect(true).toBe(true)`); it prints an occupancy table and
    /// a flux table and leaves the reader to draw the conclusion. Its own header names the three
    /// possible readings — *DB violated ⇒ kernel bug · DB holds and ratios match ⇒ correct · DB holds
    /// and ratios are wrong ⇒ "mixing is the issue"*. ✔ MEASURED, the third one holds, and this cell
    /// makes the whole decomposition executable:
    ///
    ///  1. **The TARGET is right.** The engine's own per-cell marginal, enumerated from its own
    ///     `engine_log_indel + engine_log_sub` and sharing no code with Machine Boss, matches the
    ///     committed oracle to **ratio 1.0000** on every top cell.
    ///  2. **DB holds.** Accepted flux is symmetric on every qualifying pair, and `|ln(n_ij/n_ji)|`
    ///     CONVERGES to 0 with chain length — ✔ A↔D 0.1395 → 0.0533 → **0.0022** at 200 k → 1 M → 4 M.
    ///  3. **The chain samples the reachable region's conditional EXACTLY.** Against the
    ///     `(|P|, |R|) = (2, 2)` slice law it is right to ~2 significant figures on all eight top
    ///     cells, including the four it appears to get badly wrong against the full oracle:
    ///     cell `0@1,1@0,2@0` slice 0.00336 vs chain 0.0033; `0@0,1@1,2@0` slice 0.00154 vs 0.0015.
    ///  4. **It never leaves that slice**, which carries only **~0.81** of the posterior. ✔ 18 997 of
    ///     19 000 samples sit at `(2, 2)`, and ✔ that is NOT specific to alignSubtree — every realign
    ///     move mix measures the same (`subtree`, `subtree+branch`, `subtree+branch+node`,
    ///     `branch+node`: long-internal 0.00 %-0.01 %, cell ratios 0.10-0.26 on the same four cells).
    ///
    /// ⇒ **the ~0.053 total variation that W5-53/W5-54/W5-55 absorb is the ~0.19 of posterior mass
    /// outside the reachable region, NOT Monte-Carlo noise and NOT an ESS floor.** The reference's own
    /// note that the floor *"does NOT shrink with iterations (100 k → 0.0303 ; 300 k → 0.0300)"* is
    /// this, observed and mis-attributed. ⛔ So "run it longer" cannot help, and a bound tightened
    /// against that TV would be tightened against a structural bias.
    ///
    /// ⚠ **A MIXING defect, not a correctness one** — recorded as debt, not fixed here: claims 1-3 say
    /// the sampler is right about everything it can reach. What is missing is a move that changes an
    /// INTERNAL SEQUENCE LENGTH often enough to matter; the realign family does it ~0.01 % of the time.
    /// Full write-up: `doc/findings/realign-internal-length-mode-2026-12-10.md`.
    ///
    /// # ✔ PROVEN TO BITE, on the two claims that can fail for two different reasons
    ///
    /// ```text
    ///   perturbation                 worst|ln(eng/oracle)|   TV(chain,slice)   flux worst|ln|
    ///   clean                                     0.00023            0.0010           0.1001
    ///   accept tempered to pi^1.08                0.00023            0.0023           0.1335   PASSES
    ///   accept tempered to pi^1.50                0.00023          **0.0072** ✗        0.3228   FAILS
    ///   (deg-1) written as deg in the            **0.28945** ✗            --               --   FAILS
    ///     per-node root-length correction
    /// ```
    ///
    /// ★ The two failures land on DIFFERENT assertions and say different things: the target
    /// perturbation is caught by claim 1 — *"the target, not the sampler, is the thing to look at
    /// first"* — while the tempering is caught by claim 3, with claim 2 CORRECTLY staying green,
    /// because a tempered chain is still detailed-balanced with respect to the tempered law.
    /// ⚠ RESOLUTION FLOOR, stated: `pi^1.08` passes at 0.0023. Like W5-53 and W5-54, this cell
    /// resolves a GROSS target error, not a few-percent one.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_chain_is_db_correct_and_samples_the_reachable_slice_exactly() {
        use crate::analysis::state_lumping::oracle_fixture_support::{
            empirical_with_flux, exact_target,
        };
        use rustc_hash::FxHashMap;
        let q = vec![-0.5f64, 0.5, 0.5, -0.5];
        let pi = vec![0.5f64, 0.5];

        // ---- Claim 1: the engine's target IS the oracle's ------------------------------------
        let (full, slice, slice_mass, n_hist) = engine_cell_law(6, &q, &pi);
        let oracle: std::collections::BTreeMap<String, f64> =
            exact_target().into_iter().collect();
        let mut worst_target = 0.0f64;
        for (k, p) in &oracle {
            if *p < 1e-3 { continue; }
            let e = full.get(k).copied().unwrap_or(0.0);
            worst_target = worst_target.max((e / p).ln().abs());
        }
        eprintln!(
            "kinf: histories={n_hist} cells={} slice_mass={slice_mass:.4} \
             worst |ln(engine/oracle)| over cells >=1e-3 = {worst_target:.5}",
            full.len()
        );
        assert!(n_hist > 400_000, "enumeration reached only {n_hist} histories");
        assert!(
            worst_target < 0.01,
            "the ENGINE's own per-cell marginal disagrees with Machine Boss by {worst_target:.4} in \
             log — the target, not the sampler, is the thing to look at first"
        );

        // ⛔ Non-vacuity for the whole decomposition: if the slice carried ~all the mass, claims 3
        //    and 4 would be the same statement and the cell would assert nothing new.
        assert!(
            (0.5..0.95).contains(&slice_mass),
            "the (2,2) slice carries {slice_mass:.4} of the posterior — the decomposition is vacuous"
        );

        // ---- The chain, POOLED over three seeds ----------------------------------------------
        // ⛔ Pooled, not single-seed, and the reason is MEASURED: a single chain's TV against the
        //    slice law is 0.00098-0.00330 over four seeds while a pi^1.5 temper of the accept reads
        //    0.0063 — a 1.9x separation that no single-chain threshold can sit inside without being
        //    flaky. Pooling shrinks the sampling part by ~sqrt(3) and leaves a BIAS where it is.
        //    [[inherited-tolerance-cannot-fail]], the W5-40 construction.
        let mut counts: FxHashMap<String, usize> = FxHashMap::default();
        let mut n = 0usize;
        let mut keys: Vec<String> = Vec::new();
        let (mut acc, mut prop) = (0u32, 0u32);
        for seed in POOLED_SEEDS {
            let (c, cn, k, a, p) = empirical_with_flux(seed, 2_000_000, 100_000, 20);
            for (key, v) in c { *counts.entry(key).or_insert(0) += v; }
            n += cn;
            // ⚠ The per-seed accepted-state sequences are concatenated for the FLUX count. The one
            //    spurious transition at each join is diluted by ~1e6 real ones and cannot bias a
            //    DIRECTION, since which pair it lands on is arbitrary.
            keys.extend(k);
            acc += a;
            prop += p;
        }
        assert!(acc > 0 && acc < prop, "alignSubtree accepted {acc} of {prop}");
        let emp: std::collections::BTreeMap<String, f64> =
            counts.iter().map(|(k, &c)| (k.clone(), c as f64 / n as f64)).collect();
        assert!(emp.len() >= 20, "chain reached only {} cells", emp.len());

        let tv = |a: &std::collections::BTreeMap<String, f64>,
                  b: &std::collections::BTreeMap<String, f64>| {
            let mut ks: std::collections::BTreeSet<&str> = Default::default();
            for k in a.keys() { ks.insert(k); }
            for k in b.keys() { ks.insert(k); }
            0.5 * ks.iter()
                .map(|k| (a.get(*k).copied().unwrap_or(0.0) - b.get(*k).copied().unwrap_or(0.0)).abs())
                .sum::<f64>()
        };
        let tv_oracle = tv(&emp, &oracle);
        let tv_slice = tv(&emp, &slice);

        // ---- Claim 2: DB -- accepted flux is symmetric on every qualifying pair ---------------
        let idx: std::collections::BTreeMap<&str, usize> =
            slice.keys().enumerate().map(|(i, k)| (k.as_str(), i)).collect();
        let mut flux: std::collections::BTreeMap<(usize, usize), usize> = Default::default();
        for w in keys.windows(2) {
            if let (Some(&a), Some(&b)) = (idx.get(w[0].as_str()), idx.get(w[1].as_str())) {
                if a != b { *flux.entry((a, b)).or_insert(0) += 1; }
            }
        }
        let mut worst_flux = 0.0f64;
        let mut flux_pairs = 0usize;
        for i in 0..slice.len() {
            for j in (i + 1)..slice.len() {
                let (a, b) = (
                    flux.get(&(i, j)).copied().unwrap_or(0),
                    flux.get(&(j, i)).copied().unwrap_or(0),
                );
                // ⛔ `|ln(a/b)|` has sampling sd ~ 2/sqrt(a+b), so a pair with few transitions reads
                //    large for no reason; the floor is the counterweight, as in the flux family.
                if a + b < MIN_FLUX_PAIRS { continue; }
                flux_pairs += 1;
                worst_flux = worst_flux.max((a as f64 / b as f64).ln().abs());
            }
        }

        eprintln!(
            "kinf: samples={n} accepts={acc}/{prop} cells={} | TV(chain,oracle)={tv_oracle:.4} \
             TV(chain,slice)={tv_slice:.4} | flux pairs={flux_pairs} worst |ln|={worst_flux:.4}",
            emp.len()
        );

        assert!(flux_pairs >= 8, "only {flux_pairs} pairs cleared the {MIN_FLUX_PAIRS}-transition floor");
        assert!(
            worst_flux < FLUX_BOUND,
            "accepted flux is asymmetric: worst |ln(n_ij/n_ji)| = {worst_flux:.4} over {flux_pairs} \
             pairs (bound {FLUX_BOUND}). ⛔ THIS is the reading that means a kernel defect — the other \
             two statistics below do not."
        );

        // ---- Claims 3 + 4: the chain samples the SLICE, and the slice is not everything -------
        assert!(
            tv_slice < TV_SLICE_BOUND,
            "TV(chain, (2,2)-slice conditional) = {tv_slice:.4} (bound {TV_SLICE_BOUND}) — the chain \
             does NOT sample the conditional of the region it occupies, which claims 1 and 2 say it \
             should"
        );
        assert!(
            tv_oracle > tv_slice * 5.0,
            "TV(chain, oracle) = {tv_oracle:.4} is no longer much larger than TV(chain, slice) = \
             {tv_slice:.4}. ⇒ THE INTERNAL-LENGTH MODE HAS BEEN UNSTUCK. That is good news and this \
             cell is now wrong: re-derive the decomposition, and correct W5-53/W5-54/W5-55, whose \
             bounds absorb this bias as if it were noise."
        );
    }

    /// Accepted transitions a cell PAIR needs before its flux ratio is read: `|ln(a/b)|` has sampling
    /// sd ≈ `2/sqrt(a+b)`, so this floor caps that at ≈ 0.14.
    const MIN_FLUX_PAIRS: usize = 200;
    /// ⛔ The estate's OWN flux bound, taken WITH its statistic rather than re-derived: the sixteen
    /// shipped `_stat_db_*` cells assert `|ln(a/b)| < 0.5` under a `min_pairs` floor, and this is the
    /// same quantity on the same kind of lumped state. ✔ Measured clean at **0.1001** over 40 pairs.
    ///
    /// ⚠ My first attempt put it at 0.30 "with 2x headroom" over that clean value, and a `pi^1.5`
    /// temper then FAILED it at 0.3228 — which would have been a WRONG verdict, since a tempered
    /// chain is still detailed-balanced with respect to the tempered law and must not trip the
    /// DB check. The error was reading `0.1001` as a floor: this is a MAX over ~40 pairs, the
    /// marginal ones carry only ~`MIN_FLUX_PAIRS` transitions, and `|ln(a/b)|` has sampling sd
    /// ≈ `2/sqrt(a+b)` ≈ 0.14 there — so the max of 40 such draws sits near 0.37 by chance alone.
    /// ⇒ a bound on a max-over-pairs statistic must be derived from the WORST pair's count, not
    /// from the observed max. [[perturbation-must-be-verified-and-bounds-carry-statistics]]
    const FLUX_BOUND: f64 = 0.5;
    /// Pooled so the bound below can sit between a measured baseline and a measured defect.
    const POOLED_SEEDS: [u32; 3] = [20_260_522, 20_260_523, 20_260_524];
    /// ✔ DERIVED, and the comparison is the point: TV against the full oracle is ~0.053 while TV
    /// against the conditional of the reachable region is an order of magnitude smaller.
    const TV_SLICE_BOUND: f64 = 0.004;

    /// ★★ **THE ASSERTION THE REFERENCE PRINTS AND NEVER MAKES.**
    ///
    /// ⚠ Every bound here is DERIVED, not chosen: a truncated sum of positive terms is a strict
    /// lower bound on `Z`, so "never exceeds the oracle" and "the gap shrinks monotonically" need no
    /// tolerance at all, and the only number is the measured residual at the largest budget.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_enumerated_log_partition_function_converges_to_the_machine_boss_value() {
        // Off-diagonal `1/k` with a zero row sum — the fixture's own generator, and uniform π.
        let k = 2usize;
        let mut q = vec![0.0f64; k * k];
        for i in 0..k {
            for j in 0..k {
                q[i * k + j] = if i == j { -(1.0 / k as f64) } else { 1.0 / k as f64 };
            }
        }
        let pi = vec![1.0 / k as f64; k];

        let mut rows: Vec<(usize, f64, usize)> = Vec::new();
        for max_cols in [3usize, 4, 5, 6] {
            let (lz, n) = enumerate_log_z(max_cols, &q, &pi);
            println!(
                "max_cols={max_cols}: log_z = {lz:.9} ({n} unique histories), gap to Boss = {:.3e}",
                LOG_Z_BOSS - lz
            );
            rows.push((max_cols, lz, n));
        }

        // ⛔ A PARTIAL SUM OF POSITIVE TERMS CANNOT EXCEED THE TOTAL.  This is the assertion with no
        //    tolerance at all, and it is the one that would catch an engine whose target is too large.
        for &(mc, lz, _) in &rows {
            assert!(
                lz <= LOG_Z_BOSS + 1e-12,
                "max_cols={mc}: the truncated sum {lz:.9} EXCEEDS the exact log_z {LOG_Z_BOSS:.9} — \
                 the engine's target is larger than the true measure"
            );
        }
        // ⛔ …and it must CONVERGE: strictly more histories, strictly more mass, every step.
        for w in rows.windows(2) {
            let (m0, lz0, n0) = w[0];
            let (m1, lz1, n1) = w[1];
            assert!(n1 > n0, "max_cols {m0}→{m1}: the history count did not grow ({n0} → {n1})");
            assert!(
                lz1 > lz0,
                "max_cols {m0}→{m1}: log_z did not increase ({lz0:.9} → {lz1:.9}) — a partial sum of \
                 positive terms must"
            );
        }
        // ⛔ NON-VACUITY: the smallest budget must be visibly INCOMPLETE, or "converges" is a claim
        //    about a sequence that was already at its limit.
        let (_, lz_small, _) = rows[0];
        assert!(
            LOG_Z_BOSS - lz_small > 1e-3,
            "the smallest budget is already within {:.3e} of the oracle — the convergence assertions \
             are measuring nothing",
            LOG_Z_BOSS - lz_small
        );
        // ⛔ The decay must be GEOMETRIC, which is what makes the extrapolation below legitimate.
        //    ✔ MEASURED ratios 9.74 / 5.54 / 5.36; the floor of 3 leaves headroom without being the
        //    measurement.  A truncation that stopped shrinking would mean the missing mass is not in
        //    the longer histories at all — i.e. the enumeration is wrong, not merely incomplete.
        for w in rows.windows(2) {
            let (g0, g1) = (LOG_Z_BOSS - w[0].1, LOG_Z_BOSS - w[1].1);
            assert!(
                g0 / g1 > 3.0,
                "max_cols {}→{}: the truncation gap shrank only {:.2}× ({:.3e} → {:.3e}) — the \
                 residual is not geometric in the column budget",
                w[0].0, w[1].0, g0 / g1, g0, g1
            );
        }
        // ★★ THE HEADLINE, and it carries NO truncation tolerance: Aitken's Δ² on the last three
        //    partial sums recovers the limit of a geometrically-convergent sequence EXACTLY, so the
        //    engine's enumeration — extrapolated — must land on the Machine-Boss value itself.
        let (l0, l1, l2) = (rows[rows.len() - 3].1, rows[rows.len() - 2].1, rows[rows.len() - 1].1);
        let (d1, d2) = (l1 - l0, l2 - l1);
        let aitken = l2 - d2 * d2 / (d2 - d1);
        let resid = (aitken - LOG_Z_BOSS).abs();
        println!(
            "Aitken Δ² limit = {aitken:.9} vs Machine-Boss {LOG_Z_BOSS:.9}  (residual {resid:.3e}, \
             against a raw truncation gap of {:.3e})",
            LOG_Z_BOSS - l2
        );
        // ⚠ DERIVED, not chosen: the ceiling sits between the MEASURED clean residual (7.07e-7) and
        //   the raw un-extrapolated gap it has to beat (1.50e-5), i.e. with ~7× headroom on one side
        //   and ~3× discrimination on the other.
        assert!(
            resid < 5e-6,
            "the extrapolated log_z {aitken:.9} differs from the Machine-Boss exact \
             {LOG_Z_BOSS:.9} by {resid:.3e} — the engine's target assembly does not integrate to the \
             right measure"
        );
    }
}
