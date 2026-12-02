//! The indel likelihood: gap probabilities, `engine_log_indel`, MixFrag indel score.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// `log` probability of `i` deletions + `j` insertions between pair-HMM states
/// `xs → ys`, summed over indel orderings — port of `ts/hmm.ts logGapProb`.
/// `logt` is the 5×5 SMIDE log-transition; `i_st`/`d_st` the insert/delete states.
pub(crate) fn log_gap_prob(logt: &[[f64; 5]; 5], xs: usize, ys: usize, i_st: usize, d_st: usize, i: usize, j: usize) -> f64 {
    let a = logt[xs][ys].dexp();
    let b = logt[xs][i_st].dexp();
    let c = logt[xs][d_st].dexp();
    let f = logt[i_st][ys].dexp();
    let g = logt[i_st][i_st].dexp();
    let h = logt[i_st][d_st].dexp();
    let p = logt[d_st][ys].dexp();
    let q = logt[d_st][i_st].dexp();
    let r = logt[d_st][d_st].dexp();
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
    let l_t = |u: usize, v: usize, lin: f64| -> f64 { if lin > 0.0 { lin.dln() } else { logt[u][v] } };
    let la = l_t(xs, ys, a);
    let lb = l_t(xs, i_st, b);
    let lc = l_t(xs, d_st, c);
    let lf = l_t(i_st, ys, f);
    let lg = l_t(i_st, i_st, g);
    let lh = l_t(i_st, d_st, h);
    let lp = l_t(d_st, ys, p);
    let lq = l_t(d_st, i_st, q);
    let lr = l_t(d_st, d_st, r);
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
    let mut log_prob = 0.0f64;
    let mut prev_x: i64 = -1;
    let mut prev_y: i64 = -1;
    let mut prev_state = ST_S;
    for pr in pairs {
        let (x, y) = (pr[0] as i64, pr[1] as i64);
        let gap_x = (x - (prev_x + 1)) as usize;
        let gap_y = (y - (prev_y + 1)) as usize;
        log_prob += log_gap_prob(logt, prev_state, ST_M, ST_I, ST_D, gap_x, gap_y);
        prev_x = x;
        prev_y = y;
        prev_state = ST_M;
    }
    let fgx = (len_x as i64 - (prev_x + 1)) as usize;
    let fgy = (len_y as i64 - (prev_y + 1)) as usize;
    log_prob += log_gap_prob(logt, prev_state, ST_E, ST_I, ST_D, fgx, fgy);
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

    /// **⛔⛔ A DUPLICATED DERIVATION, found by perturbing: `log_sub_history` carries its OWN INLINE
    /// COPY of `column_peel_inputs`.**
    ///
    /// ✔ MEASURED.  Perturbing the shared `column_peel_inputs` (`likelihood.rs`) to drop observed
    /// INTERNAL nodes from `leaf_residues` — the exact defect the factorisation test above exists to
    /// catch — left that test **GREEN**, because the production `log_sub_history` loop re-spells the
    /// same five lines inline and never calls the helper.  Perturbing the INLINE copy fails it.
    ///
    /// ⇒ the duplication is pinned here as a CHECKED FACT (the two must agree column by column) rather
    /// than merged: collapsing them touches the hot per-column path of every peel in the engine, which
    /// is a behaviour-risk refactor and not this increment's business.  ⚠ Same shape as the
    /// `tkfdp_log_prior` / `tkfdp_block_sizes` duplication found earlier in this burn-down — and the
    /// same lesson: **when a perturbation does not bite, suspect a second copy before you weaken the
    /// test.**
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
