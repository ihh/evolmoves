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
pub(crate) fn log_indel_history(h: &History, lambda: f64, mu: f64, r: f64, temp_indel: f64) -> f64 {
    if h.tree.is_empty() {
        return 0.0;
    }
    let mut log_indel = 0.0f64;
    // Per-branch alignment gap probability, in CANONICAL branch-key order (content-derived,
    // resume-safe, tier-matched) — NOT `FxHashMap` iteration order, which is arbitrary (and not
    // stable across hashbrown/rustc), so the order-dependent `logIndel` sum would diverge from TS
    // by ~f64 round-off.  TS `computeLogIndel` sorts the same packed BranchKeys.
    let mut branch_keys: Vec<BranchKey> = h.pairwise.keys().copied().collect();
    branch_keys.sort_unstable();
    for bk in branch_keys {
        let canon = &h.pairwise[&bk];
        let (lo, hi) = parse_branch(bk);
        let len = *h.branch_length.get(&bk).unwrap_or(&0.0);
        let logt = tkf92_joint_log_transition(lambda, mu, r, len, temp_indel);
        let lx = *h.seq_len.get(&lo).unwrap_or(&0);
        let ly = *h.seq_len.get(&hi).unwrap_or(&0);
        log_indel += log_pair_align_gap_prob(&logt, canon, lx, ly);
    }
    // Per-node marginal-length correction: −(degree−1)·marginalLength(L_n), in CANONICAL
    // node-id order (same rationale — `FxHashSet` order is arbitrary).
    let mut nodes: Vec<Node> = get_tree_nodes(&h.tree).into_iter().collect();
    nodes.sort_unstable();
    for n in nodes {
        let deg = degree(n, &h.tree);
        if deg <= 1 {
            continue;
        }
        let ln = *h.seq_len.get(&n).unwrap_or(&0);
        log_indel -= (deg as f64 - 1.0) * tkf92_root_length_log_prob(ln, lambda, mu, r, temp_indel);
    }
    log_indel
}

/// §A0 Seam-1b Inc 2 — the MixFrag indel score (`--mixfrag`, the `IndelOverride` numeric core) on an
/// already-built History.  The SAME per-branch-gap − per-node-marginal assembly as `log_indel_history`
/// (identical canonical ascending BranchKey / node-id order — bit-critical), with the MixFrag mixture
/// kernels (`mixfrag_pair_trans_log` + `log_mixfrag_pair_gap_prob` + `mixfrag_marginal_length_log_prob`)
/// swapped in for the base TKF92 ones.  UNTEMPERED — the framework applies `1/T_indel` result-level.
pub(crate) fn mixfrag_indel_score(h: &History, lambda: f64, mu: f64, mix: &crate::models::mixfrag::MixFragMixture) -> f64 {
    if h.tree.is_empty() {
        return 0.0;
    }
    let mut log_indel = 0.0f64;
    let mut branch_keys: Vec<BranchKey> = h.pairwise.keys().copied().collect();
    branch_keys.sort_unstable();
    for bk in branch_keys {
        let canon = &h.pairwise[&bk];
        let (lo, hi) = parse_branch(bk);
        let len = *h.branch_length.get(&bk).unwrap_or(&0.0);
        let mat = crate::models::mixfrag::mixfrag_pair_trans_log(lambda, mu, len, mix);
        let lx = *h.seq_len.get(&lo).unwrap_or(&0);
        let ly = *h.seq_len.get(&hi).unwrap_or(&0);
        log_indel += crate::models::mixfrag::log_mixfrag_pair_gap_prob(&mat, canon, lx, ly);
    }
    let mut nodes: Vec<Node> = get_tree_nodes(&h.tree).into_iter().collect();
    nodes.sort_unstable();
    for n in nodes {
        let deg = degree(n, &h.tree);
        if deg <= 1 {
            continue;
        }
        let ln = *h.seq_len.get(&n).unwrap_or(&0);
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
