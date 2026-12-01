//! Pairwise Viterbi (most-probable alignment) for the TKF92 one-hot pair HMM.
//!
//! - `pair_viterbi`: full O(Lx·Ly·5) matrix + backpointers — the direct port of
//!   `ts/fsa/viterbi_sl.ts` `pairViterbi`.
//! - `pair_viterbi_linear_space`: Hirschberg divide-and-conquer in
//!   O((Ly+1)·log Lx) working memory — the max-plus analogue of the linear-space
//!   Forward-Backward (`pair_fb.rs`), porting `ts/fsa/viterbi_linspace.ts`.
//!
//! Standard one-hot TKF92 emission convention (M emits π_a·P_ab, I emits π_b,
//! D emits π_a), matching the TS reference, which is the definitive arbiter.
//! State order (S, M, I, D, E) = (0, 1, 2, 3, 4).

use crate::numerics::detm::DetMath;
use crate::numerics::math::{Real, NEG_INF};
use crate::fsa::{S, M, I, D, E};
use crate::fsa::pair_fb::PairHMMParams;

/// Viterbi result: the most-probable alignment as a list of per-column kinds
/// (1 = match X~Y, 2 = insert Y, 3 = delete X — numerically the M/I/D state
/// indices) plus its joint log-probability.
#[derive(Clone, Debug)]
pub struct ViterbiResult {
    pub log_joint: Real,
    pub kinds: Vec<u8>,
}

#[inline]
fn log_chi_of(params: &PairHMMParams) -> [[Real; 5]; 5] {
    let mut lc = [[NEG_INF; 5]; 5];
    for s in 0..5 {
        for t in 0..5 {
            lc[s][t] = if params.chi[s][t] > 0.0 { params.chi[s][t].dln() } else { NEG_INF };
        }
    }
    lc
}

// ============================================================
// Full-matrix Viterbi (direct port of pairViterbi)
// ============================================================

/// Full-matrix Viterbi.  Reference semantics; O(Lx·Ly·5) memory.
pub fn pair_viterbi(x: &[u32], y: &[u32], params: &PairHMMParams) -> ViterbiResult {
    let lx = x.len();
    let ly = y.len();
    let log_pi: Vec<Real> = params.pi.iter().map(|&p| p.dln()).collect();
    let log_emit_i: Vec<Real> = y.iter().map(|&yj| log_pi[yj as usize]).collect();
    let log_emit_d: Vec<Real> = x.iter().map(|&xi| log_pi[xi as usize]).collect();
    let log_chi = log_chi_of(params);
    let lm = |i: usize, j: usize| -> Real {
        log_pi[x[i] as usize] + params.p[(x[i] as usize, y[j] as usize)].dln()
    };

    let stride_j = 5usize;
    let stride_i = (ly + 1) * 5;
    let mut v = vec![NEG_INF; (lx + 1) * (ly + 1) * 5];
    let mut bp = vec![-1i8; (lx + 1) * (ly + 1) * 5];
    let idx = |i: usize, j: usize, s: usize| i * stride_i + j * stride_j + s;
    v[idx(0, 0, S)] = 0.0;
    for i in 0..=lx {
        for j in 0..=ly {
            if i == 0 && j == 0 { continue; }
            if i >= 1 && j >= 1 {
                let (mut bt, mut bv) = (-1i8, NEG_INF);
                for t in 0..5 { let val = v[idx(i - 1, j - 1, t)] + log_chi[t][M]; if val > bv { bv = val; bt = t as i8; } }
                v[idx(i, j, M)] = bv + lm(i - 1, j - 1); bp[idx(i, j, M)] = bt;
            }
            if j >= 1 {
                let (mut bt, mut bv) = (-1i8, NEG_INF);
                for t in 0..5 { let val = v[idx(i, j - 1, t)] + log_chi[t][I]; if val > bv { bv = val; bt = t as i8; } }
                v[idx(i, j, I)] = bv + log_emit_i[j - 1]; bp[idx(i, j, I)] = bt;
            }
            if i >= 1 {
                let (mut bt, mut bv) = (-1i8, NEG_INF);
                for t in 0..5 { let val = v[idx(i - 1, j, t)] + log_chi[t][D]; if val > bv { bv = val; bt = t as i8; } }
                v[idx(i, j, D)] = bv + log_emit_d[i - 1]; bp[idx(i, j, D)] = bt;
            }
        }
    }
    let (mut end_state, mut log_joint) = (-1i8, NEG_INF);
    for t in 0..5 { let val = v[idx(lx, ly, t)] + log_chi[t][E]; if val > log_joint { log_joint = val; end_state = t as i8; } }

    let mut kinds: Vec<u8> = Vec::new();
    let (mut i, mut j, mut s) = (lx, ly, end_state);
    while !(i == 0 && j == 0 && s as usize == S) {
        let su = s as usize;
        if su == M { kinds.push(1); let t = bp[idx(i, j, M)]; i -= 1; j -= 1; s = t; }
        else if su == I { kinds.push(2); let t = bp[idx(i, j, I)]; j -= 1; s = t; }
        else if su == D { kinds.push(3); let t = bp[idx(i, j, D)]; i -= 1; s = t; }
        else { break; }
    }
    kinds.reverse();
    ViterbiResult { log_joint, kinds }
}

// ============================================================
// Linear-space (Hirschberg) Viterbi
// ============================================================

struct ViterbiLinCtx<'a> {
    x: &'a [u32],
    y: &'a [u32],
    lx: usize,
    ly: usize,
    log_chi: [[Real; 5]; 5],
    log_emit_i: Vec<Real>,
    log_emit_d: Vec<Real>,
    log_pi: Vec<Real>,
    log_p: Vec<Vec<Real>>,
}

impl ViterbiLinCtx<'_> {
    #[inline]
    fn lm(&self, i: usize, j: usize) -> Real {
        self.log_pi[self.x[i] as usize] + self.log_p[self.x[i] as usize][self.y[j] as usize]
    }
}

fn make_lin_ctx<'a>(x: &'a [u32], y: &'a [u32], params: &PairHMMParams) -> ViterbiLinCtx<'a> {
    let a = params.pi.len();
    let log_pi: Vec<Real> = params.pi.iter().map(|&p| p.dln()).collect();
    let log_p: Vec<Vec<Real>> = (0..a).map(|i| (0..a).map(|j| params.p[(i, j)].dln()).collect()).collect();
    let log_emit_i: Vec<Real> = y.iter().map(|&yj| log_pi[yj as usize]).collect();
    let log_emit_d: Vec<Real> = x.iter().map(|&xi| log_pi[xi as usize]).collect();
    ViterbiLinCtx {
        x, y, lx: x.len(), ly: y.len(), log_chi: log_chi_of(params),
        log_emit_i, log_emit_d, log_pi, log_p,
    }
}

#[inline]
fn mx4(a: Real, b: Real, c: Real, d: Real) -> Real {
    let mut m = a; if b > m { m = b; } if c > m { m = c; } if d > m { m = d; } m
}

/// Row representation: `Vec<[M, I, D]>` (state 0/1/2) over columns [j0..j1].
type Row = Vec<[Real; 3]>;

fn viterbi_forward_strip_last_row(c: &ViterbiLinCtx, i0: usize, j0: usize, s0: usize, i_cut: usize, j1: usize) -> Row {
    let lt = &c.log_chi;
    let cn = j1 - j0 + 1;
    let mut prev: Row = vec![[NEG_INF; 3]; cn];
    let mut cur: Row = vec![[NEG_INF; 3]; cn];
    for i in i0..=i_cut {
        for cell in cur.iter_mut() { *cell = [NEG_INF; 3]; }
        for j in j0..=j1 {
            let rj = j - j0;
            if i > i0 && j > j0 {
                let p = prev[rj - 1];
                let ps = if s0 == S && i == i0 + 1 && j == j0 + 1 { lt[S][M] } else { NEG_INF };
                cur[rj][0] = mx4(ps, p[0] + lt[M][M], p[1] + lt[I][M], p[2] + lt[D][M]) + c.lm(i - 1, j - 1);
            }
            if i > i0 {
                let p = prev[rj];
                let ps = if s0 == S && i == i0 + 1 && j == j0 { lt[S][D] } else { NEG_INF };
                cur[rj][2] = mx4(ps, p[0] + lt[M][D], p[1] + lt[I][D], p[2] + lt[D][D]) + c.log_emit_d[i - 1];
            }
            if j > j0 {
                let p = cur[rj - 1];
                let ps = if s0 == S && i == i0 && j == j0 + 1 { lt[S][I] } else { NEG_INF };
                cur[rj][1] = mx4(ps, p[0] + lt[M][I], p[1] + lt[I][I], p[2] + lt[D][I]) + c.log_emit_i[j - 1];
            }
            if i == i0 && j == j0 && s0 != S && cur[rj][s0 - 1] < 0.0 { cur[rj][s0 - 1] = 0.0; }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev
}

fn viterbi_reverse_strip_last_row(c: &ViterbiLinCtx, i_cut: usize, j0: usize, i1: usize, j1: usize, s1: usize) -> Row {
    let lt = &c.log_chi;
    let cn = j1 - j0 + 1;
    let mut next: Row = vec![[NEG_INF; 3]; cn];
    let mut cur: Row = vec![[NEG_INF; 3]; cn];
    // calc for one (i, j, s) reading cur (same row, j+1) and next (row i+1).
    let calc = |i: usize, j: usize, s: usize, cur_r: &Row, next_r: &Row| -> Real {
        let rj = j - j0;
        let mut m = NEG_INF;
        if i == i1 && j == j1 && s == s1 { m = 0.0; }
        if s1 == E && i == c.lx && j == c.ly { let v = lt[s][E]; if v > m { m = v; } }
        if i < i1 && j < j1 { let v = lt[s][M] + c.lm(i, j) + next_r[rj + 1][0]; if v > m { m = v; } }
        if j < j1 { let v = lt[s][I] + c.log_emit_i[j] + cur_r[rj + 1][1]; if v > m { m = v; } }
        if i < i1 { let v = lt[s][D] + c.log_emit_d[i] + next_r[rj][2]; if v > m { m = v; } }
        m
    };
    let mut i = i1 + 1;
    while i > i_cut {
        i -= 1;
        for cell in cur.iter_mut() { *cell = [NEG_INF; 3]; }
        let mut j = j1 + 1;
        while j > j0 {
            j -= 1;
            let rj = j - j0;
            cur[rj][0] = calc(i, j, M, &cur, &next);
            cur[rj][1] = calc(i, j, I, &cur, &next);
            cur[rj][2] = calc(i, j, D, &cur, &next);
        }
        std::mem::swap(&mut next, &mut cur);
    }
    next
}

fn viterbi_forward_subrect(c: &ViterbiLinCtx, i0: usize, j0: usize, s0: usize, i1: usize, j1: usize) -> Vec<Row> {
    let lt = &c.log_chi;
    let n_rows = i1 - i0 + 1;
    let cn = j1 - j0 + 1;
    let mut f: Vec<Row> = vec![vec![[NEG_INF; 3]; cn]; n_rows];
    for i in i0..=i1 {
        let ri = i - i0;
        for j in j0..=j1 {
            let rj = j - j0;
            if i > i0 && j > j0 {
                let p = f[ri - 1][rj - 1];
                let ps = if s0 == S && i == i0 + 1 && j == j0 + 1 { lt[S][M] } else { NEG_INF };
                f[ri][rj][0] = mx4(ps, p[0] + lt[M][M], p[1] + lt[I][M], p[2] + lt[D][M]) + c.lm(i - 1, j - 1);
            }
            if i > i0 {
                let p = f[ri - 1][rj];
                let ps = if s0 == S && i == i0 + 1 && j == j0 { lt[S][D] } else { NEG_INF };
                f[ri][rj][2] = mx4(ps, p[0] + lt[M][D], p[1] + lt[I][D], p[2] + lt[D][D]) + c.log_emit_d[i - 1];
            }
            if j > j0 {
                let p = f[ri][rj - 1];
                let ps = if s0 == S && i == i0 && j == j0 + 1 { lt[S][I] } else { NEG_INF };
                f[ri][rj][1] = mx4(ps, p[0] + lt[M][I], p[1] + lt[I][I], p[2] + lt[D][I]) + c.log_emit_i[j - 1];
            }
            if i == i0 && j == j0 && s0 != S && f[ri][rj][s0 - 1] < 0.0 { f[ri][rj][s0 - 1] = 0.0; }
        }
    }
    f
}

/// Base case: full subrect + argmax-predecessor traceback.  Returns the states
/// s0 … (excluding s1) as M/I/D indices (1/2/3).
fn viterbi_base_subrect_traceback(c: &ViterbiLinCtx, i0: usize, j0: usize, s0: usize, i1: usize, j1: usize, s1: usize) -> Vec<u8> {
    let f = viterbi_forward_subrect(c, i0, j0, s0, i1, j1);
    let lt = &c.log_chi;
    let mut states: Vec<u8> = Vec::new();
    let (mut i, mut j, mut k) = (i1, j1, s1);
    states.push(k as u8);
    while !(i == i0 && j == j0 && k == s0) {
        // (predecessor state, di, dj) candidates by current state k.
        let prevs: &[(usize, i64, i64)] = match k {
            x if x == M => &[(M, -1, -1), (I, -1, -1), (D, -1, -1), (S, -1, -1)],
            x if x == I => &[(M, 0, -1), (I, 0, -1), (D, 0, -1), (S, 0, -1)],
            x if x == D => &[(M, -1, 0), (I, -1, 0), (D, -1, 0), (S, -1, 0)],
            x if x == E => &[(M, 0, 0), (I, 0, 0), (D, 0, 0), (S, 0, 0)],
            _ => &[],
        };
        let (mut best_p, mut best_i, mut best_j, mut best_score) = (usize::MAX, 0usize, 0usize, NEG_INF);
        for &(p, di, dj) in prevs {
            let ni = i as i64 + di;
            let nj = j as i64 + dj;
            if ni < i0 as i64 || nj < j0 as i64 { continue; }
            let (ni, nj) = (ni as usize, nj as usize);
            let lf: Real = if p == S {
                if !(ni == i0 && nj == j0 && s0 == S) { continue; }
                0.0
            } else {
                f[ni - i0][nj - j0][p - 1]
            };
            let ltpk = lt[p][k];
            if lf > NEG_INF && ltpk > NEG_INF {
                let score = lf + ltpk;
                if score > best_score { best_score = score; best_p = p; best_i = ni; best_j = nj; }
            }
        }
        assert!(best_p != usize::MAX, "pair_viterbi_linear_space: no traceback path in base case");
        i = best_i; j = best_j; k = best_p;
        states.push(k as u8);
    }
    states.reverse();   // s0 … s1
    states.pop();       // drop s1
    // s0 may be S (top-level start); a leading S contributes no column — strip it.
    states.into_iter().filter(|&s| s != S as u8).collect()
}

fn viterbi_lin_space_rec(c: &ViterbiLinCtx, i0: usize, j0: usize, s0: usize, i1: usize, j1: usize, s1: usize, budget: usize) -> Vec<u8> {
    let cells = (i1 - i0 + 1) * (j1 - j0 + 1);
    if cells <= budget || i1 - i0 <= 1 {
        return viterbi_base_subrect_traceback(c, i0, j0, s0, i1, j1, s1);
    }
    let cut = (i0 + i1) / 2;
    let fr = viterbi_forward_strip_last_row(c, i0, j0, s0, cut, j1);
    let rr = viterbi_reverse_strip_last_row(c, cut, j0, i1, j1, s1);
    let (mut best_j, mut best_s, mut best_score) = (usize::MAX, usize::MAX, NEG_INF);
    for j in j0..=j1 {
        let rj = j - j0;
        for &s in &[M, D] {
            let lf = fr[rj][s - 1];
            let lr = rr[rj][s - 1];
            if lf > NEG_INF && lr > NEG_INF {
                let score = lf + lr;
                if score > best_score { best_score = score; best_j = j; best_s = s; }
            }
        }
    }
    assert!(best_s != usize::MAX, "pair_viterbi_linear_space: no crossing at cut row");
    let mut upper = viterbi_lin_space_rec(c, i0, j0, s0, cut, best_j, best_s, budget);
    let lower = viterbi_lin_space_rec(c, cut, best_j, best_s, i1, j1, s1, budget);
    upper.extend(lower);
    upper
}

/// Linear-space (Hirschberg) Viterbi.  `budget_cells = 0` ⇒ default
/// `max(256, 8·(Ly+1))`; `usize::MAX` ⇒ single base case (dense).
pub fn pair_viterbi_linear_space(x: &[u32], y: &[u32], params: &PairHMMParams, budget_cells: usize) -> ViterbiResult {
    let c = make_lin_ctx(x, y, params);
    let lx = c.lx;
    let ly = c.ly;
    if lx == 0 && ly == 0 {
        return ViterbiResult { log_joint: c.log_chi[S][E], kinds: vec![] };
    }
    let budget = if budget_cells == 0 { 256.max(8 * (ly + 1)) } else { budget_cells };

    let last_row = viterbi_forward_strip_last_row(&c, 0, 0, S, lx, ly);
    let end = last_row[ly];
    let log_joint = mx4(
        end[0] + c.log_chi[M][E],
        end[1] + c.log_chi[I][E],
        end[2] + c.log_chi[D][E],
        NEG_INF,
    );

    let states = viterbi_lin_space_rec(&c, 0, 0, S, lx, ly, E, budget);
    ViterbiResult { log_joint, kinds: states }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fsa::pair_fb::build_pair_hmm_params;

    fn params(tau: Real) -> PairHMMParams {
        let pi = vec![0.27, 0.21, 0.33, 0.19];
        let exch = [[0.0, 1.3, 0.7, 0.9], [1.3, 0.0, 1.1, 0.5], [0.7, 1.1, 0.0, 1.7], [0.9, 0.5, 1.7, 0.0]];
        let mut q = vec![vec![0.0; 4]; 4];
        for a in 0..4 {
            let mut rs = 0.0;
            for b in 0..4 { if a != b { q[a][b] = exch[a][b] * pi[b]; rs += q[a][b]; } }
            q[a][a] = -rs;
        }
        build_pair_hmm_params(0.03, 0.034, 0.55, tau, &q, &pi)
    }

    #[test]
    fn linspace_matches_full() {
        let p = params(0.6);
        let cases: Vec<(Vec<u32>, Vec<u32>)> = vec![
            (vec![0, 1, 2], vec![0, 1, 2]),
            (vec![0, 1, 2, 3], vec![0, 2, 3]),
            (vec![3, 2, 1, 0, 3], vec![3, 2, 0, 3]),
            (vec![], vec![0, 1, 2]),
            (vec![0, 1, 2], vec![]),
        ];
        for (x, y) in &cases {
            let full = pair_viterbi(x, y, &p);
            for budget in [0usize, usize::MAX, 16] {
                let lin = pair_viterbi_linear_space(x, y, &p, budget);
                assert!((full.log_joint - lin.log_joint).abs() < 1e-9, "logJoint x={:?} y={:?}", x, y);
                assert_eq!(full.kinds, lin.kinds, "kinds x={:?} y={:?}", x, y);
            }
        }
    }

    /// **W12: the cells `linspace_matches_full` does NOT reach — degenerate pairs, a MEDIUM random
    /// pair, and a LONG pair deep enough to recurse.**
    ///
    /// ⛔ Hirschberg is a DIVIDE-AND-CONQUER, so its interesting behaviour is in the recursion, and the
    /// existing cases are all ≤5 residues — short enough that the linear-space path may never split at
    /// all. A medium and a long pair are what actually exercise the midpoint search, the row-swap
    /// buffers and the recursive re-entry.
    ///
    /// ⚠ The `budget` sweep is part of the claim: 0 and `usize::MAX` are the two ends of the
    /// memory-budget switch, so a case run at only one of them tests only one implementation.
    ///
    /// ⚠⚠ DECLARED NON-ASSERTION, MEASURED: moving the recursion's CUT POSITION (`(i0+i1)/2` →
    /// `(i0+i1+1)/2`, and even → `i0+1`) leaves every case GREEN, and that is CORRECT rather than a
    /// fixture gap — Hirschberg returns the optimal path for ANY cut, so the split point is a
    /// PERFORMANCE choice and nothing here should pin it. What IS load-bearing is the set of states
    /// the two halves may join at: restricting the crossing search from `{M, D}` to `{M}` fails every
    /// case, because an optimal path can cross the cut row mid-deletion.
    #[test]
    fn linspace_matches_full_on_the_degenerate_medium_and_recursing_cases() {
        let p = params(0.6);

        // (a) DEGENERATE: single residues, repeats, and single-vs-empty in both directions.
        let degenerate: Vec<(Vec<u32>, Vec<u32>)> = vec![
            (vec![0], vec![0]),
            (vec![0, 0, 0], vec![0]),
            (vec![1], vec![2, 3, 1]),
            (vec![2], vec![]),
            (vec![], vec![3]),
            (vec![], vec![]),
        ];
        for (x, y) in &degenerate {
            let full = pair_viterbi(x, y, &p);
            for budget in [0usize, usize::MAX, 16] {
                let lin = pair_viterbi_linear_space(x, y, &p, budget);
                assert!((full.log_joint - lin.log_joint).abs() < 1e-9, "logJoint x={x:?} y={y:?} budget={budget}");
                assert_eq!(full.kinds, lin.kinds, "kinds x={x:?} y={y:?} budget={budget}");
            }
        }

        // (b) MEDIUM (47 × 39) and (c) LONG (240 × 210) pseudo-random pairs — deterministic, no rng
        // dependency. The long one is where the recursion genuinely nests.
        let seq = |n: usize, a: u32, b: u32| -> Vec<u32> {
            (0..n).map(|i| ((i as u32).wrapping_mul(a).wrapping_add(b)) % 4).collect()
        };
        for &(nx, ny) in &[(47usize, 39usize), (240, 210)] {
            let (x, y) = (seq(nx, 7, 1), seq(ny, 11, 3));
            let full = pair_viterbi(&x, &y, &p);
            for budget in [0usize, usize::MAX, 16] {
                let lin = pair_viterbi_linear_space(&x, &y, &p, budget);
                assert!(
                    (full.log_joint - lin.log_joint).abs() < 1e-9,
                    "logJoint {nx}x{ny} budget={budget}: {} vs {}", full.log_joint, lin.log_joint
                );
                assert_eq!(full.kinds, lin.kinds, "kinds {nx}x{ny} budget={budget}");
            }
            // ⛔ NON-VACUITY: the alignment must be NON-TRIVIAL — a path of pure matches (or one that
            //    the two implementations could only agree on because there is nothing to decide) would
            //    make the comparison empty. Require both indels and matches to appear.
            let kinds = &full.kinds;
            let n_match = kinds.iter().filter(|&&k| k == 1).count(); // 1 = M (2 = I, 3 = D)
            assert!(n_match > 0, "{nx}x{ny}: no matches at all");
            assert!(n_match < kinds.len(), "{nx}x{ny}: the path is all matches — no indel decision was made");
        }
    }
}
