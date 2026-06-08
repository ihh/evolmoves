//! Forward-Backward on the TKF92 joint pair HMM.
//!
//! Standard probability convention (M emits π_a · P_ab(τ)), matching the
//! TS reference in `ts/fsa/pair_fb.ts`.  This is NOT the odds-ratio
//! convention used inside `smide::SmideForwardMatrix` — keeping the
//! probabilities un-divided makes the expected match-emission counts W
//! convenient to read off.

use crate::math::{Real, NEG_INF};
use crate::fsa::{S, M, I, D, E};
use crate::fsa::derivatives::{chi_and_derivs, expm_q_tau};

use rustc_hash::FxHashMap;
use nalgebra::DMatrix;

/// TKF92 pair-HMM parameter bundle at fixed τ.
#[derive(Clone, Debug)]
pub struct PairHMMParams {
    pub chi: [[Real; 5]; 5],
    pub p: DMatrix<Real>,   // A × A substitution matrix
    pub pi: Vec<Real>,
}

pub fn build_pair_hmm_params(
    lambda: Real, mu: Real, r: Real, tau: Real,
    qsub_rows: &[Vec<Real>], pi: &[Real],
) -> PairHMMParams {
    let cm = chi_and_derivs(lambda, mu, r, tau);
    let p = expm_q_tau(qsub_rows, tau);
    PairHMMParams { chi: cm.chi, p, pi: pi.to_vec() }
}

/// One Forward-Backward pass result.
#[derive(Clone, Debug)]
pub struct PairFBResult {
    pub log_z: Real,
    /// 5×5 expected transition counts.  Stored as a flat array indexed [src][dst].
    pub n: [[Real; 5]; 5],
    /// A×A expected match-emission counts, indexed [ancestor][descendant].
    pub w: Vec<Vec<Real>>,
    /// Sparse residue-alignment posteriors P(X[i] ~ Y[j]) with prob ≥ threshold.
    /// Keys are (i, j) 1-indexed; values are probabilities in [0, 1].
    pub match_post: FxHashMap<(usize, usize), Real>,
}

#[inline]
fn lse_2(a: Real, b: Real) -> Real {
    if a == NEG_INF { return b; }
    if b == NEG_INF { return a; }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

#[inline]
fn lse_arr(xs: &[Real]) -> Real {
    let mut m = NEG_INF;
    for &x in xs { if x > m { m = x; } }
    if m == NEG_INF { return NEG_INF; }
    let mut s = 0.0;
    for &x in xs { s += (x - m).exp(); }
    m + s.ln()
}

/// Forward-Backward on the TKF92 joint pair HMM.
///
/// Sequences are alphabet-indexed (0..A-1).  Returns expected counts and
/// sparse match posteriors above `threshold`.
pub fn forward_backward(
    x: &[u32],
    y: &[u32],
    params: &PairHMMParams,
    threshold: Real,
) -> PairFBResult {
    let lx = x.len();
    let ly = y.len();
    let a_size = params.pi.len();

    // Pre-compute log-emission tables (1-indexed; entry [i-1] / [j-1]).
    let log_emit_i: Vec<Real> = y.iter().map(|&yj| params.pi[yj as usize].ln()).collect();
    let log_emit_d: Vec<Real> = x.iter().map(|&xi| params.pi[xi as usize].ln()).collect();
    let log_emit_m: Vec<Vec<Real>> = x.iter().map(|&xi| {
        let xi_u = xi as usize;
        y.iter().map(|&yj| {
            let yj_u = yj as usize;
            (params.pi[xi_u] * params.p[(xi_u, yj_u)]).ln()
        }).collect()
    }).collect();
    let mut log_chi = [[NEG_INF; 5]; 5];
    for i in 0..5 {
        for j in 0..5 {
            log_chi[i][j] = if params.chi[i][j] > 0.0 { params.chi[i][j].ln() } else { NEG_INF };
        }
    }

    // -------- Forward --------
    // F[i][j][s]; flat-indexed for cache-friendliness.
    let stride_j = 5;
    let stride_i = (ly + 1) * stride_j;
    let mut f = vec![NEG_INF; (lx + 1) * stride_i];
    let idx = |i: usize, j: usize, s: usize| i * stride_i + j * stride_j + s;
    f[idx(0, 0, S)] = 0.0;

    for i in 0..=lx {
        for j in 0..=ly {
            if i == 0 && j == 0 { continue; }
            // M arrives at (i, j) from (i-1, j-1)
            if i >= 1 && j >= 1 {
                let incoming: [Real; 5] = [
                    f[idx(i - 1, j - 1, 0)] + log_chi[0][M],
                    f[idx(i - 1, j - 1, 1)] + log_chi[1][M],
                    f[idx(i - 1, j - 1, 2)] + log_chi[2][M],
                    f[idx(i - 1, j - 1, 3)] + log_chi[3][M],
                    f[idx(i - 1, j - 1, 4)] + log_chi[4][M],
                ];
                f[idx(i, j, M)] = lse_arr(&incoming) + log_emit_m[i - 1][j - 1];
            }
            // I arrives at (i, j) from (i, j-1)
            if j >= 1 {
                let incoming: [Real; 5] = [
                    f[idx(i, j - 1, 0)] + log_chi[0][I],
                    f[idx(i, j - 1, 1)] + log_chi[1][I],
                    f[idx(i, j - 1, 2)] + log_chi[2][I],
                    f[idx(i, j - 1, 3)] + log_chi[3][I],
                    f[idx(i, j - 1, 4)] + log_chi[4][I],
                ];
                f[idx(i, j, I)] = lse_arr(&incoming) + log_emit_i[j - 1];
            }
            // D arrives at (i, j) from (i-1, j)
            if i >= 1 {
                let incoming: [Real; 5] = [
                    f[idx(i - 1, j, 0)] + log_chi[0][D],
                    f[idx(i - 1, j, 1)] + log_chi[1][D],
                    f[idx(i - 1, j, 2)] + log_chi[2][D],
                    f[idx(i - 1, j, 3)] + log_chi[3][D],
                    f[idx(i - 1, j, 4)] + log_chi[4][D],
                ];
                f[idx(i, j, D)] = lse_arr(&incoming) + log_emit_d[i - 1];
            }
        }
    }
    // E only at the corner
    let e_incoming: [Real; 5] = [
        f[idx(lx, ly, 0)] + log_chi[0][E],
        f[idx(lx, ly, 1)] + log_chi[1][E],
        f[idx(lx, ly, 2)] + log_chi[2][E],
        f[idx(lx, ly, 3)] + log_chi[3][E],
        f[idx(lx, ly, 4)] + log_chi[4][E],
    ];
    f[idx(lx, ly, E)] = lse_arr(&e_incoming);
    let log_z = f[idx(lx, ly, E)];

    // -------- Backward --------
    let mut b = vec![NEG_INF; (lx + 1) * stride_i];
    b[idx(lx, ly, E)] = 0.0;
    for s in 0..5 {
        if s == E { continue; }
        b[idx(lx, ly, s)] = log_chi[s][E];
    }
    for i in (0..=lx).rev() {
        for j in (0..=ly).rev() {
            if i == lx && j == ly { continue; }
            for s in 0..5 {
                let mut contribs: [Real; 4] = [NEG_INF; 4];
                let mut nk = 0usize;
                if i + 1 <= lx && j + 1 <= ly {
                    contribs[nk] = log_chi[s][M] + log_emit_m[i][j] + b[idx(i + 1, j + 1, M)];
                    nk += 1;
                }
                if j + 1 <= ly {
                    contribs[nk] = log_chi[s][I] + log_emit_i[j] + b[idx(i, j + 1, I)];
                    nk += 1;
                }
                if i + 1 <= lx {
                    contribs[nk] = log_chi[s][D] + log_emit_d[i] + b[idx(i + 1, j, D)];
                    nk += 1;
                }
                if i == lx && j == ly {
                    contribs[nk] = log_chi[s][E] + b[idx(i, j, E)];
                    nk += 1;
                }
                b[idx(i, j, s)] = lse_arr(&contribs[..nk]);
            }
        }
    }

    // -------- Expected transition counts --------
    let mut n = [[0.0; 5]; 5];
    for i in 0..=lx {
        for j in 0..=ly {
            for s in 0..5 {
                let fsij = f[idx(i, j, s)];
                if fsij == NEG_INF { continue; }
                // s → M (consume X[i], Y[j])
                if i + 1 <= lx && j + 1 <= ly {
                    let c = fsij + log_chi[s][M] + log_emit_m[i][j] + b[idx(i + 1, j + 1, M)] - log_z;
                    if c > NEG_INF { n[s][M] += c.exp(); }
                }
                // s → I (consume Y[j])
                if j + 1 <= ly {
                    let c = fsij + log_chi[s][I] + log_emit_i[j] + b[idx(i, j + 1, I)] - log_z;
                    if c > NEG_INF { n[s][I] += c.exp(); }
                }
                // s → D (consume X[i])
                if i + 1 <= lx {
                    let c = fsij + log_chi[s][D] + log_emit_d[i] + b[idx(i + 1, j, D)] - log_z;
                    if c > NEG_INF { n[s][D] += c.exp(); }
                }
                // s → E only at corner
                if i == lx && j == ly {
                    let c = fsij + log_chi[s][E] + b[idx(i, j, E)] - log_z;
                    if c > NEG_INF { n[s][E] += c.exp(); }
                }
            }
        }
    }

    // -------- Expected match-emission counts + sparse posteriors --------
    let mut w = vec![vec![0.0_f64; a_size]; a_size];
    let mut match_post: FxHashMap<(usize, usize), Real> = FxHashMap::default();
    for i in 1..=lx {
        for j in 1..=ly {
            let lp = f[idx(i, j, M)] + b[idx(i, j, M)] - log_z;
            if lp == NEG_INF { continue; }
            let p = lp.exp();
            if p < 1e-15 { continue; }
            let xi = x[i - 1] as usize;
            let yj = y[j - 1] as usize;
            w[xi][yj] += p;
            if p >= threshold {
                match_post.insert((i, j), p);
            }
        }
    }
    // Silence `lse_2` unused warning while keeping the helper alongside `lse_arr`.
    let _ = lse_2;
    PairFBResult { log_z, n, w, match_post }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Identical sequences over a binary alphabet should have a match posterior
    /// concentrated near the diagonal and an expected match-count sum ≤ length.
    #[test]
    fn identical_seqs_match_diagonal() {
        let lambda = 0.03;
        let mu = 0.032;
        let r = 0.65;
        let tau = 0.5;
        let q_rows = vec![vec![-1.0, 1.0], vec![1.0, -1.0]];
        let pi = vec![0.5, 0.5];
        let params = build_pair_hmm_params(lambda, mu, r, tau, &q_rows, &pi);
        let x = vec![0u32, 1, 0, 1, 1];
        let y = x.clone();
        let res = forward_backward(&x, &y, &params, 0.1);
        // diagonal posteriors should be present in the sparse map
        let mut diag_count = 0;
        for i in 1..=x.len() {
            if let Some(&p) = res.match_post.get(&(i, i)) {
                if p > 0.5 { diag_count += 1; }
            }
        }
        assert!(diag_count > 0, "expected diagonal matches");
        // logZ should be finite
        assert!(res.log_z.is_finite());
        // ΣW = ΣN[:][M] (both are total expected matches)
        let total_w: Real = res.w.iter().flat_map(|r| r.iter()).sum();
        let total_n_m: Real = (0..5).map(|s| res.n[s][M]).sum();
        assert!((total_w - total_n_m).abs() < 1e-9, "W vs N consistency: {} vs {}", total_w, total_n_m);
    }
}
