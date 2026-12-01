//! Forward-Backward on the TKF92 joint pair HMM.
//!
//! Standard probability convention (M emits π_a · P_ab(τ)), matching the
//! TS reference in `ts/fsa/pair_fb.ts`.  This is NOT the odds-ratio
//! convention used inside `smide::SmideForwardMatrix` — keeping the
//! probabilities un-divided makes the expected match-emission counts W
//! convenient to read off.

use crate::numerics::detm::DetMath;
use crate::numerics::math::{Real, NEG_INF};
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
pub(crate) fn lse_2(a: Real, b: Real) -> Real {
    if a == NEG_INF { return b; }
    if b == NEG_INF { return a; }
    let m = a.max(b);
    m + ((a - m).dexp() + (b - m).dexp()).dln()
}

#[inline]
pub(crate) fn lse_arr(xs: &[Real]) -> Real {
    let mut m = NEG_INF;
    for &x in xs { if x > m { m = x; } }
    if m == NEG_INF { return NEG_INF; }
    let mut s = 0.0;
    for &x in xs { s += (x - m).dexp(); }
    m + s.dln()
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
    top_k: Option<usize>,
) -> PairFBResult {
    let lx = x.len();
    let ly = y.len();
    let a_size = params.pi.len();

    // Pre-compute log-emission tables (1-indexed; entry [i-1] / [j-1]).
    let log_emit_i: Vec<Real> = y.iter().map(|&yj| params.pi[yj as usize].dln()).collect();
    let log_emit_d: Vec<Real> = x.iter().map(|&xi| params.pi[xi as usize].dln()).collect();
    let log_emit_m: Vec<Vec<Real>> = x.iter().map(|&xi| {
        let xi_u = xi as usize;
        y.iter().map(|&yj| {
            let yj_u = yj as usize;
            (params.pi[xi_u] * params.p[(xi_u, yj_u)]).dln()
        }).collect()
    }).collect();
    let mut log_chi = [[NEG_INF; 5]; 5];
    for i in 0..5 {
        for j in 0..5 {
            log_chi[i][j] = if params.chi[i][j] > 0.0 { params.chi[i][j].dln() } else { NEG_INF };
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
                    if c > NEG_INF { n[s][M] += c.dexp(); }
                }
                // s → I (consume Y[j])
                if j + 1 <= ly {
                    let c = fsij + log_chi[s][I] + log_emit_i[j] + b[idx(i, j + 1, I)] - log_z;
                    if c > NEG_INF { n[s][I] += c.dexp(); }
                }
                // s → D (consume X[i])
                if i + 1 <= lx {
                    let c = fsij + log_chi[s][D] + log_emit_d[i] + b[idx(i + 1, j, D)] - log_z;
                    if c > NEG_INF { n[s][D] += c.dexp(); }
                }
                // s → E only at corner
                if i == lx && j == ly {
                    let c = fsij + log_chi[s][E] + b[idx(i, j, E)] - log_z;
                    if c > NEG_INF { n[s][E] += c.dexp(); }
                }
            }
        }
    }

    // -------- Expected match-emission counts + sparse posteriors --------
    let mut w = vec![vec![0.0_f64; a_size]; a_size];
    let mut match_post: FxHashMap<(usize, usize), Real> = FxHashMap::default();
    // When `top_k` is set, keep the K strongest match posteriors instead of every
    // posterior >= threshold.  Adaptive to the pair (divergent pairs still
    // contribute their best K candidates, where a fixed threshold would keep
    // nothing and the annealed MSA collapses to a diagonal) and bounded at K.
    // `w` still accumulates ALL posterior mass.  Mirrors ts/fsa/pair_fb.ts.
    let mut cand: Vec<((usize, usize), Real)> = Vec::new();
    for i in 1..=lx {
        for j in 1..=ly {
            let lp = f[idx(i, j, M)] + b[idx(i, j, M)] - log_z;
            if lp == NEG_INF { continue; }
            let p = lp.dexp();
            if p < 1e-15 { continue; }
            let xi = x[i - 1] as usize;
            let yj = y[j - 1] as usize;
            w[xi][yj] += p;
            if top_k.is_some() {
                cand.push(((i, j), p));
            } else if p >= threshold {
                match_post.insert((i, j), p);
            }
        }
    }
    if let Some(k) = top_k {
        // Descending by posterior; keep the first K.  STABLE sort so ties keep the
        // (i, j) row-major order in which `cand` was built — identical to the TS
        // reference (JS Array.sort is stable), giving bit-identical top-K sets.
        cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for &(key, p) in cand.iter().take(k) {
            match_post.insert(key, p);
        }
    }
    // Silence `lse_2` unused warning while keeping the helper alongside `lse_arr`.
    let _ = lse_2;
    PairFBResult { log_z, n, w, match_post }
}

// ============================================================
// Linear-space Forward-Backward (Meyer & Miklós 2005)
// ============================================================
//
// Port of `ts/fsa/pair_fb.ts: forwardBackwardLinearSpace`.  Same outputs
// as `forward_backward` (log_z, n, w, sparse match_post) at f64 precision,
// but O((ly+1)·5·log lx) peak DP memory instead of O(lx·ly·5) via the
// Hirschberg-style divide-and-conquer described in the TS module banner.
//
// Responsibility split (no double counting):
//   Strip [i0..i1] handles transitions whose TAIL is in rows [i0..i1-1].
//   If i1 == lx it additionally handles transitions with tail in row lx —
//   s→I stays and the s→E at (lx, ly).
//   Strip [i0..i1] handles M-state cells (i, j, M) for i ∈ [i0+1..i1].
//
// Reversible-Q caveat: the optional transpose for Ly > Lx assumes that
// π[a]·P[a][b] is symmetric in (a, b).  True for every standard nucleotide
// / amino-acid rate matrix; if you supply a non-reversible Q, set
// `no_transpose: true`.

type StateRow = [Real; 5];

#[derive(Clone)]
struct FBLinCtx<'a> {
    x: &'a [u32],
    y: &'a [u32],
    lx: usize,
    ly: usize,
    a_size: usize,
    log_chi: [[Real; 5]; 5],
    log_emit_m: Vec<Vec<Real>>, // lx × ly
    log_emit_i: Vec<Real>,      // ly
    log_emit_d: Vec<Real>,      // lx
}

#[inline]
fn empty_row(ly: usize) -> Vec<StateRow> {
    vec![[NEG_INF; 5]; ly + 1]
}

#[inline]
fn reset_row(row: &mut [StateRow]) {
    for cell in row.iter_mut() { *cell = [NEG_INF; 5]; }
}

#[inline]
fn copy_row(src: &[StateRow]) -> Vec<StateRow> {
    src.to_vec()
}

/// Forward I-recurrence within row 0: F[0][0][S] = 0 (seeded by caller),
/// then F[0][j][I] for j ∈ [1..ly].
fn propagate_forward_i(ctx: &FBLinCtx, row: &mut [StateRow]) {
    for j in 1..=ctx.ly {
        let prev = row[j - 1];
        let terms = [
            prev[0] + ctx.log_chi[0][I],
            prev[1] + ctx.log_chi[1][I],
            prev[2] + ctx.log_chi[2][I],
            prev[3] + ctx.log_chi[3][I],
            prev[4] + ctx.log_chi[4][I],
        ];
        row[j][I] = lse_arr(&terms) + ctx.log_emit_i[j - 1];
    }
}

/// Build B at the absorbing row Lx: row[Ly][E] = 0, row[Ly][s≠E] =
/// log_chi[s][E]; then I-stays propagate right-to-left.
fn build_boundary_b_at_last_row(ctx: &FBLinCtx) -> Vec<StateRow> {
    let mut row = empty_row(ctx.ly);
    row[ctx.ly][E] = 0.0;
    for s in 0..5 {
        if s != E { row[ctx.ly][s] = ctx.log_chi[s][E]; }
    }
    for j in (0..ctx.ly).rev() {
        for s in 0..5 {
            // Only s→I is possible from (Lx, j) with j < Ly.
            row[j][s] = ctx.log_chi[s][I] + ctx.log_emit_i[j] + row[j + 1][I];
        }
    }
    row
}

/// Rolling-row Forward strip: F[i0] in → F[i1] out.
fn strip_forward(ctx: &FBLinCtx, i0: usize, i1: usize, f_i0: &[StateRow]) -> Vec<StateRow> {
    if i1 == i0 { return copy_row(f_i0); }
    let mut prev = copy_row(f_i0);
    let mut cur = empty_row(ctx.ly);
    for i in (i0 + 1)..=i1 {
        reset_row(&mut cur);
        let e_d_i = ctx.log_emit_d[i - 1];
        for j in 0..=ctx.ly {
            // M: tail prev[j-1]
            if j >= 1 {
                let p = prev[j - 1];
                let terms = [
                    p[0] + ctx.log_chi[0][M],
                    p[1] + ctx.log_chi[1][M],
                    p[2] + ctx.log_chi[2][M],
                    p[3] + ctx.log_chi[3][M],
                    p[4] + ctx.log_chi[4][M],
                ];
                cur[j][M] = lse_arr(&terms) + ctx.log_emit_m[i - 1][j - 1];
            }
            // D: tail prev[j]
            {
                let p = prev[j];
                let terms = [
                    p[0] + ctx.log_chi[0][D],
                    p[1] + ctx.log_chi[1][D],
                    p[2] + ctx.log_chi[2][D],
                    p[3] + ctx.log_chi[3][D],
                    p[4] + ctx.log_chi[4][D],
                ];
                cur[j][D] = lse_arr(&terms) + e_d_i;
            }
            // I: tail cur[j-1]
            if j >= 1 {
                let p = cur[j - 1];
                let terms = [
                    p[0] + ctx.log_chi[0][I],
                    p[1] + ctx.log_chi[1][I],
                    p[2] + ctx.log_chi[2][I],
                    p[3] + ctx.log_chi[3][I],
                    p[4] + ctx.log_chi[4][I],
                ];
                cur[j][I] = lse_arr(&terms) + ctx.log_emit_i[j - 1];
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev
}

/// Rolling-row Backward strip: B[i1] in → B[i0] out.
fn strip_backward(ctx: &FBLinCtx, i0: usize, i1: usize, b_i1: &[StateRow]) -> Vec<StateRow> {
    if i1 == i0 { return copy_row(b_i1); }
    let mut next = copy_row(b_i1);
    let mut cur = empty_row(ctx.ly);
    for i in (i0..i1).rev() {
        reset_row(&mut cur);
        let e_d_i = ctx.log_emit_d[i];
        for j in (0..=ctx.ly).rev() {
            for s in 0..5 {
                let mut terms: [Real; 3] = [NEG_INF; 3];
                let mut nk = 0usize;
                if j + 1 <= ctx.ly {
                    terms[nk] = ctx.log_chi[s][M] + ctx.log_emit_m[i][j] + next[j + 1][M];
                    nk += 1;
                    terms[nk] = ctx.log_chi[s][I] + ctx.log_emit_i[j] + cur[j + 1][I];
                    nk += 1;
                }
                terms[nk] = ctx.log_chi[s][D] + e_d_i + next[j][D];
                nk += 1;
                // s→E only at (Lx, Ly); never inside a strip with i < i1 ≤ Lx.
                cur[j][s] = lse_arr(&terms[..nk]);
            }
        }
        std::mem::swap(&mut next, &mut cur);
    }
    next
}

#[allow(clippy::too_many_arguments)]
fn fb_base_case(
    ctx: &FBLinCtx,
    i0: usize, i1: usize,
    f_i0: &[StateRow], b_i1: &[StateRow],
    log_z: Real, threshold: Real,
    n: &mut [[Real; 5]; 5],
    w: &mut [Vec<Real>],
    match_post: &mut FxHashMap<(usize, usize), Real>,
) {
    let lx = ctx.lx;
    let ly = ctx.ly;
    let n_rows = i1 - i0 + 1;
    let mut f: Vec<Vec<StateRow>> = (0..n_rows).map(|_| empty_row(ly)).collect();
    let mut b: Vec<Vec<StateRow>> = (0..n_rows).map(|_| empty_row(ly)).collect();
    // Seed boundaries.
    for j in 0..=ly { f[0][j] = f_i0[j]; b[n_rows - 1][j] = b_i1[j]; }
    // Forward fill F[1..n_rows-1].
    for i in (i0 + 1)..=i1 {
        let ri = i - i0;
        let e_d_i = ctx.log_emit_d[i - 1];
        for j in 0..=ly {
            if j >= 1 {
                let p = f[ri - 1][j - 1];
                let terms = [
                    p[0] + ctx.log_chi[0][M],
                    p[1] + ctx.log_chi[1][M],
                    p[2] + ctx.log_chi[2][M],
                    p[3] + ctx.log_chi[3][M],
                    p[4] + ctx.log_chi[4][M],
                ];
                f[ri][j][M] = lse_arr(&terms) + ctx.log_emit_m[i - 1][j - 1];
            }
            {
                let p = f[ri - 1][j];
                let terms = [
                    p[0] + ctx.log_chi[0][D],
                    p[1] + ctx.log_chi[1][D],
                    p[2] + ctx.log_chi[2][D],
                    p[3] + ctx.log_chi[3][D],
                    p[4] + ctx.log_chi[4][D],
                ];
                f[ri][j][D] = lse_arr(&terms) + e_d_i;
            }
            if j >= 1 {
                let p = f[ri][j - 1];
                let terms = [
                    p[0] + ctx.log_chi[0][I],
                    p[1] + ctx.log_chi[1][I],
                    p[2] + ctx.log_chi[2][I],
                    p[3] + ctx.log_chi[3][I],
                    p[4] + ctx.log_chi[4][I],
                ];
                f[ri][j][I] = lse_arr(&terms) + ctx.log_emit_i[j - 1];
            }
        }
    }
    // Backward fill B[0..n_rows-2].
    for i in (i0..i1).rev() {
        let ri = i - i0;
        let e_d_i = ctx.log_emit_d[i];
        for j in (0..=ly).rev() {
            for s in 0..5 {
                let mut terms: [Real; 4] = [NEG_INF; 4];
                let mut nk = 0usize;
                if i + 1 <= lx && j + 1 <= ly {
                    terms[nk] = ctx.log_chi[s][M] + ctx.log_emit_m[i][j] + b[ri + 1][j + 1][M];
                    nk += 1;
                }
                if j + 1 <= ly {
                    terms[nk] = ctx.log_chi[s][I] + ctx.log_emit_i[j] + b[ri][j + 1][I];
                    nk += 1;
                }
                if i + 1 <= lx {
                    terms[nk] = ctx.log_chi[s][D] + e_d_i + b[ri + 1][j][D];
                    nk += 1;
                }
                if i == lx && j == ly {
                    terms[nk] = ctx.log_chi[s][E];
                    nk += 1;
                }
                b[ri][j][s] = lse_arr(&terms[..nk]);
            }
        }
    }
    // Aggregate transitions with tail in rows [i0..i1-1].
    for i in i0..i1 {
        let ri = i - i0;
        for j in 0..=ly {
            for s in 0..5 {
                let fsij = f[ri][j][s];
                if fsij == NEG_INF { continue; }
                if i + 1 <= lx && j + 1 <= ly {
                    let c = fsij + ctx.log_chi[s][M] + ctx.log_emit_m[i][j] + b[ri + 1][j + 1][M] - log_z;
                    if c > NEG_INF { n[s][M] += c.dexp(); }
                }
                if j + 1 <= ly {
                    let c = fsij + ctx.log_chi[s][I] + ctx.log_emit_i[j] + b[ri][j + 1][I] - log_z;
                    if c > NEG_INF { n[s][I] += c.dexp(); }
                }
                if i + 1 <= lx {
                    let c = fsij + ctx.log_chi[s][D] + ctx.log_emit_d[i] + b[ri + 1][j][D] - log_z;
                    if c > NEG_INF { n[s][D] += c.dexp(); }
                }
            }
        }
    }
    // Row-Lx tail (I and E) when this is the rightmost leaf.
    if i1 == lx {
        let ri = lx - i0;
        for j in 0..=ly {
            for s in 0..5 {
                let fsij = f[ri][j][s];
                if fsij == NEG_INF { continue; }
                if j + 1 <= ly {
                    let c = fsij + ctx.log_chi[s][I] + ctx.log_emit_i[j] + b[ri][j + 1][I] - log_z;
                    if c > NEG_INF { n[s][I] += c.dexp(); }
                }
                if j == ly {
                    let c = fsij + ctx.log_chi[s][E] - log_z;
                    if c > NEG_INF { n[s][E] += c.dexp(); }
                }
            }
        }
    }
    // M-state posteriors at rows [i0+1..i1].
    for i in (i0 + 1)..=i1 {
        let ri = i - i0;
        for j in 1..=ly {
            let lp = f[ri][j][M] + b[ri][j][M] - log_z;
            if lp == NEG_INF { continue; }
            let p = lp.dexp();
            if p < 1e-15 { continue; }
            let xi = ctx.x[i - 1] as usize;
            let yj = ctx.y[j - 1] as usize;
            w[xi][yj] += p;
            if p >= threshold { match_post.insert((i, j), p); }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fb_recurse(
    ctx: &FBLinCtx,
    i0: usize, i1: usize,
    f_i0: &[StateRow], b_i1: &[StateRow],
    log_z: Real, threshold: Real, budget_cells: usize,
    n: &mut [[Real; 5]; 5],
    w: &mut [Vec<Real>],
    match_post: &mut FxHashMap<(usize, usize), Real>,
) {
    let n_cells = (i1 - i0 + 1) * (ctx.ly + 1);
    if n_cells <= budget_cells || (i1 - i0) <= 1 {
        fb_base_case(ctx, i0, i1, f_i0, b_i1, log_z, threshold, n, w, match_post);
        return;
    }
    let i_cut = (i0 + i1) / 2;
    let f_at_cut = strip_forward(ctx, i0, i_cut, f_i0);
    let b_at_cut = strip_backward(ctx, i_cut, i1, b_i1);
    fb_recurse(ctx, i0, i_cut, f_i0, &b_at_cut, log_z, threshold, budget_cells, n, w, match_post);
    fb_recurse(ctx, i_cut, i1, &f_at_cut, b_i1, log_z, threshold, budget_cells, n, w, match_post);
}

fn build_boundary_f_at_first_row(ctx: &FBLinCtx) -> Vec<StateRow> {
    let mut row = empty_row(ctx.ly);
    row[0][S] = 0.0;
    propagate_forward_i(ctx, &mut row);
    row
}

/// One rolling-row Forward sweep to obtain log_z prior to the D&C recursion.
fn compute_log_z(ctx: &FBLinCtx, f0: &[StateRow]) -> Real {
    let f_lx = strip_forward(ctx, 0, ctx.lx, f0);
    let terms: [Real; 5] = [
        f_lx[ctx.ly][0] + ctx.log_chi[0][E],
        f_lx[ctx.ly][1] + ctx.log_chi[1][E],
        f_lx[ctx.ly][2] + ctx.log_chi[2][E],
        f_lx[ctx.ly][3] + ctx.log_chi[3][E],
        f_lx[ctx.ly][4] + ctx.log_chi[4][E],
    ];
    lse_arr(&terms)
}

fn transpose_pair_hmm_params(p: &PairHMMParams) -> PairHMMParams {
    let swap = |s: usize| -> usize { if s == I { D } else if s == D { I } else { s } };
    let mut new_chi = [[0.0; 5]; 5];
    for s in 0..5 {
        for t in 0..5 {
            new_chi[swap(s)][swap(t)] = p.chi[s][t];
        }
    }
    // For reversible Q, joint(a, b) = π[a]·P[a][b] is symmetric — P is unchanged.
    PairHMMParams { chi: new_chi, p: p.p.clone(), pi: p.pi.clone() }
}

fn untranspose_fb_result(result: PairFBResult, a_size: usize) -> PairFBResult {
    let swap = |s: usize| -> usize { if s == I { D } else if s == D { I } else { s } };
    let mut n = [[0.0; 5]; 5];
    for s in 0..5 {
        for t in 0..5 {
            n[swap(s)][swap(t)] = result.n[s][t];
        }
    }
    let mut w = vec![vec![0.0_f64; a_size]; a_size];
    for a in 0..a_size {
        for b in 0..a_size {
            w[b][a] = result.w[a][b];
        }
    }
    let mut match_post: FxHashMap<(usize, usize), Real> = FxHashMap::default();
    for (&(i, j), &p) in result.match_post.iter() {
        match_post.insert((j, i), p);
    }
    PairFBResult { log_z: result.log_z, n, w, match_post }
}

/// Tuning knobs for {@link forward_backward_linear_space}.
#[derive(Clone, Copy, Debug, Default)]
pub struct ForwardBackwardLinearSpaceOpts {
    /// Maximum cells (rows × (ly+1)) per base-case strip.  `None` ⇒
    /// `max(256, 8 · (ly + 1))`.  `Some(usize::MAX)` degenerates to a single
    /// base case (equivalent to `forward_backward`).
    pub budget_cells: Option<usize>,
    /// If true, skip the Ly > Lx transposition.  Set when Q is non-reversible.
    pub no_transpose: bool,
}

/// Linear-space Forward-Backward — same outputs as `forward_backward` at
/// f64 precision, but O((ly+1)·5·log lx) peak DP memory.  See the module
/// banner above `FBLinCtx` for the algorithm and responsibility split.
pub fn forward_backward_linear_space(
    x: &[u32],
    y: &[u32],
    params: &PairHMMParams,
    threshold: Real,
    opts: ForwardBackwardLinearSpaceOpts,
) -> PairFBResult {
    if !opts.no_transpose && y.len() > x.len() {
        let params_t = transpose_pair_hmm_params(params);
        let mut inner_opts = opts;
        inner_opts.no_transpose = true;
        let result = forward_backward_linear_space(y, x, &params_t, threshold, inner_opts);
        return untranspose_fb_result(result, params.pi.len());
    }

    let lx = x.len();
    let ly = y.len();
    let a_size = params.pi.len();
    let budget_cells = opts.budget_cells.unwrap_or_else(|| 256.max(8 * (ly + 1)));

    let log_emit_i: Vec<Real> = y.iter().map(|&yj| params.pi[yj as usize].dln()).collect();
    let log_emit_d: Vec<Real> = x.iter().map(|&xi| params.pi[xi as usize].dln()).collect();
    let log_emit_m: Vec<Vec<Real>> = x.iter().map(|&xi| {
        let xi_u = xi as usize;
        y.iter().map(|&yj| {
            let yj_u = yj as usize;
            (params.pi[xi_u] * params.p[(xi_u, yj_u)]).dln()
        }).collect()
    }).collect();
    let mut log_chi = [[NEG_INF; 5]; 5];
    for i in 0..5 {
        for j in 0..5 {
            log_chi[i][j] = if params.chi[i][j] > 0.0 { params.chi[i][j].dln() } else { NEG_INF };
        }
    }

    let ctx = FBLinCtx { x, y, lx, ly, a_size, log_chi, log_emit_m, log_emit_i, log_emit_d };
    let f0 = build_boundary_f_at_first_row(&ctx);
    let bl = build_boundary_b_at_last_row(&ctx);
    let log_z = compute_log_z(&ctx, &f0);

    let mut n = [[0.0; 5]; 5];
    let mut w = vec![vec![0.0_f64; a_size]; a_size];
    let mut match_post: FxHashMap<(usize, usize), Real> = FxHashMap::default();

    fb_recurse(&ctx, 0, lx, &f0, &bl, log_z, threshold, budget_cells, &mut n, &mut w, &mut match_post);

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
        let res = forward_backward(&x, &y, &params, 0.1, None);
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

    fn build_params() -> (PairHMMParams, Vec<u32>, Vec<u32>) {
        // F81-like Q over a 4-letter alphabet.
        let pi = vec![0.27, 0.23, 0.28, 0.22];
        let a = pi.len();
        let mut q_rows = vec![vec![0.0; a]; a];
        let mut total_rate = 0.0;
        for ai in 0..a {
            let mut row_sum = 0.0;
            for bi in 0..a {
                if ai != bi { q_rows[ai][bi] = pi[bi]; row_sum += pi[bi]; }
            }
            q_rows[ai][ai] = -row_sum;
            total_rate += pi[ai] * row_sum;
        }
        if total_rate > 0.0 {
            for ai in 0..a { for bi in 0..a { q_rows[ai][bi] /= total_rate; } }
        }
        let params = build_pair_hmm_params(0.03, 0.032, 0.65, 0.7, &q_rows, &pi);
        let x: Vec<u32> = vec![0, 2, 1, 3, 0, 1, 2, 0, 3, 2, 1, 0, 2];
        let y: Vec<u32> = vec![0, 2, 0, 3, 1, 2, 0, 3, 2, 0, 2];
        (params, x, y)
    }

    fn assert_fb_results_close(a: &PairFBResult, b: &PairFBResult, atol: Real) {
        assert!((a.log_z - b.log_z).abs() < atol, "log_z: {} vs {}", a.log_z, b.log_z);
        for s in 0..5 {
            for t in 0..5 {
                assert!((a.n[s][t] - b.n[s][t]).abs() < atol,
                    "N[{},{}]: {} vs {}", s, t, a.n[s][t], b.n[s][t]);
            }
        }
        assert_eq!(a.w.len(), b.w.len(), "W shape");
        for (ra, rb) in a.w.iter().zip(b.w.iter()) {
            for (va, vb) in ra.iter().zip(rb.iter()) {
                assert!((va - vb).abs() < atol, "W: {} vs {}", va, vb);
            }
        }
        // matchPost should have identical keys when threshold is identical.
        let keys_a: std::collections::BTreeSet<_> = a.match_post.keys().copied().collect();
        let keys_b: std::collections::BTreeSet<_> = b.match_post.keys().copied().collect();
        assert_eq!(keys_a, keys_b, "match_post key sets differ");
        for k in keys_a {
            let va = a.match_post[&k];
            let vb = b.match_post[&k];
            assert!((va - vb).abs() < atol, "match_post[{:?}]: {} vs {}", k, va, vb);
        }
    }

    #[test]
    fn linear_space_matches_dense_small_strip() {
        let (params, x, y) = build_params();
        let dense = forward_backward(&x, &y, &params, 1e-4, None);
        let linsp = forward_backward_linear_space(&x, &y, &params, 1e-4,
            ForwardBackwardLinearSpaceOpts {
                budget_cells: Some(4 * (y.len() + 1)),
                no_transpose: false,
            });
        assert_fb_results_close(&dense, &linsp, 1e-10);
    }

    #[test]
    fn linear_space_matches_dense_when_ly_gt_lx() {
        // Force the Ly > Lx transpose branch.
        let (params, _, _) = build_params();
        let x: Vec<u32> = vec![0, 1, 2, 0, 3, 1, 2, 0];      // shorter
        let y: Vec<u32> = vec![0, 2, 1, 3, 0, 2, 1, 0, 3, 0, 2, 1, 3, 2, 0]; // longer
        let dense = forward_backward(&x, &y, &params, 1e-4, None);
        let linsp = forward_backward_linear_space(&x, &y, &params, 1e-4,
            ForwardBackwardLinearSpaceOpts {
                budget_cells: Some(4 * (x.len() + 1)),
                no_transpose: false,
            });
        assert_fb_results_close(&dense, &linsp, 1e-10);
    }

    #[test]
    fn linear_space_with_infinite_budget_equals_dense() {
        let (params, x, y) = build_params();
        let dense = forward_backward(&x, &y, &params, 1e-2, None);
        let linsp = forward_backward_linear_space(&x, &y, &params, 1e-2,
            ForwardBackwardLinearSpaceOpts {
                budget_cells: Some(usize::MAX),
                no_transpose: true,
            });
        assert_fb_results_close(&dense, &linsp, 1e-12);
    }

    // ========================================================================
    // ★★ W12 port of the blocks `ts/__tests__/fsa-pair-fb.test.ts` has and this module does not.
    //
    // ✔ The four tests above cover the dense/linear-space AGREEMENT. What they do not assert is that
    // either one computes a PROBABILITY: nothing pins `logZ ≤ 0`, nothing pins the expected-count
    // conservation, and nothing pins the posteriors' range. Agreement between two implementations of
    // the same wrong formula is exactly the blindness a differential test cannot see.
    // ========================================================================

    /// **`logZ` is a log-PROBABILITY, and the expected counts conserve what they count.**
    ///
    /// ⛔ `logZ ≤ 0` is the cheapest statement that the Forward is normalised at all — an unnormalised
    /// emission or a double-counted transition shows up here and nowhere in a dense-vs-linear
    /// comparison, because both arms would carry it.
    ///
    /// ★ The transition-count conservation is the stronger half: `Σ_{src,dst} N[src][dst]` is the
    /// expected PATH LENGTH, so it must be at least `max(Lx, Ly) + 1` (every residue needs a step, plus
    /// the terminal) and finite. A count matrix that leaked mass into an unreachable state pair would
    /// still look like a plausible 5×5 table.
    #[test]
    fn the_forward_backward_returns_a_normalised_probability_and_conserving_counts() {
        let (p, x, y) = build_params();

        // ★ THE TIGHT ANCHOR, and the reason the `logZ ≤ 0` bound below is not the whole claim.
        //   For the EMPTY/EMPTY pair the only path is S→E, so `logZ == ln χ[S][E]` EXACTLY.
        //   ⚠ MEASURED: `logZ ≤ 0` alone is weak — adding 0.5 to every returned `logZ` leaves it green,
        //   because a real pair's `logZ` is comfortably negative. This point pin is what makes the
        //   normalisation checkable rather than merely bounded.
        let empty = forward_backward(&[], &[], &p, 1e-6, None);
        let want = p.chi[0][4].ln();
        assert!((empty.log_z - want).abs() < 1e-12, "empty/empty logZ = {} != ln χ[S][E] = {want}", empty.log_z);
        for (xs, ys) in [(x.clone(), y.clone()), (x.clone(), x.clone()), (vec![], y.clone()), (x.clone(), vec![])] {
            let r = forward_backward(&xs, &ys, &p, 1e-6, None);
            assert!(r.log_z.is_finite(), "logZ is not finite for {}x{}", xs.len(), ys.len());
            assert!(r.log_z <= 1e-12, "logZ = {} > 0 for {}x{}", r.log_z, xs.len(), ys.len());

            // Every expected count is non-negative and finite.
            for (si, row) in r.n.iter().enumerate() {
                for (di, &v) in row.iter().enumerate() {
                    assert!(v.is_finite() && v >= -1e-12, "N[{si}][{di}] = {v}");
                }
            }
            let total: Real = r.n.iter().flat_map(|row| row.iter()).sum();
            let floor = xs.len().max(ys.len()) as Real + 1.0;
            assert!(total >= floor - 1e-9, "expected path length {total} < {floor} for {}x{}", xs.len(), ys.len());

            // The match-emission counts are non-negative, and their total cannot exceed the shorter
            // sequence (you cannot match more residues than one side has).
            let wsum: Real = r.w.iter().flat_map(|row| row.iter()).sum();
            assert!(wsum >= -1e-12, "negative emission mass {wsum}");
            assert!(
                wsum <= xs.len().min(ys.len()) as Real + 1e-9,
                "expected matches {wsum} exceed min(Lx,Ly) = {}", xs.len().min(ys.len())
            );

            // Posteriors are probabilities, and each residue's total posterior is at most 1.
            for (&(i, j), &v) in r.match_post.iter() {
                assert!((0.0..=1.0 + 1e-9).contains(&v), "P({i}~{j}) = {v}");
            }
            for i in 1..=xs.len() {
                let row: Real = r.match_post.iter().filter(|(&(a, _), _)| a == i).map(|(_, &v)| v).sum();
                assert!(row <= 1.0 + 1e-9, "row {i} posteriors sum to {row}");
            }
        }
    }

    /// **The `threshold` and `top_k` filters SHRINK the posterior set and change nothing else.**
    ///
    /// ⛔ They are reporting filters, not model parameters: `logZ` and the expected counts are sums over
    /// the FULL lattice and must be bit-identical under any filter. A filter that fed back into the
    /// accumulation would make the sufficient statistics depend on a display setting.
    #[test]
    fn the_posterior_filters_shrink_the_report_without_touching_the_statistics() {
        let (p, x, y) = build_params();
        let all = forward_backward(&x, &y, &p, 0.0, None);
        let thresholded = forward_backward(&x, &y, &p, 0.5, None);
        let topk = forward_backward(&x, &y, &p, 0.0, Some(1));

        for (name, r) in [("threshold", &thresholded), ("top_k", &topk)] {
            assert_eq!(r.log_z.to_bits(), all.log_z.to_bits(), "{name} moved logZ");
            for si in 0..5 {
                for di in 0..5 {
                    assert_eq!(r.n[si][di].to_bits(), all.n[si][di].to_bits(), "{name} moved N[{si}][{di}]");
                }
            }
        }
        // The filtered sets are SUBSETS, and every surviving value is unchanged.
        for (name, r) in [("threshold", &thresholded), ("top_k", &topk)] {
            assert!(r.match_post.len() <= all.match_post.len(), "{name} GREW the posterior set");
            for (k, v) in r.match_post.iter() {
                assert_eq!(all.match_post.get(k).map(|x| x.to_bits()), Some(v.to_bits()), "{name} changed P{k:?}");
            }
        }
        assert!(thresholded.match_post.values().all(|&v| v >= 0.5), "a sub-threshold posterior survived");
        // ⛔ NON-VACUITY: the filters must actually REMOVE something, or this is a test of two
        //    identical calls.
        assert!(thresholded.match_post.len() < all.match_post.len(), "the 0.5 threshold removed nothing");
        assert!(topk.match_post.len() < all.match_post.len(), "top_k = 1 removed nothing");
    }
}
