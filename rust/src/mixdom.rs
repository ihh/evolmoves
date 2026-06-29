//! MixDom generalised Phylo-HMM O(L^2) partition Forward DP (`\secref{mixdom}`).
//!
//! Pure-DP f64 port of `ts/substmodels/mixdom.ts:mixdomForwardDP` (#239): the block-likelihood
//! sweep `G[k][l][d]` (last-touched-carry TKF + fragment Markov chain) and the inter-block Forward
//! `F(l,d) = κ ν_d Σ_{k<l} Fbar(k) G(k+1,l,d)`, returning `(1-κ) Σ_d F(L,d)` in log space.
//!
//! The per-domain substitution emission `U(l,d)` (Felsenstein column log-prob) and the TKF91
//! conditional matrices are precomputed host-side (TS, reusing the already-ported primitives) and
//! passed in flat; this kernel is pure arithmetic on those tables.  Flat layouts (all row-major):
//!   - `log_u`      : `L·ndom`           index `l*ndom + d`
//!   - `log_breal`  : `nb·ndom·25`       index `((r*ndom + d)*5 + from)*5 + to`  (states [S,M,I,D,E])
//!   - `log_broot`  : `ndom·25`          index `(d*5 + from)*5 + to`
//!   - `log_ext`    : `ndom·F·F`         index `(d*F + f)*F + g`
//!   - `log_notext` : `ndom·F`           index `d*F + f`
//!   - `log_frag`   : `ndom·F`           index `d*F + g`
//!   - `type_real`  : `nb·L` (i32)       index `r*L + l`   (`ST_M`/`ST_I`/`ST_D` or `UNTOUCHED`)
//!   - `type_root`  : `L`   (i32)
//!   - `profile_id` : `L`   (i32)        (same presence profile iff equal — the fragment test)
//!   - `log_v`      : `ndom`
//!
//! UNIFORM fragtype count `F` across domains (the d3f1 / v1 case).  The TS reference handles
//! per-domain `F`; the WASM wrapper asserts uniformity before calling here.  Matches the TS
//! arithmetic op-for-op (same accumulation order, same `log_sum_exp` over the same element order) so
//! the parity test holds to f64 round-off.

use crate::math::{log_sum_exp, NEG_INF};

const ST_S: usize = 0;
const ST_E: usize = 4;
const UNTOUCHED: i32 = -1;

/// Compute `log P(MSA | tree, params)` for the MixDom partition model over the precomputed tables.
/// See the module docs for the flat input layouts.  = inter-block Forward over the block-DP `G`.
#[allow(clippy::too_many_arguments)]
pub fn mixdom_forward_log_z(
    l_cols: usize,
    ndom: usize,
    nb: usize,
    f_frag: usize,
    log_u: &[f64],
    log_breal: &[f64],
    log_broot: &[f64],
    log_ext: &[f64],
    log_notext: &[f64],
    log_frag: &[f64],
    type_real: &[i32],
    type_root: &[i32],
    profile_id: &[i32],
    log_v: &[f64],
    log_kappa: f64,
    log_1m_kappa: f64,
) -> f64 {
    if l_cols == 0 {
        return log_1m_kappa; // empty alignment: zero domains
    }
    let g = mixdom_block_dp(
        l_cols, ndom, nb, f_frag, log_u, log_breal, log_broot, log_ext, log_notext, log_frag,
        type_real, type_root, profile_id,
    );
    mixdom_inter_block_log_z(&g, l_cols, ndom, log_v, log_kappa, log_1m_kappa)
}

/// The block-likelihood sweep `G[k][l][d]` (flat `(k*L+l)*ndom+d`; `NEG_INF` for `l<k`): the heavy
/// O(L^2) part of the MixDom Forward (last-touched-carry TKF + fragment Markov chain per block).
/// This is the unit the GPU (`crate::wgpu::mixdom`) computes; the cheap inter-block tail
/// ({@link mixdom_inter_block_log_z}) runs on the host afterwards, mirroring the SMIDE GPU split.
#[allow(clippy::too_many_arguments)]
pub fn mixdom_block_dp(
    l_cols: usize,
    ndom: usize,
    nb: usize,
    f_frag: usize,
    log_u: &[f64],
    log_breal: &[f64],
    log_broot: &[f64],
    log_ext: &[f64],
    log_notext: &[f64],
    log_frag: &[f64],
    type_real: &[i32],
    type_root: &[i32],
    profile_id: &[i32],
) -> Vec<f64> {
    let l = l_cols;
    let breal = |r: usize, d: usize, from: usize, to: usize| -> f64 {
        log_breal[((r * ndom + d) * 5 + from) * 5 + to]
    };
    let broot = |d: usize, from: usize, to: usize| -> f64 { log_broot[(d * 5 + from) * 5 + to] };

    // Block likelihoods G[k][l][d] (0-indexed columns; block = columns k..=ll inclusive).
    let gidx = |k: usize, ll: usize, d: usize| -> usize { (k * l + ll) * ndom + d };
    let mut g = vec![NEG_INF; l * l * ndom];

    let mut terms: Vec<f64> = Vec::with_capacity(f_frag.max(1));
    let mut close_terms: Vec<f64> = Vec::with_capacity(f_frag.max(1));
    for d in 0..ndom {
        for k in 0..l {
            let mut last_real = vec![ST_S; nb];
            let mut last_root = ST_S;
            let mut fintra = vec![NEG_INF; f_frag];
            let mut prev_profile: i32 = -1;
            for ll in k..l {
                // Per-column TKF increment over TOUCHED branches (carry last state across untouched).
                let mut log_branch_inc = 0.0_f64;
                for r in 0..nb {
                    let t = type_real[r * l + ll];
                    if t != UNTOUCHED {
                        log_branch_inc += breal(r, d, last_real[r], t as usize);
                        last_real[r] = t as usize;
                    }
                }
                let tr = type_root[ll];
                if tr != UNTOUCHED {
                    log_branch_inc += broot(d, last_root, tr as usize);
                    last_root = tr as usize;
                }

                let log_e = log_u[ll * ndom + d]; // single-class emission: E(d,l,f)=U(l,d) ∀f
                if ll == k {
                    for g_ in 0..f_frag {
                        fintra[g_] = log_branch_inc + log_frag[d * f_frag + g_] + log_e;
                    }
                } else {
                    let same = profile_id[ll] == prev_profile;
                    let mut nf = vec![NEG_INF; f_frag];
                    for g_ in 0..f_frag {
                        terms.clear();
                        for f_ in 0..f_frag {
                            let t_not =
                                log_notext[d * f_frag + f_] + log_branch_inc + log_frag[d * f_frag + g_];
                            let tcol = if same {
                                log_sum_exp(&[log_ext[(d * f_frag + f_) * f_frag + g_], t_not])
                            } else {
                                t_not
                            };
                            terms.push(fintra[f_] + tcol);
                        }
                        nf[g_] = log_sum_exp(&terms) + log_e;
                    }
                    fintra = nf;
                }
                prev_profile = profile_id[ll];

                // Block close: every branch (incl root edge) closes from its last-touched state to End.
                let mut log_tend = 0.0_f64;
                for r in 0..nb {
                    log_tend += breal(r, d, last_real[r], ST_E);
                }
                log_tend += broot(d, last_root, ST_E);
                close_terms.clear();
                for f_ in 0..f_frag {
                    close_terms.push(fintra[f_] + log_notext[d * f_frag + f_]);
                }
                g[gidx(k, ll, d)] = log_sum_exp(&close_terms) + log_tend;
            }
        }
    }
    g
}

/// Inter-block Forward over a precomputed block-DP `g` ((k*L+l)*ndom+d):
/// `F(l,d) = κ ν_d Σ_{k<l} Fbar(k) G(k+1,l,d)`, returning `(1-κ) Σ_d F(L,d)`.  The cheap
/// O(L^2·ndom) tail of the MixDom Forward (the host runs it after the GPU block-DP).
pub fn mixdom_inter_block_log_z(
    g: &[f64],
    l_cols: usize,
    ndom: usize,
    log_v: &[f64],
    log_kappa: f64,
    log_1m_kappa: f64,
) -> f64 {
    if l_cols == 0 {
        return log_1m_kappa;
    }
    let l = l_cols;
    let gidx = |k: usize, ll: usize, d: usize| -> usize { (k * l + ll) * ndom + d };
    let mut bar_f = vec![NEG_INF; l + 1];
    bar_f[0] = 0.0; // Fbar(0) = 1
    let mut farr = vec![NEG_INF; (l + 1) * ndom];
    let mut inter: Vec<f64> = Vec::with_capacity(l);
    for ll in 1..=l {
        for d in 0..ndom {
            inter.clear();
            for k in 0..ll {
                inter.push(bar_f[k] + g[gidx(k, ll - 1, d)]); // block columns k..=ll-1
            }
            farr[ll * ndom + d] = log_kappa + log_v[d] + log_sum_exp(&inter);
        }
        let row: Vec<f64> = (0..ndom).map(|d| farr[ll * ndom + d]).collect();
        bar_f[ll] = log_sum_exp(&row);
    }
    let last_row: Vec<f64> = (0..ndom).map(|d| farr[l * ndom + d]).collect();
    log_1m_kappa + log_sum_exp(&last_row)
}
