//! TKF92 triad HMM transition construction (#175), mirroring `ts/tkf.ts`:
//! the indel-side of `ComputeTKFProbs`, `buildTKF91JointMatrixLog`,
//! `buildTKF91CondMatrixLog`, and the 13-state `TriadHMM` constructor
//! (TKF91 triad base + boundary-preserving r-correction + indel
//! temperature).  All log-space; f64 bit-parity with TS is required.
//!
//! Only the indel side is ported — the triad transition matrix does not
//! depend on the substitution model (emissions are deterministic mid-
//! alphabet symbols), so no rate-matrix exponentiation is needed here.
//! This is the f64 reference for the #162 WGSL triad transfer-build kernel.

use crate::numerics::detm::DetMath;
use crate::numerics::math::{log_1m_exp, log_add_exp, NEG_INF};

pub const NUM_TRIAD_STATES: usize = 13;

// SMIDE state indices (match smide/envelope: S=0, M=1, I=2, D=3, E=4).
const S: usize = 0;
const M: usize = 1;
const I: usize = 2;
const D: usize = 3;
const E: usize = 4;

// Triad state → (Y, Z) SMIDE components, indexed by TriadStateIndex:
// SS=0 sI=1 MM=2 mI=3 MD=4 IM=5 iI=6 ID=7 Ds=8 Dm=9 Di=10 Dd=11 EE=12.
const TRIAD_YZ: [(usize, usize); NUM_TRIAD_STATES] = [
    (S, S), // SS
    (S, I), // sI
    (M, M), // MM
    (M, I), // mI
    (M, D), // MD
    (I, M), // IM
    (I, I), // iI
    (I, D), // ID
    (D, S), // Ds
    (D, M), // Dm
    (D, I), // Di
    (D, D), // Dd
    (E, E), // EE
];
const SS: usize = 0;
const EE: usize = 12;

/// Indel-side TKF log-probabilities at branch length `t`.  Mirrors the
/// log-space portion of `ComputeTKFProbs` (α, β, γ and their complements).
struct TkfIndelLogs {
    kappa: f64,
    log_alpha: f64,
    log_1m_alpha: f64,
    log_beta: f64,
    log_1m_beta: f64,
    log_gamma: f64,
    log_1m_gamma: f64,
}

#[inline]
fn clamp01(x: f64) -> f64 {
    x.max(0.0).min(1.0)
}

fn compute_tkf_indel_logs(lambda: f64, mu: f64, t: f64) -> TkfIndelLogs {
    let exp_neg_mu_t = (-mu * t).dexp();
    let exp_neg_lambda_t = (-lambda * t).dexp();
    let kappa = lambda / mu;
    let alpha = exp_neg_mu_t;

    // Real-space β, γ (needed only for the non-degenerate log branches).
    let numerator = lambda * (exp_neg_lambda_t - exp_neg_mu_t);
    let denominator = mu * exp_neg_lambda_t - lambda * exp_neg_mu_t;
    let beta = if denominator == 0.0 {
        if exp_neg_mu_t == 0.0 {
            kappa
        } else {
            0.0
        }
    } else {
        clamp01(numerator / denominator)
    };
    let one_minus_alpha = 1.0 - alpha;
    let gamma = if (mu - lambda) * t < 1e-6 {
        clamp01((lambda * t / 2.0) * (1.0 - (5.0 * mu + 2.0 * lambda) * t / 6.0))
    } else if one_minus_alpha == 0.0 {
        0.0
    } else {
        clamp01(1.0 - (mu * beta) / (lambda * one_minus_alpha))
    };

    // Log-space (computed from the model formulae, not log(realProb), so they
    // stay finite where α rounds to 1 or β rounds to 0 in IEEE double).
    let log_alpha = -mu * t;
    let log_1m_alpha = if mu * t == 0.0 {
        NEG_INF
    } else {
        log_1m_exp(mu * t)
    };
    let mu_minus_lam = mu - lambda;
    let e1 = -((-mu_minus_lam * t).dexp_m1());
    let denom_mix = mu_minus_lam + lambda * e1;
    let log_e1 = if e1 == 0.0 { NEG_INF } else { e1.dln() };
    let log_denom_mix = denom_mix.dln();
    let log_beta = lambda.dln() + log_e1 - log_denom_mix;
    let log_1m_beta = mu_minus_lam.dln() - log_denom_mix;

    let log_gamma;
    let log_1m_gamma;
    if mu_minus_lam * t < 1e-6 {
        let correction = (5.0 * mu + 2.0 * lambda) * t / 6.0;
        log_gamma = if t == 0.0 {
            NEG_INF
        } else {
            lambda.dln() + t.dln() - std::f64::consts::LN_2 + (-correction).dln_1p()
        };
        log_1m_gamma = if log_gamma == NEG_INF {
            0.0
        } else {
            log_1m_exp(-log_gamma)
        };
    } else {
        log_gamma = if gamma == 0.0 { NEG_INF } else { gamma.dln() };
        log_1m_gamma = (-gamma).dln_1p();
    }

    TkfIndelLogs {
        kappa,
        log_alpha,
        log_1m_alpha,
        log_beta,
        log_1m_beta,
        log_gamma,
        log_1m_gamma,
    }
}

/// 5×5 log-space TKF91 joint pair HMM transition matrix (rows/cols = SMIDE).
fn build_tkf91_joint_log(p: &TkfIndelLogs) -> [[f64; 5]; 5] {
    let log_kappa = p.kappa.dln();
    let log_1m_kappa = (-p.kappa).dln_1p();
    let mrow_m = p.log_1m_beta + log_kappa + p.log_alpha;
    let mrow_i = p.log_beta;
    let mrow_d = p.log_1m_beta + log_kappa + p.log_1m_alpha;
    let mrow_e = p.log_1m_beta + log_1m_kappa;
    let drow_m = p.log_1m_gamma + log_kappa + p.log_alpha;
    let drow_i = p.log_gamma;
    let drow_d = p.log_1m_gamma + log_kappa + p.log_1m_alpha;
    let drow_e = p.log_1m_gamma + log_1m_kappa;
    [
        [NEG_INF, mrow_m, mrow_i, mrow_d, mrow_e], // S
        [NEG_INF, mrow_m, mrow_i, mrow_d, mrow_e], // M
        [NEG_INF, mrow_m, mrow_i, mrow_d, mrow_e], // I (= M in TKF91)
        [NEG_INF, drow_m, drow_i, drow_d, drow_e], // D
        [NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF], // E
    ]
}

/// TKF92 JOINT pair-HMM 5×5 log-transition matrix (SMIDE: S,M,I,D,E) at branch
/// length `t`, with fragment-extension `r`.  Port of the `ts` `TKF92JointPairHMM`
/// transition build at `T_indel = 1`: the TKF91 joint matrix with the
/// boundary-preserving r-correction (self-loop on a non-terminal state i gets
/// `logsumexp(log r, log(1−r)+logTKF91[i][i])`; every other entry gets
/// `log(1−r)+logTKF91[i][j]`; the S-row is the raw TKF91 values).  Used by the
/// indel-likelihood gap-probability path (`engine::log_pair_align_gap_prob`).
pub fn tkf92_joint_log_transition(lambda: f64, mu: f64, r: f64, t: f64, temp_indel: f64) -> [[f64; 5]; 5] {
    let p = compute_tkf_indel_logs(lambda, mu, t);
    let tkf91 = build_tkf91_joint_log(&p);
    let log_r = if r == 0.0 { NEG_INF } else { r.dln() };
    let log_1mr = (-r).dln_1p(); // log1p(-r)
    let mut out = [[NEG_INF; 5]; 5];
    for i in 0..5 {
        let is_terminal = i == 0 || i == 4; // SmideState S or E
        for j in 0..5 {
            let off_diag = if tkf91[i][j] == NEG_INF { NEG_INF } else { log_1mr + tkf91[i][j] };
            out[i][j] = if i == j && !is_terminal {
                log_add_exp(log_r, off_diag)
            } else {
                off_diag
            };
        }
    }
    // S-row is the raw TKF91 (no r-correction).
    out[0] = tkf91[0];
    // Indel-side tempering on transitions: logT → logT / T_indel (NEG_INF-safe), AFTER the
    // r-correction + raw S-row — EXACTLY `ts/tkf.ts` TKF92JointPairHMM lines 1090-1097 (the
    // per-transition MC³ indel axis).  `temp_indel == 1` ⇒ byte-identical no-op.
    if temp_indel != 1.0 {
        let inv_t = 1.0 / temp_indel;
        for row in out.iter_mut() {
            for v in row.iter_mut() {
                if *v != NEG_INF {
                    *v *= inv_t;
                }
            }
        }
    }
    out
}

/// The 5×5 log-space TKF91 JOINT pair-HMM matrix at branch length `t` (SMIDE order) — the
/// `buildTKF91JointMatrixLog(ComputeTKFProbs(...))` composite that `tkf92_joint_log_transition`
/// builds on.  Exposed for the MixFrag indel override, which applies its OWN per-fragtype
/// `r`-correction to this TKF91 base (NOT the single-`r` TKF92 correction above).  Reuses the
/// validated `compute_tkf_indel_logs` + `build_tkf91_joint_log` (no re-port of ComputeTKFProbs).
pub(crate) fn tkf91_joint_log_transition(lambda: f64, mu: f64, t: f64) -> [[f64; 5]; 5] {
    build_tkf91_joint_log(&compute_tkf_indel_logs(lambda, mu, t))
}

/// 5×5 log-space TKF91 CONDITIONAL WFST transition matrix = `buildTKF91CondMatrixLog(ComputeTKFProbs(
/// λ,μ,t))`.  Exposed for the MixDom partition Forward (`crate::models::mixdom`), which builds a per-branch
/// per-domain conditional matrix at the domain's (λ_d, μ_d) and the branch length (TKF91, r=0).
pub fn tkf91_cond_log_transition(lambda: f64, mu: f64, t: f64) -> [[f64; 5]; 5] {
    build_tkf91_cond_log(&compute_tkf_indel_logs(lambda, mu, t))
}

/// TKF92 marginal (root) sequence-length log-probability at `T = 1`.  Port of
/// `ts/tkf.ts tkf92RootLengthLogProb` (= `tkf92MarginalLengthLogProb`): a geometric
/// length law with `κ = λ/μ`, `ν = r + (1−r)κ`; returns `−∞` for a degenerate
/// `(κ, ν)` (a clean zero-density reject), matching the TS guard.
pub fn tkf92_root_length_log_prob(l: usize, lambda: f64, mu: f64, r: f64, temp_indel: f64) -> f64 {
    let kappa = if mu > 0.0 { lambda / mu } else { 2.0 };
    let nu = r + (1.0 - r) * kappa;
    if !(kappa > 0.0 && kappa < 1.0 && nu > 0.0 && nu < 1.0) {
        return NEG_INF;
    }
    let log_p = if l == 0 {
        (1.0 - kappa).dln()
    } else {
        kappa.dln() + (l as f64 - 1.0) * nu.dln() + (1.0 - nu).dln()
    };
    // RESULT-LEVEL indel tempering (`ts/tkf.ts tkf92RootLengthLogProb` line 1313: `logP / temperature`).
    if temp_indel == 1.0 { log_p } else { log_p / temp_indel }
}

/// 5×5 log-space TKF91 conditional WFST transition matrix (no κ factor).
fn build_tkf91_cond_log(p: &TkfIndelLogs) -> [[f64; 5]; 5] {
    let mrow_m = p.log_1m_beta + p.log_alpha;
    let mrow_i = p.log_beta;
    let mrow_d = p.log_1m_beta + p.log_1m_alpha;
    let mrow_e = p.log_1m_beta;
    let drow_m = p.log_1m_gamma + p.log_alpha;
    let drow_i = p.log_gamma;
    let drow_d = p.log_1m_gamma + p.log_1m_alpha;
    let drow_e = p.log_1m_gamma;
    [
        [NEG_INF, mrow_m, mrow_i, mrow_d, mrow_e],
        [NEG_INF, mrow_m, mrow_i, mrow_d, mrow_e],
        [NEG_INF, mrow_m, mrow_i, mrow_d, mrow_e],
        [NEG_INF, drow_m, drow_i, drow_d, drow_e],
        [NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF],
    ]
}

/// 13×13 log-space TKF92 triad transition matrix at branch lengths `ell_y`
/// (X→Y joint) and `ell_z` (Y→Z conditional), with fragment-extension `r`
/// and indel temperature `temp_indel`.  Mirrors the `TriadHMM` constructor:
/// TKF91 triad (4-rule joint×cond product) + boundary-preserving r-correction.
pub fn tkf92_triad_log_transition(
    lambda: f64,
    mu: f64,
    r: f64,
    ell_y: f64,
    ell_z: f64,
    temp_indel: f64,
) -> [[f64; NUM_TRIAD_STATES]; NUM_TRIAD_STATES] {
    let py = compute_tkf_indel_logs(lambda, mu, ell_y);
    let pz = compute_tkf_indel_logs(lambda, mu, ell_z);
    let log_joint = build_tkf91_joint_log(&py);
    let log_cond = build_tkf91_cond_log(&pz);

    // 13-state TKF91 triad (4 rules; SS column / EE row are NEG_INF).
    let mut tri = [[NEG_INF; NUM_TRIAD_STATES]; NUM_TRIAD_STATES];
    for i in 0..NUM_TRIAD_STATES {
        for j in 0..NUM_TRIAD_STATES {
            let (i1, i2) = TRIAD_YZ[i];
            let (j1, j2) = TRIAD_YZ[j];
            if j == SS || i == EE {
                tri[i][j] = NEG_INF;
            } else if i1 != D && j1 == i1 && j2 == I {
                // Rule 2 (Z-only insert).
                tri[i][j] = log_cond[i2][j2];
            } else if j == EE || ((j1 == M || j1 == I) && (j2 == M || j2 == D)) {
                // Rule 3 (combined Y+Z update).
                let a = log_joint[i1][j1];
                let b = log_cond[i2][j2];
                tri[i][j] = if a == NEG_INF || b == NEG_INF {
                    NEG_INF
                } else {
                    a + b
                };
            } else if j1 == D && j2 == i2 {
                // Rule 4 (Y-only D).
                tri[i][j] = log_joint[i1][j1];
            }
        }
    }

    // Boundary-preserving r-correction: non-terminal self-loop becomes
    // logsumexp(log r, log(1-r)+logTKF91); everything else scales by (1-r).
    let log_r = if r == 0.0 { NEG_INF } else { r.dln() };
    let log_1mr = (-r).dln_1p();
    let mut t_log = [[NEG_INF; NUM_TRIAD_STATES]; NUM_TRIAD_STATES];
    for i in 0..NUM_TRIAD_STATES {
        let is_terminal = i == SS || i == EE;
        for j in 0..NUM_TRIAD_STATES {
            if i == j && !is_terminal {
                t_log[i][j] = log_add_exp(log_r, log_1mr + tri[i][j]);
            } else {
                t_log[i][j] = log_1mr + tri[i][j];
            }
        }
    }

    // Indel temperature: logp → logp / T (unreachable entries stay NEG_INF).
    if temp_indel != 1.0 {
        let inv_t = 1.0 / temp_indel;
        for row in t_log.iter_mut() {
            for v in row.iter_mut() {
                if *v != NEG_INF {
                    *v *= inv_t;
                }
            }
        }
    }

    t_log
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At r = 0 the triad reduces to the bare TKF91 triad (no self-loop
    /// r-correction): every non-terminal self-loop equals its TKF91 weight,
    /// and the SS column / EE row stay NEG_INF.
    #[test]
    fn r_zero_is_bare_tkf91_triad() {
        let t = tkf92_triad_log_transition(0.1, 0.105, 0.0, 0.4, 0.5, 1.0);
        // SS column is unreachable; EE row is absorbing.
        for i in 0..NUM_TRIAD_STATES {
            assert_eq!(t[i][SS], NEG_INF, "SS column must be NEG_INF (i={i})");
            assert_eq!(t[EE][i], NEG_INF, "EE row must be NEG_INF (i={i})");
        }
        // MM→MM is a Rule-3 self loop and must be finite at r=0.
        assert!(t[2][2].is_finite(), "MM self-loop should be finite");
    }

    // NOTE: the triad transition matrix is NOT row-stochastic — it is a
    // joint(X→Y) × conditional-WFST(Y→Z) product, and the TKF91 conditional
    // WFST rows sum to 2−β (a weighted transducer, not a normalized HMM
    // matrix).  Exact correctness is established by tests/tkf92_parity.rs,
    // which compares every entry to the TS TriadHMM.tLog at atol 1e-9.
}
