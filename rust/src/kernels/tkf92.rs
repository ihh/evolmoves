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
use crate::numerics::math::{exp_m1_minus_x, log_1m_exp, log_add_exp, NEG_INF};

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

/// `S = d·φ(λt) + λ·φ(−dt)` — the TKF91 γ numerator's cancellation-free kernel
/// (`d = μ−λ`, `φ(x) = eˣ−1−x`; derivation at the γ site below).  A sum of two
/// NON-NEGATIVE terms, so it never cancels — but it contains `e^{λt}`, so it
/// OVERFLOWS to `+inf` once `λt > ~709.78`.  Pair it with [`tkf_gamma_alpha_s`],
/// which is exact across that boundary.
///
/// Mirrors `ts/tkf.ts tkfGammaS` operation-for-operation.
#[inline]
fn tkf_gamma_s(lambda: f64, mu_minus_lam: f64, t: f64) -> f64 {
    mu_minus_lam * exp_m1_minus_x(lambda * t) + lambda * exp_m1_minus_x(-mu_minus_lam * t)
}

/// `α·S`, the γ numerator, EXACT at every representable `t` — the quantity
/// [`tkf_gamma_s`] alone cannot deliver.
///
/// `α = e^{−μt}` underflows to 0 for `μt > ~745.13` while `S ∼ d·e^{λt}` overflows for
/// `λt > ~709.78`, and WHICH COMES FIRST depends on `μ/λ`, so both failure shapes are
/// reachable on a real chain:
///   * `α` first (`μ/λ > 745.13/709.78 ≈ 1.0498`): `0 · inf = NaN` — loud.
///   * `S` first (`μ/λ < 1.0498`): `finite · inf = +inf`, so `log(+inf)` made
///     `log_gamma = +inf` — a log-probability above zero, with the true limit's sign
///     (`log γ → −inf`) INVERTED, feeding `drow` at `:157`/`:253`.  Silent, and so
///     strictly worse than the NaN.  Measured over 378 cells of that window.
/// Testing `α == 0.0` is therefore NOT a fix: it misses the second shape entirely.
///
/// The repair is an exact algebraic rewrite, not a threshold.  From `α·e^{λt} = e^{−dt}`,
/// the overflowing product telescopes to
///
/// ```text
///   α·S = d·(e^{−dt} − α(1+λt)) + λ·α·φ(−dt)
/// ```
///
/// every term of which is BOUNDED (`e^{−dt} ≤ 1`, and the exponential `α` beats both
/// linear factors).  That form in turn CANCELS as `t → 0` (both terms → `1−dt`, leaving
/// an `O(t²)` result from `O(1)` operands) — precisely where the direct product is
/// exactly representable.  So the two forms are selected on REPRESENTABILITY, each exact
/// on its own side, with no fitted constant: the predicate is `is_finite`, which carries
/// no number at all.
///
/// Measured against 80-digit mpmath: BIT-IDENTICAL to the direct product in 744 of 744
/// representable `(λ, μ/λ, t)` cells, and ≤ 3.53e-15 relative over the 378 window cells
/// plus every cell where the direct product is non-finite (0 remaining).
///
/// Mirrors `ts/tkf.ts tkfGammaAlphaS` operation-for-operation.
#[inline]
fn tkf_gamma_alpha_s(lambda: f64, mu_minus_lam: f64, t: f64, alpha: f64, s_gamma: f64) -> f64 {
    let direct = alpha * s_gamma;
    if direct.is_finite() {
        return direct;
    }
    mu_minus_lam * ((-mu_minus_lam * t).dexp() - alpha * (1.0 + lambda * t))
        + lambda * alpha * exp_m1_minus_x(-mu_minus_lam * t)
}

fn compute_tkf_indel_logs(lambda: f64, mu: f64, t: f64) -> TkfIndelLogs {
    let exp_neg_mu_t = (-mu * t).dexp();
    let exp_neg_lambda_t = (-lambda * t).dexp();
    let kappa = lambda / mu;

    // Real-space β (needed only for `log_beta`'s degenerate-case siblings).  Real-space
    // γ is GONE: `TkfIndelLogs` exposes only logs, and the one consumer was
    // `log(γ)` — which the cancellation-free form below computes directly.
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

    // γ, CANCELLATION-FREE — no branch on `(μ−λ)t`, no Taylor constant.
    //
    //   γ = 1 − μβ/(λ(1−α)),  β = λ·e1/denom_mix,  so  1−γ = μ·e1/(denom_mix·(1−α)).
    //
    // Writing the numerator of γ = [denom_mix·(1−α) − μ·e1] / [denom_mix·(1−α)] over
    // the exponentials and using `d + λ = μ` collapses it to
    //
    //   γ = α · S / (denom_mix · (1−α)),   S = d·φ(λt) + λ·φ(−dt),   φ(x) = eˣ−1−x
    //
    // (verified against 80-digit mpmath over 175 (λ, μ/λ, t) cells to 9.8e-92, i.e.
    // EXACT; see doc/findings/tkf91-gamma-reformulation-2026-11-20.md).  The point of
    // the φ form is that the two O(t) terms `dλt` and `−λdt` cancel SYMBOLICALLY, so
    // nothing cancels in floating point: `φ ≥ 0` for every real argument and `d, λ > 0`
    // here, making S a sum of two NON-NEGATIVE terms.  The old form instead evaluated
    // `1 − μβ/(λ(1−α))` — a difference of two nearly-equal numbers — and papered over it
    // with a `(μ−λ)t < 1e-6` switch to a two-term Taylor series, which is accurate only
    // to O(t²) and so moved the ANSWER discontinuously across the threshold.
    //
    // log(1−γ) needs no φ at all: every factor is well-conditioned, so it is now four
    // exact logs instead of `log1p(−γ)` inheriting γ's cancellation error.
    //
    // The `== 0.0` tests below are EXACT-zero tests on computed quantities (the house
    // `if e1 == 0.0 { NEG_INF }` idiom), not epsilon guards:
    //   * `S == 0` ⟺ γ underflows to 0 ⟺ log γ = −∞.  It also subsumes the old explicit
    //     `t == 0` case, and is what keeps `(−μt) + (−∞) − … − (−∞)` from being NaN: S > 0
    //     implies μt > 0 (S ≈ λdμt²/2 underflows well before μt does), so `log_1m_alpha`
    //     is finite whenever this branch is taken.
    //   * `e1 == 0` ⟺ 1−γ rounds to exactly 1 ⟺ log(1−γ) = 0.
    //
    // ★ `S` OVERFLOWS for λt > ~709.78 (it contains e^{λt}), and `log(+inf) = +inf` made
    // this `log_gamma = +inf` — a log-probability above zero, with the true limit's sign
    // (log γ → −inf) INVERTED, flowing straight into `drow_i = p.log_gamma` at `:157`
    // and `:253`.  Silent, and invisible to a DIFFERENTIAL gate because the TS twin
    // shared the expression.  So the SEPARATED `log α + log S` form (kept where S is
    // representable, since it also avoids underflowing the product when α is tiny and S
    // modest) is paired with a single `log(α·S)` from the exact bounded identity in
    // [`tkf_gamma_alpha_s`] where it is not.  Representability is the predicate; both
    // arms are exact; no fitted constant appears.
    let s_gamma = tkf_gamma_s(lambda, mu_minus_lam, t);
    let log_gamma = if s_gamma == 0.0 {
        NEG_INF
    } else if s_gamma.is_finite() {
        log_alpha + s_gamma.dln() - log_denom_mix - log_1m_alpha
    } else {
        let alpha_s = tkf_gamma_alpha_s(lambda, mu_minus_lam, t, exp_neg_mu_t, s_gamma);
        if alpha_s > 0.0 {
            alpha_s.dln() - log_denom_mix - log_1m_alpha
        } else {
            NEG_INF
        }
    };
    // log(1−γ) = log μ + log e1 − log denom_mix − log(1−α) needs no φ and contains no
    // e^{λt}: every factor is bounded and well-conditioned, so it is unaffected by the
    // overflow above (verified, not assumed — all four terms are finite for every t at
    // which this branch is taken).
    let log_1m_gamma = if log_e1 == NEG_INF {
        0.0
    } else {
        mu.dln() + log_e1 - log_denom_mix - log_1m_alpha
    };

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

    /// `log γ` is a LOG-PROBABILITY: it must be `≤ 0` at every branch length, and it
    /// must approach `−inf` (not `+inf`) as `t → ∞`, because `γ → 0`.
    ///
    /// ★ THIS IS THE ASSERTION THAT WAS MISSING, and its absence is how a `+inf`
    /// shipped.  `S = d·φ(λt) + λ·φ(−dt)` contains `e^{λt}`, so it overflows for
    /// `λt > ~709.78`; `log(+inf) = +inf` then made `log_gamma = +inf`, inverting the
    /// sign of the limit.  No differential gate could see it — the TS twin shares the
    /// expression, so `engine-logsub-parity` was comparing `+inf` to `+inf`.
    ///
    /// BOTH rate regimes are exercised, because WHICH of `α`'s underflow and `S`'s
    /// overflow comes first depends on `μ/λ` and the two produce DIFFERENT failures:
    ///   * `μ = 1.1λ` (the production defaults, `μ/λ > 1.0498`): `α` underflows first,
    ///     so the direct product is `0 · inf = NaN`.
    ///   * `μ = 1.001λ` (`μ/λ < 1.0498`): `S` overflows first, so the direct product is
    ///     `finite · inf = +inf` — the silent case, where the correct `γ` is still
    ///     comfortably representable (e.g. 9.65e-4 at λ=0.01, t=7.1e4).
    #[test]
    fn log_gamma_is_a_log_probability_across_the_whole_t_spectrum() {
        let regimes = [(0.01_f64, 0.011_f64), (0.01, 0.01001), (0.1, 0.2), (1.0, 1.000001)];
        let ts = [
            0.0, 1e-300, 1e-100, 1e-20, 1e-12, 1e-8, 1e-4, 0.01, 0.35, 1.0, 10.0, 100.0,
            1e3, 1e4, 7.1e4, 1e5, 1e6, 1e8, 1e12,
        ];
        for &(lambda, mu) in &regimes {
            for &t in &ts {
                let p = compute_tkf_indel_logs(lambda, mu, t);
                assert!(
                    !p.log_gamma.is_nan(),
                    "log_gamma is NaN at lambda={lambda} mu={mu} t={t:e}"
                );
                assert!(
                    p.log_gamma <= 0.0,
                    "log_gamma = {} > 0 at lambda={lambda} mu={mu} t={t:e} \
                     (a log-probability above zero)",
                    p.log_gamma
                );
                // log(1−γ) is the sum log μ + log e1 − log denom_mix − log(1−α), so its
                // ABSOLUTE error is a few ULP of the largest summand — and where the
                // true value is ~0⁻ that rounds microscopically POSITIVE (measured worst
                // +2.27e-13, at λ=1e-4 and t=1e-300 where the summands reach ~700;
                // ≤ 1.4e-87 for any reachable branch length t ∈ [1e-9, 1e3]).  A
                // pre-existing property of the four-log form and a DIFFERENT class from
                // the `+inf` this test exists to catch, so the bound is DERIVED from the
                // summand scale rather than asserted as `<= 0` (false) or clamped.
                let ulp_bound = 64.0
                    * f64::EPSILON
                    * p.log_1m_alpha.abs().max(p.log_alpha.abs()).max(1.0);
                assert!(
                    !p.log_1m_gamma.is_nan() && p.log_1m_gamma <= ulp_bound,
                    "log_1m_gamma = {} exceeds the {ulp_bound:e} ULP bound at \
                     lambda={lambda} mu={mu} t={t:e}",
                    p.log_1m_gamma
                );
            }
            // t → ∞: γ → 0, so log γ → −inf.  Checked WELL past the overflow onset.
            let far = compute_tkf_indel_logs(lambda, mu, 1e12);
            assert_eq!(
                far.log_gamma, NEG_INF,
                "log_gamma must reach the t→∞ limit −inf at lambda={lambda} mu={mu}"
            );
        }
    }

    /// In the `S`-overflows-first regime the correct `γ` is NOT the limit — it is a
    /// perfectly ordinary number that the pre-fix code replaced with `+inf` (and the
    /// obvious `alpha == 0.0` guard would replace with 0, since `α` has not underflowed).
    /// These references come from 80-digit mpmath
    /// (scratchpad probe, `doc/findings/tkf91-gamma-reformulation-2026-11-20.md`), so
    /// they are an ABSOLUTE check, not a differential one.
    #[test]
    fn log_gamma_is_accurate_past_the_overflow_onset_not_merely_finite() {
        // (lambda, mu, t, log gamma — mpmath at dps 60, printed to 20 digits)
        let cells = [
            (0.01_f64, 0.01001_f64, 7.1e4_f64, -6.9431467950179650578_f64),
            (0.01, 0.01001, 1e5, -7.4506608602948978884),
            (0.01, 0.01001, 1e6, -16.908709423711116698),
            (0.01, 0.011, 7.1e4, -73.397895272798311228),
            (0.01, 0.011, 1e5, -102.39789527279828668),
        ];
        for &(lambda, mu, t, want) in &cells {
            let got = compute_tkf_indel_logs(lambda, mu, t).log_gamma;
            // λt ≥ 710 at every cell, i.e. every one is PAST the overflow onset.
            assert!(
                !tkf_gamma_s(lambda, mu - lambda, t).is_finite(),
                "cell (lambda={lambda}, t={t:e}) is supposed to be past the S overflow \
                 onset; if S is finite here this guard has gone vacuous"
            );
            let rel = (got - want).abs() / want.abs();
            assert!(
                rel < 1e-9,
                "log_gamma at lambda={lambda} mu={mu} t={t:e}: got {got}, mpmath {want} \
                 (rel {rel:e})"
            );
        }
    }

    /// `α·S` must agree BIT-FOR-BIT with the direct product wherever the direct product
    /// is representable — the bounded identity is a repair for the unrepresentable
    /// corner, never a re-baseline of the ordinary regime.
    #[test]
    fn tkf_gamma_alpha_s_is_bit_identical_where_the_direct_product_is_representable() {
        let mut checked = 0usize;
        for &lambda in &[1e-4_f64, 1e-3, 0.01, 0.1, 1.0, 10.0] {
            for &ratio in &[1.0000001_f64, 1.001, 1.01, 1.1, 1.5, 2.0, 10.0] {
                let mu = lambda * ratio;
                let d = mu - lambda;
                for &t in &[1e-300_f64, 1e-20, 1e-8, 1e-4, 0.35, 1.0, 10.0, 100.0, 1e3, 1e4] {
                    let s = tkf_gamma_s(lambda, d, t);
                    let alpha = (-mu * t).dexp();
                    let direct = alpha * s;
                    if !direct.is_finite() {
                        continue;
                    }
                    assert_eq!(
                        tkf_gamma_alpha_s(lambda, d, t, alpha, s).to_bits(),
                        direct.to_bits(),
                        "alpha*S moved at lambda={lambda} mu={mu} t={t:e}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 300, "bit-identity sweep went vacuous ({checked} cells)");
    }
}
