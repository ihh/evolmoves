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
/// OVERFLOWS to `+inf` once `λt > ~709.78`.  Pair it with [`tkf_log_gamma_s`],
/// which evaluates `log S` in log space and so is finite across that boundary.
///
/// Mirrors `ts/tkf.ts tkfGammaS` operation-for-operation.
#[inline]
fn tkf_gamma_s(lambda: f64, mu_minus_lam: f64, t: f64) -> f64 {
    mu_minus_lam * exp_m1_minus_x(lambda * t) + lambda * exp_m1_minus_x(-mu_minus_lam * t)
}

/// `log φ(x) = log(eˣ − 1 − x)`, evaluated WITHOUT EVER FORMING `eˣ`.
///
/// Two representations of one analytic function, switched at the SAME `|x| = 1`
/// boundary [`exp_m1_minus_x`] already owns — so no new constant is introduced, and
/// each arm is exact on its own side:
///   * `x ≥ 1` — `log φ(x) = x + log1p(−(1+x)·e^{−x})`.  `eˣ` never appears; `e^{−x}`
///     decays, so the `log1p` argument is a small negative number (exactly 0 once
///     `x > ~745`, where the correction is far below `ulp(x)` anyway).  This is the
///     arm that makes the whole function total: it is finite for EVERY finite `x`,
///     including the `x = λt > 709.78` at which `φ(x)` itself overflows to `+inf`.
///   * `x < 1` — `φ(x)` is itself representable there (`φ(x) ≤ e−2` for `0 < x < 1`,
///     and `φ(x) = |x| − (1−eˣ) ≤ |x|` for `x ≤ 0`, so no overflow is possible), so
///     take its log directly off the cancellation-free [`exp_m1_minus_x`].
///
/// Mirrors `ts/tkf.ts logExpm1MinusX` operation-for-operation.
#[inline]
fn log_exp_m1_minus_x(x: f64) -> f64 {
    if x >= 1.0 {
        x + (-((1.0 + x) * (-x).dexp())).dln_1p()
    } else {
        exp_m1_minus_x(x).dln()
    }
}

/// `log S` — the LOG of [`tkf_gamma_s`], read off the same two-term structure in log
/// space: `log S = logsumexp(log d + log φ(λt), log λ + log φ(−dt))`.
///
/// This is the arm for `λt > ~709.78`, where `φ(λt)` overflows so `S` is not
/// representable even though `log S` (and `log γ`) are perfectly ordinary numbers.
/// Because [`log_exp_m1_minus_x`] never forms `eˣ`, every intermediate here is finite
/// for every finite `(λ, d, t)`, and the result is EXACT in the sense that matters: a
/// few ULP of the dominant summand `λt`.
///
/// ⚠ Deliberately NOT used where `S` is representable: there the separated
/// `log α + log S` form is kept bit-for-bit, so this repair cannot re-baseline the
/// ordinary regime (see the γ site below).
///
/// Mirrors `ts/tkf.ts tkfLogGammaS` operation-for-operation.
#[inline]
fn tkf_log_gamma_s(lambda: f64, mu_minus_lam: f64, t: f64) -> f64 {
    log_add_exp(
        mu_minus_lam.dln() + log_exp_m1_minus_x(lambda * t),
        lambda.dln() + log_exp_m1_minus_x(-mu_minus_lam * t),
    )
}

fn compute_tkf_indel_logs(lambda: f64, mu: f64, t: f64) -> TkfIndelLogs {
    // F5.10 — the INDEL half of the tabulated likelihood (`--tabulate-time-grid`).  Identity when
    // no grid is set.  ★ This one line covers all four public entry points
    // (`tkf92_joint_log_transition`, `tkf91_joint_log_transition`, `tkf91_cond_log_transition` and
    // BOTH times of `tkf92_triad_log_transition`) and every internal use, because they all route
    // through here — the same single point the reference achieves with its `ComputeTKFProbs`
    // short-circuit (`ts/tkf.ts:816`).  ⚠ `tkf92_root_length_log_prob` is deliberately NOT snapped:
    // it takes no `t` (the stationary length law), and the reference tabulates only the
    // time-dependent factors.
    let t = crate::numerics::time_grid::snap(t);
    // ⛔ A branch length is a non-negative TIME; a negative `t` is a support violation, not a
    // sampling outcome.  It is NOT harmless: `α = e^{−μt}` becomes `e^{+μ|t|}`, and MEASURED, ANY
    // `t < 0` — even `-1e-12` — turns 41 of the 169 triad transition entries into NaN.  That NaN
    // then reaches `triad_restore_null_state`, where `rng() < NaN` is FALSE in IEEE-754, so its
    // loop takes the via-null branch every time and NEVER TERMINATES (an O(n²) prepend per trip).
    // Failing HERE names the offending length; failing there names only a NaN, three frames away.
    //
    // The reachable producer is `sample_midpoint_core`'s `t_mn = t_ln − t_lm` when the stored
    // split length exceeds its branch.
    assert!(
        t >= 0.0,
        "compute_tkf_indel_logs: negative branch length t={t} (lambda={lambda}, mu={mu}).  \
         A branch length must be >= 0; a negative one makes the TKF transition matrix NaN."
    );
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
    // shared the expression.
    //
    // ⛔ The REAL-SPACE repair that first replaced it (`α·S = d·(e^{−dt} − α(1+λt)) +
    // λ·α·φ(−dt)`, an exact but BOUNDED rearrangement of the overflowing product) traded
    // the `+inf` for a `−inf`: it forms the PRODUCT `α·S`, which UNDERFLOWS once `e^{−dt}`
    // does, so past `dt > ~745` it fell through to a `−inf` for a `log γ` that log space
    // represents perfectly well (measured: λ=0.01, μ/λ=1.1, t=1e6 gave `α·S = 0` ⇒ `−inf`
    // against a true `log γ = −1002.397895`).  The lesson is the general one: do not form a
    // product in real space in order to take its log.  So the non-representable arm now
    // evaluates `log S` DIRECTLY in log space via [`tkf_log_gamma_s`], and `log α = −μt` is
    // exact at every `t`, making `log γ` finite wherever it is representable at all.
    //
    // The SEPARATED `log α + log S` form is kept BIT-FOR-BIT where `S` is representable
    // (it also avoids underflowing the product when α is tiny and S modest), so this is a
    // repair of the unrepresentable corner and never a re-baseline.  Representability is
    // the predicate; both arms are exact; no fitted constant appears.
    //
    // `s_gamma == 0.0` keeps its own arm BEFORE the representability test: it is the
    // `t → 0` degeneracy, where `log S = −inf` AND `log_1m_alpha = −inf`, so routing it
    // through the subtraction would give `(−inf) − (−inf) = NaN`.
    let s_gamma = tkf_gamma_s(lambda, mu_minus_lam, t);
    let log_gamma = if s_gamma == 0.0 {
        NEG_INF
    } else if s_gamma.is_finite() {
        log_alpha + s_gamma.dln() - log_denom_mix - log_1m_alpha
    } else {
        log_alpha + tkf_log_gamma_s(lambda, mu_minus_lam, t) - log_denom_mix - log_1m_alpha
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
    // ========================================================================
    // ★★ W12 port of the JOINT PAIR HMM blocks of `ts/__tests__/tkf.test.ts`.
    //
    // ✔ MEASURED 2026-12-01: `tkf92_joint_log_transition` has **ZERO test callers** — all eight-plus
    // callers are production (`simulator.rs`, `summed_out.rs`, `indel.rs`, `align/kernels.rs`). The
    // module's existing tests cover the γ/log-γ numerics densely and the TRIAD matrix via
    // `rust/tests/tkf92_parity.rs`, but nothing asserts anything about the 5×5 JOINT matrix — which is
    // the pair HMM every indel likelihood and every realign proposal is scored against.
    //
    // ⛔ A matrix whose rows did not normalise would make `logIndel` a non-probability without ever
    // being non-finite: the chain would run, accept, and converge to the wrong law.
    // ========================================================================

    /// **TS block: "should create a valid joint pair HMM" — rows are proper distributions.**
    ///
    /// ★ Asserted as ROW NORMALISATION, which the TypeScript does not check: its block only requires
    /// each entry to be positive. Positivity is satisfied by any matrix of positive numbers;
    /// normalisation is what makes it a Markov chain.
    #[test]
    fn the_joint_pair_matrix_rows_are_proper_probability_distributions() {
        // S=0, M=1, I=2, D=3, E=4.
        for &(lambda, mu, r) in &[(0.1f64, 0.2f64, 0.5f64), (0.01, 0.011, 0.0), (0.03, 0.04, 0.9)] {
            for &t in &[0.05f64, 0.5, 1.0, 5.0] {
                let logt = tkf92_joint_log_transition(lambda, mu, r, t, 1.0);

                // Every row except E must sum to 1 in probability space.
                for from in 0..4usize {
                    let total: f64 = (0..5).map(|to| logt[from][to].dexp()).sum();
                    assert!(
                        (total - 1.0).abs() < 1e-12,
                        "λ={lambda} μ={mu} r={r} t={t}: row {from} sums to {total}, not 1 — the joint \
                         pair HMM is not a Markov chain and logIndel is not a probability"
                    );
                }
                // E is absorbing: it has no outgoing mass at all.
                for to in 0..5usize {
                    assert_eq!(
                        logt[4][to],
                        f64::NEG_INFINITY,
                        "λ={lambda} t={t}: E→{to} is {} , but E must be absorbing",
                        logt[4][to]
                    );
                }
                // Every entry is a log-probability: ≤ 0, never positive.
                for from in 0..5usize {
                    for to in 0..5usize {
                        let v = logt[from][to];
                        assert!(
                            v <= 1e-12,
                            "λ={lambda} t={t}: entry ({from},{to}) is {v} > 0 — a log-probability above \
                             zero means the quantity is not a probability"
                        );
                        assert!(!v.is_nan(), "λ={lambda} t={t}: entry ({from},{to}) is NaN");
                    }
                }
                // ⛔ NON-VACUITY: the matrix must not be all −∞ (which satisfies "≤ 0" perfectly).
                let finite = (0..5).flat_map(|i| (0..5).map(move |j| (i, j))).filter(|&(i, j)| logt[i][j].is_finite()).count();
                assert!(finite >= 8, "λ={lambda} t={t}: only {finite} finite entries");
            }
        }
    }

    /// **The limits the TS suite checks on `(α, β, γ)`, expressed on the matrix they build.**
    ///
    /// ⛔ At `t → 0` nothing has happened: the ancestor and descendant are identical, so the chain must
    /// go `S → M → M → … → E` with probability ~1 and the indel states must be unreachable. At
    /// `t → ∞` the two sequences are independent, so the descendant is generated from scratch — the
    /// shape that makes `logIndel` behave like a product of independent length priors.
    #[test]
    fn the_joint_matrix_has_the_right_limits_at_zero_and_infinite_branch_length() {
        let (lambda, mu, r) = (0.1f64, 0.2f64, 0.5f64);

        let near_zero = tkf92_joint_log_transition(lambda, mu, r, 1e-9, 1.0);

        // ⛔⛔ **THE t→0 LIMIT IS NOT "S→M ≈ 1", AND MY FIRST VERSION ASSERTED THAT AND FAILED.**
        //    ✔ MEASURED at λ=0.1, μ=0.2, r=0.5, t=1e-9 the S row is
        //    `[0, 0.49999999985, 1e-10, 1e-10, 0.49999999995]`. The joint pair HMM does not only model
        //    the ALIGNMENT — it also carries the ROOT LENGTH, a geometric with parameter `λ/μ`. So at a
        //    zero-length branch the chain still has to decide whether the ancestor is non-empty at all,
        //    and `S→M → λ/μ` with `S→E → 1 − λ/μ`. Likewise `M→M → r + (1−r)·λ/μ` = 0.75 here, the
        //    fragment-extension probability plus the surviving-continuation one.
        //
        //    ⇒ asserted as those closed forms, which are far stronger than "≈ 1" would have been.
        let kappa = lambda / mu;
        assert!(
            (near_zero[0][1].dexp() - kappa).abs() < 1e-9,
            "at t=1e-9, S→M is {} , not λ/μ = {kappa} — the root-length geometric is wrong",
            near_zero[0][1].dexp()
        );
        assert!(
            (near_zero[0][4].dexp() - (1.0 - kappa)).abs() < 1e-9,
            "at t=1e-9, S→E is {} , not 1 − λ/μ = {}",
            near_zero[0][4].dexp(),
            1.0 - kappa
        );
        // The indel states vanish linearly in t — nothing has had time to happen.
        assert!(near_zero[0][2].dexp() < 1e-6, "at t=1e-9, S→I is {}", near_zero[0][2].dexp());
        assert!(near_zero[0][3].dexp() < 1e-6, "at t=1e-9, S→D is {}", near_zero[0][3].dexp());

        // M→M = r + (1−r)·λ/μ, over several r so the two terms are separable.
        for &rr in &[0.0f64, 0.5, 0.9] {
            let m = tkf92_joint_log_transition(lambda, mu, rr, 1e-9, 1.0);
            let want = rr + (1.0 - rr) * kappa;
            assert!(
                (m[1][1].dexp() - want).abs() < 1e-9,
                "at t=1e-9, r={rr}: M→M is {} , not r + (1−r)·λ/μ = {want}",
                m[1][1].dexp()
            );
        }
        let huge = tkf92_joint_log_transition(lambda, mu, r, 1e6, 1.0);
        for from in 0..4usize {
            let total: f64 = (0..5).map(|to| huge[from][to].dexp()).sum();
            assert!((total - 1.0).abs() < 1e-9, "at t=1e6, row {from} sums to {total}");
        }
        assert!(
            huge[0][1].dexp() < 1e-3,
            "at t=1e6, S→M is {} — an infinitely long branch still proposes homology",
            huge[0][1].dexp()
        );
        // ⛔ NON-VACUITY: the two limits must be DIFFERENT matrices, or "limits" means nothing.
        assert!((near_zero[0][1] - huge[0][1]).abs() > 1.0, "the t→0 and t→∞ matrices agree at S→M");
    }

    /// **TS block: "TKF91 triad reduces to direct joint pair HMM" — the `r = 0` reduction, on the
    /// JOINT matrix.**
    ///
    /// ⚠ The TRIAD half of that block is already covered far more strongly by
    /// `rust/tests/tkf92_parity.rs` (169 entries against a TS fixture, six parameter sets). What is
    /// NOT covered is that the TKF92 joint matrix at `r = 0` IS the TKF91 one — the reduction the
    /// whole `r`-correction construction rests on.
    #[test]
    fn at_zero_fragment_extension_the_joint_matrix_is_the_bare_tkf91_one() {
        for &(lambda, mu) in &[(0.1f64, 0.2f64), (0.01, 0.011), (0.05, 0.9)] {
            for &t in &[0.05f64, 0.5, 2.0] {
                let tkf92 = tkf92_joint_log_transition(lambda, mu, 0.0, t, 1.0);
                let tkf91 = tkf91_joint_log_transition(lambda, mu, t);
                for i in 0..5 {
                    for j in 0..5 {
                        let (a, b) = (tkf92[i][j], tkf91[i][j]);
                        if a.is_finite() || b.is_finite() {
                            assert!(
                                (a - b).abs() < 1e-12,
                                "λ={lambda} μ={mu} t={t}: entry ({i},{j}) is {a} at r=0 but {b} in TKF91"
                            );
                        } else {
                            assert_eq!(a.is_infinite(), b.is_infinite(), "λ={lambda} t={t}: ({i},{j})");
                        }
                    }
                }
                // ⛔ NON-VACUITY: a NON-zero r must give a DIFFERENT matrix, or the reduction is
                //    vacuous because `r` is being ignored.
                let r_half = tkf92_joint_log_transition(lambda, mu, 0.5, t, 1.0);
                let moved = (0..5)
                    .flat_map(|i| (0..5).map(move |j| (i, j)))
                    .filter(|&(i, j)| tkf92[i][j].is_finite() && r_half[i][j].is_finite())
                    .map(|(i, j)| (tkf92[i][j] - r_half[i][j]).abs())
                    .fold(0.0f64, f64::max);
                assert!(moved > 1e-6, "λ={lambda} t={t}: r=0 and r=0.5 give the same matrix");
            }
        }
    }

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
            // t → ∞: γ → 0, so log γ → −inf.  ⚠ CORRECTED: this used to assert
            // `far.log_gamma == NEG_INF` at t = 1e12, which PINNED THE DEFECT — the
            // limit is `−inf` but at any FINITE `t` the value is a finite number, and
            // the only reason the pre-fix code returned `−inf` here is that it formed
            // the real-space product `α·S` and underflowed it.  Measured at λ=0.01,
            // μ=0.011, t=1e12 the truth is `log γ = −1.0000000024e9`, which the fixed
            // code now returns.  So the assertion is the STRONGER one: hugely negative,
            // still finite, and equal to the independent asymptote.
            let far = compute_tkf_indel_logs(lambda, mu, 1e12);
            let d_far = mu - lambda;
            let denom_far = d_far + lambda * -((-d_far * 1e12).dexp_m1());
            let asym_far = d_far.dln() - denom_far.dln() - d_far * 1e12;
            assert!(
                far.log_gamma.is_finite() && far.log_gamma < -1e5,
                "log_gamma at t=1e12 must be finite and hugely negative at \
                 lambda={lambda} mu={mu}; got {}",
                far.log_gamma
            );
            let bound_far = 8.0 * f64::EPSILON * (mu * 1e12).max(asym_far.abs()).max(1.0);
            assert!(
                (far.log_gamma - asym_far).abs() <= bound_far,
                "log_gamma at t=1e12 = {} vs asymptote {asym_far} at lambda={lambda} \
                 mu={mu} (|Δ| {:e} > bound {bound_far:e})",
                far.log_gamma,
                (far.log_gamma - asym_far).abs()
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

    /// `log φ(x) = log(eˣ − 1 − x)` against a HIGH-PRECISION reference, across both
    /// representations and straight through the `|x| = 1` crossover.
    ///
    /// ⚠ This test REPLACES a TAUTOLOGICAL one.  Its predecessor
    /// (`tkf_gamma_alpha_s_is_bit_identical_where_the_direct_product_is_representable`)
    /// computed `direct = alpha * s`, `continue`d when it was non-finite, and then
    /// asserted that `tkf_gamma_alpha_s(..)` equalled `direct` — but that function
    /// OPENED with `let direct = alpha * s_gamma; if direct.is_finite() { return
    /// direct; }`, so the assertion was unfailable by construction.  Its own
    /// `assert!(checked > 300)` vacuity guard counted CELLS, not BRANCHES, so it never
    /// noticed; and the "BIT-IDENTICAL in 744 of 744 representable cells" claim that
    /// rested on it was therefore unsupported.  Lesson: a non-vacuity guard must count
    /// the thing the assertion discriminates, which here is the BRANCH TAKEN.
    ///
    /// References: `scripts`-free scratch generator `oracle.py`/`refs.py` on mpmath at
    /// **dps 60**, printed to 22 significant digits; verified dps-STABLE (`log S` moves
    /// by ≤ 1.3e-58 between dps 60 and dps 120).
    ///
    /// Tolerance DERIVED, not fitted: the `x ≥ 1` arm is `x + log1p(−(1+x)e^{−x})`, an
    /// exact `x` plus a correction of magnitude `≤ (1+x)e^{−x}`, so its absolute error
    /// is a few ULP of `max(|x|, |log φ|)`; the `x < 1` arm is one `dln` of the
    /// cancellation-free `exp_m1_minus_x`, i.e. a few ULP of its own result.  Measured
    /// worst coefficient **1.75**; the bound uses 16, i.e. ~9× headroom.
    #[test]
    fn log_exp_m1_minus_x_matches_high_precision_through_both_arms() {
        // (x, log φ(x) — mpmath dps 60)
        let cells = [
            (-1000.0_f64, 6.906754778648553518554_f64),
            (-2.5, 0.4587435964886685927126),
            (-1.0000001, -0.999999828171826916557),
            (-1.0, -1.0),                 // log(e⁻¹ − 1 + 1) = −1 EXACTLY
            (-0.9999999, -1.000000171828192608367),
            (-0.25, -3.547352702230541891041),
            (0.25, -3.380647484002578829143),
            (0.9999999, -0.3308935074251833425601), // series arm, one ULP below …
            (1.0, -0.3308932682040545335661),       // … the x ≥ 1 arm: no step here
            (1.0000001, -0.3308930289829451070922),
            (2.5, 2.161308810064698201103),
            (40.0, 39.99999999999999982582),
            (709.78, 709.78),
            (710.0, 710.0),
            (1000.0, 1000.0),
            (1e4, 1e4),
        ];
        let mut arm_hi = 0usize;
        let mut arm_lo = 0usize;
        for &(x, want) in &cells {
            if x >= 1.0 { arm_hi += 1 } else { arm_lo += 1 }
            let got = log_exp_m1_minus_x(x);
            let bound = 16.0 * f64::EPSILON * want.abs().max(x.abs()).max(1.0);
            assert!(
                (got - want).abs() <= bound,
                "log phi({x}): got {got}, mpmath {want} (|Δ| {:e} > bound {bound:e})",
                (got - want).abs()
            );
        }
        // NON-VACUITY, counting BRANCHES not cells: both representations are exercised.
        assert!(arm_hi >= 6 && arm_lo >= 6, "one arm unexercised ({arm_hi} hi / {arm_lo} lo)");
        // And the whole point of the `x ≥ 1` arm: it is finite exactly where φ itself
        // is NOT.  If `exp_m1_minus_x` ever stops overflowing here, this helper's
        // reason to exist has changed and the γ site must be revisited.
        assert!(
            !exp_m1_minus_x(1000.0).is_finite() && log_exp_m1_minus_x(1000.0).is_finite(),
            "phi(1000) must overflow while log phi(1000) stays finite; got \
             phi={} log_phi={}",
            exp_m1_minus_x(1000.0),
            log_exp_m1_minus_x(1000.0)
        );
    }

    /// `tkf_log_gamma_s` — the log-space `log S` arm — against HIGH-PRECISION mpmath,
    /// at nine `(λ, μ, t)` cells EVERY ONE OF WHICH is past the `e^{λt}` overflow onset
    /// (asserted per cell, so the sweep cannot drift out of the arm it tests).
    ///
    /// This is the gate for the SECOND defect in this family.  #196 replaced a `+inf`
    /// with a BOUNDED REAL-SPACE PRODUCT `α·S` and logged that; the product UNDERFLOWS,
    /// so past the onset the code returned `log γ = −inf` for a value log space
    /// represents perfectly well (λ=0.01, μ/λ=1.1, t=1e6: `α·S = 0` ⇒ `−inf`, truth
    /// `log γ = −1002.397895`).  Evaluating `log S` directly removes the product.
    ///
    /// Tolerance DERIVED: `log S = logsumexp(ln d + log φ(λt), ln λ + log φ(−dt))`, and
    /// `log φ(λt) = λt + O((1+λt)e^{−λt})`, so the absolute error is a few ULP of the
    /// dominant summand — bounded by `k·eps·max(λt, |ln d|, |ln λ|, 1)`.  Measured worst
    /// coefficient **0.72**; the bound uses 8, i.e. ~11× headroom.  (Reference
    /// generator: mpmath dps 60, cross-checked dps-stable to 1.3e-58 and against an
    /// independent closed-form γ route.)
    #[test]
    fn tkf_log_gamma_s_matches_high_precision_past_the_overflow_onset() {
        // (lambda, mu, t, log S — mpmath dps 60, 22 significant digits)
        let cells = [
            (0.01_f64, 0.011_f64, 1e5_f64, 993.0922447210178629479_f64),
            (0.01, 0.01001, 1e5, 988.4870745350297715799),
            (0.01, 0.011, 1e6, 9993.092244721017862948),
            (0.5, 0.55, 3000.0, 1497.004267726446009007),
            (0.01, 0.01001, 7.1e4, 698.4870745350297715799), // λt = 710, just past onset
            (1e-4, 0.00011, 1e8, 9988.48707453502977158),
            (1.0, 2.0, 1000.0, 1000.0),
            (0.08, 0.11, 1e4, 796.4934421026800183234), // the tkf-log-probs fixture rates
            (0.1, 0.2, 1e4, 997.697414907005954316),
        ];
        for &(lambda, mu, t, want) in &cells {
            let d = mu - lambda;
            // NON-VACUITY, per cell: S itself must be unrepresentable here, i.e. this
            // cell really does exercise the arm under test.
            assert!(
                !tkf_gamma_s(lambda, d, t).is_finite(),
                "cell (lambda={lambda}, mu={mu}, t={t:e}) is supposed to be past the S \
                 overflow onset; if S is finite here this guard has gone vacuous"
            );
            let got = tkf_log_gamma_s(lambda, d, t);
            let scale = (lambda * t).max(d.dln().abs()).max(lambda.dln().abs()).max(1.0);
            let bound = 8.0 * f64::EPSILON * scale;
            assert!(
                (got - want).abs() <= bound,
                "log S at lambda={lambda} mu={mu} t={t:e}: got {got}, mpmath {want} \
                 (|Δ| {:e} > bound {bound:e})",
                (got - want).abs()
            );
        }
    }

    /// ★ THE DOMAIN-EDGE GUARD, and the reason `log γ ≤ 0` was not enough.
    ///
    /// `−inf ≤ 0` is TRUE, so the #196 gates — which assert exactly that — were blind
    /// to the underflow this test exists to catch, by construction.  A log-probability
    /// at a FINITE branch length is a FINITE number unless the probability is exactly
    /// zero, and `γ = α·S/(D·(1−α))` is zero only at `t = 0`; so over a spectrum of
    /// strictly positive `t` the assertion must be `is_finite()`, not `≤ 0`.
    ///
    /// The spectrum is laid out in units of `1/λ` so that it straddles BOTH failure
    /// points at once, for both rate ratios:
    ///   * the `e^{λt}` OVERFLOW onset at `λt ≈ 709.78` (709 / 710 / 711 bracket it);
    ///   * the `α·S` UNDERFLOW point at `d·t ≈ 745`, which is `λt ≈ 7450` at μ/λ = 1.1
    ///     and `λt ≈ 7.45e5` at μ/λ = 1.001 — hence those two landmarks in the list.
    /// All three regimes (representable `S`, overflowed `S` with representable `α·S`,
    /// overflowed `S` with underflowed `α·S`) are therefore visited.
    #[test]
    fn log_gamma_is_finite_and_negative_straddling_both_failure_points() {
        // λt landmarks: the overflow onset, and d·t = 745 at each ratio.
        let lambda_t = [
            500.0_f64, 709.0, 709.78, 710.0, 711.0, 1000.0, 7449.0, 7450.0, 7451.0, 1e4,
            1e5, 7.45e5, 1e6, 1e7, 1e10,
        ];
        let mut seen_representable_s = 0usize;
        let mut seen_overflowed_s = 0usize;
        for &lambda in &[1e-4_f64, 0.01, 0.5] {
            for &ratio in &[1.1_f64, 1.001] {
                let mu = lambda * ratio;
                let d = mu - lambda;
                for &lt in &lambda_t {
                    let t = lt / lambda;
                    let p = compute_tkf_indel_logs(lambda, mu, t);
                    let where_ = format!(
                        "lambda={lambda} mu/lambda={ratio} lambda*t={lt:e} d*t={:e}",
                        d * t
                    );
                    if tkf_gamma_s(lambda, d, t).is_finite() {
                        seen_representable_s += 1;
                    } else {
                        seen_overflowed_s += 1;
                    }
                    assert!(
                        p.log_gamma.is_finite(),
                        "log_gamma = {} is not finite at {where_} — a log-probability at a \
                         finite branch length.  NB `log_gamma <= 0` passes for -inf, which \
                         is exactly how the underflow survived the #196 gates.",
                        p.log_gamma
                    );
                    assert!(
                        p.log_gamma <= 0.0,
                        "log_gamma = {} > 0 at {where_}",
                        p.log_gamma
                    );
                    // INDEPENDENT reference where the asymptote is valid (d·t ≫ 1):
                    //   γ → (d/D)·e^{−dt},  D = d + λ(1−e^{−dt})
                    // — a closed form that shares no code with the φ/log-φ machinery.
                    if d * t > 50.0 {
                        let denom = d + lambda * -((-d * t).dexp_m1());
                        let asym = d.dln() - denom.dln() - d * t;
                        // Same ULP-of-largest-summand argument as above; `log α = −μt`
                        // is the biggest term in the assembly.  Measured worst 0.76 of
                        // this bound over the 90 cells here.
                        let bound = 8.0 * f64::EPSILON * (mu * t).max(asym.abs()).max(1.0);
                        assert!(
                            (p.log_gamma - asym).abs() <= bound,
                            "log_gamma = {} vs asymptote {asym} at {where_} (|Δ| {:e} > \
                             bound {bound:e})",
                            p.log_gamma,
                            (p.log_gamma - asym).abs()
                        );
                    }
                }
            }
        }
        assert!(
            seen_representable_s > 0 && seen_overflowed_s > 0,
            "the spectrum must straddle the overflow onset ({seen_representable_s} \
             representable / {seen_overflowed_s} overflowed)"
        );
    }

    /// ★★ **W12 port of `ts/__tests__/tkf-log-probs.test.ts` — the FOUR fields nothing asserted.**
    ///
    /// ⛔ ✔ MEASURED 2026-11-30: of the six log-form fields, only **γ** was tested. `log_alpha` and
    /// `log_1m_alpha` appear exactly once in this module's tests — used to BUILD a ULP bound for
    /// `log_1m_gamma`, never asserted — and `log_beta`/`log_1m_beta` not at all. The γ work was
    /// thorough (the #193/#196 overflow batch), and it left two thirds of the struct unchecked.
    ///
    /// ⚠ These are not decorative fields: `log_alpha`/`log_beta` and their complements are the TKF92
    /// pair-HMM's transition probabilities. A wrong one is a wrong indel model on every branch, and
    /// the `log_gamma`-only tests cannot see it.
    ///
    /// Three regimes, chosen because each can fail differently:
    #[test]
    fn the_alpha_and_beta_log_forms_match_their_real_forms_and_their_limits() {
        let (lambda, mu) = (0.01f64, 0.011f64);

        // ── (1) MODERATE t: the log form must equal an ACCURATE real-form reference.
        //
        // ⚠⚠ **NOT `(1.0 - alpha).ln()` — my first version used it and the test FAILED against a
        //    CORRECT implementation.** ✔ Measured at t = 1e-8 against 40-digit mpmath:
        //      exact  -22.93054075019113198…
        //      impl   -22.93054075019113      ✔ all 16 digits
        //      naive  -22.930540667395764     ✘ wrong from the 9th
        //    `1.0 - exp(-mu*t)` catastrophically cancels once `mu*t` is small — which is precisely
        //    the defect the log forms exist to avoid, so using it as the REFERENCE would have
        //    "fixed" the accurate side. (The #193 lesson, arriving from the other direction.)
        //
        //    `ln(-expm1(-x))` is accurate at every scale AND is a different expression from the
        //    implementation's `log_1m_exp`, so it is still an independent check.
        for &t in &[1.0f64, 0.1, 1e-3, 1e-5, 1e-8] {
            let p = compute_tkf_indel_logs(lambda, mu, t);
            let alpha = (-mu * t).dexp();
            assert!(
                (p.log_alpha - alpha.dln()).abs() < 1e-12,
                "t={t}: log_alpha={} vs ln(alpha)={}",
                p.log_alpha,
                alpha.dln()
            );
            let ref_1m_alpha = (-((-mu * t).dexp_m1())).dln();
            assert!(
                (p.log_1m_alpha - ref_1m_alpha).abs() < 1e-12,
                "t={t}: log_1m_alpha={} vs ln(-expm1(-mu t))={ref_1m_alpha}",
                p.log_1m_alpha
            );
            // β and 1−β must be a probability pair: both ≤ 0 and exp-summing to 1.
            let s = log_add_exp(p.log_beta, p.log_1m_beta);
            assert!(p.log_beta <= 0.0 && p.log_1m_beta <= 0.0, "t={t}: beta logs are not <= 0");
            assert!(s.abs() < 1e-9, "t={t}: beta + (1-beta) = exp({s}) != 1");
        }

        // ── (2) SMALL t: the ANALYTIC LIMITS. ⛔ This is the regime where a cancelling form silently
        //        loses its leading term — agreement with `log(real form)` is useless here because the
        //        real form has itself underflowed. The limits are what pin the answer.
        for &t in &[1e-12f64, 1e-15, 1e-18] {
            let p = compute_tkf_indel_logs(lambda, mu, t);
            for (name, v) in [
                ("log_alpha", p.log_alpha),
                ("log_1m_alpha", p.log_1m_alpha),
                ("log_beta", p.log_beta),
                ("log_1m_beta", p.log_1m_beta),
            ] {
                assert!(v.is_finite(), "t={t}: {name} is not finite ({v})");
            }
            // α → 1 − μt  ⇒  log α → −μt
            assert!((p.log_alpha - (-mu * t)).abs() < 1e-15, "t={t}: log_alpha limit");
            // 1 − α → μt  ⇒  log(1−α) → ln μ + ln t
            let want_1ma = mu.dln() + t.dln();
            assert!(
                (p.log_1m_alpha - want_1ma).abs() < 1e-9,
                "t={t}: log_1m_alpha={} vs ln(mu)+ln(t)={want_1ma}",
                p.log_1m_alpha
            );
            // β → λt  ⇒  log β → ln λ + ln t
            let want_b = lambda.dln() + t.dln();
            assert!(
                (p.log_beta - want_b).abs() < 1e-9,
                "t={t}: log_beta={} vs ln(lambda)+ln(t)={want_b}",
                p.log_beta
            );
        }

        // ── (3) t = 0: the DEGENERATE values. ⚠ An untested accepting branch — `log_gamma <= 0` is
        //        satisfied by −∞, so even the γ spectrum test learns nothing at t = 0.
        // ⚠ Note while here: `compute_tkf_indel_logs`'s `if mu * t == 0.0 { NEG_INF }` guard for
        //    `log_1m_alpha` is REDUNDANT — `log_1m_exp(0.0)` already returns `NEG_INF`
        //    (`numerics/math.rs:57`). ✔ Measured by removing the guard: no test changes. Recorded so a
        //    reader does not take it for a load-bearing special case; it is a short-circuit.
        let p0 = compute_tkf_indel_logs(lambda, mu, 0.0);
        assert_eq!(p0.log_alpha, 0.0, "t=0: alpha must be exactly 1 ⇒ log_alpha == 0");
        assert_eq!(p0.log_1m_alpha, f64::NEG_INFINITY, "t=0: 1-alpha must be exactly 0");
        assert_eq!(p0.log_beta, f64::NEG_INFINITY, "t=0: beta must be exactly 0");
        assert_eq!(p0.log_1m_beta, 0.0, "t=0: 1-beta must be exactly 1");
        assert_eq!(p0.log_gamma, f64::NEG_INFINITY, "t=0: gamma must be exactly 0");
        assert_eq!(p0.log_1m_gamma, 0.0, "t=0: 1-gamma must be exactly 1");

        // ── (4) LARGE t: the EQUILIBRIUM. β → λ/μ = κ, which is the stationary insertion odds; a form
        //        that drifted here would give the wrong long-branch indel model while looking fine at
        //        t ≈ 1.
        let t_big = 100.0 / (mu - lambda);
        let pb = compute_tkf_indel_logs(lambda, mu, t_big);
        let kappa = lambda / mu;
        assert!(
            (pb.log_beta - kappa.dln()).abs() < 1e-9,
            "large t: log_beta={} vs ln(lambda/mu)={}",
            pb.log_beta,
            kappa.dln()
        );
        assert!(
            (pb.log_1m_beta - (1.0 - kappa).dln()).abs() < 1e-9,
            "large t: log_1m_beta={} vs ln(1-lambda/mu)={}",
            pb.log_1m_beta,
            (1.0 - kappa).dln()
        );
        assert!((pb.log_alpha - (-mu * t_big)).abs() < 1e-9, "large t: log_alpha == -mu*t");
        assert!(pb.log_1m_alpha.abs() < 1e-9, "large t: alpha -> 0 ⇒ log(1-alpha) -> 0");
        // NON-VACUITY: κ must be a non-degenerate probability, else the two β pins are trivial.
        assert!(kappa > 0.05 && kappa < 0.995, "kappa={kappa} is degenerate for this fixture");
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/temperature.test.ts` — the MC³ INDEL axis.
//
// ⛔ MEASURED BEFORE WRITING THESE: `grep temp_indel` across `rust/src/**/tests` returned ZERO —
// NO cargo test anywhere exercised `temp_indel != 1.0`.  Every existing pin on these three
// functions passes the default `1.0`, so the entire tempering branch (three separate copies of
// it) was reachable only from a replica run and asserted by nothing.
//
// ★ The axis is DELIBERATELY NOT a power posterior, and that asymmetry is the content.  The base
// TKF92 path tempers the pair/triad HMM **PER TRANSITION** (`logτ_ij → logτ_ij / T`), whereas an
// `'indel-pairhmm'` factor OVERRIDE (MixFrag, electric-monk) tempers **RESULT-LEVEL**
// (`(1/T)·logP`).  The two coincide at `T = 1` — the cold/target rung — and differ only in the
// shape of hot rungs.  A test that only ever ran at `T = 1` could not tell them apart.
// ============================================================================
#[cfg(test)]
mod indel_tempering_tests {
    use super::*;

    const LAM: f64 = 0.05;
    const MU: f64 = 0.06;
    const R: f64 = 0.4;

    /// **`T = 1` IS the untempered law — the rows are proper probability distributions, and no
    /// `T ≠ 1` matrix is.**
    ///
    /// ⛔ My first version of this test compared the function to ITSELF and so asserted only
    /// determinism — near-vacuous, and recorded here because the trap is generic: "T=1 is a no-op"
    /// has no second implementation to compare against, so it has to be expressed as a PROPERTY.
    /// The property that separates them is STOCHASTICITY: at `T = 1` every reachable row
    /// exponentiates to exactly 1, and dividing the logs by any `T ≠ 1` destroys that (rows sum
    /// `> 1` when hot, `< 1` when cold).  ⇒ a guard written against the wrong value (`>= 1.0`,
    /// `> 0.0`), or a tempering applied twice, fails here.
    #[test]
    fn unit_temperature_is_the_untempered_stochastic_law() {
        let row_mass = |m: &[[f64; 5]; 5], i: usize| -> f64 { m[i].iter().map(|v| v.exp()).sum() };
        let unit = tkf92_joint_log_transition(LAM, MU, R, 0.5, 1.0);
        // Rows 1..3 (M, I, D) are the recurrent block; S is the raw TKF91 start row and E absorbs.
        for i in 0..4 {
            let mass = row_mass(&unit, i);
            assert!((mass - 1.0).abs() < 1e-12, "row {i} of the T=1 joint matrix sums to {mass}, not 1");
        }
        for &temp in &[0.5_f64, 2.0] {
            let hot = tkf92_joint_log_transition(LAM, MU, R, 0.5, temp);
            let mut any_off = false;
            for i in 0..4 {
                let mass = row_mass(&hot, i);
                if (mass - 1.0).abs() > 1e-6 {
                    any_off = true;
                    // The direction is forced: hot (T>1) raises every log toward 0 ⇒ mass > 1.
                    if temp > 1.0 {
                        assert!(mass > 1.0, "T={temp} row {i} mass {mass} did not grow");
                    } else {
                        assert!(mass < 1.0, "T={temp} row {i} mass {mass} did not shrink");
                    }
                }
            }
            assert!(any_off, "T={temp} left every row stochastic — the tempering did not apply");
        }
        // The ROOT-LENGTH law is a distribution over l, and the same separation holds there.
        let unit_mass: f64 = (0..4000).map(|l| tkf92_root_length_log_prob(l, LAM, MU, R, 1.0).exp()).sum();
        assert!((unit_mass - 1.0).abs() < 1e-9, "the T=1 root-length law sums to {unit_mass}, not 1");
        let hot_mass: f64 = (0..4000).map(|l| tkf92_root_length_log_prob(l, LAM, MU, R, 2.0).exp()).sum();
        assert!(hot_mass > 1.0 + 1e-6, "the T=2 root-length law still sums to {hot_mass}");
    }

    /// **Tempering is EXACTLY `logτ / T` per transition, and it PRESERVES the −∞ pattern.**
    ///
    /// ⛔ The −∞ preservation is the load-bearing half: an unreachable transition must stay
    /// unreachable at EVERY temperature.
    ///
    /// ⚠ **MEASURED NON-ASSERTION, recorded rather than implied: at every FINITE `T` the explicit
    /// `!= NEG_INF` guard is a no-op.**  ✔ Deleting it — rewriting the body as an unguarded
    /// `*v = *v * inv_t` — leaves ALL FIVE tests in this module GREEN, because `(−∞) · x` is `−∞`
    /// for any finite positive `x`.  The guard becomes load-bearing only at `T = ∞`, where
    /// `inv_t` is exactly `0.0` and `0 · (−∞)` is `NaN`; that input is pinned by the sibling test
    /// below so the guard's existence is falsifiable at all, but it is NOT demonstrated reachable
    /// from a replica ladder, so read the guard as total-ness insurance rather than as a live
    /// defence.
    #[test]
    fn per_transition_tempering_divides_the_log_and_keeps_minus_infinity() {
        let base = tkf92_joint_log_transition(LAM, MU, R, 0.5, 1.0);
        let mut saw_neg_inf = false;
        let mut saw_finite = false;
        for &temp in &[0.25_f64, 2.0, 10.0] {
            let hot = tkf92_joint_log_transition(LAM, MU, R, 0.5, temp);
            for i in 0..5 {
                for j in 0..5 {
                    if base[i][j] == NEG_INF {
                        saw_neg_inf = true;
                        assert_eq!(hot[i][j], NEG_INF, "τ[{i}][{j}] was impossible and became {}", hot[i][j]);
                    } else {
                        saw_finite = true;
                        assert!(hot[i][j].is_finite(), "τ[{i}][{j}] became {} at T={temp}", hot[i][j]);
                        assert!(
                            (hot[i][j] - base[i][j] / temp).abs() < 1e-12,
                            "τ[{i}][{j}] at T={temp}: got {}, want {}",
                            hot[i][j],
                            base[i][j] / temp
                        );
                    }
                }
            }
        }
        // ⚠ NON-VACUITY in both directions — a matrix with no −∞, or no finite entry, would satisfy
        //   one arm of the loop with the other never executing.
        assert!(saw_neg_inf, "the joint matrix has no impossible transition — the −∞ arm never ran");
        assert!(saw_finite, "the joint matrix has no reachable transition — the finite arm never ran");
    }

    /// **A HOT rung FLATTENS the transition law; a COLD rung SHARPENS it.**
    ///
    /// ★ This is the property the axis exists for, stated as a monotone invariant rather than as a
    /// recorded number: dividing every log by `T > 1` moves each row toward uniform, so the SPREAD
    /// of the finite entries in a row must shrink monotonically in `T`.  ⛔ It is also the one
    /// assertion that would catch a sign error (`logτ · T` instead of `logτ / T`), which the
    /// per-entry pin above would catch only because it re-spells the same formula.
    #[test]
    fn a_hot_rung_flattens_each_transition_row_and_a_cold_rung_sharpens_it() {
        let spread = |temp: f64| -> f64 {
            let m = tkf92_joint_log_transition(LAM, MU, R, 0.5, temp);
            // Max finite spread over rows that have ≥2 reachable successors.
            let mut worst = 0.0f64;
            for row in m.iter() {
                let fin: Vec<f64> = row.iter().copied().filter(|v| v.is_finite()).collect();
                if fin.len() >= 2 {
                    let hi = fin.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let lo = fin.iter().copied().fold(f64::INFINITY, f64::min);
                    worst = worst.max(hi - lo);
                }
            }
            worst
        };
        let (cold, unit, hot, hotter) = (spread(0.5), spread(1.0), spread(2.0), spread(8.0));
        assert!(unit > 0.0, "the unit-temperature rows are already flat — nothing to flatten");
        assert!(hotter < hot && hot < unit && unit < cold, "spread is not monotone in T: {cold} {unit} {hot} {hotter}");
        // The scaling is exactly 1/T, so the ratios are pinned too.
        assert!((hot - unit / 2.0).abs() < 1e-12, "the T=2 spread is {hot}, not half of {unit}");
        assert!((cold - unit * 2.0).abs() < 1e-12, "the T=0.5 spread is {cold}, not double {unit}");
    }

    /// **The ROOT-LENGTH law is tempered RESULT-LEVEL, and `−∞` survives.**
    ///
    /// ⚠ Different mechanism from the matrices and worth its own test: the root length is ONE
    /// scalar log-probability, so there is no per-entry loop — `tkf92_root_length_log_prob` simply
    /// divides.  ⛔ The degenerate-`(κ,ν)` reject must stay `−∞` at every `T`: a chain whose λ
    /// exceeds μ reaches that branch, and `−∞ / T` being turned into a finite number by a careless
    /// guard would make an impossible root length ACCEPTABLE on a hot rung.
    #[test]
    fn the_root_length_law_is_tempered_result_level_and_keeps_its_reject() {
        for &temp in &[0.5_f64, 2.0, 7.0] {
            for l in 0..8 {
                let base = tkf92_root_length_log_prob(l, LAM, MU, R, 1.0);
                let hot = tkf92_root_length_log_prob(l, LAM, MU, R, temp);
                assert!(base.is_finite(), "the untempered root length at l={l} is {base}");
                assert!((hot - base / temp).abs() < 1e-12, "l={l}, T={temp}: got {hot}, want {}", base / temp);
            }
            // κ = λ/μ ≥ 1 is the degenerate reject (an insertion rate at or above the deletion rate).
            let bad = tkf92_root_length_log_prob(3, 0.06, 0.05, R, temp);
            assert_eq!(bad, NEG_INF, "a degenerate (κ,ν) returned {bad} at T={temp} instead of −∞");
        }
    }

    /// **At `T = ∞` the matrix is still a well-formed log-matrix — this is the ONE input at which
    /// the `!= NEG_INF` guard bites.**
    ///
    /// ⚠ Its purpose is to make the guard FALSIFIABLE.  Without it the guard could be deleted with
    /// every other test in this module staying green (✔ measured), so nothing would record why it
    /// is there.  ⛔ It is NOT a claim that `T = ∞` is reachable: it is the limit at which the
    /// per-transition tempering degenerates to "every reachable transition is free", and a NaN
    /// there would poison a whole Forward row rather than producing a flat law.
    #[test]
    fn an_infinite_temperature_still_yields_a_nan_free_log_matrix() {
        let m = tkf92_joint_log_transition(LAM, MU, R, 0.5, f64::INFINITY);
        let base = tkf92_joint_log_transition(LAM, MU, R, 0.5, 1.0);
        let mut saw_zero = false;
        for i in 0..5 {
            for j in 0..5 {
                assert!(!m[i][j].is_nan(), "τ[{i}][{j}] is NaN at T=∞");
                if base[i][j] == NEG_INF {
                    assert_eq!(m[i][j], NEG_INF, "an impossible transition became {} at T=∞", m[i][j]);
                } else {
                    assert_eq!(m[i][j], 0.0, "a reachable transition is {} at T=∞, not log 1", m[i][j]);
                    saw_zero = true;
                }
            }
        }
        assert!(saw_zero, "no reachable transition — the T=∞ limit was not exercised");
    }

    /// **The TRIAD HMM carries the SAME per-transition tempering as the joint pair HMM.**
    ///
    /// ⛔ THIRD COPY of the same five lines — which is exactly why it needs its own pin.  The
    /// `hand-maintained-list-drift` shape: three independent spellings of one rule, and only this
    /// test ties the triad's to the pair HMM's.  ⚠ The triad is the realign kernel's transition
    /// law, so a triad tempered differently from the pair HMM would make a hot rung's realign
    /// proposal inconsistent with its own target.
    #[test]
    fn the_triad_transition_matrix_is_tempered_the_same_way() {
        let base = tkf92_triad_log_transition(LAM, MU, R, 0.3, 0.7, 1.0);
        let mut moved = 0usize;
        for &temp in &[0.5_f64, 3.0] {
            let hot = tkf92_triad_log_transition(LAM, MU, R, 0.3, 0.7, temp);
            assert_eq!(hot.len(), base.len(), "the triad matrix changed size with temperature");
            for i in 0..base.len() {
                for j in 0..base[i].len() {
                    if base[i][j] == NEG_INF {
                        assert_eq!(hot[i][j], NEG_INF, "triad[{i}][{j}] left −∞ at T={temp}");
                    } else {
                        assert!(
                            (hot[i][j] - base[i][j] / temp).abs() < 1e-12,
                            "triad[{i}][{j}] at T={temp}: got {}, want {}",
                            hot[i][j],
                            base[i][j] / temp
                        );
                        if (hot[i][j] - base[i][j]).abs() > 1e-9 {
                            moved += 1;
                        }
                    }
                }
            }
        }
        assert!(moved > 20, "only {moved} triad entries moved — the tempering is nearly inert here");
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/tkf-log-matrices.test.ts` — the LOG-SPACE representability claim.
//
// ⛔ TWO of the suite's three cells are UNPORTABLE AS WRITTEN, and that is the row's whole value.
// They assert `exp(logMatrix) == realMatrix` entrywise — but ✔ MEASURED, Rust has ONLY the log form
// (`grep 'fn build_tkf91'` returns `build_tkf91_joint_log` and `build_tkf91_cond_log` and nothing
// else), so there is no second implementation to compare against and a "port" would be the matrix
// compared to its own exp/ln round trip.  ★ The THIRD cell is the one that carries a real claim, and
// it needs no real-space builder: it is about what log space BUYS.
// ============================================================================
#[cfg(test)]
mod log_space_representability_tests {
    use super::*;

    const M: usize = 1;
    const I: usize = 2;
    const D: usize = 3;

    /// **A two-branch transition PRODUCT stays finite in log space across 200 decades of branch
    /// length, and it is EXACTLY ZERO in real space at the far end.**
    ///
    /// ⛔ The production defect this guards: the triad's Rule-3 composition multiplies a JOINT entry
    /// by a CONDITIONAL entry (`T_joint[M][I] · T_cond[D][D]`, i.e. `MD → ID`).  Each factor is
    /// ~`μt` at a short branch, so the product is ~`(μt)²`; a real-space composition that reaches 0
    /// makes the path UNREACHABLE — a structurally wrong alignment, not a rounding error.
    ///
    /// ⚠⚠ A MEASURED CORRECTION to my first version of this test, and to the TS suite's framing.  I
    /// asserted the real product underflows at `t = 1e-13`; ✔ it does NOT — it is **8.8e-29**, very
    /// comfortably representable.  (The TS cell hedges, "real product MAY underflow"; only the
    /// finiteness of the log product is asserted there.)  ✔ MEASURED, the real product reaches
    /// EXACTLY `0` at `t = 1e-200`, where the log product is a perfectly ordinary `−925.8`.  ⇒ the
    /// test sweeps the whole range and asserts BOTH regimes, so it states what log space buys rather
    /// than what it was assumed to buy.
    ///
    /// ⚠ `t = 1e-200` is not a branch length any chain visits.  The claim it stands in for is about
    /// COMPOSITION: a triad path multiplies many such factors, and the product reaches the underflow
    /// floor long before any single factor does.  Said out loud rather than implied by the fixture.
    #[test]
    fn a_two_branch_product_survives_in_log_space_where_the_real_product_underflows() {
        let mut saw_representable = false;
        let mut saw_underflow = false;
        for &t in &[1.0e-13_f64, 1e-50, 1e-100, 1e-150, 1e-200] {
            let p = compute_tkf_indel_logs(0.08, 0.11, t);
            let joint = build_tkf91_joint_log(&p);
            let cond = build_tkf91_cond_log(&p);

            let log_product = joint[M][I] + cond[D][D];
            assert!(log_product.is_finite(), "at t={t:e} the LOG product is {log_product}");
            assert!(log_product < 0.0, "at t={t:e} the log product is {log_product}, not a log-probability");

            let real_product = joint[M][I].exp() * cond[D][D].exp();
            if real_product > 0.0 {
                saw_representable = true;
                // Where real space CAN hold it, the two agree.
                assert!(
                    (log_product.exp() - real_product).abs() <= 1e-9 * real_product.max(f64::MIN_POSITIVE),
                    "at t={t:e} exp(log product) = {} disagrees with the real product {real_product}",
                    log_product.exp()
                );
            } else {
                saw_underflow = true;
                // ⛔ THE CLAIM: the value is NOT zero — real space simply cannot hold it.
                assert!(
                    log_product > -1.0e4,
                    "at t={t:e} the log product {log_product} is implausibly large in magnitude"
                );
            }
        }
        // ⛔ NON-VACUITY IN BOTH DIRECTIONS: the sweep must cross the floor.  Without the first the
        //    test could be about a range where everything underflows; without the second it never
        //    reaches the regime it exists for.
        assert!(saw_representable, "the sweep never saw a representable real product");
        assert!(saw_underflow, "the sweep never reached the real-space underflow floor");
    }

    /// **An IMPOSSIBLE transition is `−∞` in log space, and stays `−∞` under composition.**
    ///
    /// ⚠ The complement of the test above: log space must distinguish "unrepresentably small" from
    /// "exactly zero", and the second must be ABSORBING.  ⛔ A builder that wrote a large negative
    /// FINITE value for an impossible transition would make it reachable at a long branch — the
    /// opposite failure, and invisible to any tolerance-based comparison.
    #[test]
    fn an_impossible_transition_is_minus_infinity_and_absorbs_under_composition() {
        let p = compute_tkf_indel_logs(0.08, 0.11, 0.3);
        let joint = build_tkf91_joint_log(&p);
        let cond = build_tkf91_cond_log(&p);
        for (mat, name) in [(&joint, "joint"), (&cond, "cond")] {
            let mut impossible = 0usize;
            for i in 0..5 {
                for j in 0..5 {
                    let v = mat[i][j];
                    assert!(!v.is_nan(), "{name}[{i}][{j}] is NaN");
                    assert!(v <= 0.0 || v == f64::NEG_INFINITY, "{name}[{i}][{j}] = {v} is a log-probability > 0");
                    if v == f64::NEG_INFINITY {
                        impossible += 1;
                        // Composition with ANY finite partner stays impossible.
                        assert_eq!(v + cond[M][M], f64::NEG_INFINITY, "{name}[{i}][{j}] did not absorb");
                    }
                }
            }
            // ⛔ NON-VACUITY, PER MATRIX.  ✔ A pooled counter was MEASURED insufficient: replacing the
            //    JOINT's −∞ entries with a large finite −745 (which exponentiates to a subnormal, so it
            //    is still "almost zero") left a pooled check green on the conditional's −∞ entries
            //    alone.  Each matrix must carry its own impossible transition.
            assert!(impossible > 0, "{name} has no impossible transition — a finite stand-in has crept in");
        }
    }

    /// **The JOINT is row-STOCHASTIC; the CONDITIONAL WFST is NOT — and that asymmetry is what
    /// distinguishes the two builders.**
    ///
    /// ⛔⛔ MEASURED, AND THE OPPOSITE OF WHAT I FIRST ASSERTED.  I wrote this test expecting the
    /// CONDITIONAL rows to sum to 1 (a "proper distribution") and the JOINT to carry a sub-unit `κ`
    /// factor.  ✔ It is the other way round: every joint row exponentiates to **1.0**, while the
    /// conditional rows sum to **≈ 1.98** — because the conditional object is a weighted
    /// TRANSDUCER, whose arc weights are conditional odds and are under no obligation to normalise
    /// per row.  ⇒ the claim pinned here is the MEASURED asymmetry.
    ///
    /// ★ Why it is worth pinning: a port that copied one builder into the other, or "fixed" the
    /// conditional by normalising its rows, would still produce finite, negative, plausible
    /// log-matrices — and would silently change every pair-HMM composition that uses them.
    #[test]
    fn the_joint_is_row_stochastic_and_the_conditional_transducer_is_not() {
        let p = compute_tkf_indel_logs(0.08, 0.11, 0.3);
        let joint = build_tkf91_joint_log(&p);
        let cond = build_tkf91_cond_log(&p);
        for i in 0..4 {
            let jm: f64 = joint[i].iter().map(|v| v.exp()).sum();
            assert!((jm - 1.0).abs() < 1e-12, "joint row {i} sums to {jm}, not 1");
            let cm: f64 = cond[i].iter().map(|v| v.exp()).sum();
            assert!(
                cm > 1.0 + 1e-6,
                "conditional row {i} sums to {cm} — it has become a normalised distribution, which \
                 the transducer is not"
            );
            assert!(cm.is_finite(), "conditional row {i} sums to {cm}");
        }
        // The E row absorbs in both (no outgoing arcs).
        assert_eq!(joint[4].iter().map(|v| v.exp()).sum::<f64>(), 0.0, "the joint E row has outgoing mass");
        assert_eq!(cond[4].iter().map(|v| v.exp()).sum::<f64>(), 0.0, "the conditional E row has outgoing mass");
        // ⛔ NON-VACUITY: the two builders must differ ENTRYWISE somewhere, or "one was copied into
        //    the other" is not something this test could detect.
        let differing = (0..5)
            .flat_map(|i| (0..5).map(move |j| (i, j)))
            .filter(|&(i, j)| (joint[i][j] - cond[i][j]).abs() > 1e-9 && joint[i][j].is_finite())
            .count();
        assert!(differing >= 3, "only {differing} finite entries differ between the two builders");
    }
}
