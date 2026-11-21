//! Numerical-stability helpers, mirroring `ts/mathutil.ts`.
//!
//! All log-space arithmetic; the runner stores transition matrices in
//! log space, and the Pair-HMM and Felsenstein DPs accumulate via
//! `log_sum_exp`.  Match the TS implementations bit-for-bit at f64
//! precision (the `NaN` and `±∞` edge cases matter for parity tests).

use crate::numerics::detm::DetMath;

pub type Real = f64;

pub const NEG_INF: Real = f64::NEG_INFINITY;

/// `log(Σᵢ exp(xᵢ))` with the standard max-factor stabilisation.
/// Match `ts/mathutil.ts:41-45`: factor out the max; return `-∞` if
/// all inputs are `-∞`.
#[inline]
pub fn log_sum_exp(arr: &[Real]) -> Real {
    let mut max = NEG_INF;
    for &x in arr {
        if x > max {
            max = x;
        }
    }
    if max == NEG_INF {
        return NEG_INF;
    }
    let mut acc = 0.0;
    for &x in arr {
        acc += (x - max).dexp();
    }
    max + acc.dln()
}

/// `log(exp(a) + exp(b))` without allocating an array.
/// Match `ts/mathutil.ts:69-75`.
#[inline]
pub fn log_add_exp(a: Real, b: Real) -> Real {
    if a == NEG_INF {
        return b;
    }
    if b == NEG_INF {
        return a;
    }
    let (max, min) = if a > b { (a, b) } else { (b, a) };
    max + (min - max).dexp().dln_1p()
}

/// Numerically stable `log(1 - exp(-x))` for `x > 0`.  Two-branch
/// Mächler 2012; boundary at `ln 2`.  Returns `-∞` at `x = 0` and `NaN`
/// for `x < 0`.  Match `ts/mathutil.ts:58-62`.
#[inline]
pub fn log_1m_exp(x: Real) -> Real {
    if x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return NEG_INF;
    }
    if x < std::f64::consts::LN_2 {
        (-(-x).dexp_m1()).dln()
    } else {
        (-(-x).dexp()).dln_1p()
    }
}

/// `φ(x) = e^x − 1 − x`, accurate to a few ULP for EVERY `x`.  Match
/// `ts/mathutil.ts expm1MinusX` operation-for-operation.
///
/// Needed because the TKF91 `γ` numerator is a sum of two `φ`s whose LINEAR terms
/// cancel symbolically (`\secref{tkfgamma}`); evaluating it as `expm1(x) − x` would
/// re-introduce exactly the cancellation the reformulation removes, since
/// `expm1(x) → x` as `x → 0`.
///
/// TWO REPRESENTATIONS OF ONE ANALYTIC FUNCTION, not a clamp and not a truncation:
///   * `|x| ≥ 1` — the direct difference.  `|expm1(x)| / |φ(x)| ≤ 2.4` there, so the
///     subtraction costs at most ~2 ULP.
///   * `|x| < 1` — the Maclaurin series `Σ_{n≥2} xⁿ/n!`, summed until the running
///     term is below the partial sum's own ULP.  No fixed term count and no fitted
///     constant: the series IS the function.
/// The arms agree to ≤ 6e-16 RELATIVE throughout the overlap (pinned by
/// `expm1_minus_x_arms_agree_at_the_crossover`), so the crossover introduces no step
/// — unlike a Taylor *cliff*, which switches to an expression that is only
/// `O(x²)`-accurate and therefore changes the ANSWER discontinuously.
#[inline]
pub fn exp_m1_minus_x(x: Real) -> Real {
    if x.abs() >= 1.0 {
        return x.dexp_m1() - x;
    }
    // Σ_{n≥2} xⁿ/n!, built as term_{n+1} = term_n · x/(n+1) from term_2 = x²/2.
    let mut term = x * x / 2.0;
    let mut sum = term;
    let mut n = 3.0;
    for _ in 0..40 {
        term *= x / n;
        if term == 0.0 || term.abs() < sum.abs() * 1e-17 {
            break;
        }
        sum += term;
        n += 1.0;
    }
    sum
}

/// `log 2F1(a, b; c; z)` for NON-POSITIVE-integer `a, b` (a terminating series) in
/// log space.  Port of `ts/mathutil.ts logHypergeom2F1` — the gap-probability
/// hypergeometric.  The caller guarantees `a ≤ 0`, `b ≤ 0`, `c ≥ 1`.
#[inline]
pub fn log_hypergeom_2f1(a: i64, b: i64, c: i64, z: Real) -> Real {
    let max_k = (-a).min(-b);
    let log_z = z.dln();
    let (mut poch_a, mut poch_b, mut poch_c, mut kfact, mut powz) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut terms: Vec<Real> = Vec::with_capacity((max_k.max(0) + 1) as usize);
    terms.push(0.0); // k = 0 term (all logs are 0)
    let mut k = 1i64;
    while k <= max_k {
        poch_a += ((1 - a - k) as f64).dln();
        poch_b += ((1 - k - b) as f64).dln();
        poch_c += ((c + k - 1) as f64).dln();
        kfact += (k as f64).dln();
        powz += log_z;
        terms.push(powz + poch_a + poch_b - poch_c - kfact);
        k += 1;
    }
    log_sum_exp(&terms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_hypergeom_2f1_basic() {
        // 2F1(0,·;·;z) = 1 ⇒ log = 0.
        assert!((log_hypergeom_2f1(0, -3, 2, 0.4)).abs() < 1e-15);
        // 2F1(-1,-1;1;z) = 1 + z  (single non-trivial term).
        let z = 0.37;
        assert!((log_hypergeom_2f1(-1, -1, 1, z) - (1.0 + z).dln()).abs() < 1e-14);
    }

    #[test]
    fn log_sum_exp_basic() {
        assert!((log_sum_exp(&[0.0, 0.0]) - std::f64::consts::LN_2).abs() < 1e-15);
        assert!((log_sum_exp(&[1000.0, 1000.0]) - (1000.0 + std::f64::consts::LN_2)).abs() < 1e-12);
        assert!(log_sum_exp(&[NEG_INF, NEG_INF]).is_infinite() && log_sum_exp(&[NEG_INF, NEG_INF]) < 0.0);
        assert_eq!(log_sum_exp(&[NEG_INF, 0.0]), 0.0);
    }

    #[test]
    fn log_add_exp_basic() {
        assert!((log_add_exp(0.0, 0.0) - std::f64::consts::LN_2).abs() < 1e-15);
        assert_eq!(log_add_exp(NEG_INF, 1.5), 1.5);
        assert_eq!(log_add_exp(1.5, NEG_INF), 1.5);
    }

    #[test]
    fn log_1m_exp_basic() {
        assert!((log_1m_exp(1.0) - (1.0_f64 - (-1.0_f64).dexp()).dln()).abs() < 1e-15);
        assert!(log_1m_exp(0.0).is_infinite() && log_1m_exp(0.0) < 0.0);
        assert!(log_1m_exp(-1.0).is_nan());
    }

    /// The two `exp_m1_minus_x` representations must agree THROUGHOUT the overlap, so the
    /// `|x| = 1` switch introduces no step in the answer.  This is what distinguishes a
    /// change of representation from a Taylor CLIFF (the thing #193 removed): a cliff's
    /// arms disagree by `O(x²)`, which is a discontinuity in the value.
    #[test]
    fn expm1_minus_x_arms_agree_at_the_crossover() {
        // Re-derive the far arm explicitly so the test does not just call the function twice.
        let direct = |x: f64| x.dexp_m1() - x;
        for &x in &[
            1.0, -1.0, 0.9999999, -0.9999999, 1.0000001, -1.0000001, 0.9, -0.9, 1.1, -1.1,
        ] {
            let got = exp_m1_minus_x(x);
            let rel = (got - direct(x)).abs() / direct(x).abs();
            assert!(
                rel < 1e-14,
                "arms disagree at x={x}: series/far={got:e} vs direct={:e} (rel {rel:e})",
                direct(x)
            );
        }
    }

    /// `exp_m1_minus_x` must beat the naive `expm1(x) − x` for SMALL `x` — the whole reason
    /// it exists.  Reference: `x²/2 · (1 + x/3)` is itself accurate to `O(x²)` relative at
    /// `|x| ≤ 1e-5`, which is ample to expose a cancelling implementation.
    #[test]
    fn expm1_minus_x_is_cancellation_free_where_the_naive_form_is_not() {
        for &x in &[1e-5, -1e-5, 1e-8, -1e-8, 1e-11, -1e-11] {
            let reference = x * x / 2.0 * (1.0 + x / 3.0);
            let good = (exp_m1_minus_x(x) - reference).abs() / reference.abs();
            assert!(good < 1e-10, "series arm inaccurate at x={x}: rel {good:e}");
        }
        // And the naive form really is the thing being avoided: at x = 1e-11 it is
        // catastrophically wrong (its relative error is ~2·eps/|x| ≈ 4e-5), so a future
        // "simplification" back to `expm1(x) - x` fails this assertion loudly.
        let x = 1e-11;
        let reference = x * x / 2.0 * (1.0 + x / 3.0);
        let naive_rel = ((x.dexp_m1() - x) - reference).abs() / reference.abs();
        assert!(
            naive_rel > 1e-6,
            "the naive expm1(x)-x is supposed to be badly wrong at x={x} (rel {naive_rel:e}); \
             if it is not, this guard has gone vacuous"
        );
    }

    /// `φ(0) = 0` exactly, and `φ ≥ 0` everywhere (the property that makes the TKF91 `γ`
    /// numerator a sum of NON-NEGATIVE terms, i.e. cancellation-free).
    #[test]
    fn expm1_minus_x_is_zero_at_zero_and_never_negative() {
        assert_eq!(exp_m1_minus_x(0.0), 0.0);
        for k in -60..60 {
            let x = (k as f64) * 0.25;
            assert!(
                exp_m1_minus_x(x) >= 0.0,
                "phi({x}) = {} is negative",
                exp_m1_minus_x(x)
            );
        }
    }
}
