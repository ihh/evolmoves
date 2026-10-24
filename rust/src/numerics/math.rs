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
}
