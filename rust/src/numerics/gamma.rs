//! Yang-1994 discretised-Γ rate categories + the special functions they need — bit-faithful ports of
//! `ts/substmodels/gamma.ts` (`logGamma` Lanczos, `regularizedLowerIncompleteGamma` NR §6.2 `gammp`,
//! its inverse by bisection, `yangGammaRates`).  All transcendentals (`ln`/`exp`/`sin`) are the same
//! wasm `libm` `detmath` binds on the TS side, so under WASM these are byte-identical to the TS values;
//! the +Γ likelihood parity gate confirms it.

use crate::numerics::detm::DetMath;
use std::f64::consts::PI;

/// Port of `logGamma` (ts/substmodels/gamma.ts:41): Lanczos approximation (g=7), reflection for z<0.5.
pub fn log_gamma(z: f64) -> f64 {
    const P: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];
    const G: f64 = 7.0;
    if z < 0.5 {
        // Reflection: Γ(z)Γ(1−z) = π / sin(πz).
        return (PI / (PI * z).dsin()).dln() - log_gamma(1.0 - z);
    }
    let z = z - 1.0;
    let mut x = P[0];
    for i in 1..9 {
        x += P[i] / (z + i as f64);
    }
    let t = z + G + 0.5;
    0.5 * (2.0 * PI).dln() + (z + 0.5) * t.dln() - t + x.dln()
}

/// Port of `regularizedLowerIncompleteGamma` (gamma.ts:62): `P(a,x)=γ(a,x)/Γ(a)`, series for `x<a+1`,
/// Lentz continued fraction for `x≥a+1` (NR §6.2 `gammp`).  Caller ensures `a>0`, `x≥0`.
pub fn reg_lower_inc_gamma(a: f64, x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let gln = log_gamma(a);
    if x < a + 1.0 {
        // Series.
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut term = sum;
        for _ in 1..=200 {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() < sum.abs() * 1e-15 {
                return sum * (-x + a * x.dln() - gln).dexp();
            }
        }
        sum * (-x + a * x.dln() - gln).dexp()
    } else {
        // Continued fraction (Lentz's method).
        const FPMIN: f64 = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / FPMIN;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=200 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = b + an / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-15 {
                break;
            }
        }
        1.0 - h * (-x + a * x.dln() - gln).dexp()
    }
}

/// Port of `inverseRegularizedLowerIncompleteGamma` (gamma.ts): find `x≥0` with `P(a,x)=p`, by a
/// GEOMETRIC bracket (double up, then halve down) and a RELATIVE stop condition.
///
/// The stop condition is relative — `hi − lo < 1e-14·lo` — and the bracket is geometric, because
/// the root behaves like `(p·a·Γ(a))^{1/a}` and so spans the whole exponent range as `a → 0`:
/// at `a = 0.02, p = 0.0625` it is `1.2e-58`.  The previous ABSOLUTE condition
/// `hi − lo < 1e-14·(1 + |mid|)` was satisfied the moment the bracket was narrower than ~1e-14 in
/// absolute terms, so for any root far below that it returned the bracket MIDPOINT — and since
/// `lo` started at 0, the first `p` values of a `yang_gamma_rates` grid all returned the SAME
/// number (`yang_gamma_rates(8, 0.02)` gave FOUR bit-identical rates where the true values span
/// `1.2e-58 … 2.2e-16`).  The 80-iteration cap was equally binding: arithmetic bisection of
/// `[0, 1]` bottoms out at `2⁻⁸⁰ ≈ 8e-25`, so no iteration count could have reached `1e-58`.
///
/// Halving `hi` until `P(a, lo) < p` makes the initial bracket ratio exactly 2, after which
/// ARITHMETIC bisection is already relative (each step halves `(hi−lo)/lo`), so ~47 of the 80
/// iterations suffice at any `a`.  Uniformly accurate through `a → 0` with no threshold and no
/// fitted constant: measured ≤ 4.8e-14 RELATIVE for every `(α, K)` with `α ∈ [0.01, 5]`, against
/// 60-digit mpmath (see doc/findings/tkf91-gamma-reformulation-2026-11-20.md).  The residual
/// `1/a` growth is inherent to the inverse problem — `P ∝ xᵃ` means `rel(x) = rel(P)/a` — and is
/// bounded by `reg_lower_inc_gamma`'s own `1e-15` convergence test, not by this bracket.
///
/// If the root genuinely underflows (`a` ≲ 0.0035, where the smallest quantile is below
/// `f64::MIN_POSITIVE`), `lo` halves to 0 and the relative condition cannot fire; the bounded loop
/// then returns a denormal or 0, which IS the correctly-rounded answer there.
pub fn inv_reg_lower_inc_gamma(a: f64, p: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    // Bracket geometrically: grow `hi` until it is above the root, then shrink `lo` below it.
    let mut hi = (2.0 * a).max(1.0);
    while reg_lower_inc_gamma(a, hi) < p {
        hi *= 2.0;
    }
    let mut lo = hi;
    while reg_lower_inc_gamma(a, lo) >= p {
        hi = lo;
        lo *= 0.5;
    }
    // Now `P(a,lo) < p ≤ P(a,hi)` with `hi == 2·lo`.
    for _ in 0..80 {
        if hi - lo < 1e-14 * lo {
            break;
        }
        let mid = 0.5 * (lo + hi);
        if reg_lower_inc_gamma(a, mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Port of `yangGammaRates` (gamma.ts:138): K equal-area median-quantile rates of Γ(α,1/α) (mean 1),
/// renormalised to arithmetic mean exactly 1.  K=1 ⇒ `[1.0]`.
pub fn yang_gamma_rates(k: usize, alpha: f64) -> Vec<f64> {
    if k == 1 {
        return vec![1.0];
    }
    let mut rates = vec![0.0f64; k];
    for (kk, r) in rates.iter_mut().enumerate() {
        let p = (kk as f64 + 0.5) / k as f64;
        let std_q = inv_reg_lower_inc_gamma(alpha, p);
        *r = std_q / alpha;
    }
    let mean: f64 = rates.iter().sum::<f64>() / k as f64;
    rates.iter().map(|&r| r / mean).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #194 drift guard, ORACLE-FREE.  From the series
    /// `γ(a,x) = Σ_{n≥0} (−1)ⁿ x^{a+n}/(n!(a+n))` the regularised function is
    /// `P(a,x) = xᵃ/Γ(a+1) · (1 − a·x/(a+1) + O(x²))`, so inverting and substituting once gives
    ///
    ///   `x₀ = (p·Γ(a+1))^(1/a)`,   `x ≈ x₀·(1 + x₀/(a+1)) + O(x²)`
    ///
    /// which shares NO code with the bisection (no `reg_lower_inc_gamma`, no bracketing) — an
    /// independent reference available right here in Rust, with no mpmath and no frozen fixture.
    ///
    /// Verified against 150-digit mpmath at exactly these five points: the refined reference
    /// matches the true quantile to 3.1e-61, 3.7e-61, 2.9e-37, 4.3e-61 and 3.3e-19 respectively,
    /// i.e. ~1e8 × tighter than the assertion below.  (The UNREFINED `x₀` would only be good to
    /// 5.1e-10 at `a = 0.1`, which is why the second term is carried.)  Restricted to `a ≤ 0.1`
    /// because the `O(x²)` truncation grows with `a` — 3.5e-10 at `a = 0.2`, 8.7e-05 at `a = 0.5`
    /// — and `a ≤ 0.1` is precisely the regime #194 broke.
    #[test]
    fn inv_reg_lower_inc_gamma_is_relatively_accurate_at_small_a() {
        for &(a, p) in &[
            (0.02_f64, 0.0625_f64),
            (0.02, 0.1875),
            (0.05, 0.125),
            (0.01, 0.25),
            (0.1, 0.125),
        ] {
            let x0 = ((p.dln() + log_gamma(a + 1.0)) / a).dexp();
            let reference = x0 * (1.0 + x0 / (a + 1.0));
            let got = inv_reg_lower_inc_gamma(a, p);
            let rel = (got - reference).abs() / reference.abs();
            assert!(
                rel < 1e-11,
                "inv_reg_lower_inc_gamma({a}, {p}) = {got:e} but the small-x series says \
                 {reference:e} (rel {rel:e}).  An ABSOLUTE bracket tolerance returns the bracket \
                 MIDPOINT for any root far below it — that is defect #194."
            );
        }
    }

    /// The structural property an ABSOLUTE stop condition destroys, and the one that needs no
    /// reference value at all: `yang_gamma_rates` reads quantiles at STRICTLY INCREASING `p`, so
    /// the rates must be STRICTLY INCREASING.  Pre-fix, `yang_gamma_rates(8, 0.02)` returned FOUR
    /// BIT-IDENTICAL values (1.2261815731969394e-12) for `r[0..3]` where the truth spans
    /// 1.2e-58 … 2.2e-16, so this assertion fails on the old code by equality alone.
    #[test]
    fn yang_gamma_rates_are_strictly_increasing_even_at_small_alpha() {
        for &alpha in &[0.01_f64, 0.02, 0.05, 0.1, 0.5, 1.0, 2.0] {
            for &k in &[2_usize, 4, 8] {
                let r = yang_gamma_rates(k, alpha);
                for i in 1..k {
                    assert!(
                        r[i] > r[i - 1],
                        "yang_gamma_rates({k}, {alpha}) is not strictly increasing at index {i}: \
                         r[{}]={:e} r[{i}]={:e} (equal neighbours are the #194 signature)",
                        i - 1,
                        r[i - 1],
                        r[i]
                    );
                }
                // Mean exactly 1 by construction — the renormalisation must survive the fix.
                let mean: f64 = r.iter().sum::<f64>() / k as f64;
                assert!(
                    (mean - 1.0).abs() < 1e-14,
                    "yang_gamma_rates({k}, {alpha}) mean {mean} != 1"
                );
            }
        }
        // K=1 stays the exact degenerate case (an `Exact`-bound golden cell depends on it).
        assert_eq!(yang_gamma_rates(1, 0.37), vec![1.0]);
    }

    /// The small-α rates must actually REACH the tiny magnitudes — a guard that only checked
    /// ordering could be satisfied by eight barely-separated values near the old 1.2e-12 plateau.
    #[test]
    fn yang_gamma_rates_span_the_true_orders_of_magnitude_at_small_alpha() {
        let r = yang_gamma_rates(8, 0.02);
        assert!(
            r[0] < 1e-50,
            "r[0] = {:e} for (K=8, alpha=0.02); the true smallest rate is ~1.2e-58, and the \
             pre-fix plateau was 1.2e-12",
            r[0]
        );
        assert!(r[3] < 1e-14, "r[3] = {:e}, true ~2.2e-16", r[3]);
        assert!(r[7] > 1.0, "r[7] = {:e}, true ~7.99", r[7]);
    }
}
