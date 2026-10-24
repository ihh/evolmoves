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

/// Port of `inverseRegularizedLowerIncompleteGamma` (gamma.ts:107): find `x≥0` with `P(a,x)=p`, by a
/// geometric bracket then 80-iter bisection (abs tol `1e-14·(1+|mid|)`).
pub fn inv_reg_lower_inc_gamma(a: f64, p: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    let mut lo = 0.0f64;
    let mut hi = (2.0 * a).max(1.0);
    while reg_lower_inc_gamma(a, hi) < p {
        hi *= 2.0;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if hi - lo < 1e-14 * (1.0 + mid.abs()) {
            return mid;
        }
        let p_mid = reg_lower_inc_gamma(a, mid);
        if p_mid < p {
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
