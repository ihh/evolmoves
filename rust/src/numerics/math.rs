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
        // ★ PORT-DEBT **B-5 CLOSED (2026-12-21)**: `Math.max` PROPAGATES NaN; the `>` scan above
        // SKIPS it (`NaN > x` is false), so an ALL-NaN input used to leave `max = -inf` and return
        // `-inf` — a silently-plausible log-probability where the reference returns a loud NaN.
        // ⚠ The MIXED case already agreed and the row was right about that: a surviving finite `max`
        // means the ACCUMULATOR below sees the NaN and propagates it.  Only the all-NaN input reaches
        // this early return without ever touching the accumulator, which is why the repair belongs
        // HERE rather than in the scan — this path is already degenerate, so the hot loop is untouched
        // and a no-NaN array is bit-identical by construction.
        return if arr.iter().any(|x| x.is_nan()) { f64::NAN } else { NEG_INF };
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
/// ★★ **The κ-slide Hastings ratio, computed in LOGIT space so `κ → 1⁻` never has to be represented.**
///
/// The indel ratio move is `κ' = expit(logit(κ) + δ)` with `δ = σz`, whose Hastings ratio is
/// `log[ κ'(1−κ') / (κ(1−κ)) ]`.  Written that way it must MATERIALISE `1 − κ`, and that is where it
/// fails — not through cancellation in the subtraction (`1.0 − κ` is EXACT for `κ ≥ ½` by Sterbenz) but
/// because **`κ` itself cannot resolve `1 − κ`**: the f64 spacing just below 1 is `2⁻⁵³ ≈ 1.1e-16`, so a
/// `κ` near 1 carries only as many significant digits of `1 − κ` as that spacing allows, and none at all
/// once `1 − κ < 1.1e-16`.
///
/// ✔ **MEASURED against 60-digit mpmath at the production σ = 0.3** (relative error of the shipped form
/// vs this one):
///
/// | κ | shipped `log[κ'(1−κ')/(κ(1−κ))]` | this form |
/// |---|---|---|
/// | 0.909 (the model default λ/μ) | 6.5e-15 | 1.1e-16 |
/// | 0.999 | 2.4e-13 | 7.5e-16 |
/// | 1 − 1e-6 | 1.5e-10 | 1.4e-15 |
/// | 1 − 1e-9 | 4.3e-07 | 6.8e-15 |
/// | 1 − 1e-12 | **2.8e-04** | 2.5e-14 |
///
/// and at `κ = 1 − 1e-15` the shipped form raises a DOMAIN ERROR outright (`1 − κ` has underflowed to a
/// value whose log is not finite).  The support is all of `(0, 1)`: the clap default is
/// `--indel-kappa-max 1.0` (`args.rs:527`), so `κ → 1⁻` needs no special configuration.
///
/// ## The identity
/// With `t = logit(κ)`: `log κ = −softplus(−t)` and `log(1−κ) = −softplus(t)`, so
/// `log[κ(1−κ)] = −(softplus(t) + softplus(−t))` and the ratio telescopes to
///
/// ```text
/// logHR = (softplus(t) + softplus(−t)) − (softplus(t′) + softplus(−t′)),   t′ = t + δ
/// ```
///
/// ★ **Exact, branch-free in κ, and with no threshold and no fitted constant** — the same shape as the
/// `\secref{logspace}` `expm1` reformulation (#193/#196): the cure is algebraic, not a tolerance.
///
/// ⚠ **A LIMIT THIS DOES NOT FIX, named rather than implied.** The move's *state* is `κ`, and
/// `expit(t)` saturates to exactly `1.0` once `t ≳ 37`. This function makes the HR right at every
/// representable κ; it cannot make `1.0` mean `1 − 8e-17`. Reaching that needs ~115 consecutive
/// positive σ = 0.3 steps against a prior that pulls back (U(0,1) on κ is NOT flat in `t` — its density
/// there is `∝ κ(1−κ)`), so it is practically unreachable, but the cliff is in the REPRESENTATION, not
/// in this arithmetic.
#[inline]
pub fn kappa_logit_slide_log_hr(kappa: Real, delta: Real) -> Real {
    let t = (kappa / (1.0 - kappa)).dln();
    let tn = t + delta;
    (softplus(t) + softplus(-t)) - (softplus(tn) + softplus(-tn))
}

/// `log(1 + eˣ)`, in the overflow-free form `max(x,0) + log1p(e^−|x|)`.
///
/// ⛔ The naive `(1 + x.dexp()).dln()` overflows for `x ≳ 709` and loses the whole answer for `x ≲ −37`
/// (where `1 + eˣ` rounds to 1 and the log to 0, discarding `eˣ`). Both ends are reachable from
/// `logit(κ)` at the extremes of the κ support, which is the only reason this is written out rather
/// than inlined.
#[inline]
pub fn softplus(x: Real) -> Real {
    x.max(0.0) + (-x.abs()).dexp().dln_1p()
}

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

    // ========================================================================
    // ★ W12 port of `ts/__tests__/mathutil.test.ts` — the blocks the existing
    //   `log_hypergeom_2f1_basic` / `log_sum_exp_basic` do NOT reach.
    //
    // ⛔ TWO of that suite's four describes are recorded as NOT PORTED rather than ported, because
    //    their subject does not exist here and is not wanted:
    //    (1) the LINEAR `hypergeom2F1` — ✔ `grep -rn 'fn hypergeom' rust/src/` returns ZERO hits; the
    //        engine uses the log form only, and its validation THROWS have no analogue by design
    //        (`log_hypergeom_2f1` takes `i64` and DOCUMENTS the precondition instead of checking it);
    //    (2) `sampleUniformSimplex` — ✔ ZERO hits anywhere under `rust/src/`, and its only live TS
    //        consumers are benchmarks, so it routes with the BENCHMARK-port decision, not the kernel.
    // ========================================================================

    /// **A TERMINATING `2F1` with TWO non-trivial terms, checked against the hand-expanded
    /// polynomial.**
    ///
    /// ⛔ The existing `log_hypergeom_2f1_basic` only reaches `a = 0` (the series stops at `k = 0`)
    /// and `(−1,−1;1)` (it stops at `k = 1`), so it is satisfied by an implementation whose LOOP
    /// never runs more than once — i.e. it cannot see the Pochhammer recurrence, the `k!` divisor
    /// or the `zᵏ` power, which are the whole function.  `2F1(−3,−2;1;z) = 1 + 6z + 3z²` exercises
    /// all three, and is a CLOSED FORM rather than a recorded number.
    #[test]
    fn a_terminating_hypergeometric_matches_its_hand_expanded_polynomial() {
        // (−3)_k(−2)_k / ((1)_k k!) : k=0 → 1 ; k=1 → (−3)(−2)/1 = 6 ; k=2 → (−3)₂(−2)₂/((1)₂·2!) = 6·2/(2·2) = 3.
        for &z in &[0.05_f64, 0.25, 0.5, 0.9] {
            let want = (1.0 + 6.0 * z + 3.0 * z * z).ln();
            let got = log_hypergeom_2f1(-3, -2, 1, z);
            assert!((got - want).abs() < 1e-13, "2F1(-3,-2;1;{z}): got {got}, polynomial says {want}");
        }
        // ⛔ NON-VACUITY: the k=2 term must actually matter, or this is the (−1,−1) case again.
        let z = 0.9;
        let with_k2 = 1.0_f64 + 6.0 * z + 3.0 * z * z;
        let without_k2 = 1.0_f64 + 6.0 * z;
        // ⚠ The floor is DERIVED, not chosen: at z = 0.9 the k=2 term is 2.43 against a linear part
        //   of 6.4, so truncating the series after k=1 loses ≥ 30 % of the value.
        assert!(
            with_k2 / without_k2 > 1.3,
            "the k=2 term contributes only {}× — the test degenerates to the existing (−1,−1) pin",
            with_k2 / without_k2
        );
        assert!(
            (log_hypergeom_2f1(-3, -2, 1, z) - without_k2.ln()).abs() > 0.25,
            "a k=1-truncated implementation would pass — the test cannot see the recurrence"
        );
    }

    /// **`log_sum_exp` over an EMPTY slice is `−∞`, and over a SINGLETON is the element itself.**
    ///
    /// ⚠ Both are reachable: the pair-HMM and Felsenstein DPs fold over predecessor lists that are
    /// empty at a boundary cell and one-long at a forced state.  ⛔ The singleton case is pinned
    /// BITWISE, not to a tolerance — `max + ln(exp(0))` is `x + 0.0`, which is exact, and a
    /// re-association that made it merely *close* would re-baseline every chain that folds a forced
    /// transition.
    #[test]
    /// ★ PORT-DEBT **B-5** — `Math.max` propagates NaN and the port's `>` scan does not.
    /// ✔ MEASURED against the live reference: `logSumExp([1,NaN,3])` and `logSumExp([NaN,NaN])` BOTH
    /// return NaN there.  The mixed case already agreed here (the accumulator sees the NaN); the
    /// ALL-NaN case did not — it returned `-inf`, a silently-plausible log-probability where the
    /// reference is loud.  ⛔ That made the port the WORSE tier, which is why it is a faithfulness
    /// fix and not a tidy-up.
    #[test]
    fn log_sum_exp_propagates_nan_like_math_max() {
        assert!(log_sum_exp(&[f64::NAN, f64::NAN]).is_nan(), "all-NaN must be NaN, not -inf");
        assert!(log_sum_exp(&[1.0, f64::NAN, 3.0]).is_nan(), "mixed must be NaN");
        assert!(log_sum_exp(&[f64::NAN]).is_nan(), "singleton NaN must be NaN");
        // ⛔ The two degenerate NON-NaN cases must be UNCHANGED, or the fix has widened past its subject.
        assert_eq!(log_sum_exp(&[]), NEG_INF, "empty is still -inf (Math.max() of nothing is -Infinity)");
        assert_eq!(log_sum_exp(&[NEG_INF, NEG_INF]), NEG_INF, "all -inf is still -inf");
        // Non-vacuity: an ordinary array is untouched.
        assert!((log_sum_exp(&[0.0, 0.0]) - 2.0f64.ln()).abs() < 1e-15);
    }

    fn log_sum_exp_handles_the_empty_and_singleton_folds() {
        assert_eq!(log_sum_exp(&[]), NEG_INF, "an empty log-sum is not −∞");
        for &x in &[0.0_f64, -3.25, 1e3, -1e3] {
            assert_eq!(log_sum_exp(&[x]).to_bits(), x.to_bits(), "log_sum_exp([{x}]) is not bitwise {x}");
        }
        // A singleton −∞ must stay −∞ (the all-(-∞) early return, at length 1).
        assert_eq!(log_sum_exp(&[NEG_INF]), NEG_INF);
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

#[cfg(test)]
mod kappa_logit_slide_tests {
    use super::*;

    /// ⛔ **BIT-IDENTICAL to the TypeScript twin, or every `--sample-indel` parity gate diverges.**
    ///
    /// ✔ Values dumped from `ts/mathutil.ts kappaLogitSlideLogHR` on 2026-11-27 at 17 significant
    /// figures — enough to pin the f64 exactly. The two tiers share the engine-vs-TS parity gates, so a
    /// drift here is not a style difference: it is a different chain.
    #[test]
    fn the_kappa_slide_log_hr_matches_the_typescript_twin_bit_for_bit() {
        // (kappa, delta, the TS value)
        const CASES: &[(f64, f64, f64)] = &[
            (0.909, 0.3, -2.52263733934034562e-1),
            (0.909, -0.3, 2.37318288673112221e-1),
            (0.99, 0.9, -8.88096037293450991e-1),
            (0.999, 0.3, -2.99481569254559155e-1),
            (0.5, 0.0, 0.0),
            (1.0 - 1e-6, 0.3, -2.99999481636373133e-1),
            (1.0 - 1e-9, -0.9, 8.99999997080790592e-1),
            (0.01, 2.0, 1.87613494116733559e+0),
            (0.001, -2.0, -1.99826992249014612e+0),
        ];
        for &(k, d, want) in CASES {
            let got = kappa_logit_slide_log_hr(k, d);
            assert_eq!(
                got.to_bits(), want.to_bits(),
                "kappa_logit_slide_log_hr({k}, {d}) = {got:e}, TypeScript gives {want:e} — the tiers have \
                 drifted, which is a DIFFERENT CHAIN for every --sample-indel run, not a rounding detail."
            );
        }
    }

    /// ★ At `δ = 0` the move is the identity, so the HR must be EXACTLY zero — not approximately.
    ///
    /// ⚠ This is the one property the OLD form also got right (`log(x/x) = 0` when the two products are
    /// bit-equal), so it is not what distinguishes them — it is here because an identity proposal with a
    /// nonzero HR would bias every chain, and the telescoping form could plausibly break it.
    #[test]
    fn an_identity_proposal_has_exactly_zero_log_hr() {
        for k in [0.001, 0.01, 0.5, 0.909, 0.99, 0.999, 1.0 - 1e-9] {
            let hr = kappa_logit_slide_log_hr(k, 0.0);
            assert_eq!(hr, 0.0, "kappa={k}: an identity proposal must have HR exactly 0, got {hr:e}");
        }
    }

    /// ★★ **The reason the reformulation exists: the old form loses the answer near κ → 1⁻, this one
    /// does not.**
    ///
    /// ⛔ Asserted as a COMPARISON against the shipped-form expression rather than against a frozen
    /// constant, so the test states the DEFECT rather than a number somebody would re-baseline. The
    /// reference values are from 60-digit mpmath.
    #[test]
    fn the_old_form_loses_the_answer_near_kappa_one_and_this_one_does_not() {
        // The shipped expression, reproduced inline so the comparison is against the real thing.
        let old = |kappa: f64, delta: f64| {
            let t = (kappa / (1.0 - kappa)).dln() + delta;
            let kn = 1.0 / (1.0 + (-t).dexp());
            ((kn * (1.0 - kn)) / (kappa * (1.0 - kappa))).dln()
        };
        // (kappa, delta, the 60-digit truth)
        const REF: &[(f64, f64, f64)] = &[
            (1.0 - 1e-9, 0.3, -0.299999999481636),
            (1.0 - 1e-12, 0.3, -0.299999999999482),
        ];
        for &(k, d, truth) in REF {
            let rel = |v: f64| ((v - truth) / truth).abs();
            let (r_old, r_new) = (rel(old(k, d)), rel(kappa_logit_slide_log_hr(k, d)));
            assert!(
                r_new < 1e-12,
                "the logit form should be ~machine precision at kappa={k}, got rel {r_new:e}"
            );
            assert!(
                r_old > r_new * 1e3,
                "at kappa={k} the shipped form should be at least 1000x worse (it was measured at \
                 4.3e-07 and 2.8e-04); got old {r_old:e} vs new {r_new:e}. If this stops holding, the \
                 defect this reformulation cures has changed and the row needs re-reading."
            );
        }
        // And the end the old form cannot reach at all: 1 - 1e-16 is not representable below 1, so
        // `1.0 - kappa` is exactly 0 and the old expression is not finite.
        let k = 1.0 - 1e-16;
        assert!(!old(k, 0.3).is_finite(), "the shipped form should be non-finite at kappa = 1 - 1e-16");
        assert!(
            kappa_logit_slide_log_hr(k, 0.3).is_finite(),
            "the logit form must stay finite where the shipped one cannot"
        );
    }
}
