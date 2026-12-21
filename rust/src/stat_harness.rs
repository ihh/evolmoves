//! ★★ **The W5 statistical-gate harness** — the shared reference machinery for the
//! parameter-RECOVERY family (`_stat_*_db` / `_stat_*_prior`).
//!
//! ⛔ **TEST-ONLY, and extracted BEFORE a third copy existed.**  `models/codon.rs`
//! (`omega_recovery_tests`) and `models/raser.rs` (`nu_recovery_tests`) each carried their own
//! Lanczos `ln Γ`, their own Riemann grid, their own interpolated quantile and their own
//! tolerance loop — the same five functions, twice.  ~18 further W5 rows share that shape, so a
//! third copy would have made this a duplicated derivation of the kind the port already tracks as
//! debt (register rows A-1, A-2).
//!
//! ## What a recovery gate asserts, and why it is built this way
//!
//! A sampled scalar's MARGINAL under the chain must match its posterior.  Three decisions here are
//! load-bearing and were each measured rather than assumed:
//!
//! 1. **The reference is a mesh of the REAL posterior**, with the truncated tail ASSERTED negligible
//!    — not the TypeScript suites' trick of driving the chain against a linear interpolant of the
//!    grid.  That trick makes the comparison exact at any resolution, but it tests the move against a
//!    SURROGATE likelihood.  Rust has no seam for substituting the target, and the real-posterior
//!    comparison is the stronger claim anyway.
//! 2. **The quantile interpolates the CDF across the cell, ANCHORED AT CELL EDGES.**  ✔ MEASURED: the
//!    step form (first grid point whose CDF clears the target) quantises the answer to the cell
//!    width, which on a typical posterior here was **0.18·sd** and appeared as a systematic median
//!    offset on ALL five probe seeds — a grid artefact I first read as a chain defect.
//!
//!    ⛔⛔ **AND MY FIRST FIX WAS ITSELF WRONG, by exactly half a cell.**  Interpolating between
//!    MIDPOINTS is the natural-looking form and is a REGRESSION under a midpoint rule: measured
//!    worse than the step form at every mesh size (ratios 0.97 / 0.96 / 0.47 / 0.68 / 0.53 at
//!    n = 60 … 4000).  Edge-anchored is **54 / 227 / 179 / 1529 / 577** better.  ★ The decisive
//!    confirmation came from converting the two already-shipped users: every reference quantile moved
//!    by EXACTLY `dx/2` — 0.005 on a 0.01 mesh (ν) and 0.002 on a 0.004 mesh (ω) — which is the
//!    half-cell the midpoint anchoring was displacing them by, in both files independently.
//! 3. **`ln Γ` is written out here, not taken from `numerics::gamma`.**  A reference that called the
//!    engine's own special function could not catch a defect in it.

/// Lanczos `ln Γ(x)` for `x > 0`, independent of `crate::numerics::gamma` by design (see the module
/// doc).
///
/// ⛔ **`x > 0` is a PRECONDITION, asserted, and the assertion is there because I got this wrong.**
/// The reflection branch is `ln(π / sin(πx)) − ln Γ(1−x)`, which is correct on `0 < x < 0.5` where
/// `sin(πx) > 0` — and returns **NaN** for `x < 0`, where `sin(πx)` can be negative and `Γ` itself
/// is negative on half the intervals.  ✔ My first test case was `ln Γ(−0.5)`, which silently produced
/// NaN rather than `ln|Γ(−0.5)| = ln(2√π)`.  A density shape is always positive, so the fix is to
/// REFUSE the input rather than to grow a `ln|Γ|` branch nothing calls.
pub(crate) fn ln_gamma(x: f64) -> f64 {
    assert!(x > 0.0, "ln_gamma: x must be positive (got {x}); the reflection branch is NaN for x < 0");
    const G: [f64; 9] = [
        0.999_999_999_999_809_93, 676.520_368_121_885_1, -1259.139_216_722_402_8,
        771.323_428_777_653_1, -176.615_029_162_140_6, 12.507_343_278_686_905,
        -0.138_571_095_265_720_12, 9.984_369_578_019_572e-6, 1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = G[0];
    let t = x + 7.5;
    for (i, &g) in G.iter().enumerate().skip(1) {
        a += g / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// `log Γ(x; shape, rate)` — the rate parameterisation, matching the engine's priors.
pub(crate) fn log_gamma_density(x: f64, shape: f64, rate: f64) -> f64 {
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    shape * rate.ln() - ln_gamma(shape) + (shape - 1.0) * x.ln() - rate * x
}

/// A summarised Riemann reference posterior.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GridRef {
    pub mean: f64,
    pub sd: f64,
    pub q25: f64,
    pub q50: f64,
    pub q75: f64,
    /// The mass in the top 1 % of `[lo, hi]` — the TRUNCATION diagnostic.  A gate must assert this
    /// is negligible, or the chain can sit where the reference cannot see it.
    pub tail: f64,
}

/// Midpoint-rule Riemann summary of `exp(log_post(x))` over `[lo, hi]`.
///
/// ⚠ `log_post` is an inline closure CONSUMED IMMEDIATELY — never stored — so this does not engage
/// the no-closures rule, which targets closures that bury durable configuration.
pub(crate) fn grid_reference(lo: f64, hi: f64, n: usize, log_post: impl Fn(f64) -> f64) -> GridRef {
    let dx = (hi - lo) / n as f64;
    let xs: Vec<f64> = (0..n).map(|i| lo + (i as f64 + 0.5) * dx).collect();
    let lp: Vec<f64> = xs.iter().map(|&x| log_post(x)).collect();
    let mx = lp.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = lp.iter().map(|l| (l - mx).exp()).collect();
    let z: f64 = w.iter().sum();
    let p: Vec<f64> = w.iter().map(|x| x / z).collect();

    let mean: f64 = xs.iter().zip(&p).map(|(x, q)| x * q).sum();
    let var: f64 = xs.iter().zip(&p).map(|(x, q)| (x - mean) * (x - mean) * q).sum();
    // ⛔⛔ **THE CDF IS INTERPOLATED ACROSS THE CELL, AND IT IS ANCHORED AT THE CELL EDGES — which
    //     is the whole correctness of this helper, and which I got wrong twice.**
    //
    //     This is a MIDPOINT rule: `xs[k]` is the CENTRE of `[lo + k·dx, lo + (k+1)·dx]` and `p[k]`
    //     is that whole cell's mass.  So the running sum AFTER adding `p[k]` is the CDF at the
    //     cell's RIGHT EDGE, not at `xs[k]`.
    //
    //     ✔ MEASURED: interpolating between the MIDPOINTS (my first version) is systematically
    //     shifted left by `dx/2` and is WORSE than the plain step form at every mesh size — ratios
    //     0.97 / 0.96 / 0.47 / 0.68 / 0.53 at n = 60 … 4000, i.e. the "fix" was a regression the
    //     original tests were too coarse to see.  Anchoring at the edges and solving for `x` inside
    //     the cell (where the density is `p[k]/dx`) is the version that actually converges.
    let quant = |target: f64| -> f64 {
        let mut cum = 0.0f64; // the CDF at the LEFT edge of cell k
        for (k, q) in p.iter().enumerate() {
            if cum + q >= target {
                if *q <= 0.0 {
                    return lo + k as f64 * dx;
                }
                return lo + k as f64 * dx + ((target - cum) / q) * dx;
            }
            cum += q;
        }
        hi
    };
    let cut = n - n / 100;
    GridRef { mean, sd: var.sqrt(), q25: quant(0.25), q50: quant(0.5), q75: quant(0.75),
              tail: p[cut..].iter().sum() }
}

/// ★ **The 2-D sibling of `grid_reference`: a product-midpoint quadrature whose two AXIS MARGINALS
/// come back as ordinary `GridRef`s**, so a two-parameter recovery cell compares with exactly the
/// same assertions a one-parameter one does.
///
/// ⛔ The marginals are formed by summing the NORMALISED joint along each axis and then re-running
/// the SAME edge-anchored quantile construction the 1-D helper uses — not by re-gridding the
/// conditional at a fixed value of the other coordinate.  On a correlated posterior (which is the
/// only reason to reach for this) a conditional is not a marginal, and the difference is exactly
/// the correlation the cell exists to be sensitive to.
///
/// ⚠ Cost is `n_x · n_y` evaluations of `log_post`, and for the codon-model cells each evaluation
/// is a 61-state eigendecomposition.  Pick the mesh for the fixture, not by habit.
pub(crate) fn grid_reference_2d(
    lo_x: f64, hi_x: f64, n_x: usize,
    lo_y: f64, hi_y: f64, n_y: usize,
    log_post: impl Fn(f64, f64) -> f64,
) -> (GridRef, GridRef, f64) {
    let dx = (hi_x - lo_x) / n_x as f64;
    let dy = (hi_y - lo_y) / n_y as f64;
    let xs: Vec<f64> = (0..n_x).map(|i| lo_x + (i as f64 + 0.5) * dx).collect();
    let ys: Vec<f64> = (0..n_y).map(|j| lo_y + (j as f64 + 0.5) * dy).collect();
    let mut lp = vec![f64::NEG_INFINITY; n_x * n_y];
    for (i, &x) in xs.iter().enumerate() {
        for (j, &y) in ys.iter().enumerate() {
            lp[i * n_y + j] = log_post(x, y);
        }
    }
    let mx = lp.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    assert!(mx.is_finite(), "the 2-D reference has no finite cell — the mesh misses the support");
    let w: Vec<f64> = lp.iter().map(|l| (l - mx).exp()).collect();
    let z: f64 = w.iter().sum();
    let p: Vec<f64> = w.iter().map(|v| v / z).collect();

    let px: Vec<f64> = (0..n_x).map(|i| (0..n_y).map(|j| p[i * n_y + j]).sum()).collect();
    let py: Vec<f64> = (0..n_y).map(|j| (0..n_x).map(|i| p[i * n_y + j]).sum()).collect();
    let gx = marginal_gridref(lo_x, dx, n_x, &xs, &px);
    let gy = marginal_gridref(lo_y, dy, n_y, &ys, &py);

    // The CORRELATION is returned because on a ridged surface it is the one summary a pair of
    // marginal comparisons cannot see: two independent chains hitting both marginals exactly would
    // still miss a ridge entirely.
    let cov: f64 = (0..n_x)
        .flat_map(|i| (0..n_y).map(move |j| (i, j)))
        .map(|(i, j)| (xs[i] - gx.mean) * (ys[j] - gy.mean) * p[i * n_y + j])
        .sum();
    let corr = if gx.sd > 0.0 && gy.sd > 0.0 { cov / (gx.sd * gy.sd) } else { 0.0 };
    (gx, gy, corr)
}

/// The `GridRef` summary of an already-normalised 1-D mass vector — shared by `grid_reference_2d`'s
/// two axes so the quantile construction cannot drift between them.
fn marginal_gridref(lo: f64, dx: f64, n: usize, xs: &[f64], p: &[f64]) -> GridRef {
    let mean: f64 = xs.iter().zip(p).map(|(x, q)| x * q).sum();
    let var: f64 = xs.iter().zip(p).map(|(x, q)| (x - mean) * (x - mean) * q).sum();
    let quant = |target: f64| -> f64 {
        let mut cum = 0.0f64;
        for (k, q) in p.iter().enumerate() {
            if cum + q >= target {
                if *q <= 0.0 {
                    return lo + k as f64 * dx;
                }
                return lo + k as f64 * dx + ((target - cum) / q) * dx;
            }
            cum += q;
        }
        lo + n as f64 * dx
    };
    let cut = n - n / 100;
    GridRef { mean, sd: var.sqrt(), q25: quant(0.25), q50: quant(0.5), q75: quant(0.75),
              tail: p[cut..].iter().sum() }
}

/// The empirical correlation of a two-column sample — the chain-side counterpart of
/// `grid_reference_2d`'s third return value.
pub(crate) fn sample_correlation(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "correlation needs paired columns");
    let (ma, mb) = (mean(a), mean(b));
    let (sa, sb) = (sd(a), sd(b));
    if !(sa > 0.0) || !(sb > 0.0) {
        return 0.0;
    }
    let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum::<f64>() / a.len() as f64;
    cov / (sa * sb)
}

/// The empirical quantile of an ALREADY-SORTED sample.
pub(crate) fn quantile(sorted: &[f64], t: f64) -> f64 {
    sorted[((t * sorted.len() as f64) as usize).min(sorted.len() - 1)]
}

pub(crate) fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

pub(crate) fn sd(v: &[f64]) -> f64 {
    let m = mean(v);
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64).sqrt()
}

/// ⛔ The reference must be USABLE before anything is compared to it: the mesh must cover the
/// posterior, and the posterior must not be a spike (every tolerance below is a fraction of `sd`, so
/// a degenerate reference makes them all vacuous).
pub(crate) fn assert_reference_is_usable(label: &str, r: &GridRef, min_sd: f64) {
    assert!(
        r.tail < 1e-6,
        "{label}: the grid's top 1% carries {:.3e} of the mass — the mesh does not cover the posterior",
        r.tail
    );
    assert!(r.sd > min_sd, "{label}: the reference posterior is a spike (sd {:.4})", r.sd);
}

/// ⛔ The SAMPLE must be live: a chain that barely moved, or that returned the same value over and
/// over, can still pass a mean test by luck of where it started.
pub(crate) fn assert_sample_is_live(label: &str, v: &[f64], accepted: usize, min_samples: usize) {
    assert!(v.len() >= min_samples, "{label}: only {} samples", v.len());
    assert!(accepted > 100, "{label}: only {accepted} accepts — the chain barely moved");
    assert!(v.iter().all(|x| x.is_finite()), "{label}: a non-finite draw");
    let distinct = {
        let mut b: Vec<u64> = v.iter().map(|x| x.to_bits()).collect();
        b.sort_unstable();
        b.dedup();
        b.len()
    };
    assert!(distinct > v.len() / 10, "{label}: only {distinct} distinct values in {} samples", v.len());
}

/// Compare a chain's marginal to the reference on mean, sd and the three quartiles.
///
/// ⚠ Tolerances are FRACTIONS OF THE REFERENCE SD: an absolute bound would be arbitrary and would
/// not scale with how peaked the posterior happens to be.  `(mean_tol, spread_tol)` — the spread
/// bound applies to the sd and all three quartiles.
///
/// ⛔⛔ **PROVENANCE, stated precisely because an earlier version of this comment OVER-CLAIMED it.**
/// It read *"following the TypeScript suites"* without qualification.  ✔ MEASURED: that is true of
/// the MutSel family (`_stat_db_mutsel*` bound `0.15·sd + 0.05`) and of the codon/RASER/partition
/// slides, which is where the scheme came from — and FALSE of the twelve tree-prior suites that
/// also route through this function, every one of which bounds a BINNED TOTAL VARIATION instead.
/// ⇒ for those callers the fractions-of-sd bound is a **NEW decision taken here**, not an inherited
/// one, and a caller must say so at its own site.  A shared helper claiming a provenance on behalf
/// of callers that do not have it is how an unexamined constant acquires borrowed authority.
pub(crate) fn assert_recovers(label: &str, samples: &[f64], r: &GridRef, mean_tol: f64, spread_tol: f64) {
    let mut v = samples.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).expect("NaN in the sample"));
    let (m, s) = (mean(samples), sd(samples));
    let checks: [(&str, f64, f64, f64); 5] = [
        ("mean", m, r.mean, mean_tol),
        ("sd", s, r.sd, spread_tol),
        ("q25", quantile(&v, 0.25), r.q25, spread_tol),
        ("q50", quantile(&v, 0.50), r.q50, spread_tol),
        ("q75", quantile(&v, 0.75), r.q75, spread_tol),
    ];
    for (what, got, want, tol) in checks {
        assert!(
            (got - want).abs() < tol * r.sd,
            "{label} {what}: chain {got:.4}, grid {want:.4} (Δ {:.4} vs {tol}·sd = {:.4}) — the move \
             is not sampling its own posterior",
            (got - want).abs(),
            tol * r.sd
        );
    }
    println!("{label}: chain mean {m:.4} sd {s:.4} | grid {:.4}/{:.4} q25/50/75 {:.3}/{:.3}/{:.3} | tail {:.2e} n={}",
             r.mean, r.sd, r.q25, r.q50, r.q75, r.tail, samples.len());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ `ln Γ` against values that are EXACT in closed form, so the harness's own reference is
    /// anchored to arithmetic rather than to another implementation.
    #[test]
    fn ln_gamma_matches_its_closed_forms() {
        // Γ(n) = (n−1)!
        let mut fact = 1.0f64;
        for n in 1..=12usize {
            assert!((ln_gamma(n as f64) - fact.ln()).abs() < 1e-10, "ln Γ({n})");
            fact *= n as f64;
        }
        // Γ(1/2) = √π — and this is the case that exercises the REFLECTION branch (x < 0.5).
        assert!((ln_gamma(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-12);
        // Γ(1/4)·Γ(3/4) = π/sin(π/4) = π√2 — a reflection identity that needs BOTH branches and so
        // cannot be satisfied by a one-sided implementation.
        let refl = ln_gamma(0.25) + ln_gamma(0.75);
        assert!((refl - (std::f64::consts::PI * 2.0f64.sqrt()).ln()).abs() < 1e-10, "reflection {refl}");
    }

    /// ★★ The grid reference must reproduce a law whose moments are known in closed form, or every
    /// gate built on it is comparing a chain to an unvalidated curve.
    #[test]
    fn the_grid_reference_recovers_a_known_gamma() {
        let (shape, rate) = (3.0f64, 2.0f64);
        let r = grid_reference(1e-4, 20.0, 4000, |x| log_gamma_density(x, shape, rate));
        assert!((r.mean - shape / rate).abs() < 1e-4, "mean {:.6}", r.mean);
        assert!((r.sd - shape.sqrt() / rate).abs() < 1e-4, "sd {:.6}", r.sd);
        assert!(r.tail < 1e-12, "tail {:.3e}", r.tail);
        // ⛔ The quartiles of Gamma(3,2), obtained by BISECTING the exact closed-form CDF
        //    `1 − e^(−2x)(1 + 2x + 2x²)` to 1e-12.  ⚠ My first version quoted these as "from an
        //    independent high-resolution evaluation" and had INVENTED two of the three — a
        //    Pattern-8 claim inside the one place a reader cannot check by reading.  They are now
        //    what bisection actually returns.
        for (q, want) in [(r.q25, 0.863_650f64), (r.q50, 1.337_030), (r.q75, 1.960_201)] {
            assert!((q - want).abs() < 2e-3, "quantile {q:.4} vs {want:.4}");
        }
    }

    /// ★★ **The interpolated quantile must beat the step form by ORDERS OF MAGNITUDE, and the bound
    /// is a RATIO rather than an absolute error** — an absolute bound would pass for a version that
    /// was merely not catastrophic.
    ///
    /// ⛔ This cell exists because my FIRST interpolation was a REGRESSION.  Anchoring at cell
    /// MIDPOINTS (the natural-looking form) is shifted left by `dx/2` under a midpoint rule and is
    /// WORSE than the step form at every mesh size — measured ratios 0.97 / 0.96 / 0.47 / 0.68 /
    /// 0.53 at n = 60 … 4000.  Edge-anchored: **54 / 227 / 179 / 1529 / 577**.  A test asserting only
    /// "interpolated is close to the truth" would have passed the broken version on a fine mesh.
    #[test]
    fn interpolating_the_quantile_beats_the_step_form_by_orders_of_magnitude() {
        let (shape, rate) = (3.0f64, 2.0f64);
        let (lo, hi) = (1e-4f64, 20.0f64);
        let fine = grid_reference(lo, hi, 20_000, |x| log_gamma_density(x, shape, rate));
        for n in [60usize, 150, 400, 1000] {
            let coarse = grid_reference(lo, hi, n, |x| log_gamma_density(x, shape, rate));
            let interp_err = (coarse.q50 - fine.q50).abs();

            // The step form, reproduced inline for the comparison.
            let dx = (hi - lo) / n as f64;
            let xs: Vec<f64> = (0..n).map(|i| lo + (i as f64 + 0.5) * dx).collect();
            let lp: Vec<f64> = xs.iter().map(|&x| log_gamma_density(x, shape, rate)).collect();
            let mx = lp.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let w: Vec<f64> = lp.iter().map(|l| (l - mx).exp()).collect();
            let z: f64 = w.iter().sum();
            let (mut acc, mut step) = (0.0f64, *xs.last().unwrap());
            for (x, q) in xs.iter().zip(w.iter().map(|x| x / z)) {
                acc += q;
                if acc >= 0.5 {
                    step = *x;
                    break;
                }
            }
            let step_err = (step - fine.q50).abs();
            assert!(
                step_err > 20.0 * interp_err,
                "n={n}: the step form ({step_err:.6}) is only {:.1}x worse than the interpolated one \
                 ({interp_err:.6}) — the quantile is anchored at cell MIDPOINTS again",
                step_err / interp_err.max(1e-15)
            );
        }
    }

}

/// ★★ **Self-normalised IMPORTANCE SAMPLING against the term's own density** — the reference shape
/// the four phylodynamic DB suites share (`_stat_bd_db`, `_stat_bdsky_db`, `_stat_bdsir_db`,
/// `_stat_phydyn_db`).
///
/// ⛔ **Why IS and not a grid here**: these posteriors are 2-D or 3-D over parameters with a RIDGE
/// (`d`/`ε` trade off against each other), and this project has already recorded that an exact
/// Riemann grid is resolution-UNSTABLE on a ridged posterior
/// ([[exact-grid-unreliable-for-ridge-posteriors]]).  Drawing from the PRIOR and weighting by the
/// likelihood is stable there and shares no quadrature with the chain.
///
/// ⚠ **The reference calls the TERM'S OWN density function.**  That is deliberate and is what the
/// gate is for: it isolates the MOVE — the proposal, its Jacobian and the accept — from the density,
/// which is pinned separately by its own unit tests.  A re-implemented density here would test two of
/// my own functions against each other and blame the wrong one when they disagreed.
pub(crate) struct ImportanceRef {
    pub mean: Vec<f64>,
    pub sd: Vec<f64>,
    /// Kish effective sample size — the diagnostic that says whether the reference means anything.
    pub ess: f64,
    pub n: usize,
}

/// Draw `n` prior samples via `draw`, weight each by `exp(log_w(θ))`, and summarise each coordinate.
///
/// ⚠ Both closures are consumed immediately and store nothing durable — the no-closures rule targets
/// closures that bury configuration, not transient arguments.
pub(crate) fn importance_reference(
    n: usize,
    mut draw: impl FnMut() -> Vec<f64>,
    log_w: impl Fn(&[f64]) -> f64,
) -> ImportanceRef {
    let mut thetas: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut lw: Vec<f64> = Vec::with_capacity(n);
    for _ in 0..n {
        let t = draw();
        lw.push(log_w(&t));
        thetas.push(t);
    }
    let mx = lw.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    assert!(mx.is_finite(), "every importance weight is non-finite — the proposal misses the support");
    let w: Vec<f64> = lw.iter().map(|l| (l - mx).exp()).collect();
    let z: f64 = w.iter().sum();
    let z2: f64 = w.iter().map(|x| x * x).sum();
    let d = thetas[0].len();
    let mut mean = vec![0.0f64; d];
    for (t, wi) in thetas.iter().zip(&w) {
        for k in 0..d {
            mean[k] += wi * t[k];
        }
    }
    for m in mean.iter_mut() {
        *m /= z;
    }
    let mut var = vec![0.0f64; d];
    for (t, wi) in thetas.iter().zip(&w) {
        for k in 0..d {
            var[k] += wi * (t[k] - mean[k]) * (t[k] - mean[k]);
        }
    }
    ImportanceRef {
        sd: var.iter().map(|v| (v / z).sqrt()).collect(),
        mean,
        ess: z * z / z2,
        n,
    }
}

/// ⛔ An importance reference is only as good as its EFFECTIVE sample size: with a few dominating
/// weights the "reference" is a handful of draws wearing a mean.  This is the diagnostic the TS
/// suites print and do not assert.
pub(crate) fn assert_importance_reference_is_usable(label: &str, r: &ImportanceRef, min_ess_frac: f64) {
    let frac = r.ess / r.n as f64;
    assert!(
        frac > min_ess_frac,
        "{label}: importance ESS is {:.0} of {} draws ({:.3}%) — the reference is a few draws, not a \
         distribution",
        r.ess, r.n, 100.0 * frac
    );
    for (k, s) in r.sd.iter().enumerate() {
        assert!(*s > 1e-6, "{label}: coordinate {k} has sd {s:.3e} — a degenerate reference");
    }
}

/// Compare a chain's per-coordinate marginals to an importance reference.
///
/// ⚠ Tolerances are fractions of the REFERENCE sd per coordinate, as for the grid version.
pub(crate) fn assert_recovers_importance(
    label: &str,
    names: &[&str],
    samples: &[Vec<f64>],
    r: &ImportanceRef,
    mean_tol: f64,
    sd_tol: f64,
) {
    for (k, name) in names.iter().enumerate() {
        let col: Vec<f64> = samples.iter().map(|s| s[k]).collect();
        let (m, s) = (mean(&col), sd(&col));
        assert!(
            (m - r.mean[k]).abs() < mean_tol * r.sd[k],
            "{label} {name} mean: chain {m:.4}, IS {:.4} (Δ {:.4} vs {mean_tol}·sd = {:.4})",
            r.mean[k], (m - r.mean[k]).abs(), mean_tol * r.sd[k]
        );
        assert!(
            (s - r.sd[k]).abs() < sd_tol * r.sd[k],
            "{label} {name} sd: chain {s:.4}, IS {:.4} (Δ {:.4} vs {sd_tol}·sd = {:.4})",
            r.sd[k], (s - r.sd[k]).abs(), sd_tol * r.sd[k]
        );
        println!("{label} {name}: chain {m:.4}/{s:.4} | IS {:.4}/{:.4}", r.mean[k], r.sd[k]);
    }
    println!("{label}: importance ESS {:.0}/{} ({:.1}%)", r.ess, r.n, 100.0 * r.ess / r.n as f64);
}

/// ★ **The CLOSED-FORM class-pair reference shared by every FUBAR-shaped cell** (codon site-ω,
/// per-site RASER, and any later fixed-grid per-column mixture).
///
/// On a TWO-column fixture with a `G`-cell grid and `w ~ Dir(δ·1_G)`, the joint over the two
/// columns' class assignments has NO Monte-Carlo in it at all:
///
/// ```text
///   P(z_0 = a, z_1 = b) ∝ E_w[w_a w_b] · f_0(a) · f_1(b),
///   E_w[w_a w_b] = (δ + 1[a = b])·δ / (Gδ·(Gδ + 1))
/// ```
///
/// ⛔ The `1[a=b]` term is the whole content: it is what makes the two columns DEPENDENT after `w`
/// is integrated out, and it is exactly what a sampler that drew `w` wrong, or that resampled the
/// two columns independently, would get wrong.  A reference that used `E[w_a]E[w_b] = 1/G²` would
/// be satisfied by such a sampler.
pub(crate) fn class_pair_reference(g: usize, delta: f64, f0: &[f64], f1: &[f64]) -> Vec<f64> {
    assert_eq!(f0.len(), g, "f_0 must have one entry per grid cell");
    assert_eq!(f1.len(), g, "f_1 must have one entry per grid cell");
    let gd = g as f64 * delta;
    let mut p = vec![0.0f64; g * g];
    let mut tot = 0.0f64;
    for a in 0..g {
        for b in 0..g {
            let e_ww = (delta + if a == b { 1.0 } else { 0.0 }) * delta / (gd * (gd + 1.0));
            let v = e_ww * f0[a] * f1[b];
            p[a * g + b] = v;
            tot += v;
        }
    }
    assert!(tot > 0.0 && tot.is_finite(), "the class-pair reference has no mass");
    for v in p.iter_mut() {
        *v /= tot;
    }
    p
}

/// Compare an empirical two-column class-pair histogram to a closed-form reference.
///
/// ⛔ `max_cell` is a NON-DEGENERACY floor, not decoration: if the reference piles ~all its mass on
/// one cell, total variation is near zero for any sampler that finds that cell, and the comparison
/// stops being evidence about the kernel.  The TypeScript suites carry the same guard at 0.97.
pub(crate) fn assert_recovers_class_pair(
    label: &str,
    draws: &[(usize, usize)],
    reference: &[f64],
    g: usize,
    tv_tol: f64,
    max_cell: f64,
) {
    assert!(!draws.is_empty(), "{label}: no class-pair draws — the owner's wire did not take");
    let peak = reference.iter().cloned().fold(0.0f64, f64::max);
    assert!(
        peak < max_cell,
        "{label}: the reference puts {peak:.4} of its mass on ONE of {} cells — TV is not evidence \
         about the sampler on a fixture this degenerate",
        g * g
    );
    let mut hist = vec![0.0f64; g * g];
    for &(a, b) in draws {
        assert!(a < g && b < g, "{label}: class ({a},{b}) outside the {g}-cell grid");
        hist[a * g + b] += 1.0;
    }
    for v in hist.iter_mut() {
        *v /= draws.len() as f64;
    }
    let tv: f64 = 0.5 * hist.iter().zip(reference).map(|(x, y)| (x - y).abs()).sum::<f64>();
    // The DIAGONAL mass is reported and bounded separately because it is the one summary that
    // isolates the `1[a=b]` coupling above; a sampler that lost it can still match the two
    // MARGINALS and show only a modest total variation.
    let diag: f64 = (0..g).map(|a| hist[a * g + a]).sum();
    let diag_ref: f64 = (0..g).map(|a| reference[a * g + a]).sum();
    println!(
        "{label}: TV {tv:.4} (tol {tv_tol}) | P(z0=z1) chain {diag:.4} ref {diag_ref:.4} | n={}",
        draws.len()
    );
    assert!(tv < tv_tol, "{label}: class-pair TV {tv:.4} ≥ {tv_tol} — the Gibbs kernels are not \
                          sampling the closed-form class-pair posterior");
    assert!(
        (diag - diag_ref).abs() < tv_tol,
        "{label}: P(z0=z1) chain {diag:.4} vs reference {diag_ref:.4} — the w-integrated COUPLING \
         between the two columns is wrong even where the marginals may agree"
    );
}

/// ★★ **The FLUX-BALANCE gate: the single largest assertion class in the statistical estate** (29 of
/// the 91 rows unported at the time this was written).
///
/// A reversible chain at stationarity satisfies `π(i)·P(i→j) = π(j)·P(j→i)`, so over a long run the
/// ACCEPTED transition counts must balance pairwise: `N(i→j) ≈ N(j→i)`.  That is a statement about
/// the SAMPLER, and — unlike a density comparison — it needs no reference distribution at all, which
/// is exactly why it survives the reference tier's retirement.
///
/// ⛔ **What it CANNOT do, stated because the TypeScript headers state it too:** flux balance says
/// the chain is in detailed balance *with respect to whatever target it is scoring*.  It is blind to
/// a target that is uniformly WRONG.  Every suite in this family therefore owns only half the proof;
/// the other half is a separate bit-exact check that the target is the intended one.
///
/// ⛔⛔ **THE DEVIATION IS `|ln(a/b)|`, THE REFERENCE'S OWN STATISTIC — and getting this wrong is
/// how I nearly shipped four red cells as a "detailed-balance violation".**  My first version used
/// the STANDARDISED deviation `|a−b|/sqrt(a+b)` while keeping the estate's familiar `maxDev < 0.5`
/// bound.  ✔ MEASURED: on four correct chains that reported 1.34 / 1.64 / 1.89 — apparent gross
/// violations — where the reference's own statistic reads 0.36 / 0.21 / 0.49, all inside the bound.
/// ⇒ **a bound copied without the statistic it bounds is not a bound.**  (The z-score is not even
/// wrong as a statistic; at 45 pairs a maximum near 1.9 is the EXPECTED order for a correct chain,
/// which is exactly why 0.5 was absurd there.)
///
/// `maxDev < 0.5` is deliberately loose for the reason these gates run on every `cargo test`: a
/// tight bound would make them flaky, and the first response to a flaky gate is to weaken it.
pub(crate) struct FluxReport {
    /// How many pairs were ASSESSED (the densest `top_pairs` of the qualifying ones).
    pub pairs: usize,
    /// How many pairs met `min_each` in both directions, before the density cut.
    pub qualifying: usize,
    pub max_dev: f64,
    pub worst: String,
    pub self_loops: usize,
    pub transitions: usize,
    pub states: usize,
}

/// Count accepted transitions between consecutive DISTINCT lumped states and report the worst
/// standardised imbalance over the pairs seen at least `min_each` times in EACH direction.
pub(crate) fn flux_report(keys: &[String], min_each: usize, top_pairs: usize) -> FluxReport {
    use std::collections::HashMap;
    let mut counts: HashMap<(&str, &str), usize> = HashMap::new();
    let mut states: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let mut self_loops = 0usize;
    let mut transitions = 0usize;
    for w in keys.windows(2) {
        states.insert(w[0].as_str());
        states.insert(w[1].as_str());
        if w[0] == w[1] {
            // ⚠ An accepted move that leaves the LUMPED state unchanged (a branch-length move, a
            //   re-alignment that re-lumps identically) is a self-loop.  It contributes to both
            //   sides of detailed balance equally and carries no information; counted and reported
            //   so a gate whose moves never change the state shows up as such rather than as a
            //   clean pass over zero pairs.
            self_loops += 1;
            continue;
        }
        transitions += 1;
        *counts.entry((w[0].as_str(), w[1].as_str())).or_insert(0) += 1;
    }
    assess_flux(counts, states.len(), self_loops, transitions, min_each, top_pairs)
}

/// The shared ASSESSMENT half of a flux report: pick the densest reversible pairs and take the
/// worst `|ln(a/b)|` over them.  Both builders — the chain-trace one and the (from, to) PAIR one —
/// feed it, so the selection rule cannot drift between them.
fn assess_flux<'a>(
    counts: std::collections::HashMap<(&'a str, &'a str), usize>,
    n_states: usize,
    self_loops: usize,
    transitions: usize,
    min_each: usize,
    top_pairs: usize,
) -> FluxReport {
    let mut qualifying: Vec<(usize, usize, &str, &str)> = Vec::new();
    let mut seen: std::collections::HashSet<(&str, &str)> = std::collections::HashSet::new();
    for (&(i, j), &a) in counts.iter() {
        let key = if i < j { (i, j) } else { (j, i) };
        if !seen.insert(key) {
            continue;
        }
        let b = *counts.get(&(j, i)).unwrap_or(&0);
        if a < min_each || b < min_each {
            continue;
        }
        // ⛔⛔ **STORE THE PAIR IN CANONICAL DIRECTION, not the one the map happened to yield.**
        //     `counts.iter()` may reach `(i, j)` or `(j, i)` first, so pushing the raw `(i, j)`
        //     leaves the TUPLE order map-dependent — and the tie-break below compares those tuples,
        //     so the selection stays non-deterministic even with a total sort.  ✔ `|ln(a/b)|` is
        //     SYMMETRIC under the swap, so each pair's deviation is unaffected; what changes is
        //     WHICH pairs the top-`top_pairs` cut keeps.  ⚠ This was the residual the determinism
        //     guard caught in the full suite after passing in isolation — the map seed is fixed per
        //     PROCESS, so a single-test run can agree by luck.
        let (fwd, rev) = if i < j { (a, b) } else { (b, a) };
        qualifying.push((fwd, rev, key.0, key.1));
    }
    // ⛔⛔ **ASSESS THE DENSEST PAIRS, NOT ALL OF THEM — and this is a statistical necessity, not a
    //     convenience.**  `|ln(a/b)|` has sampling sd ≈ `2/sqrt(a+b)`, so at the 30-count floor a
    //     single pair fluctuates by ≈0.26 and the MAXIMUM over P such pairs grows like
    //     `0.26·z_max(P)`.  ✔ MEASURED: a correct realigning chain with **231** qualifying pairs
    //     reported 0.566 against the 0.5 bound — a guaranteed failure produced by the pair COUNT,
    //     not by the sampler.  The reference does the same thing (its own rows speak of the
    //     "top-16 states"), and it is why `max_dev < 0.5` is meaningful there at all.
    //
    // ⚠ This is a one-sided selection — it looks where the evidence is strongest — so it must be
    //    paired with the `min_pairs` floor, or a chain with ONE dense pair would look clean.
    // ⛔⛔ **A TOTAL ORDER, and the tie-break is LOAD-BEARING — without it this gate's statistic is
    //     not a function of the chain.**  `counts` is a `std::collections::HashMap` with the
    //     randomly-seeded `RandomState`, so `qualifying` is built in a per-PROCESS order; sorting by
    //     density ALONE leaves equal-density pairs in that order, and the top-`top_pairs` cut then
    //     selects a different subset from run to run.  ✔ MEASURED on one fixed chain (same seed,
    //     same iterations, same parameters), three consecutive runs of the per-move cell:
    //     pruneGraftAlign reported maxDev **0.3009, 0.3009, 0.1724**.  A gate that can report two
    //     different numbers for identical input can pass on one run and fail on the next, and every
    //     "✔ MEASURED maxDev 0.xxxx" recorded against this harness was one draw from that spread
    //     rather than a reproducible value.
    //  ⇒ ties break on the pair's own KEYS, which are canonical lumped-state strings, so the
    //     selection is now a deterministic function of the data.  This is the estate's
    //     canonical-enumeration rule applied to a REPORTED STATISTIC rather than to a float sum.
    qualifying.sort_by(|x, y| (y.0 + y.1).cmp(&(x.0 + x.1)).then_with(|| (x.2, x.3).cmp(&(y.2, y.3))));
    let assessed = qualifying.len().min(top_pairs);
    let mut max_dev = 0.0f64;
    let mut worst = String::new();
    for &(a, b, i, j) in qualifying.iter().take(assessed) {
        // `|ln(a/b)|` — the reference's `Math.abs(Math.log(nij / Math.max(nji, 1)))`.
        let dev = ((a as f64) / (b.max(1) as f64)).ln().abs();
        if dev > max_dev {
            max_dev = dev;
            worst = format!("{i} ⇄ {j}: {a} vs {b}");
        }
    }
    FluxReport {
        pairs: assessed, qualifying: qualifying.len(), max_dev, worst, self_loops, transitions,
        states: n_states,
    }
}

/// Assert pairwise detailed balance over the lumped-state trace.
///
/// ⛔ `min_pairs` is NOT decoration: a chain whose topology never moves produces ZERO qualifying
/// pairs and would otherwise report `maxDev = 0` — a perfect score for a frozen sampler.  Every
/// flux gate in this estate has been bitten by that shape, which is why the floor is required
/// rather than optional.
pub(crate) fn assert_flux_balanced(
    label: &str,
    keys: &[String],
    min_each: usize,
    min_pairs: usize,
    top_pairs: usize,
    max_dev: f64,
) {
    let r = flux_report(keys, min_each, top_pairs);
    println!(
        "{label}: {} of {} qualifying pair(s) (≥{min_each} each way) assessed, maxDev {:.4} \
         (bound {max_dev}) | {} states, {} transitions, {} self-loops | worst {}",
        r.pairs, r.qualifying, r.max_dev, r.states, r.transitions, r.self_loops,
        if r.worst.is_empty() { "—" } else { &r.worst }
    );
    assert!(
        r.pairs >= min_pairs,
        "{label}: only {} reversible pair(s) reached {min_each} accepted transitions each way \
         (needed {min_pairs}); {} states and {} non-self transitions were seen.  A chain that does \
         not move between lumped states scores maxDev 0 — this floor is what stops that reading \
         as a pass.",
        r.pairs, r.states, r.transitions
    );
    assert!(
        r.max_dev < max_dev,
        "{label}: flux imbalance {:.4} ≥ {max_dev} on {} — the chain is not in detailed balance \
         with respect to the target it is scoring",
        r.max_dev, r.worst
    );
}

/// ★ **PER-MOVE-TYPE flux balance — the breakdown that LOCALISES a violation.**
///
/// ⛔ A pooled check over a mixed chain can be green while one mover is biased one way and another
/// is biased the other: the two cancel in the pooled counts.  Splitting the transitions by the move
/// that produced them is what turns "something is wrong" into "this mover is wrong", and it is the
/// stated point of the TypeScript suites that do it.
///
/// ⚠ `move_types[i]` is the move that produced `keys[i + 1]`, so it is one shorter than `keys`.
pub(crate) fn assert_flux_balanced_by_move(
    label: &str,
    keys: &[String],
    move_types: &[u8],
    min_each: usize,
    top_pairs: usize,
    max_dev: f64,
    min_movers: usize,
) {
    assert_eq!(
        move_types.len() + 1,
        keys.len(),
        "{label}: the move-type trace must be exactly one shorter than the key trace"
    );
    let mut seen: Vec<u8> = move_types.to_vec();
    seen.sort_unstable();
    seen.dedup();
    let mut assessed = 0usize;
    let mut worst_overall = (0.0f64, String::new());
    for mt in seen.iter().copied() {
        // Rebuild a key trace containing only this mover's transitions.  ⚠ A transition is
        // (prev, next), so the slice has to be reassembled pairwise rather than filtered in place.
        let mut sub: Vec<String> = Vec::new();
        for (i, &m) in move_types.iter().enumerate() {
            if m == mt {
                sub.push(keys[i].clone());
                sub.push(keys[i + 1].clone());
            }
        }
        // ⚠ Consecutive PAIRS, so `flux_report`'s windows(2) would also count the junction between
        // one pair and the next.  Count them here instead, pair by pair.
        let r = flux_report_pairs(&sub, min_each, top_pairs);
        if r.pairs == 0 {
            println!("{label}: move {mt} — {} transitions, no pair dense enough to assess", r.transitions);
            continue;
        }
        assessed += 1;
        println!(
            "{label}: move {mt} — {} of {} pair(s), maxDev {:.4} | {} transitions",
            r.pairs, r.qualifying, r.max_dev, r.transitions
        );
        if r.max_dev > worst_overall.0 {
            worst_overall = (r.max_dev, format!("move {mt}: {}", r.worst));
        }
    }
    assert!(
        assessed >= min_movers,
        "{label}: only {assessed} mover(s) produced an assessable pair (needed {min_movers}) — a \
         per-move breakdown over one mover is the pooled check wearing a different name"
    );
    assert!(
        worst_overall.0 < max_dev,
        "{label}: per-move flux imbalance {:.4} ≥ {max_dev} on {} — the pooled check can hide this, \
         which is why the breakdown exists",
        worst_overall.0, worst_overall.1
    );
}

/// `flux_report` over a trace laid out as consecutive (from, to) PAIRS rather than a chain.
pub(crate) fn flux_report_pairs(pairs: &[String], min_each: usize, top_pairs: usize) -> FluxReport {
    let mut counts: std::collections::HashMap<(&str, &str), usize> = std::collections::HashMap::new();
    let mut states: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let (mut self_loops, mut transitions) = (0usize, 0usize);
    for ch in pairs.chunks(2) {
        states.insert(ch[0].as_str());
        states.insert(ch[1].as_str());
        if ch[0] == ch[1] {
            self_loops += 1;
            continue;
        }
        transitions += 1;
        *counts.entry((ch[0].as_str(), ch[1].as_str())).or_insert(0) += 1;
    }
    assess_flux(counts, states.len(), self_loops, transitions, min_each, top_pairs)
}

/// The coefficient of variation of a sample — the across-chain statistic the multichain gates use.
pub(crate) fn coefficient_of_variation(xs: &[f64]) -> f64 {
    let m = mean(xs);
    if m.abs() < 1e-300 {
        return f64::INFINITY;
    }
    sd(xs) / m.abs()
}

/// The upper-tail critical value of χ²(dof) at p = 0.001, via the Wilson-Hilferty normal
/// approximation `χ²_p ≈ dof·(1 − 2/(9·dof) + z_p·√(2/(9·dof)))³` with `z_{0.001} = 3.0902`.
///
/// ⛔ **p = 0.001, not 0.05, and the reason is the test estate rather than the statistics.**  This
/// helper serves cells that run on every `cargo test`, so a 5 % false-alarm rate would make them
/// flaky and the first response to a flaky gate is to weaken it.  At p = 0.001 a false alarm is a
/// once-in-a-thousand-runs event, while a sampler whose probabilities are WRONG (not merely noisy)
/// exceeds the bound by orders of magnitude, so the power that matters is untouched.
pub(crate) fn chi2_critical_p001(dof: usize) -> f64 {
    let d = dof as f64;
    let t = 2.0 / (9.0 * d);
    d * (1.0 - t + 3.0902 * t.sqrt()).powi(3)
}

// ===========================================================================================
// ★★ W5-46 — the SIMULATION-BASED-CALIBRATION harness, shared by the tree-prior SBC family.
//
// Port of `ts/__tests__/__test_helpers__/tree-prior-sbc.ts` + the two rank helpers from
// `ts/experiments/sbc.ts`.  Four rows want this (`_stat_bd_sbc`, `_stat_yule_sbc`,
// `_stat_masco_sbc`, `_stat_fbd_sa_sbc`), so it is extracted BEFORE a second copy exists.
//
// ⛔⛔ **WHY IMPORTANCE-RESAMPLING AND NOT A FORWARD SIMULATOR**, which is the whole reason this
// family does not reduce to `simulate_history`.  A valid SBC draws the truth from EXACTLY the joint
// the term defines, `T(θ, tree) ∝ exp(term.logProb)`.  For these priors the joint's PARAMETER
// MARGINAL is not the clean hyperprior: the crown-conditioned density's times-integral `Z_times(θ)`
// is θ-dependent (`∝ 1/λ` for the Yule; a non-trivial function of `(d, ε)` for the crBD — the
// reference records this as verified numerically).  So "θ⁰ ~ hyperprior, tree⁰ ~ forward process"
// targets the WRONG joint.  Drawing `(θ⁰, tree⁰)` by self-normalised importance resampling of `T`
// is consistent with whatever density the term computes, by construction.
//
// ⚠ **The ESS is a GATE, not a diagnostic.**  A self-normalised estimate with a collapsed ESS is a
// draw from the proposal, not the target, and the rank test would then be measuring the envelope.
// The reference gates on it (`essMed`, `essP05`) and so must any port.
// ===========================================================================================

/// Total tree time-length `L = Σ_{k=2}^N k·w_k` from interval widths `w[2..=N]`.
pub(crate) fn interval_tree_len(w: &[f64], n: usize) -> f64 {
    (2..=n).map(|k| k as f64 * w[k]).sum()
}

/// Ascending internal-node ages from interval widths `w[2..=N]` (cumulative, youngest first;
/// the LAST entry is the root age).
pub(crate) fn interval_ages_asc(w: &[f64], n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n - 1);
    let mut acc = 0.0f64;
    for k in (2..=n).rev() {
        acc += w[k];
        out.push(acc);
    }
    out
}

/// A ranked CATERPILLAR N-tip tree from interval widths: leaves `0..N-1` at age 0, internal nodes
/// `N..2N-2` at the cumulative ages (youngest first).
///
/// ★ Any valid ranked topology carries the same density — the Yule/crBD densities are functions of
/// the node AGES only — so the caterpillar is chosen for being the simplest, not for being special.
pub(crate) fn caterpillar_tree(w: &[f64], n: usize) -> (Vec<[u32; 2]>, Vec<(u32, f64)>, u32) {
    let ages = interval_ages_asc(w, n);
    let mut edges: Vec<[u32; 2]> = Vec::with_capacity(2 * (n - 1));
    let mut node_times: Vec<(u32, f64)> = (0..n as u32).map(|l| (l, 0.0)).collect();
    let (mut prev_internal, mut root) = (u32::MAX, n as u32);
    for j in 0..n - 1 {
        let internal = n as u32 + j as u32;
        node_times.push((internal, ages[j]));
        if j == 0 {
            edges.push([0, internal]);
            edges.push([1, internal]);
        } else {
            edges.push([prev_internal, internal]);
            edges.push([j as u32 + 1, internal]);
        }
        prev_internal = internal;
        root = internal;
    }
    (edges, node_times, root)
}

/// One truth `(θ⁰, tree⁰)` drawn from `T ∝ exp(term.logProb)` by self-normalised importance
/// resampling, with the importance ESS returned as the health gauge the caller MUST gate on.
///
/// The proposal draws `θ` from its hyperprior and each interval width `w_k` from a UNIFORM MIXTURE
/// of `Exp(λ_j·k + root_rate)` over the caller's rates.  ⚠ The MIXTURE is load-bearing for the crBD:
/// its peak time-scale runs from `~1/d` (low turnover, Yule-like) to `~1/λ` (high turnover), and the
/// reference records that a single-rate envelope collapses the ESS from 2000+/400+ to 1074/53.
pub(crate) fn draw_tree_prior_truth_snis<T: Clone>(
    n: usize,
    rng: &mut crate::numerics::rng::MersenneTwister,
    k_proposals: usize,
    root_age_prior_rate: f64,
    sample_theta: impl Fn(&mut crate::numerics::rng::MersenneTwister) -> T,
    envelope_lambdas: impl Fn(&T) -> Vec<f64>,
    log_times_density: impl Fn(&T, &[f64], usize) -> f64,
) -> (T, Vec<[u32; 2]>, Vec<(u32, f64)>, u32, f64) {
    // log of the uniform mixture density `(1/J) Σ_j Exp(w; rate_j)`.
    let log_mix = |rates: &[f64], wk: f64| -> f64 {
        let terms: Vec<f64> = rates.iter().map(|r| r.ln() - r * wk).collect();
        let m = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let s: f64 = terms.iter().map(|t| (t - m).exp()).sum();
        -(rates.len() as f64).ln() + m + s.ln()
    };
    let mut thetas: Vec<T> = Vec::with_capacity(k_proposals);
    let mut widths: Vec<Vec<f64>> = Vec::with_capacity(k_proposals);
    let mut log_w: Vec<f64> = Vec::with_capacity(k_proposals);
    let mut w = vec![0.0f64; n + 1];
    for _ in 0..k_proposals {
        let theta = sample_theta(rng);
        let lams = envelope_lambdas(&theta);
        let j_len = lams.len();
        let mut log_env = 0.0f64;
        for k in 2..=n {
            let j = ((rng.random() * j_len as f64).floor() as usize).min(j_len - 1);
            let rate = lams[j] * k as f64 + root_age_prior_rate;
            let mut u = rng.random();
            while u <= 0.0 {
                u = rng.random();
            }
            let wk = -u.ln() / rate;
            w[k] = wk;
            let rates: Vec<f64> = lams.iter().map(|l| l * k as f64 + root_age_prior_rate).collect();
            log_env += log_mix(&rates, wk);
        }
        let ld = log_times_density(&theta, &w, n);
        log_w.push(if ld.is_finite() { ld - log_env } else { f64::NEG_INFINITY });
        thetas.push(theta);
        widths.push(w.clone());
    }
    let (idx, ess) = snis_resample(&log_w, rng);
    let (edges, node_times, root) = caterpillar_tree(&widths[idx], n);
    (thetas[idx].clone(), edges, node_times, root, ess)
}

/// Resample ONE index from unnormalised log-weights, with the effective sample size.
pub(crate) fn snis_resample(
    log_weights: &[f64],
    rng: &mut crate::numerics::rng::MersenneTwister,
) -> (usize, f64) {
    let mx = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !mx.is_finite() {
        return (0, 0.0);
    }
    let (mut sw, mut sw2) = (0.0f64, 0.0f64);
    let w: Vec<f64> = log_weights
        .iter()
        .map(|lw| {
            let x = (lw - mx).exp();
            sw += x;
            sw2 += x * x;
            x
        })
        .collect();
    let ess = if sw > 0.0 { sw * sw / sw2 } else { 0.0 };
    let mut u = rng.random() * sw;
    let mut idx = 0usize;
    while idx < w.len() {
        u -= w[idx];
        if u <= 0.0 {
            break;
        }
        idx += 1;
    }
    (idx.min(w.len() - 1), ess)
}

/// Normalised rank of `x` among `xs` — the fraction strictly below, in `[0, 1)`.  0.5 if empty.
/// ⛔⛔ **VALID ONLY FOR A CONTINUOUS SCALAR**, where `P(x == xs[i]) ≈ 0.  For a scalar that TIES —
/// any discrete statistic, and any likelihood on a fixture whose posterior has an atom — this
/// strict-`<` convention puts the truth at rank **0** every time it ties with the whole sample, and
/// the rank histogram grows a spike in bin 0 that looks exactly like a biased sampler.
///
/// ✔ MEASURED 2026-12-09 on the `_stat_sbc` alignSubtree fixture, where **89 % of samples equal the
/// truth exactly** (76 % of simulated histories are gapless, so the alignment posterior is an atom):
/// this convention gives `[59,22,27,25,19,23,15]`, χ² 47.04, while
/// [`normalised_rank_with_ties`] on the SAME chains gives `[74,51,52,59,54,49,61]`, **χ² 7.75**.
/// A day was spent explaining the first histogram as a kernel or exchangeability problem; it was
/// this function.  Use [`normalised_rank_with_ties`] unless ties are provably impossible.
///
/// ⚠ The three shipped tree-prior SBC cells (`bd_sbc_tests`, `fbd_sa_sbc_tests`, `masco_sbc_tests`)
/// are UNAFFECTED and deliberately still call this: their truth is a continuous SNIS draw and their
/// chain values come from multiplicative slides, so the truth never equals a sample exactly.  The
/// guard below pins that the two functions agree whenever nothing ties.
pub(crate) fn normalised_rank(x: f64, xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.5;
    }
    xs.iter().filter(|&&s| s < x).count() as f64 / xs.len() as f64
}

/// The randomised rank, which is uniform for ANY scalar, tied or not.
///
/// ★ The construction: give the truth ONE uniform jitter `U₀` and each tied sample its own, so a tie
/// is resolved by `U_i < U₀`.  Marginally `extra ~ Binomial(ties, U₀)` with `U₀ ~ U(0,1)`, whose
/// mean is `ties·U₀` — spread uniformly across the tied block, which is what restores the uniform
/// null.
///
/// ⛔ **A FAIR COIN PER TIE IS THE NATURAL-LOOKING MISTAKE AND IS WRONG.**  `Binomial(ties, ½)`
/// concentrates at `ties/2`, dragging every heavily-tied replicate toward the MIDDLE.  ✔ MEASURED on
/// the same 400 replicates: the fair coin gives `[14,9,90,168,95,13,11]`, **χ² 403.53** — a worse
/// failure than the strict convention it was meant to fix, and a central hump rather than a spike,
/// so it does not even look like the same bug.
pub(crate) fn normalised_rank_with_ties(
    x: f64,
    xs: &[f64],
    rng: &mut crate::numerics::rng::MersenneTwister,
) -> f64 {
    if xs.is_empty() {
        return 0.5;
    }
    let below = xs.iter().filter(|&&s| s < x).count();
    let ties = xs.iter().filter(|&&s| s == x).count();
    let u0 = rng.random();
    let extra = (0..ties).filter(|_| rng.random() < u0).count();
    (below + extra) as f64 / xs.len() as f64
}

#[cfg(test)]
mod rank_tie_tests {
    use super::*;
    use crate::numerics::rng::MersenneTwister;

    /// With NO ties the two conventions must agree exactly — this is what licenses the three shipped
    /// tree-prior SBC cells to keep using the cheaper one.
    #[test]
    fn the_two_rank_conventions_agree_when_nothing_ties() {
        let xs: Vec<f64> = (0..50).map(|i| i as f64 * 0.37).collect();
        let mut rng = MersenneTwister::new(1);
        for k in 0..50 {
            let x = xs[k] + 0.001; // strictly between two samples
            assert_eq!(normalised_rank(x, &xs), normalised_rank_with_ties(x, &xs, &mut rng));
        }
    }

    /// ★ The property the whole `_stat_sbc` investigation turned on, tested the way the real cell
    /// works: TRUTH AND SAMPLES ARE DRAWN FROM THE SAME atom-heavy law (89 % mass on one value, the
    /// measured tie fraction of the alignSubtree fixture), so the rank MUST be uniform.
    ///
    /// ⚠ The first version of this test fixed the below/above counts and asserted uniformity on
    /// [0,1]; that is impossible — with `n` samples the rank lives on a grid of `n+1` points, and
    /// fixing the flanking counts confines it to a sub-interval.  Draw both sides from the same law
    /// and the artifact disappears.
    #[test]
    fn the_randomised_rank_is_uniform_under_heavy_tying_and_the_strict_one_is_not() {
        const N: usize = 20;
        const REPS: usize = 60_000;
        // ⛔⛔ `BINS` MUST DIVIDE `N + 1`.  The rank of the truth among `N` samples lives on a GRID of
        //    `N + 1` points `k/N`, so binning 21 points into 4 bins gives sizes 5/5/5/6 and the test
        //    is non-uniform BY CONSTRUCTION, independently of the sampler.  ✔ MEASURED: at 4 bins
        //    this guard read χ² 404.3 with bin 3 high by 2121 against a predicted 21·(6/21 − 1/4)·REPS
        //    = 2143 — the whole discrepancy, with nothing left for the rank convention to explain.
        //    ⚠ The TypeScript `_stat_sbc` suite has exactly this defect (K = 4 over 21 ranks), on top
        //    of its midrank tie collapse.
        const BINS: usize = 7; // 21 = 7 × 3
        assert!((N + 1) % BINS == 0, "BINS must divide N+1 or the null is not uniform");
        let mut rng = MersenneTwister::new(7);
        // 89 % mass on 0.0 (the atom), the rest spread over four distinct values.
        let draw = |r: &mut MersenneTwister| -> f64 {
            let u = r.random();
            if u < 0.89 { 0.0 } else { (((u - 0.89) / 0.11 * 4.0) as i32 - 2) as f64 }
        };
        let (mut rand_bins, mut strict_bins) = ([0usize; BINS], [0usize; BINS]);
        for _ in 0..REPS {
            let t = draw(&mut rng);
            let xs: Vec<f64> = (0..N).map(|_| draw(&mut rng)).collect();
            let r = normalised_rank_with_ties(t, &xs, &mut rng);
            rand_bins[((r * BINS as f64) as usize).min(BINS - 1)] += 1;
            let r0 = normalised_rank(t, &xs);
            strict_bins[((r0 * BINS as f64) as usize).min(BINS - 1)] += 1;
        }
        let exp = REPS as f64 / BINS as f64;
        let chi2 = |b: &[usize; BINS]| -> f64 {
            b.iter().map(|&c| { let d = c as f64 - exp; d * d / exp }).sum()
        };
        let (c_rand, c_strict) = (chi2(&rand_bins), chi2(&strict_bins));
        println!("rank-tie guard: randomised chi2={c_rand:.1} {rand_bins:?} | strict chi2={c_strict:.1} {strict_bins:?}");
        assert!(
            c_rand < 22.46, // χ²_{6, 0.999}
            "the randomised rank is NOT uniform under tying: chi2 = {c_rand:.1} {rand_bins:?}"
        );
        // ⛔ And the strict convention must be MASSIVELY non-uniform on the same draws — otherwise
        //    this guard is green for a fixture that does not tie, and proves nothing.
        assert!(
            c_strict > 1000.0,
            "the strict convention is not failing here, so this fixture does not tie enough to be a \
             test of anything: chi2 = {c_strict:.1} {strict_bins:?}"
        );
    }}

/// Bin normalised ranks into `k` equal-width bins on `[0, 1]` — `floor(r·k)`, clamped.
pub(crate) fn histogram_ranks(ranks: &[f64], k: usize) -> Vec<usize> {
    let mut counts = vec![0usize; k];
    for &r in ranks {
        let b = ((r * k as f64).floor() as isize).clamp(0, k as isize - 1) as usize;
        counts[b] += 1;
    }
    counts
}

/// χ² for uniformity of `counts` against `N/K` per bin; dof = `K − 1`.
pub(crate) fn chi_squared_uniformity(counts: &[usize]) -> f64 {
    let n: usize = counts.iter().sum();
    let expected = n as f64 / counts.len() as f64;
    counts
        .iter()
        .map(|&c| {
            let d = c as f64 - expected;
            d * d / expected
        })
        .sum()
}

#[cfg(test)]
mod flux_determinism_tests {
    use super::*;

    /// ⛔ **The reported statistic must be a FUNCTION OF THE DATA — pinned, because for a long time
    /// it was not.**
    ///
    /// `assess_flux` selects the `top_pairs` DENSEST reversible pairs and takes the worst
    /// `|ln(a/b)|` over them.  The counts live in a `std::collections::HashMap`, whose iteration
    /// order is randomly seeded PER PROCESS, so a sort by density alone left equal-density pairs in
    /// that order and the top-`N` cut picked a different subset from run to run.  ✔ MEASURED on one
    /// fixed chain, three consecutive runs: `0.3009, 0.3009, 0.1724`.
    ///
    /// ★ The fixture below is built to make ties UNAVOIDABLE — every pair carries the identical
    /// count — so the ordering is decided entirely by the tie-break.  A fixture with distinct
    /// densities would sort the same way with or without it and could not see the defect.
    #[test]
    fn the_densest_pair_selection_is_deterministic_under_ties() {
        // 12 pairs, ALL with the same (a, b) counts, so density sorting alone cannot order them.
        // Their deviations differ, so WHICH ones land in the top-4 decides `max_dev`.
        let mut pairs: Vec<String> = Vec::new();
        for k in 0..12usize {
            // `a` forward, `b` reverse — total always 100, but the split (and so |ln(a/b)|) varies.
            let (a, b) = (50 + k * 2, 50 - k * 2);
            for _ in 0..a { pairs.push(format!("s{k}")); pairs.push(format!("t{k}")); }
            for _ in 0..b { pairs.push(format!("t{k}")); pairs.push(format!("s{k}")); }
        }
        let first = flux_report_pairs(&pairs, 20, 4);
        assert!(first.qualifying >= 8, "fixture too thin: {} qualifying", first.qualifying);
        // ⛔ Repeat IN THIS PROCESS is not enough — `RandomState` is seeded per process, so the map
        //    order is fixed within a run.  Rebuilding the map from a DIFFERENT insertion order is
        //    what reproduces the cross-run variation inside one test.
        let mut shuffled: Vec<String> = Vec::new();
        for chunk in pairs.chunks(2).rev() { shuffled.push(chunk[0].clone()); shuffled.push(chunk[1].clone()); }
        let second = flux_report_pairs(&shuffled, 20, 4);
        assert_eq!(
            first.qualifying, second.qualifying,
            "the qualifying count changed with insertion order — the selection is not a function of the data"
        );
        assert_eq!(
            first.max_dev.to_bits(), second.max_dev.to_bits(),
            "maxDev changed with insertion order ({} vs {}) — the densest-pair selection is still \
             order-dependent, so this gate can report two different numbers for identical input",
            first.max_dev, second.max_dev
        );
    }
}
