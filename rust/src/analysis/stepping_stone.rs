//! F4.4 stepping-stone marginal-likelihood estimator — a bit-for-bit port of
//! `ts/posterior/stepping-stone.ts` (`betaLadder` / `steppingStoneEstimator` /
//! `steppingStoneBootstrapSE`).  Xie et al. 2011 power-posterior product.
//!
//! The chains themselves run via the already-bit-identical engine (`run_mcmc_native` /
//! `engine_move_chain` per rung, `beta_power = betas[k]`).  This module is the pure
//! REDUCTION over their per-rung UNTEMPERED logL samples.  Byte-identity hinges on:
//!   - `beta_ladder`: `pow(k/K, 1/α)` via the det-math `dpowf` (TS `Util.pow` = libm pow).
//!   - the estimator: `-ln(Nk) + logSumExp(dβ·logL)` with `crate::numerics::math::log_sum_exp` (which is
//!     documented bit-for-bit vs TS `logSumExp`) and `dln` (libm ln), summed in rung order.
//!   - the bootstrap: `MersenneTwister(seed)` (byte-compatible with TS `seededRNG = mersenneTwisterRNG`)
//!     consumed in the SAME nested order (replicate → rung[0..=K] → sample), `floor(rng()·Nk)`.

use crate::numerics::detm::DetMath;
use crate::numerics::math::log_sum_exp;
use crate::numerics::rng::MersenneTwister;

/// The β ladder `betas[k] = (k/K)^(1/α)`, `k=0..=K`, with `betas[0]=0`, `betas[K]=1` set exactly
/// (avoiding the `pow(0,x)` corner / rounding at the endpoints).  Port of TS `betaLadder`.
pub fn beta_ladder(k: usize, alpha: f64) -> Vec<f64> {
    assert!(k >= 1, "beta_ladder: K must be >= 1, got {k}");
    assert!(alpha > 0.0 && alpha.is_finite(), "beta_ladder: alpha must be positive finite, got {alpha}");
    let inv_alpha = 1.0 / alpha;
    let mut out = vec![0.0f64; k + 1];
    for (kk, slot) in out.iter_mut().enumerate() {
        *slot = (kk as f64 / k as f64).dpowf(inv_alpha);
    }
    out[0] = 0.0;
    out[k] = 1.0;
    out
}

/// The stepping-stone log marginal-likelihood estimate from per-rung UNTEMPERED logL samples
/// (`per_rung[k]` = rung k's samples; `betas` the length-`K+1` ladder, `betas[0]=0`, `betas[K]=1`).
/// Returns `(log_marginal_likelihood, log_increments[0..K])`.  Port of TS `steppingStoneEstimator`.
pub fn stepping_stone_estimator(per_rung: &[Vec<f64>], betas: &[f64]) -> (f64, Vec<f64>) {
    let kp1 = betas.len();
    assert!(kp1 >= 2, "stepping_stone_estimator: need >= 2 ladder points, got {kp1}");
    assert!(per_rung.len() == kp1, "stepping_stone_estimator: per_rung has {} rungs, ladder has {kp1}", per_rung.len());
    assert!(betas[0].abs() == 0.0 && (betas[kp1 - 1] - 1.0).abs() <= 1e-12,
        "stepping_stone_estimator: ladder must run beta_0=0 to beta_K=1, got [{}, {}]", betas[0], betas[kp1 - 1]);
    for k in 1..kp1 {
        assert!(betas[k] > betas[k - 1],
            "stepping_stone_estimator: ladder not strictly increasing at k={k}: {} -> {}", betas[k - 1], betas[k]);
    }
    let k = kp1 - 1;
    let mut log_increments = vec![0.0f64; k];
    let mut total = 0.0f64;
    for (kk, inc) in log_increments.iter_mut().enumerate() {
        let samples = &per_rung[kk];
        let nk = samples.len();
        assert!(nk > 0, "stepping_stone_estimator: rung {kk} has zero samples");
        let d_beta = betas[kk + 1] - betas[kk];
        // log r_k = -ln(N_k) + logSumExp_i(dBeta · logL_i)  (scaled array built in sample order)
        let scaled: Vec<f64> = samples.iter().map(|&v| d_beta * v).collect();
        let lr = -(nk as f64).dln() + log_sum_exp(&scaled);
        *inc = lr;
        total += lr;
    }
    (total, log_increments)
}

/// Bootstrap SE of the log-ML estimate: `B` replicates, each resampling WITH REPLACEMENT from every
/// rung's samples (ALL `K+1` rungs, matching TS — rung K is resampled too even though the estimator
/// ignores it, so the RNG stream stays synced), recompute, report the SD.  `MersenneTwister(seed)`
/// consumed replicate→rung→sample (TS `steppingStoneBootstrapSE`, `rng = seededRNG(bootstrapSeed)`).
pub fn stepping_stone_bootstrap_se(per_rung: &[Vec<f64>], betas: &[f64], b: usize, seed: u32) -> f64 {
    assert!(b >= 2, "stepping_stone_bootstrap_se: B must be >= 2, got {b}");
    let kp1 = betas.len();
    let mut rng = MersenneTwister::new(seed);
    let mut estimates = vec![0.0f64; b];
    let mut resampled: Vec<Vec<f64>> = vec![Vec::new(); kp1];
    for est in estimates.iter_mut() {
        for k in 0..kp1 {
            let src = &per_rung[k];
            let nk = src.len();
            let mut buf = vec![0.0f64; nk];
            for slot in buf.iter_mut() {
                let idx = (rng.random() * nk as f64).floor() as usize;
                *slot = src[idx];
            }
            resampled[k] = buf;
        }
        *est = stepping_stone_estimator(&resampled, betas).0;
    }
    let mean = estimates.iter().sum::<f64>() / b as f64;
    let var_sum: f64 = estimates.iter().map(|&e| (e - mean) * (e - mean)).sum();
    (var_sum / (b as f64 - 1.0)).sqrt()
}

// ⛔ `recover_untempered_rung` is DELETED, not merely unused.  It recovered a rung's statistic by
//    DIVIDING the recorded total by β (β>0) or reading a second series (β=0) — the two-route
//    carried-vs-recomputed seam.  Since 2026-12-16 β is the SUBSTITUTION temperature, so the recorded
//    series is `β·logSub + logIndel` and dividing it by β recovers NOTHING.  The statistic is
//    `log p_sub`, RE-PEELED per sampled history (`engine_log_sub`) by the one caller that needs it.
//    Keeping a dead helper that encodes the retired route is how a future caller reintroduces it.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ladder_endpoints_exact() {
        let b = beta_ladder(50, 0.3);
        assert_eq!(b.len(), 51);
        assert_eq!(b[0], 0.0);
        assert_eq!(b[50], 1.0);
        for k in 1..51 { assert!(b[k] > b[k - 1]); }
    }

    #[test]
    fn estimator_two_rung_known() {
        // K=1, betas=[0,1], one sample per rung: log r_0 = -ln(1) + (1·s0) = s0 at rung 0.
        let per = vec![vec![3.0], vec![0.0]];
        let (ml, inc) = stepping_stone_estimator(&per, &[0.0, 1.0]);
        assert!((ml - 3.0).abs() < 1e-15);
        assert_eq!(inc.len(), 1);
        assert!((inc[0] - 3.0).abs() < 1e-15);
    }

    // ========================================================================
    // ★★ W12 port of `ts/__tests__/posterior-stepping-stone.test.ts` — the EXACT analytical case plus
    // the ladder and bootstrap properties the existing three do not reach.
    // ========================================================================

    /// **A CONSTANT log-likelihood across every rung gives `log p(D) = c` EXACTLY — and each increment
    /// is `(β_{k+1} − β_k)·c`.**
    ///
    /// ⛔ The one configuration with a closed form, and it pins the estimator's SHAPE rather than a
    /// number: with every `logL_i = c` the inner `logSumExp` is `ln N_k + Δβ·c`, the `−ln N_k` cancels
    /// exactly, and the increments telescope to `c·Σ Δβ = c·(1 − 0) = c`. An estimator that forgot the
    /// `−ln N_k` normaliser, or that used `β_k` instead of `Δβ`, is still monotone and still looks like
    /// a marginal likelihood — and fails here.
    ///
    /// ⚠ Checked across several ladder shapes AND several sample counts, because the `−ln N_k`
    /// cancellation is exactly what an unequal-`N_k` ladder would expose.
    #[test]
    fn a_constant_log_likelihood_gives_the_estimator_that_constant_exactly() {
        for &c in &[-12.5f64, 0.0, 3.25] {
            for &(k, alpha) in &[(4usize, 0.3f64), (8, 1.0), (3, 2.0)] {
                let betas = beta_ladder(k, alpha);
                // Deliberately UNEQUAL sample counts per rung, so a dropped `−ln N_k` cannot cancel.
                let per_rung: Vec<Vec<f64>> = (0..=k).map(|r| vec![c; 1 + r * 3]).collect();
                let (total, incs) = stepping_stone_estimator(&per_rung, &betas);
                assert!((total - c).abs() < 1e-9, "K={k} α={alpha} c={c}: total {total} != {c}");
                assert_eq!(incs.len(), k, "expected {k} increments");
                for (kk, &inc) in incs.iter().enumerate() {
                    let want = (betas[kk + 1] - betas[kk]) * c;
                    assert!((inc - want).abs() < 1e-9, "increment {kk}: {inc} != {want}");
                }
            }
        }
    }

    /// **The β ladder runs 0 → 1, is strictly increasing, and `α` controls its CONCENTRATION.**
    ///
    /// ⛔ The endpoints are a hard requirement of the estimator (it asserts them), and `α < 1` is what
    /// packs the rungs toward β = 0 — which is where the integrand varies fastest and where the whole
    /// method's accuracy lives. ⚠ Asserting only "strictly increasing" would pass a UNIFORM ladder,
    /// i.e. an `α` that is being ignored.
    #[test]
    fn the_beta_ladder_spans_zero_to_one_and_alpha_concentrates_it_near_zero() {
        for &k in &[1usize, 4, 16] {
            for &alpha in &[0.3f64, 1.0, 3.0] {
                let b = beta_ladder(k, alpha);
                assert_eq!(b.len(), k + 1, "K={k}: {} points", b.len());
                assert_eq!(b[0], 0.0, "β_0 is not 0");
                assert!((b[k] - 1.0).abs() < 1e-12, "β_K = {} is not 1", b[k]);
                for w in b.windows(2) {
                    assert!(w[1] > w[0], "K={k} α={alpha}: not strictly increasing: {b:?}");
                }
            }
        }
        // α = 1 is the UNIFORM ladder; α < 1 packs rungs near 0; α > 1 packs them near 1.
        let k = 8usize;
        let uniform = beta_ladder(k, 1.0);
        for (i, &x) in uniform.iter().enumerate() {
            assert!((x - i as f64 / k as f64).abs() < 1e-12, "α=1 is not uniform at {i}: {x}");
        }
        let low = beta_ladder(k, 0.3);
        let high = beta_ladder(k, 3.0);
        assert!(low[1] < uniform[1], "α=0.3 did not pack the first rung toward 0 ({} vs {})", low[1], uniform[1]);
        assert!(high[1] > uniform[1], "α=3.0 did not push the first rung away from 0");
        // ⛔ NON-VACUITY: the three ladders must be genuinely different, not three spellings of uniform.
        assert!((low[1] - high[1]).abs() > 1e-3, "α has no effect on the ladder");
    }

    /// **The bootstrap SE is 0 when every rung is degenerate, and positive when it is not.**
    ///
    /// ⛔ The zero case is the sharp one: if every sample in a rung is identical, resampling with
    /// replacement cannot change anything, so the SE must be EXACTLY 0 — and a bootstrap that
    /// accidentally resampled across rungs, or that perturbed the estimate, could not produce that.
    /// ⚠ And it must still consume its RNG in the same order (the comment records that rung K is
    /// resampled even though the estimator ignores it, to keep the stream synced with TS), which is
    /// why the positive case is checked for REPRODUCIBILITY at a fixed seed rather than just for
    /// being non-zero.
    #[test]
    fn the_bootstrap_se_is_zero_on_degenerate_rungs_and_reproducible_otherwise() {
        let betas = beta_ladder(4, 0.3);
        let degenerate: Vec<Vec<f64>> = (0..=4).map(|_| vec![-7.5f64; 6]).collect();
        let se = stepping_stone_bootstrap_se(&degenerate, &betas, 32, 11);
        assert_eq!(se, 0.0, "a degenerate ladder gave SE {se}");

        // A spread rung ⇒ positive SE, and the SAME seed reproduces it bit-for-bit.
        let spread: Vec<Vec<f64>> = (0..=4)
            .map(|r| (0..8).map(|i| -7.5 + (r as f64) * 0.1 + (i as f64) * 0.37).collect())
            .collect();
        let a = stepping_stone_bootstrap_se(&spread, &betas, 32, 11);
        let b = stepping_stone_bootstrap_se(&spread, &betas, 32, 11);
        assert!(a > 0.0, "a spread ladder gave SE {a}");
        assert_eq!(a.to_bits(), b.to_bits(), "the bootstrap is not reproducible at a fixed seed");
        // A DIFFERENT seed must give a different draw, or the seed is not reaching the resampler.
        let c = stepping_stone_bootstrap_se(&spread, &betas, 32, 12);
        assert_ne!(a.to_bits(), c.to_bits(), "the bootstrap ignores its seed");
    }
}

#[cfg(test)]
mod se_localisation {
    use super::*;

    /// **Given the SAME per-rung samples, the two tiers' estimator AND bootstrap SE agree to the
    /// BIT.**  Frozen from the live reference (`steppingStoneEstimator` /
    /// `steppingStoneBootstrapSE` with `mersenneTwisterRNG(42)`) on the synthetic ladder below.
    ///
    /// ⛔ This exists to LOCALISE a cross-tier SE disagreement, which is otherwise expensive to
    /// chase: `marginal-likelihood` reported a ~7e-16 relative difference in `logSE` while its
    /// ESTIMATE was bit-identical, and the obvious reading — "float-order inside the resample
    /// reduction" — was WRONG.  With this cell green, a future SE divergence is upstream in the
    /// per-rung SAMPLES and the search starts there, not here.
    ///
    /// ⚠ The duplicates are deliberate: the real bootstrap resamples WITH REPLACEMENT, so a
    /// multiset with repeated values is what stresses `log_sum_exp`'s max path.  A fixture of
    /// distinct values would not exercise the thing the reduction is suspected of.
    #[test]
    fn the_reduction_is_bit_identical_to_the_reference_given_the_same_samples() {
        let betas = [0.0, 0.0625, 0.25, 0.5625, 1.0];
        let per_rung: Vec<Vec<f64>> = (0..=4)
            .map(|k| (0..40).map(|i| -100.0 - (k as f64) * 10.0 - ((i % 7) as f64) * 0.5).collect())
            .collect();
        // Frozen from the reference, transcribed WHILE IT STILL EXISTS.
        assert_eq!(stepping_stone_estimator(&per_rung, &betas).0.to_bits(), 0xc05e_a218_3695_b48e,
            "estimator diverged from the reference on identical samples");
        assert_eq!(stepping_stone_bootstrap_se(&per_rung, &betas, 20, 42).to_bits(), 0x3fbc_bce2_51d4_40ab,
            "bootstrap SE diverged from the reference on identical samples - the divergence IS in the \
             reduction, which is the branch the I-1 tail had ruled out");
        // ⛔ NON-VACUITY: a fixture whose rungs carry no spread makes the SE exactly 0, and then
        //   both assertions above would pass against a reduction that does nothing.
        assert!(stepping_stone_bootstrap_se(&per_rung, &betas, 20, 42) > 1e-3,
            "fixture is degenerate: the SE must be resolvably positive for this cell to assert anything");
    }
}
