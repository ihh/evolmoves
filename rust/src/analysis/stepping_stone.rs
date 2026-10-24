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

/// Recover a rung's UNTEMPERED logL samples from the engine's recorded series.  For `β>0`, TS divides
/// the β-scaled `logLikelihoodThinned` back out as `v · (1/β)` (the `1/β` computed FIRST — match the
/// IEEE op order exactly).  For `β=0` the tempered series is all 0; the UNTEMPERED thinned series
/// (the engine's raw `cur_ll`, == TS's `makeTKFLogLikelihood` re-eval on the sampled history) is used.
pub fn recover_untempered_rung(beta: f64, tempered_thinned: &[f64], untempered_thinned: &[f64]) -> Vec<f64> {
    if beta > 0.0 {
        let inv = 1.0 / beta;
        tempered_thinned.iter().map(|&v| v * inv).collect()
    } else {
        untempered_thinned.to_vec()
    }
}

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

    #[test]
    fn recover_beta0_uses_untempered() {
        let r = recover_untempered_rung(0.0, &[0.0, 0.0], &[-5.0, -6.0]);
        assert_eq!(r, vec![-5.0, -6.0]);
        // β>0: divide back out with 1/β first.
        let r2 = recover_untempered_rung(0.5, &[-2.5, -3.0], &[0.0, 0.0]);
        assert_eq!(r2, vec![-2.5 * 2.0, -3.0 * 2.0]);
    }
}
