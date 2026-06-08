//! 2-FB-pass invariant: FB at τ_init → NR on log(τ) → FB at τ*.
//!
//! Mirrors `ts/fsa/pair_posteriors.ts`.  Per the FSA paper / porting notes,
//! exactly two FB passes per pair — no third "verification" pass.

use crate::math::Real;
use crate::fsa::pair_fb::{build_pair_hmm_params, forward_backward};
use crate::fsa::newton::newton_on_log_tau;
use rustc_hash::FxHashMap;

#[derive(Clone, Debug)]
pub struct PairPosteriorsResult {
    /// Sparse posterior alignment probabilities keyed (i, j) 1-indexed.
    pub match_post: FxHashMap<(usize, usize), Real>,
    pub tau_star: Real,
    pub log_z: Real,
    pub log_z_init: Real,
}

pub fn pair_posteriors(
    x: &[u32], y: &[u32],
    lambda: Real, mu: Real, r: Real,
    qsub_rows: &[Vec<Real>], pi: &[Real],
    tau_init: Real,
    threshold: Real,
    n_newton_iters: usize,
) -> PairPosteriorsResult {
    // Pass #1 at τ_init with low threshold (need accurate counts).
    let params1 = build_pair_hmm_params(lambda, mu, r, tau_init, qsub_rows, pi);
    let fb1 = forward_backward(x, y, &params1, 1e-6);

    // NR on log(τ)
    let nr = newton_on_log_tau(
        lambda, mu, r, tau_init, qsub_rows, &fb1.n, &fb1.w, n_newton_iters,
    );

    // Pass #2 at τ*
    let params2 = build_pair_hmm_params(lambda, mu, r, nr.tau, qsub_rows, pi);
    let fb2 = forward_backward(x, y, &params2, threshold);

    PairPosteriorsResult {
        match_post: fb2.match_post,
        tau_star: nr.tau,
        log_z: fb2.log_z,
        log_z_init: fb1.log_z,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similar_seqs_finite_output() {
        let lambda = 0.03;
        let mu = 0.032;
        let r = 0.65;
        let q_rows = vec![vec![-1.0, 1.0], vec![1.0, -1.0]];
        let pi = vec![0.5, 0.5];
        let x = vec![0u32, 1, 0, 1, 0, 1];
        let y = vec![0u32, 1, 0, 1, 0, 1];
        let res = pair_posteriors(&x, &y, lambda, mu, r, &q_rows, &pi, 1.0, 1e-2, 5);
        // NR optimum may land anywhere in [TAU_MIN, TAU_MAX] depending on the
        // gradient sign at τ_init; only check finiteness + bounds.  Parity
        // fixtures will pin exact values vs TS.
        assert!(res.tau_star > 0.0 && res.tau_star <= crate::fsa::newton::TAU_MAX);
        assert!(res.log_z.is_finite());
        assert!(res.log_z_init.is_finite());
    }
}
