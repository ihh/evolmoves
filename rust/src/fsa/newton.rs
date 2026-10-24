//! Newton-Raphson on u = log(τ) for the FSA τ-objective.
//!
//! Mirrors `ts/fsa/newton.ts` exactly: fixed 5 steps (configurable), Hessian
//! floor guard, step clip ±1 in log-τ space, output τ clipped to [TAU_MIN,
//! TAU_MAX].  These constants matter for cross-tier parity.

use crate::numerics::detm::DetMath;
use crate::numerics::math::Real;
use crate::fsa::derivatives::tau_objective_derivs;

pub const TAU_MIN: Real = 1e-4;
pub const TAU_MAX: Real = 10.0;
const HESSIAN_FLOOR: Real = 1e-10;
const STEP_CLIP: Real = 1.0;

#[derive(Clone, Debug)]
pub struct NewtonResult {
    pub tau: Real,
    pub iters: usize,
    pub steps: Vec<Real>,
}

pub fn newton_on_log_tau(
    lambda: Real, mu: Real, r: Real,
    tau_init: Real,
    qsub_rows: &[Vec<Real>],
    n: &[[Real; 5]; 5],
    w_rows: &[Vec<Real>],
    n_iters: usize,
    use_indels: bool,
) -> NewtonResult {
    let mut u = tau_init.dln();
    let mut steps = Vec::with_capacity(n_iters);
    for _ in 0..n_iters {
        let tau = u.dexp();
        let (_q1, _q2, g_log, h_log) = tau_objective_derivs(
            lambda, mu, r, tau, qsub_rows, n, w_rows, use_indels,
        );
        let safe = if h_log.abs() > HESSIAN_FLOOR { -h_log } else { 1.0 };
        let mut step = g_log / safe;
        if step > STEP_CLIP { step = STEP_CLIP; }
        if step < -STEP_CLIP { step = -STEP_CLIP; }
        u += step;
        steps.push(step);
    }
    let tau = TAU_MAX.min(TAU_MIN.max(u.dexp()));
    NewtonResult { tau, iters: n_iters, steps }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fsa::{S, M, I, E};

    /// On a trivial single-match-state count distribution, NR should land in
    /// the [TAU_MIN, TAU_MAX] interval and produce non-zero step history.
    #[test]
    fn nr_runs_without_panic() {
        let lambda = 0.03;
        let mu = 0.032;
        let r = 0.65;
        let q_rows = vec![
            vec![-1.0,  1.0],
            vec![ 1.0, -1.0],
        ];
        let mut n = [[0.0; 5]; 5];
        n[S][M] = 1.0;
        n[M][M] = 5.0;
        n[M][I] = 1.0;
        n[I][M] = 1.0;
        n[M][E] = 1.0;
        let w_rows = vec![
            vec![3.0, 1.0],
            vec![1.0, 3.0],
        ];
        let result = newton_on_log_tau(lambda, mu, r, 1.0, &q_rows, &n, &w_rows, 5, true);
        assert!(result.tau > TAU_MIN);
        assert!(result.tau < TAU_MAX);
        assert_eq!(result.steps.len(), 5);
    }
}
