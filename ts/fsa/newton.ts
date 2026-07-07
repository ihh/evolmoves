/**
 * Newton-Raphson on log(τ) for the FSA τ-objective.
 *
 * Reference: doc/handoff `FSA_PORTING_NOTES.md` §4c.  The reference (JAX)
 * implementation in `_pairwise_posteriors_tkf92_jax` runs a fixed 5 Newton
 * steps in log-τ space with the standard safe/clip protections.  Matching
 * that exactly keeps cross-tier numerics consistent.
 */

import { Real , Util } from '../mathutil';
import { tauObjectiveDerivs } from './derivatives';

export interface NewtonResult {
  tau: Real;
  iters: Real;
  steps: Real[];  // signed step in log-τ at each iteration (for diagnostics)
}

const TAU_MIN = 1e-4;
const TAU_MAX = 10;
const HESSIAN_FLOOR = 1e-10;
const STEP_CLIP = 1;

/**
 * Maximise Q(τ) w.r.t. τ via Newton-Raphson on u = log(τ).
 *
 * At each step:
 *   safe = (|h_log| > HESSIAN_FLOOR) ? −h_log : 1
 *   step = clip(g_log / safe, −1, +1)
 *   u   += step
 * Final τ = clip(exp(u), TAU_MIN, TAU_MAX).
 *
 * The objective is concave near the optimum (typically) so this converges in
 * very few steps; the reference ships with `nIters = 5` and that's a
 * reasonable default here too.  Increasing `nIters` rarely changes τ by more
 * than ~1e-12.
 */
export function newtonOnLogTau(args: {
  lambda: Real;
  mu: Real;
  r: Real;
  tauInit: Real;
  Qsub: Real[][];
  N: Real[][];
  W: Real[][];
  nIters?: Real;
  /**
   * Include the pair-HMM transition (indel) term in the objective.  Default
   * `true` (the full joint TKF92-τ MLE, byte-identical to the historical
   * behaviour).  When `false`, Newton fits τ as the substitution-only ML
   * branch length (`Qsub`, `W`), dropping the indel term (λ,μ,r,`N`).  See
   * `distancesFromMSA`'s `useIndels` flag for the rationale.
   */
  useIndels?: boolean;
}): NewtonResult {
  const { lambda, mu, r, Qsub, N, W } = args;
  const nIters = args.nIters ?? 5;
  const useIndels = args.useIndels ?? true;
  let u = Util.log(args.tauInit);
  const steps: Real[] = [];
  for (let it = 0; it < nIters; it++) {
    const tau = Util.exp(u);
    const { gLog, hLog } = tauObjectiveDerivs({ lambda, mu, r, tau, Qsub, N, W, useIndels });
    const safe = Math.abs(hLog) > HESSIAN_FLOOR ? -hLog : 1;
    let step = gLog / safe;
    if (step > STEP_CLIP) step = STEP_CLIP;
    if (step < -STEP_CLIP) step = -STEP_CLIP;
    u += step;
    steps.push(step);
  }
  const tau = Math.min(TAU_MAX, Math.max(TAU_MIN, Util.exp(u)));
  return { tau, iters: nIters, steps };
}
