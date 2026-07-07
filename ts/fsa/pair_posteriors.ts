/**
 * Pair-posterior pipeline: the 2-FB-pass invariant.
 *
 * Per `~/tkf-mixdom/FSA_PORTING_NOTES.md` §1, the FSA aligner's per-pair
 * routine is:
 *   1. FB pass #1 at τ_init=1.0 → expected counts N, W
 *   2. Newton-Raphson on log(τ) for `nIters` steps (default 5) using
 *      analytic derivatives → τ*
 *   3. FB pass #2 at τ* → residue-alignment posteriors P(i ~ j)
 * Exactly two FB passes per pair.  Don't add a third "verification" pass.
 */

import { Real , Util } from '../mathutil';
import { buildPairHMMParams, forwardBackward, PairFBResult } from './pair_fb';
import { newtonOnLogTau } from './newton';

export interface PairPosteriorsResult {
  /** Sparse posterior alignment probabilities, keyed "i,j" (1-indexed). */
  matchPost: Map<string, Real>;
  /** Optimised evolutionary distance τ. */
  tauStar: Real;
  /** logZ at τ* (pass #2's marginal log-likelihood). */
  logZ: Real;
  /** logZ at τ_init (pass #1's marginal log-likelihood). */
  logZInit: Real;
}

/**
 * Compute pair posteriors via FB → NR → FB.
 *
 * `params` carries the fixed model parameters (λ, μ, r, Q, π).  `tauInit`
 * defaults to 1.0 per the JAX reference.  `threshold` controls sparsity of
 * the output map; default 1e-2 per the FSA paper.  `nNewtonIters` defaults
 * to 5.
 */
export function pairPosteriors(args: {
  X: number[];
  Y: number[];
  lambda: Real;
  mu: Real;
  r: Real;
  Qsub: Real[][];
  pi: Real[];
  tauInit?: Real;
  threshold?: Real;
  nNewtonIters?: Real;
  /** When set, keep the top ceil(topKFactor · L · ln L) match posteriors per pair
   *  (L = max(Lx, Ly)) instead of every posterior >= threshold.  Adaptive to the
   *  pair so divergent pairs still contribute their strongest candidates (avoids
   *  the near-diagonal collapse a fixed threshold causes at depth), while bounding
   *  the returned map at O(L log L). */
  topKFactor?: Real;
}): PairPosteriorsResult {
  const tauInit = args.tauInit ?? 1.0;
  const threshold = args.threshold ?? 1e-2;
  const nIters = args.nNewtonIters ?? 5;
  const L = Math.max(args.X.length, args.Y.length);
  const topK = args.topKFactor !== undefined
    ? Math.ceil(args.topKFactor * L * Util.log(Math.max(2, L)))
    : undefined;

  // Pass #1
  const params1 = buildPairHMMParams({
    lambda: args.lambda, mu: args.mu, r: args.r, tau: tauInit,
    Qsub: args.Qsub, pi: args.pi,
  });
  // Pass #1 is used only for its transition/emission counts (N, W) to refit τ.
  // N and W accumulate ALL posterior mass regardless of `threshold` (which only
  // gates the `matchPost` map), and fb1.matchPost is never read — so use a
  // threshold above 1 to skip building that (otherwise dense) map entirely.  This
  // is output-identical and removes the dominant cost at large L (a near-L²
  // Map build per pair), which is what made the warm-start intractable at depth.
  const fb1 = forwardBackward(args.X, args.Y, params1, 2.0 /* skip matchPost; counts are threshold-independent */);

  // NR on log(τ)
  const nr = newtonOnLogTau({
    lambda: args.lambda, mu: args.mu, r: args.r,
    tauInit, Qsub: args.Qsub, N: fb1.N, W: fb1.W, nIters,
  });

  // Pass #2
  const params2 = buildPairHMMParams({
    lambda: args.lambda, mu: args.mu, r: args.r, tau: nr.tau,
    Qsub: args.Qsub, pi: args.pi,
  });
  const fb2 = forwardBackward(args.X, args.Y, params2, threshold, topK);

  return {
    matchPost: fb2.matchPost,
    tauStar: nr.tau,
    logZ: fb2.logZ,
    logZInit: fb1.logZ,
  };
}
