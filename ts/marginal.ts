/**
 * Marginal log-likelihood `log P(leaves | tree, params)` via
 * Felsenstein-over-alignments.
 *
 * For a 2-leaf tree (A:t_A, B:t_B); the marginal is the sum
 *
 *   P(seq_A, seq_B) = sum_root P_root(root) *
 *                     P(seq_A | root, t_A) *
 *                     P(seq_B | root, t_B)
 *
 * where each per-branch term is the conditional pair HMM Forward
 * likelihood (sum over branch alignments) for ancestor `root` and
 * descendant `seq_X`.  For the unary alphabet there is exactly one
 * sequence per length, so the outer sum reduces to a sum over the
 * root *length*; this is what `unaryMarginal2LeafLogZ` computes.
 *
 * The root distribution is supplied by the caller because evolmoves'
 * spec (`\rootlengthprob`, TKF92 ν-modified geometric) and Machine
 * Boss's `--tkf92-root-unary-id` (TKF91 κ-geometric) disagree; this
 * module is deliberately neutral about which one is "right" and lets
 * tests dial in either.  See `tkf91RootLengthDist` and
 * `tkf92RootLengthDist` below.
 *
 * The general non-unary 2-leaf case (sum over root sequences) and the
 * multi-leaf case (Felsenstein pruning + alignment marginalisation
 * jointly) are not implemented here — both are open work.
 */
import { TKF92CondPairHMM, TKF92Params } from './tkf';
import { SmideForwardMatrix } from './smide';
import { FullEnvelope } from './envelope';
import { Real, Integer } from './mathutil';
import * as Util from './mathutil';

/**
 * Root length distribution function: returns P(L_root = k).
 */
export type RootLengthDist = (k: Integer) => Real;

/**
 * TKF91-style geometric root length distribution:
 *   P(L=k) = κ^k * (1-κ),  κ = λ/μ.
 *
 * This is the distribution Machine Boss's `--tkf92-root-unary-id`
 * uses for the TKF92 fork.
 */
export function tkf91RootLengthDist(
    lambda: Real, mu: Real,
): RootLengthDist {
    if (!(lambda > 0 && mu > 0 && lambda < mu)) {
        throw new Error(
            `tkf91RootLengthDist: require 0 < lambda < mu; got `
            + `lambda=${lambda}, mu=${mu}`,
        );
    }
    const kappa = lambda / mu;
    return (k: Integer) => Math.pow(kappa, k) * (1 - kappa);
}

/**
 * TKF92 ν-modified geometric root length distribution
 * (LaTeX `\rootlengthprob`):
 *   P(L=0)   = 1 - κ
 *   P(L=k>0) = κ * ν^(k-1) * (1-ν),  ν = r + (1-r)κ.
 */
export function tkf92RootLengthDist(
    lambda: Real, mu: Real, r: Real,
): RootLengthDist {
    if (!(lambda > 0 && mu > 0 && lambda < mu)) {
        throw new Error(
            `tkf92RootLengthDist: require 0 < lambda < mu; got `
            + `lambda=${lambda}, mu=${mu}`,
        );
    }
    if (!(r >= 0 && r < 1)) {
        throw new Error(
            `tkf92RootLengthDist: require 0 <= r < 1; got r=${r}`,
        );
    }
    const kappa = lambda / mu;
    const nu = r + (1 - r) * kappa;
    return (k: Integer) => {
        if (k === 0) return 1 - kappa;
        return kappa * Math.pow(nu, k - 1) * (1 - nu);
    };
}

/**
 * Forward log-likelihood of seq_desc (length `lenDesc`) given a unary
 * ancestor sequence of length `lenAnc`, on a single TKF92 branch of
 * length `t`.  Uses TKF92CondPairHMM with the alphabet hidden
 * (emission probabilities are 1 because the alphabet is unary).
 */
function unaryCondForwardLogProb(
    params: TKF92Params,
    t: Real,
    lenAnc: Integer,
    lenDesc: Integer,
): Real {
    const cond = new TKF92CondPairHMM(params, t);
    // Unary alphabet → log-emission profile of every position is [0].
    const profileAnc: Real[][] = Array.from({ length: lenAnc }, () => [0]);
    const profileDesc: Real[][] = Array.from({ length: lenDesc }, () => [0]);
    const env = FullEnvelope(lenAnc, lenDesc, cond.getNumStates());
    const fwd = new SmideForwardMatrix(cond, profileAnc, profileDesc, env);
    return fwd.getLogForward();
}

/**
 * Marginal log P(seq_A, seq_B | (A:t_A, B:t_B);, params) for a unary
 * alphabet, summing over root length.
 *
 * The infinite root-length sum is truncated at `kMax`; default is
 * `lenA + lenB + 30`, which gives many orders of magnitude of
 * convergence headroom for typical TKF92 parameter regimes.  Increase
 * `kMax` if your κ or ν is pathologically close to 1.
 */
export function unaryMarginal2LeafLogZ(
    params: TKF92Params,
    tA: Real,
    tB: Real,
    lenA: Integer,
    lenB: Integer,
    rootDist: RootLengthDist,
    kMax: Integer = lenA + lenB + 30,
): Real {
    const terms: Real[] = [];
    for (let k = 0; k <= kMax; k++) {
        const pRoot = rootDist(k);
        if (pRoot <= 0) continue;
        const logPRoot = Math.log(pRoot);
        const logFA = unaryCondForwardLogProb(params, tA, k, lenA);
        const logFB = unaryCondForwardLogProb(params, tB, k, lenB);
        const term = logPRoot + logFA + logFB;
        if (Number.isFinite(term)) terms.push(term);
    }
    if (terms.length === 0) return -Infinity;
    return Util.logSumExp(terms);
}
