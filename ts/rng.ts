/**
 * Shared seeded random number generators.
 *
 * Centralises the previously-duplicated LCG implementation that was
 * copy-pasted across `mcmc-runner.ts`, `integration.test.ts`,
 * `statistical.test.ts`, and `mcmc-runner.test.ts`.  Every consumer should
 * import from here so a single change of generator (e.g. swapping in
 * Mersenne-Twister for new statistical work) is a one-line update.
 */
import MersenneTwister from 'mersennetwister';
import { RandomNumberGenerator, Real } from './mathutil';

/**
 * Linear congruential generator preserving the parameters used historically
 * across the codebase: state = (state * 1103515245 + 12345) & 0x7fffffff,
 * returning state / 0x7fffffff.  Behaviour is preserved bit-for-bit so that
 * existing seeded test traces do not shift.
 *
 * The LCG has poor statistical properties; for any new work where the
 * quality of the draws matters (simulation-based calibration, marginal-
 * likelihood estimates, etc.) prefer {@link mersenneTwisterRNG}.
 */
export function lcgRNG(seed: number): RandomNumberGenerator {
    let state = seed;
    return () => {
        state = (state * 1103515245 + 12345) & 0x7fffffff;
        return state / 0x7fffffff;
    };
}

/**
 * Mersenne-Twister-backed RNG (npm package `mersennetwister`, MT19937).
 * Suitable for statistical work; not bit-compatible with {@link lcgRNG} so
 * existing tests should keep using lcgRNG.
 */
export function mersenneTwisterRNG(seed: number): RandomNumberGenerator {
    const mt = new MersenneTwister(seed);
    return () => mt.random() as Real;
}

/**
 * Default seeded RNG factory used across the codebase.  Aliased to the LCG
 * to preserve existing trace fixtures; treat this as the canonical entry
 * point and call sites should not depend on the underlying algorithm.
 */
export const seededRNG = lcgRNG;
