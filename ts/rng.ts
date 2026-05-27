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
 * Default seeded RNG factory used across the codebase.  Aliased to
 * Mersenne-Twister (MT19937) for principled statistical work: the
 * previous default (legacy glibc-style LCG with 2^31 period and
 * notoriously poor lattice structure on k-tuples) was unsuitable
 * for SBC, detailed-balance diagnostics, or any analysis where
 * draw quality matters.  Use {@link lcgRNG} explicitly if a test
 * needs bit-compatibility with pre-2026-05-24 traces.
 */
export const seededRNG = mersenneTwisterRNG;

/**
 * RNG wrapper that tracks the number of times it has been called.
 *
 * Used for per-proposal debug replay: log the callCount before each MCMC
 * proposal, then later fast-forward a fresh RNG (via `fastForwardRNG`)
 * past the recorded count to land on the same RNG state at the start of
 * that specific proposal — replay one proposal in isolation without
 * re-running the whole chain.
 */
export interface CountedRNG {
    (): Real;
    getCallCount(): number;
}

export function withCallCount(rng: RandomNumberGenerator): CountedRNG {
    let n = 0;
    const fn = (() => { n++; return rng(); }) as CountedRNG;
    fn.getCallCount = () => n;
    return fn;
}

/**
 * Build a fresh RNG (via the given factory) seeded with `seed`, and
 * advance it by `n` calls so the next `rng()` invocation matches what
 * the original chain saw at callCount=n.
 *
 * Defaults to MT19937 (same as `seededRNG`).  Pass `lcgRNG` if replaying
 * a pre-2026-05-24 LCG-based chain.
 */
export function fastForwardRNG(
    seed: number, n: number,
    factory: (s: number) => RandomNumberGenerator = mersenneTwisterRNG,
): RandomNumberGenerator {
    const rng = factory(seed);
    for (let i = 0; i < n; i++) rng();
    return rng;
}
