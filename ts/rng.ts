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
 * The exact MT19937 internal state: the 624-word state vector + the index.  This is what the ledger's
 * `seedIn`/`seedOut` must carry — a plain seed is NOT enough to resume a chain (replaying N iterations' worth
 * of draws is prohibitive), and the ledger's bit-exact re-run verification requires the EXACT stream position.
 */
export interface MTState { readonly mt: number[]; readonly mti: number; }

/** An RNG that can snapshot its exact MT19937 state (for a resumable, ledger-verifiable checkpoint). */
export interface CheckpointableRNG extends RandomNumberGenerator {
    /** Snapshot the exact stream position (deep-copied — safe to keep while the RNG keeps drawing). */
    saveState(): MTState;
}

/**
 * A checkpointable MT19937 RNG.  Seed with a number (fresh chain) OR an {@link MTState} (resume an existing
 * chain at its exact stream position — the ledger's "run N more").  `saveState()` captures `seedOut`.
 */
export function checkpointMTRNG(seedOrState: number | MTState): CheckpointableRNG {
    const mt = new MersenneTwister(typeof seedOrState === 'number' ? seedOrState : 0);
    if (typeof seedOrState !== 'number') { mt.mt = seedOrState.mt.slice(); mt.mti = seedOrState.mti; }
    const fn = (() => mt.random() as Real) as CheckpointableRNG;
    // Canonicalise to unsigned: MersenneTwister stores some words as signed int32; the RNG's bit ops are
    // sign-agnostic (same 32-bit pattern), but the CANONICAL state (for hashing + the hex codec) must be
    // unsigned so equal streams have equal seedOut bytes.
    fn.saveState = () => ({ mt: mt.mt.map((x: number) => x >>> 0), mti: mt.mti });
    return fn;
}

/** Compact hex codec for {@link MTState} — the wire form for the ledger's `seedIn`/`seedOut` (625 uint32s,
 *  big-endian, 8 hex chars each; index first).  Self-contained (no crypto dep). */
export function mtStateToHex(s: MTState): string {
    const u32 = (n: number) => (n >>> 0).toString(16).padStart(8, '0');
    return u32(s.mti) + s.mt.map(u32).join('');
}
export function mtStateFromHex(hex: string): MTState {
    if (hex.length % 8 !== 0 || hex.length < 8) throw new Error(`invalid MTState hex (length ${hex.length})`);
    const mti = parseInt(hex.slice(0, 8), 16);
    const mt: number[] = [];
    for (let i = 8; i < hex.length; i += 8) mt.push(parseInt(hex.slice(i, i + 8), 16) >>> 0);
    return { mt, mti };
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

/**
 * A {@link RandomNumberGenerator} that has been FORKED from a parent — an independent stream, safe to hand to
 * an async operation.
 *
 * The brand is nominal: {@link forkRng} / {@link forkRngN} are the ONLY way to obtain one.  So a function that
 * declares its `rng` parameter as `ForkedRng` CANNOT be given the shared master stream (a plain
 * `RandomNumberGenerator` is not assignable to `ForkedRng`) — the async-RNG-interleaving hazard becomes a
 * COMPILE error at the call site, not a latent cross-engine nondeterminism bug.  Async functions that consume
 * the RNG take `ForkedRng`; the top-level chain holds a plain `RandomNumberGenerator` and MUST fork before
 * handing it to any of them.  A `ForkedRng` is still a `RandomNumberGenerator` (draw it normally); the brand
 * only restricts where one can be OBTAINED.  See doc/plans/wasm-everywhere.md (async-RNG determinism).
 */
export type ForkedRng = RandomNumberGenerator & { readonly __forkedRngBrand: unique symbol };

/**
 * Fork a deterministic CHILD RNG stream from `parent`.
 *
 * Consumes exactly ONE draw from `parent` (so the parent's own stream stays deterministic) and uses it to
 * seed a fresh, independent MT19937.  The child is a SEPARATE stream, so an async operation handed the child
 * cannot interleave its draws with the parent's — or with sibling forks.
 *
 * This is the SAFE pattern for RNG use across an async boundary or inside a `Promise.all`: without it, if two
 * concurrent async ops draw from the shared stream, the *order* of draws depends on microtask/scheduling
 * timing, which can differ across JS engines (V8 vs JSC) and silently break the bit-identical ledger.  Fork
 * one child per concurrent op instead (see {@link forkRngN}) and the outcome is deterministic regardless of
 * scheduling.  The {@link ForkedRng} brand makes "fork before an async RNG consumer" a compile-time
 * obligation rather than a convention.  See doc/plans/wasm-everywhere.md.
 */
export function forkRng(parent: RandomNumberGenerator): ForkedRng {
    // One parent draw → a uint32 seed for a fresh MT19937.  MT's seeding separates nearby seeds well, so
    // sibling forks (from consecutive parent draws) yield distinct, uncorrelated child streams.
    const seed = Math.floor(parent() * 0x100000000) >>> 0;
    return mersenneTwisterRNG(seed) as ForkedRng;
}

/**
 * Fork `n` independent child RNGs from `parent` — one per concurrent async op in a `Promise.all`.  Draws `n`
 * parent values (deterministic), returning `n` distinct child streams so the concurrent ops never share or
 * interleave a stream; the aggregate is bit-identical regardless of which op's promise resolves first.
 */
export function forkRngN(parent: RandomNumberGenerator, n: number): ForkedRng[] {
    return Array.from({ length: n }, () => forkRng(parent));
}
