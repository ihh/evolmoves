/**
 * Program-wide compute-backend policy — the ONE switch choosing between the
 * WASM-accelerated kernels and the pure-TypeScript reference on the CPU.
 *
 * This is the set-once replacement for the old `EVOLMOVES_DISABLE_WASM=1`
 * environment variable.  The MCMC kernel must run IDENTICALLY on the web and on
 * the CLI, so it may read NO ambient environment: the backend is a pure function
 * of configuration, chosen at the boundary (CLI / browser host / a test) and
 * read by the kernel via {@link getBackend}.  It mirrors `gpu-policy.ts`'s
 * `setGpuPolicy`/`getGpuPolicy` set-once discipline (GPU/WGSL is the orthogonal
 * axis; this one is WASM-vs-TS on the CPU).
 *
 *   - `'wasm'` — use the Rust/WASM f64 kernels when the artifact is loadable
 *                (the library default; bit-faithful to the TS reference).
 *   - `'ts'`   — force the pure-TypeScript reference path (benchmarks, parity
 *                tests, and hosts where WASM is unavailable / undesired).
 *
 * `getBackend() === 'ts'` is the exact drop-in for the former
 * EVOLMOVES_DISABLE_WASM environment guard at every kernel site.
 */

export type Backend = 'wasm' | 'ts';

export const BACKENDS: readonly Backend[] = ['wasm', 'ts'];

/** Library default: WASM when loadable (each shim falls back to TS on its own if
 *  the artifact is genuinely missing). */
const DEFAULT_BACKEND: Backend = 'wasm';

let current: Backend = DEFAULT_BACKEND;

/** The active compute backend. */
export function getBackend(): Backend {
    return current;
}

/** Set the program-wide backend.  Set-once at the boundary (CLI / host / test);
 *  a test that flips it for a region should restore the previous value in a
 *  `finally` (snapshot via {@link getBackend}). */
export function setBackend(b: Backend): void {
    current = validateBackend(b);
}

/** Restore the library default (`'wasm'`). */
export function resetBackend(): void {
    current = DEFAULT_BACKEND;
}

/** Validate / normalise a backend string that may have come from a JSON config. */
export function validateBackend(b: Backend): Backend {
    if (b !== 'wasm' && b !== 'ts') {
        throw new Error(`invalid backend: ${JSON.stringify(b)} (expected 'wasm' | 'ts')`);
    }
    return b;
}
