/**
 * run-controls.ts — BOUNDARY helpers that convert a wall-clock time budget into the
 * caller-supplied `MCMCConfig.shouldStop` predicate the kernel consumes.
 *
 * WHY THIS FILE EXISTS (kernel firewall): the MCMC kernel (`runMCMC` in `mcmc-runner.ts`
 * and the pure functions reachable from `browser.ts`) must NOT read ambient time — a
 * `Date.now()` inside the chain is a hidden, machine- and host-dependent input that breaks
 * the WASM-everywhere bit-exact reproducibility contract and makes the same chain take a
 * different path on the CLI vs the browser.  So the kernel owns NO wall clock; the ONLY
 * caller-driven early stop it honours is `config.shouldStop` (→ `stoppedReason: 'cancelled'`).
 *
 * The wall-clock cap that used to live in the runner (the `maxWallClockSeconds ?? 1800`
 * default) now lives HERE, at the boundary: a caller (CLI, SBC, replica/multichain
 * orchestrators, the web worker) builds a `shouldStop` with {@link wallClockShouldStop} and
 * hands it in — the safety cap is unchanged, it just reads the clock outside the kernel.
 *
 * This module reads `Date.now`, so it is DELIBERATELY kept out of the kernel closure: it is
 * on the `kernel-firewall-guard` allow-list and is NOT reachable from `ts/browser.ts`'s
 * import closure (its importers — run-analysis / mcmc-runner / replica / multichain — are all
 * excluded from the in-browser kernel entry).
 */

/**
 * A wall-clock stop predicate: captures a start time NOW and returns `() => elapsed > seconds`.
 * A non-finite budget (e.g. `Infinity`) means "no cap" — the predicate always returns false.
 * Create one per run (or per block) so each gets its own budget window.
 */
export function wallClockShouldStop(seconds: number): () => boolean {
    if (!Number.isFinite(seconds)) return () => false;
    const start = Date.now();
    const capMs = seconds * 1000;
    return () => Date.now() - start > capMs;
}

/**
 * AND-combine several `shouldStop` predicates (any `undefined` ones dropped): the result stops
 * when ANY component wants to stop.  Returns `undefined` when nothing is active (so the caller
 * can leave `config.shouldStop` unset ⇒ the kernel's no-op path ⇒ byte-identical to no stop).
 */
export function combineShouldStop(
    ...fns: (undefined | (() => boolean))[]
): (() => boolean) | undefined {
    const active = fns.filter((f): f is () => boolean => typeof f === 'function');
    if (active.length === 0) return undefined;
    if (active.length === 1) return active[0];
    return () => active.some(f => f());
}
