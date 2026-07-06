/**
 * Run-scoped tally of which compute tier (GPU / WASM / TS) each DP engine
 * actually used during a run.  Behaviour-neutral observability: the dispatchers
 * call `recordTier()` at their leaf branch points; a runner calls
 * `resetTierUsage()` at the start and `getTierUsage()` at the end and surfaces
 * the result as metadata (e.g. `MCMCResult.tierUsage`).
 *
 * Run-scoped like `setForwardThresholds` / `setForwardMemoryBudget`: a single
 * module-level accumulator, reset per run.  (Multiple concurrent runs in ONE
 * process would interleave — the campaign runs one chain per worker process, so
 * this is exact in practice.  Cross-process aggregation happens in the harness.)
 *
 * Motivation: before this, answering "did this run use WASM or fall back to TS,
 * or hit the GPU?" required reading the dispatch code + probing `wasmAvailable()`
 * at runtime.  Now it is recorded in the trace.
 */
export type TierEngine = 'forward' | 'felsenstein' | 'dynfield';
export type Tier = 'gpu' | 'wasm' | 'ts';
export interface TierCounts { gpu: number; wasm: number; ts: number }
export type TierUsage = Record<TierEngine, TierCounts>;

function zero(): TierCounts { return { gpu: 0, wasm: 0, ts: 0 }; }

// State on a `globalThis` slot, NOT a module-local: the browser app is code-split and Vite can emit more
// than one copy of this small module, so a module-local `usage` would be written by the dispatcher's chunk
// (e.g. smide-wasm) but read as empty by the reader's chunk (the worker) — dropping that engine's tallies
// (observed: `forward: none` while the forward ran thousands of times).  A shared global slot makes every
// chunk see the same counters (same fix as perf-counters.ts and the iOS wasm-loader duplication bug).
function usageStore(): TierUsage {
    const g = globalThis as unknown as { __evolmovesTierUsage?: TierUsage };
    return (g.__evolmovesTierUsage ??= { forward: zero(), felsenstein: zero(), dynfield: zero() });
}

/** Record one dispatch of `engine` on `tier`.  Called by the dispatchers. */
export function recordTier(engine: TierEngine, tier: Tier): void {
    usageStore()[engine][tier]++;
}

/** Reset the tally (call at the start of a run). */
export function resetTierUsage(): void {
    const u = usageStore();
    u.forward = zero(); u.felsenstein = zero(); u.dynfield = zero();
}

/** Snapshot the current tally (call at the end of a run). */
export function getTierUsage(): TierUsage {
    const usage = usageStore();
    return { forward: { ...usage.forward }, felsenstein: { ...usage.felsenstein }, dynfield: { ...usage.dynfield } };
}

/** Compact one-line summary, e.g. "forward: wasm 5021; felsenstein: wasm 15063; dynfield: wasm 88". */
export function summarizeTierUsage(u: TierUsage = usageStore()): string {
    const fmt = (c: TierCounts) => {
        const parts = (['gpu', 'wasm', 'ts'] as Tier[]).filter(t => c[t] > 0).map(t => `${t} ${c[t]}`);
        return parts.length ? parts.join(', ') : 'none';
    };
    return `forward: ${fmt(u.forward)}; felsenstein: ${fmt(u.felsenstein)}; dynfield: ${fmt(u.dynfield)}`;
}
