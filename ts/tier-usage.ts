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
    fallbackStore().warned.clear();   // re-announce any accel fallback per run
}

/** Snapshot the current tally (call at the end of a run). */
export function getTierUsage(): TierUsage {
    const usage = usageStore();
    return { forward: { ...usage.forward }, felsenstein: { ...usage.felsenstein }, dynfield: { ...usage.dynfield } };
}

// ---------------------------------------------------------------------------
// NOISY fallback (Ian's standing rule: a fallback must NEVER be silent).
// When an accelerated kernel drops to a slower tier because the fast one is
// UNAVAILABLE (not chosen), announce it loudly ONCE per reason.  A run may ALSO
// declare a minimum-tier FLOOR via setRequiredTier() — set at the CLI/host
// boundary from a flag/manifest directive (NOT an env var: env-gating in library
// code is a web/CLI + ledger hazard).  When a floor is set and violated, throw.
// ---------------------------------------------------------------------------
function fallbackStore(): { warned: Set<string> } {
    const g = globalThis as unknown as { __evolmovesFallbackWarned?: { warned: Set<string> } };
    return (g.__evolmovesFallbackWarned ??= { warned: new Set<string>() });
}

const TIER_RANK: Record<Tier, number> = { ts: 0, wasm: 1, gpu: 2 };
let requiredTierFloor: Tier | null = null;
/** Run-scoped minimum-tier FLOOR (set at the CLI/host boundary from a flag/manifest, like setBackend).
 *  When set, {@link warnAccelFallback} THROWS instead of warning if the actual tier is below the floor —
 *  so benchmarks / perf runs fail loudly instead of silently producing reference-TS timings. */
export function setRequiredTier(t: Tier | null): void { requiredTierFloor = t; }
export function getRequiredTier(): Tier | null { return requiredTierFloor; }

/**
 * Announce (once per `reason`) that `engine` fell back to a slower `toTier` because the faster tier is
 * UNAVAILABLE, and — if a required-tier floor is set and violated — throw instead.  Call this ONLY on the
 * unintended fallback (WASM couldn't load, GPU dispatch failed), NOT on a tier chosen on purpose (an
 * envelope type only the TS reference supports, or an explicit setBackend('ts')).
 */
export function warnAccelFallback(engine: string, toTier: Tier, reason: string): void {
    if (requiredTierFloor && TIER_RANK[toTier] < TIER_RANK[requiredTierFloor]) {
        throw new Error(
            `[EvolMoves] required tier '${requiredTierFloor}' but ${engine} fell back to '${toTier}' — ${reason}. `
            + `Fix acceleration (rebuild WASM / check the loader), or lower the required tier.`);
    }
    const key = `${engine}:${toTier}:${reason}`;
    const s = fallbackStore();
    if (s.warned.has(key)) return;
    s.warned.add(key);
    if (typeof process !== 'undefined' && process.stderr) {
        process.stderr.write(
            `⚠ [EvolMoves] ${engine} is running on the SLOW '${toTier}' tier (fast tier unavailable): ${reason}. `
            + `This run is NOT accelerated.\n`);
    }
}

/** Compact one-line summary, e.g. "forward: wasm 5021; felsenstein: wasm 15063; dynfield: wasm 88". */
export function summarizeTierUsage(u: TierUsage = usageStore()): string {
    const fmt = (c: TierCounts) => {
        const parts = (['gpu', 'wasm', 'ts'] as Tier[]).filter(t => c[t] > 0).map(t => `${t} ${c[t]}`);
        return parts.length ? parts.join(', ') : 'none';
    };
    return `forward: ${fmt(u.forward)}; felsenstein: ${fmt(u.felsenstein)}; dynfield: ${fmt(u.dynfield)}`;
}
