/**
 * perf-counters.ts — lightweight wall-clock phase accumulators for locating the MCMC hot-path
 * bottleneck in the browser Web Worker, where a real sampling profiler (the JS Self-Profiling API)
 * is unavailable on iOS WebKit.
 *
 * Instrument-based, not sampling-based: a handful of hot functions wrap their body in {@link timedSync}
 * / {@link timedAsync} (or call {@link bumpPerf} with an already-measured span), which accumulate total
 * wall time + call count per label WHEN ENABLED.  OFF by default — each hook is a single boolean test,
 * so Node / the CLI pay ~nothing.  The browser worker calls {@link enablePerfCounters}(true) +
 * {@link resetPerfCounters} at run start and reports {@link getPerfBreakdown} in its periodic perf diag.
 *
 * State lives on a `globalThis` slot, NOT module-locals: the app is code-split, and Vite can emit more
 * than one copy of a small module across chunks — module-local `_on` would then be enabled in one chunk
 * (e.g. felsenstein-wasm) but read as `false` in another (e.g. mcmc-runner), silently dropping that
 * chunk's counters.  A shared global slot makes every chunk see the same state (same fix as the iOS
 * wasm-loader duplication bug).
 */
interface PerfStore { on: boolean; ms: Map<string, number>; n: Map<string, number>; }

function store(): PerfStore {
    const g = globalThis as unknown as { __evolmovesPerf?: PerfStore };
    return (g.__evolmovesPerf ??= { on: false, ms: new Map(), n: new Map() });
}

export function enablePerfCounters(on: boolean): void { store().on = on; }
export function resetPerfCounters(): void { const s = store(); s.ms.clear(); s.n.clear(); }
export function perfCountersOn(): boolean { return store().on; }

/** Add an already-measured `ms` span to `label` (no-op when disabled). */
export function bumpPerf(label: string, ms: number): void {
    const s = store();
    if (!s.on) return;
    s.ms.set(label, (s.ms.get(label) ?? 0) + ms);
    s.n.set(label, (s.n.get(label) ?? 0) + 1);
}

/** Time a synchronous span into `label` (no-op + zero overhead when disabled). */
export function timedSync<T>(label: string, fn: () => T): T {
    if (!store().on) return fn();
    const t0 = performance.now();
    try { return fn(); }
    finally { bumpPerf(label, performance.now() - t0); }
}

/** Time an async span into `label` (no-op + zero overhead when disabled). */
export async function timedAsync<T>(label: string, fn: () => Promise<T>): Promise<T> {
    if (!store().on) return fn();
    const t0 = performance.now();
    try { return await fn(); }
    finally { bumpPerf(label, performance.now() - t0); }
}

/** Accumulated (label, total ms, call count), largest total first. */
export function getPerfBreakdown(): { label: string; ms: number; n: number }[] {
    const s = store();
    return [...s.ms.entries()]
        .map(([label, ms]) => ({ label, ms, n: s.n.get(label) ?? 0 }))
        .sort((a, b) => b.ms - a.ms);
}
