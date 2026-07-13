/**
 * Run-scoped DEBUG channels + accel-tier FLOOR — the boundary translation of the former
 * `process.env.EVOLMOVES_*_DEBUG` / `SMIDE_PROF` env gates.
 *
 * Ian's rule (repeated): library/kernel code must NOT read `process.env` directly — an env read is a
 * web/CLI discrepancy (the browser has no `process.env`) AND a ledger/reproducibility hazard, and it is
 * enforced by `ts/__tests__/kernel-firewall-guard.test.ts`.  Env belongs ONLY at the boundary (the CLI /
 * host), which translates it into config: the CLI reads the env vars ONCE and calls {@link setDebugFlags};
 * library code calls {@link debugFlag} — the same set-once-at-the-boundary pattern as `setBackend` /
 * `setGpuPolicy` / `setForwardMemoryBudget`.
 *
 * State lives on a `globalThis` slot (NOT a module-local `Set`): the browser app is code-split and a
 * bundler can emit more than one copy of this small module, so a module-local set written by the boundary
 * chunk would read empty in a kernel chunk (the same fix as `perf-counters.ts` / `tier-usage.ts`).
 */
interface DebugStore { flags: Set<string>; }
function store(): DebugStore {
    const g = globalThis as unknown as { __evolmovesDebugFlags?: DebugStore };
    return (g.__evolmovesDebugFlags ??= { flags: new Set<string>() });
}

/** Set the active debug channels (call ONCE at the CLI/host boundary; replaces any previous set). */
export function setDebugFlags(channels: readonly string[]): void {
    const s = store().flags; s.clear();
    for (const c of channels) if (c) s.add(c);
}

/** Is a debug channel active?  Library code calls this instead of reading `process.env`. */
export function debugFlag(channel: string): boolean { return store().flags.has(channel); }

/** Canonical channel names (avoid stringly-typed drift). */
export const DEBUG_CHANNELS = {
    wgsl: 'wgsl',           // WGSL dispatch diagnostics (was EVOLMOVES_DEBUG_WGSL / EVOLMOVES_WEBGPU_DEBUG)
    fels: 'fels',           // Felsenstein WASM/TS fallback diagnostics (was EVOLMOVES_FELS_DEBUG)
    smideProf: 'smide-prof', // SMIDE GPU dispatch profiling (was SMIDE_PROF)
} as const;
