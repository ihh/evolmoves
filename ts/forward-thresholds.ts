/**
 * Tunable thresholds for SMIDE Forward dispatch — the knobs that decide, per
 * call, between the row-scan and the anti-diagonal GPU kernels, and between the
 * quadratic full matrix and linear-space (rolling-strip) memory.  The CPU↔GPU
 * choice itself is NOT here: it is driven entirely by the program-wide
 * `gpuPolicy` (`'both'` ⇒ Forward on GPU; see ts/gpu-policy.ts).  The old length
 * cutoff `gpuMinGeoMean` was ABOLISHED (2026-06-08): the single-call GPU win
 * starts at √(Lx·Ly)≈64 — low enough to be practically irrelevant — and the only
 * regime where a higher cutoff helps (the many-parallel-chains SBC swarm, where
 * one GPU can't beat N cores) is a niche that simply selects `'felsenstein'`.
 *
 * Why this exists: the GPU↔CPU crossover and the rowscan↔antidiag crossover are
 * PLATFORM-specific (GPU model, driver, alphabet size).  Rather than hardcode a
 * single machine's numbers, the dispatch (ts/wasm/smide-wasm.ts
 * `makeSmideForwardAsync`) reads these at runtime, and they can be (a) left at
 * the documented defaults, (b) calibrated by `profileForwardThresholds()`
 * (ts/webgpu/profile-forward.ts), or (c) set by an MCMC config / experiment.
 *
 * Size metric: the GEOMETRIC MEAN √(Lx·Ly) — one number for a possibly
 * rectangular DP, the metric the user specified for the rowscan↔antidiag switch.
 * Memory is measured as the DP cell count (Lx+1)(Ly+1).
 *
 * The remaining defaults are the rowscan↔antidiag crossover (≈1000 on a 2080 Ti
 * at A=20) and the quadratic↔linear-space memory limits (∞ = off); calibrate per
 * platform with `profileForwardThresholds()`.
 */

export interface ForwardThresholds {
    /** √(Lx·Ly) AT/ABOVE this ⇒ use the anti-diagonal kernel (wide diagonals
     *  spread across many SMs); BELOW ⇒ the single-workgroup row-scan.  Default
     *  1000: anti-diag ties row-scan ≤800 and wins from ~1000 (1.4× at 1000²,
     *  2.1× at 2000²) on a 68-SM 2080 Ti. */
    rowscanAntidiagGeoMean: number;
    /** DP cell count (Lx+1)(Ly+1) ABOVE which the CPU path uses linear-space
     *  (O(SMIDE·min(Lx,Ly)) rolling strips) instead of the full O(Lx·Ly) matrix.
     *  Infinity (default) ⇒ never auto-trigger; linear-space stays an explicit
     *  opt-in via `forwardMemoryBudget`. */
    cpuQuadraticCellLimit: number;
    /** Same, for the full-envelope GPU path.  Separate from the CPU limit
     *  because GPU VRAM ≫ a CPU heap budget, so the GPU tolerates a larger
     *  quadratic matrix before linear-space pays off.  Infinity ⇒ off. */
    gpuQuadraticCellLimit: number;
    /** Base-case cell count handed to the linear-space recursion when a
     *  cell-limit auto-triggers it: the subrectangle solved by the full DP at
     *  the bottom of the divide-and-conquer.  (When linear-space is reached via
     *  an explicit finite `forwardMemoryBudget`, that budget is used instead.) */
    linSpaceBaseCaseCells: number;
}

const DEFAULTS: ForwardThresholds = {
    rowscanAntidiagGeoMean: 1000,
    cpuQuadraticCellLimit: Infinity,
    gpuQuadraticCellLimit: Infinity,
    linSpaceBaseCaseCells: 1 << 20, // 1,048,576 cells (~12 MB of f32 dp)
};

let current: ForwardThresholds = { ...DEFAULTS };

/** Snapshot of the active thresholds (a copy; mutating it does nothing). */
export function getForwardThresholds(): ForwardThresholds {
    return { ...current };
}

/** Override one or more thresholds (merged onto the current values).  Run-scoped
 *  like `setForwardMemoryBudget`: callers that change it for a region should
 *  restore it in a `finally`. */
export function setForwardThresholds(t: Partial<ForwardThresholds>): void {
    current = { ...current, ...t };
}

/** Restore the documented defaults. */
export function resetForwardThresholds(): void {
    current = { ...DEFAULTS };
}

/** The compiled-in defaults (a copy), for tests / profiler reporting. */
export function defaultForwardThresholds(): ForwardThresholds {
    return { ...DEFAULTS };
}
