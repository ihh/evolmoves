/**
 * Tunable thresholds for SMIDE Forward dispatch — the knobs that decide, per
 * call, between CPU (WASM/TS) and GPU (WGSL), between the row-scan and the
 * anti-diagonal GPU kernels, and between the quadratic full matrix and
 * linear-space (rolling-strip) memory.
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
 * Defaults are deliberately conservative for the GPU (engage it only where its
 * full-envelope win is unambiguous per doc/findings/gpu-smide-forward-
 * benchmarks): an async caller at small sizes stays on the CPU — which also
 * matches how the SBC campaign runs (a swarm of small chains, where N-way CPU
 * parallelism beats one shared GPU).
 */

export interface ForwardThresholds {
    /** √(Lx·Ly) BELOW this ⇒ the GPU dispatch/readback overhead isn't amortised
     *  (and a swarm of such calls is better served by CPU parallelism); use the
     *  CPU.  AT/ABOVE ⇒ the full-envelope GPU is eligible.  Default 200: the
     *  findings show the GPU's full-envelope win is clear at 200² (≈5.7× at
     *  A=20) and absent/negative below ~150; `profileForwardThresholds()`
     *  refines it per platform/alphabet. */
    gpuMinGeoMean: number;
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
    gpuMinGeoMean: 200,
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
