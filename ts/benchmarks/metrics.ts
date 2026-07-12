/**
 * Cross-tool benchmark metrics (F4.5) — PERFORMANCE (ESS/second) + CONSISTENCY (posterior agreement).
 *
 * Both reuse the project's own `effectiveSampleSize` (autocorrelation-time ESS, `ts/diagnostics.ts`) so a
 * tool's trace is scored by the SAME estimator EvolMoves reports for itself.
 *
 *   - PERFORMANCE: ESS/second = ESS(trace column) / wall-clock seconds.  We report per-quantity and the
 *     BOTTLENECK (min over the compared quantities) — the honest "effective samples per second" a user gets,
 *     limited by the slowest-mixing quantity.
 *   - CONSISTENCY: for each shared quantity, compare each tool's posterior MEAN against every other's, scaled
 *     by the Monte-Carlo standard error (MCSE = sd/√ESS).  |Δmean| / √(MCSE_a² + MCSE_b²) is a z-score; two
 *     correct samplers targeting the same posterior agree to within a few MCSEs (it is a difference-of-means
 *     test with MC-error-inflated variances).  A large z flags a genuine disagreement (a bug in one tool's
 *     model, or a non-matched config) — NOT just slow mixing (MCSE already accounts for ESS).
 */

import { effectiveSampleSize } from '../diagnostics';

export interface ColumnStats {
    n: number;            // post-burn-in sample count
    mean: number;
    sd: number;           // sample standard deviation
    ess: number;          // effective sample size
    mcse: number;         // Monte-Carlo standard error of the mean = sd/√ess
}

export function columnStats(values: number[]): ColumnStats {
    const n = values.length;
    if (n === 0) return { n: 0, mean: NaN, sd: NaN, ess: NaN, mcse: NaN };
    const mean = values.reduce((a, b) => a + b, 0) / n;
    const varr = n > 1 ? values.reduce((a, b) => a + (b - mean) * (b - mean), 0) / (n - 1) : 0;
    const sd = Math.sqrt(varr);
    const ess = effectiveSampleSize(values);
    const mcse = ess > 0 ? sd / Math.sqrt(ess) : NaN;
    return { n, mean, sd, ess, mcse };
}

/** ESS per second for one column's trace given the run's wall-clock. */
export function essPerSecond(values: number[], wallSeconds: number): number {
    if (wallSeconds <= 0) return NaN;
    return effectiveSampleSize(values) / wallSeconds;
}

export interface ToolQuantityResult {
    tool: string;
    quantity: string;
    stats: ColumnStats;
    wallSeconds: number;
    essPerSecond: number;
}

/** A pairwise consistency verdict for one shared quantity between two tools. */
export interface ConsistencyPair {
    quantity: string;
    toolA: string;
    toolB: string;
    meanA: number;
    meanB: number;
    /** |meanA − meanB| / √(mcseA² + mcseB²) — MC-error-scaled mean discrepancy. */
    z: number;
    /** |z| ≤ threshold ⇒ the two posteriors' means agree within MC error. */
    consistent: boolean;
}

/**
 * Compare two tools' post-burn-in samples of the same quantity.  `zThreshold` default 4 — with correct
 * samplers and finite ESS the z is ~N(0,1)-ish, so 4 is a lenient "same posterior" bar that tolerates
 * MCSE under-estimation from autocorrelation while still catching order-of-MCSE-plus disagreements.
 */
export function consistencyPair(
    quantity: string,
    toolA: string, valuesA: number[],
    toolB: string, valuesB: number[],
    zThreshold = 4,
): ConsistencyPair {
    const a = columnStats(valuesA);
    const b = columnStats(valuesB);
    const denom = Math.sqrt(a.mcse * a.mcse + b.mcse * b.mcse);
    const z = denom > 0 && Number.isFinite(denom) ? Math.abs(a.mean - b.mean) / denom : NaN;
    return {
        quantity, toolA, toolB, meanA: a.mean, meanB: b.mean, z,
        consistent: Number.isFinite(z) ? z <= zThreshold : false,
    };
}

/** All pairwise consistency verdicts for one quantity across ≥2 tools' sample sets. */
export function consistencyAcrossTools(
    quantity: string,
    byTool: Array<{ tool: string; values: number[] }>,
    zThreshold = 4,
): ConsistencyPair[] {
    const out: ConsistencyPair[] = [];
    for (let i = 0; i < byTool.length; i++) {
        for (let j = i + 1; j < byTool.length; j++) {
            out.push(consistencyPair(quantity, byTool[i].tool, byTool[i].values, byTool[j].tool, byTool[j].values, zThreshold));
        }
    }
    return out;
}
