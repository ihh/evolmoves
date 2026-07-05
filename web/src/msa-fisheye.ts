/**
 * msa-fisheye.ts — the pure math for the live MSA "exponentially-decaying magnifying glass".
 *
 * The live alignment overview looks static because each MCMC move only touches one or two cells.
 * To make change visible WITHOUT a colour heatmap, we distort GEOMETRY: a mutation at cell (row r,
 * column c) magnifies that COLUMN's width (the primary effect) and that ROW's height (a subtler,
 * tempered effect), each proportional to an exponentially-decaying recency-of-change.  A fast-varying
 * region collectively bulges into a nonlinear local zoom that fades back to uniform as it settles.
 *
 * Two pure, testable pieces live here (no DOM, no React):
 *   - {@link updateActivity}: the per-sample recency bookkeeping (decay everything, light up changed
 *     cells' row+column to 1, resize on indel-driven width change).
 *   - {@link allocate}: the fixed-total pixel allocator shared by both axes (Σ px == totalPx exactly,
 *     each ≥ 1, proportional to weight).
 */

/** Per-sample multiplicative decay of activity (≈0.82 ⇒ a change is ~half-forgotten after ~4 samples). */
export const ACTIVITY_DECAY = 0.82;
/** Column-width magnification: a just-changed column is ~(1+MAG_H)× the width of a fully-settled one. */
export const MAG_H = 12;
/** Row-height magnification: MUCH subtler / tempered — a just-changed row is only ~(1+MAG_V)× a settled one. */
export const MAG_V = 2.5;

/**
 * Fold one thinned sample into the per-column / per-row recency-of-change activity.
 *
 * Steps (order matters): (1) decay every existing entry by `decay`; (2) resize to the current matrix
 * shape — new indices (a freshly-inserted alignment column, or a guard-against row) start at 1; (3) for
 * every CHANGED cell (r,c) set colActivity[c]=1 AND rowActivity[r]=1 (a mutation lights up both its
 * column and its row).  A cell is changed iff there was no previous matrix, or it is beyond the previous
 * matrix's bounds, or its residue code differs from before.
 *
 * Pure: returns FRESH arrays; does not mutate the inputs.
 *
 * @param prevMatrix  the previous sample's residue matrix, or null on the first sample (⇒ everything changed).
 * @param curMatrix   the current sample's residue matrix (rows × cols of residue codes; -1 = gap).
 * @param colActivity previous per-column activity (any length; re-fitted to the current width).
 * @param rowActivity previous per-row activity (any length; re-fitted to the current row count).
 * @param decay       multiplicative decay in (0,1); {@link ACTIVITY_DECAY} in production.
 */
export function updateActivity(
    prevMatrix: number[][] | null,
    curMatrix: number[][],
    colActivity: number[],
    rowActivity: number[],
    decay: number,
): { colActivity: number[]; rowActivity: number[] } {
    const R = curMatrix.length;
    const W = R > 0 ? curMatrix[0].length : 0;

    // (1)+(2): decayed carry-over where an old entry exists, else 1 for a brand-new index.
    const col = new Array<number>(W);
    for (let c = 0; c < W; c++) col[c] = c < colActivity.length ? colActivity[c] * decay : 1;
    const row = new Array<number>(R);
    for (let r = 0; r < R; r++) row[r] = r < rowActivity.length ? rowActivity[r] * decay : 1;

    // (3): light up the row + column of every changed cell.
    const prevRows = prevMatrix ? prevMatrix.length : 0;
    const prevCols = prevMatrix && prevRows > 0 ? prevMatrix[0].length : 0;
    for (let r = 0; r < R; r++) {
        const curRow = curMatrix[r];
        const prevRow = prevMatrix && r < prevRows ? prevMatrix[r] : null;
        for (let c = 0; c < W; c++) {
            const changed = prevMatrix === null || r >= prevRows || c >= prevCols || curRow[c] !== prevRow![c];
            if (changed) { col[c] = 1; row[r] = 1; }
        }
    }
    return { colActivity: col, rowActivity: row };
}

/**
 * Allocate `totalPx` integer pixels across `weights.length` cells so the totals are EXACT and every cell
 * gets at least one pixel: `Σ result == totalPx`, `result[i] ≥ 1`, and the surplus above the mandatory
 * 1-each baseline is split proportionally to `weights` (largest-remainder rounding).  All-equal weights
 * ⇒ a near-uniform split; a heavy weight ⇒ proportionally more pixels.
 *
 * The caller must supply `totalPx ≥ weights.length` (each cell needs ≥ 1 px); if it doesn't, the total is
 * raised to the feasible minimum (one per cell) so the ≥ 1 invariant always holds.
 */
export function allocate(weights: number[], totalPx: number): number[] {
    const n = weights.length;
    if (n === 0) return [];
    const T = Math.max(n, Math.floor(totalPx));           // feasibility: never fewer than one px per cell
    const px = new Array<number>(n).fill(1);
    const extra = T - n;                                  // surplus to distribute above the 1-each baseline
    if (extra <= 0) return px;

    let sum = 0;
    for (const w of weights) if (w > 0) sum += w;
    if (sum <= 0) {                                       // degenerate: no positive weight ⇒ spread evenly
        for (let k = 0; k < extra; k++) px[k % n] += 1;
        return px;
    }

    const ideal = weights.map((w) => (extra * (w > 0 ? w : 0)) / sum);
    let used = 0;
    for (let i = 0; i < n; i++) { const f = Math.floor(ideal[i]); px[i] += f; used += f; }
    let rem = extra - used;                               // 0 ≤ rem < n leftover from flooring
    if (rem > 0) {
        const order = ideal
            .map((x, i) => ({ i, frac: x - Math.floor(x) }))
            .sort((a, b) => b.frac - a.frac);
        for (let k = 0; k < rem; k++) px[order[k].i] += 1;
    }
    return px;
}
