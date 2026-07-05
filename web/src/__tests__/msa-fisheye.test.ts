/**
 * Tests for the pure MSA-fisheye math (`web/src/msa-fisheye.ts`): the per-sample recency-of-change
 * bookkeeping (`updateActivity`) and the fixed-total pixel allocator (`allocate`) that together drive
 * the "exponentially-decaying magnifying glass" live alignment view.  Pure functions — no DOM.
 */
import { updateActivity, allocate } from '../msa-fisheye';

describe('updateActivity', () => {
    it('lights the changed cell\'s row AND column to 1, and decays everything else', () => {
        const prev = [[0, 1], [2, 3]];
        const cur = [[0, 9], [2, 3]];                 // only cell (0,1) changed
        const { colActivity, rowActivity } = updateActivity(prev, cur, [0.5, 0.5], [0.5, 0.5], 0.8);
        // column 1 and row 0 lit to 1; the untouched column 0 / row 1 just decayed 0.5*0.8 = 0.4.
        expect(colActivity).toEqual([0.4, 1]);
        expect(rowActivity).toEqual([1, 0.4]);
    });

    it('decays every entry by `decay` when nothing changed', () => {
        const m = [[0, 1], [2, 3]];
        const { colActivity, rowActivity } = updateActivity(m, m, [1, 1], [1, 1], 0.8);
        expect(colActivity).toEqual([0.8, 0.8]);
        expect(rowActivity).toEqual([0.8, 0.8]);
    });

    it('treats a null previous matrix as all-changed (everything → 1)', () => {
        const { colActivity, rowActivity } = updateActivity(null, [[0, 1], [2, 3]], [], [], 0.8);
        expect(colActivity).toEqual([1, 1]);
        expect(rowActivity).toEqual([1, 1]);
    });

    it('resizes to a new (wider) width and starts the new column index at 1', () => {
        const prev = [[0], [1]];
        const cur = [[0, 5], [1, 6]];                 // an inserted column at index 1
        const { colActivity, rowActivity } = updateActivity(prev, cur, [0.5], [0.5, 0.5], 0.8);
        expect(colActivity).toHaveLength(2);
        expect(colActivity[0]).toBeCloseTo(0.4, 12);  // old column, unchanged ⇒ decayed
        expect(colActivity[1]).toBe(1);               // brand-new column ⇒ 1
        // the new column touches every row, so both rows are lit.
        expect(rowActivity).toEqual([1, 1]);
    });

    it('resizes to a new (narrower) width', () => {
        const { colActivity } = updateActivity([[0, 1]], [[0]], [0.5, 0.5], [0.5], 0.8);
        expect(colActivity).toHaveLength(1);
        expect(colActivity[0]).toBeCloseTo(0.4, 12);
    });

    it('does not mutate the input arrays', () => {
        const col = [0.5, 0.5], row = [0.5, 0.5];
        updateActivity([[0, 1], [2, 3]], [[0, 9], [2, 3]], col, row, 0.8);
        expect(col).toEqual([0.5, 0.5]);
        expect(row).toEqual([0.5, 0.5]);
    });
});

describe('allocate', () => {
    it('sums EXACTLY to totalPx and gives every cell ≥ 1', () => {
        for (const [weights, total] of [
            [[1, 1, 1, 1], 4] as const,
            [[1, 1, 1, 1], 8] as const,
            [[3, 1, 4, 1, 5], 23] as const,
            [[10, 1, 1, 1], 10] as const,
            [[0.2, 5, 0.01], 30] as const,
        ]) {
            const px = allocate([...weights], total);
            expect(px.reduce((a, b) => a + b, 0)).toBe(total);
            for (const v of px) expect(v).toBeGreaterThanOrEqual(1);
            expect(px).toHaveLength(weights.length);
        }
    });

    it('gives a heavy weight proportionally more pixels', () => {
        const px = allocate([5, 1], 12);
        expect(px.reduce((a, b) => a + b, 0)).toBe(12);
        expect(px[0]).toBeGreaterThan(px[1]);
    });

    it('splits equal weights ~uniformly', () => {
        const px = allocate([1, 1, 1, 1], 8);
        expect(px).toEqual([2, 2, 2, 2]);
    });

    it('nearly-uniform when equal weights do not divide evenly (largest-remainder)', () => {
        const px = allocate([1, 1, 1], 10);
        expect(px.reduce((a, b) => a + b, 0)).toBe(10);
        for (const v of px) { expect(v).toBeGreaterThanOrEqual(3); expect(v).toBeLessThanOrEqual(4); }
    });

    it('empty weights ⇒ empty allocation', () => {
        expect(allocate([], 100)).toEqual([]);
    });

    it('all-zero weights ⇒ even spread, still exact', () => {
        const px = allocate([0, 0, 0], 7);
        expect(px.reduce((a, b) => a + b, 0)).toBe(7);
        for (const v of px) expect(v).toBeGreaterThanOrEqual(1);
    });

    it('raises an infeasible total (totalPx < n) to one px per cell', () => {
        const px = allocate([1, 1, 1, 1], 2);
        expect(px).toEqual([1, 1, 1, 1]);             // each still ≥ 1
    });
});
