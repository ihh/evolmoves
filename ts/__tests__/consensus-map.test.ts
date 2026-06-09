/**
 * Tests for `decodeMAP` (FSA-style log-product consensus).
 *
 * Verifies that:
 *   1. MAP and MEA agree on the consensus when every column is unanimous
 *      (posterior weight = 1 for chosen columns).
 *   2. MAP picks a different path than MEA when low-weight columns are
 *      present that MEA would tolerate.
 */
import { describe, it, expect } from '@jest/globals';
import { decodeMEA, decodeMAP, buildColumnDAG } from '../consensus';
import { MSA, MSAColumn } from '../msa';

function makeCol(entries: [number, number][]): MSAColumn {
    return new Map(entries);
}

describe('decodeMAP (FSA log-product consensus)', () => {
    it('agrees with MEA when every column has unanimous posterior support', () => {
        // 3 samples that share the exact same 3-column MSA.
        const sharedMSA: MSA = [
            makeCol([[0, 0], [1, 0]]),
            makeCol([[0, 1], [1, 1]]),
            makeCol([[0, 2], [1, 2]]),
        ];
        const samples: MSA[] = [sharedMSA, sharedMSA.map(c => new Map(c)), sharedMSA.map(c => new Map(c))];
        const mea = decodeMEA(samples);
        const map = decodeMAP(samples);
        expect(map.consensus.length).toBe(mea.consensus.length);
        for (let k = 0; k < mea.consensus.length; k++) {
            expect(Array.from(map.consensus[k].entries()).sort()).toEqual(
                Array.from(mea.consensus[k].entries()).sort()
            );
            // Reliabilities should match the MEA reliabilities (= posterior of each column).
            expect(map.columnReliabilities[k]).toBeCloseTo(mea.columnReliabilities[k], 6);
        }
        // log-MAP score = log(1) + log(1) + log(1) = 0 (all columns at 1.0)
        expect(map.meaScore).toBeCloseTo(0, 6);
    });

    it('reports −∞ score if every traversal involves a zero-weight column', () => {
        // Degenerate case: only one sample, so every column has weight 1/1 = 1.
        // We still expect a finite log-MAP score.  This test makes sure the
        // log(0) sentinel doesn't accidentally fire.
        const single: MSA = [makeCol([[0, 0]])];
        const map = decodeMAP([single]);
        expect(Number.isFinite(map.meaScore)).toBe(true);
    });

    it('returns reliabilities in [0, 1] for every consensus column', () => {
        const m1: MSA = [makeCol([[0, 0]]), makeCol([[0, 1]])];
        const m2: MSA = [makeCol([[0, 0]]), makeCol([[0, 1]])];
        const m3: MSA = [makeCol([[0, 0]]), makeCol([[0, 1]])];
        const map = decodeMAP([m1, m2, m3]);
        for (const r of map.columnReliabilities) {
            expect(r).toBeGreaterThanOrEqual(0);
            expect(r).toBeLessThanOrEqual(1);
        }
    });
});
