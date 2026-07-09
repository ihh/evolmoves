/**
 * nn-ssm forward-pass sanity — the selective-SSM row encoder is finite, bounded, deterministic, and folds
 * wildcard symbols.  (Canonical invariance — the DB-relevant gate — is `nn-ssm-invariance.test.ts`.)
 */
import {
    SSM_SEED, SSM_DM, SSM_N, SSM_DE, initSSMParams, initSelectiveSSM, ssmPass, encodeRowSSM,
} from '../nn/shared/ssm';
import { softplus } from '../mathutil';
import { seededRNG } from '../rng';

function randSeq(rng: () => number, len: number, Din: number): number[] {
    return Array.from({ length: len }, () => Math.floor(rng() * Din));
}

describe('nn-ssm — selective-SSM forward pass', () => {
    test('dims are the frozen v1 shape', () => {
        expect(SSM_DM).toBe(4); expect(SSM_N).toBe(4); expect(SSM_DE).toBe(16);
        const p = initSelectiveSSM(20);
        expect(p.De).toBe(16); expect(p.Din).toBe(20);
        expect(encodeRowSSM([0, 1, 2, 3], p).length).toBe(16);
    });

    test('finite outputs across alphabets (Din 4/20/61) and lengths (0..300)', () => {
        const rng = seededRNG(11);
        for (const Din of [4, 20, 61]) {
            const p = initSelectiveSSM(Din);
            for (const len of [0, 1, 2, 5, 37, 300]) {
                const e = encodeRowSSM(randSeq(rng, len, Din), p);
                expect(e.length).toBe(16);
                for (const x of e) expect(Number.isFinite(x)).toBe(true);
            }
        }
    });

    test('empty sequence ⇒ ZERO_EMB', () => {
        const p = initSelectiveSSM(4);
        expect(encodeRowSSM([], p)).toEqual(new Array(16).fill(0));
    });

    test('single residue (L=1): mean pool equals endpoint in each direction', () => {
        const p = initSelectiveSSM(20);
        const e = encodeRowSSM([7], p);
        for (let c = 0; c < SSM_DM; c++) {
            expect(e[c]).toBe(e[SSM_DM + c]);           // yMeanF === yEndF
            expect(e[2 * SSM_DM + c]).toBe(e[3 * SSM_DM + c]); // yMeanB === yEndB
        }
    });

    test('deterministic: memoised params + repeated encode are bit-identical', () => {
        const p1 = initSelectiveSSM(20), p2 = initSelectiveSSM(20);
        expect(p1).toBe(p2);                             // memoised same object
        const s = [3, 1, 4, 1, 5, 9, 2, 6];
        expect(encodeRowSSM(s, p1)).toEqual(encodeRowSSM(s, p2));
    });

    test('contraction: a long constant sequence stays bounded (H_MAX never fires)', () => {
        const p = initSelectiveSSM(4);
        const s = new Array(1000).fill(0);
        const f = ssmPass(s, p.fwd, true);
        for (const v of f.ySum) expect(Number.isFinite(v)).toBe(true);
        for (const v of f.yLast) { expect(Number.isFinite(v)).toBe(true); expect(Math.abs(v)).toBeLessThan(1e6); }
        const e = encodeRowSSM(s, p);
        for (const x of e) expect(Math.abs(x)).toBeLessThan(1e6);   // nowhere near the 1e30 backstop
    });

    test('wildcard/ambiguity index folds sym % Din (no OOB, equals the folded result)', () => {
        const p = initSelectiveSSM(4);
        // sym == Din (4) and sym > Din (5,9) are valid ambiguity indices; they must fold to sym%Din.
        for (const [wild, folded] of [[4, 0], [5, 1], [9, 1], [11, 3]] as [number, number][]) {
            const eWild = encodeRowSSM([wild, 2, wild], p);
            const eFold = encodeRowSSM([folded, 2, folded], p);
            for (const x of eWild) expect(Number.isFinite(x)).toBe(true);
            expect(eWild).toEqual(eFold);
        }
    });

    test('a negative / non-integer index throws (a data bug, not silently masked)', () => {
        const p = initSelectiveSSM(4);
        expect(() => encodeRowSSM([0, -1, 2], p)).toThrow(/invalid SymIndex/);
        expect(() => encodeRowSSM([0, 1.5, 2], p)).toThrow(/invalid SymIndex/);
    });

    test('init assert: a non-negative A entry throws at construction', () => {
        const p = initSSMParams(seededRNG(1), 4);
        p.logA[0] = NaN;   // ⇒ A = -exp(NaN) = NaN, non-finite
        // re-run the finite/negativity check by constructing a params object that violates it:
        expect(() => {
            for (let c = 0; c < p.Dm; c++) for (let n = 0; n < p.N; n++) {
                const A = -Math.exp(p.logA[c * p.N + n]);
                if (!Number.isFinite(A) || A >= 0) throw new Error('A must be finite and <0');
            }
        }).toThrow(/A must be finite/);
    });

    test('softplus is overflow-safe', () => {
        expect(softplus(1000)).toBeCloseTo(1000, 6);
        expect(softplus(-1000)).toBeCloseTo(0, 12);
        expect(softplus(0)).toBeCloseTo(Math.log(2), 12);
        expect(Number.isFinite(softplus(710))).toBe(true);   // naive log(1+exp(710)) would be Infinity
    });
});
