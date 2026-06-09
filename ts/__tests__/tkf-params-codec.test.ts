/**
 * Round-trip equivalence for the TKF92Params codec (ts/tkf-params-codec.ts),
 * which transports model parameters across the rung-parallel worker boundary
 * (#21).  The contract: deserialize(serialize(p)) reproduces getMatrix(),
 * getEqmProbs(), and exp(t) for Dense and Blocky rate matrices, and preserves
 * the indel block + temperatures.
 */
import * as math from 'mathjs';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { TKF92Params } from '../tkf';
import {
    serializeRateMatrix, deserializeRateMatrix,
    serializeTKF92Params, deserializeTKF92Params,
} from '../tkf-params-codec';

const DNA = ['A', 'C', 'G', 'T'];

/** Build a 4-state DNA Dense matrix with non-uniform equilibrium. */
function buildDnaDense(tsRate: number, tvRate: number, eqm: number[]): DenseRateMatrix {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(DNA), eqm);
    const isTransition = (i: number, j: number) =>
        (i === 0 && j === 2) || (i === 2 && j === 0) || (i === 1 && j === 3) || (i === 3 && j === 1);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
        if (i !== j) m.setRate(i, j, isTransition(i, j) ? tsRate : tvRate);
    }
    m.setNegativeDiagonal();
    return m;
}

function maxAbsDiff(a: number[][], b: number[][]): number {
    let d = 0;
    for (let i = 0; i < a.length; i++) {
        for (let j = 0; j < a[i].length; j++) d = Math.max(d, Math.abs(a[i][j] - b[i][j]));
    }
    return d;
}

describe('tkf-params-codec', () => {
    test('Dense round-trip preserves matrix, eqm, and exp(t)', async () => {
        const eqm = [0.1, 0.2, 0.3, 0.4];
        const orig = buildDnaDense(0.3, 0.1, eqm);
        const round = deserializeRateMatrix(serializeRateMatrix(orig)) as DenseRateMatrix;

        expect(maxAbsDiff(
            orig.getMatrix().toArray() as number[][],
            round.getMatrix().toArray() as number[][],
        )).toBeLessThan(1e-12);
        const e0 = orig.getEqmProbs(), e1 = round.getEqmProbs();
        for (let i = 0; i < e0.length; i++) expect(e1[i]).toBeCloseTo(e0[i], 12);
        for (const t of [0.1, 0.5, 1.0, 2.5]) {
            expect(maxAbsDiff(
                orig.exp(t).toArray() as number[][],
                round.exp(t).toArray() as number[][],
            )).toBeLessThan(1e-9);
        }
    });

    test('Blocky round-trip preserves blocks, weights, eqm, and exp(t)', async () => {
        // Two distinct blocks with non-uniform weights — exercises weight
        // recovery from the combined (weighted) equilibrium vector.
        const blockA = buildDnaDense(0.3, 0.1, [0.1, 0.2, 0.3, 0.4]);
        const blockB = buildDnaDense(0.6, 0.05, [0.25, 0.25, 0.25, 0.25]);
        const weights = [0.3, 0.7];
        const orig = new BlockyRateMatrix([blockA, blockB], weights);
        const round = deserializeRateMatrix(serializeRateMatrix(orig)) as BlockyRateMatrix;

        expect(round.getSize()).toBe(orig.getSize());
        expect(maxAbsDiff(
            orig.getMatrix().toArray() as number[][],
            round.getMatrix().toArray() as number[][],
        )).toBeLessThan(1e-12);
        const e0 = orig.getEqmProbs(), e1 = round.getEqmProbs();
        expect(e1.length).toBe(e0.length);
        for (let i = 0; i < e0.length; i++) expect(e1[i]).toBeCloseTo(e0[i], 12);
        for (const t of [0.1, 0.5, 1.0]) {
            expect(maxAbsDiff(
                orig.exp(t).toArray() as number[][],
                round.exp(t).toArray() as number[][],
            )).toBeLessThan(1e-9);
        }
    });

    test('full TKF92Params round-trip preserves indel + temperatures', async () => {
        const p: TKF92Params = {
            sub: buildDnaDense(0.3, 0.1, [0.1, 0.2, 0.3, 0.4]),
            indel: { lambda: 0.04, mu: 0.05, r: 0.7 },
            temperatureSub: 1.5,
            temperatureIndel: 2.0,
        };
        const round = deserializeTKF92Params(serializeTKF92Params(p));
        expect(round.indel).toEqual(p.indel);
        expect(round.temperatureSub).toBe(1.5);
        expect(round.temperatureIndel).toBe(2.0);
        expect(round.temperature).toBeUndefined();
        expect(maxAbsDiff(
            (p.sub.getMatrix() as math.Matrix).toArray() as number[][],
            (round.sub.getMatrix() as math.Matrix).toArray() as number[][],
        )).toBeLessThan(1e-12);
    });

    test('serialized spec is JSON-safe (no functions survive a JSON round-trip)', async () => {
        const orig = buildDnaDense(0.3, 0.1, [0.1, 0.2, 0.3, 0.4]);
        const spec = serializeRateMatrix(orig);
        const viaJson = JSON.parse(JSON.stringify(spec));
        const round = deserializeRateMatrix(viaJson) as DenseRateMatrix;
        expect(maxAbsDiff(
            orig.exp(0.7).toArray() as number[][],
            round.exp(0.7).toArray() as number[][],
        )).toBeLessThan(1e-9);
    });
});
