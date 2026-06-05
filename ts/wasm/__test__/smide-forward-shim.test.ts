/**
 * Parity tests for the SMIDE Forward WASM shim across all three
 * envelope variants (full, banded, local).  The WASM path must match
 * the TS reference `new SmideForwardMatrix(..., MakeEnvelope(...))`
 * bit-equivalently on the log-Forward scalar and on every per-cell
 * `getLogF` value the traceback walks.
 */
import { TKF92JointPairHMM, TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';
import { PairwiseAlignment } from '../../pairalign';
import { MakeEnvelope } from '../../history';
import {
    makeSmideForward,
    setForceTsFallback,
    wasmAvailable,
} from '../smide-wasm';
import { LogProfile } from '../../hmm';

function makeTestParams(): TKF92Params {
    const alphabet = ['A', 'C', 'G', 'T'];
    const mapping = createDummyAlphabetMapping(alphabet);
    const rate = new DenseRateMatrix(mapping);
    // Symmetric JC-like rates (rate=1/3 each off-diagonal).
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
            if (i !== j) rate.setRate(i, j, 1 / 3);
        }
    }
    rate.setNegativeDiagonal();
    return {
        sub: rate,
        indel: { lambda: 0.05, mu: 0.08, r: 0.3 },
    };
}

function uniformPSWM(L: number, A: number): LogProfile {
    // Uniform log-profile: log(1/A) at every position.
    const log_unif = Math.log(1 / A);
    return Array.from({ length: L }, () => Array(A).fill(log_unif));
}

function deltaPSWM(symbols: number[], A: number): LogProfile {
    // Concentrated log-profile at each given symbol.
    return symbols.map((s) => {
        const row = Array(A).fill(-Infinity);
        row[s] = 0;
        return row;
    });
}

describe('SMIDE Forward WASM shim parity', () => {
    afterEach(() => setForceTsFallback(false));

    it('full envelope: log-Forward matches TS', () => {
        if (!wasmAvailable()) {
            console.warn('WASM not available; skipping');
            return;
        }
        const params = makeTestParams();
        const hmm = new TKF92JointPairHMM(params, 0.3);
        const x = deltaPSWM([0, 1, 2, 0, 1], 4);
        const y = deltaPSWM([0, 1, 1, 0], 4);
        const guide = new PairwiseAlignment([], x.length, y.length);

        const wasm = makeSmideForward(hmm, x, y, guide, Infinity, null);
        const wasmLZ = wasm.getLogForward();
        setForceTsFallback(true);
        const ts = makeSmideForward(hmm, x, y, guide, Infinity, null);
        expect(wasmLZ).toBeCloseTo(ts.getLogForward(), 10);
    });

    it('full envelope: per-cell getLogF matches TS for every (i, j, state)', () => {
        if (!wasmAvailable()) return;
        const params = makeTestParams();
        const hmm = new TKF92JointPairHMM(params, 0.3);
        const x = deltaPSWM([0, 1, 2], 4);
        const y = deltaPSWM([0, 1, 2], 4);
        const guide = new PairwiseAlignment([], x.length, y.length);

        const wasm = makeSmideForward(hmm, x, y, guide, Infinity, null);
        setForceTsFallback(true);
        const ts = makeSmideForward(hmm, x, y, guide, Infinity, null);

        for (let i = 0; i <= x.length; i++) {
            for (let j = 0; j <= y.length; j++) {
                for (let s = 0; s < 5; s++) {
                    const w = wasm.getLogF(i, j, s);
                    const t = ts.getLogF(i, j, s);
                    if (Number.isFinite(t) && Number.isFinite(w)) {
                        expect(w).toBeCloseTo(t, 12);
                    } else {
                        expect(Number.isFinite(w)).toBe(Number.isFinite(t));
                    }
                }
            }
        }
    });

    it('banded envelope: log-Forward matches TS', () => {
        if (!wasmAvailable()) return;
        const params = makeTestParams();
        const hmm = new TKF92JointPairHMM(params, 0.3);
        const x = deltaPSWM([0, 1, 2, 0, 1, 3, 2, 0], 4);
        const y = deltaPSWM([0, 1, 2, 0, 3, 2, 0], 4);
        // Guide alignment: diagonal-ish.
        const guide = new PairwiseAlignment([
            [0, 0], [1, 1], [2, 2], [3, 3], [5, 4], [6, 5], [7, 6],
        ], x.length, y.length);
        const K = 2;

        const wasm = makeSmideForward(hmm, x, y, guide, K, null);
        setForceTsFallback(true);
        const ts = makeSmideForward(hmm, x, y, guide, K, null);
        expect(wasm.getLogForward()).toBeCloseTo(ts.getLogForward(), 10);
    });

    it('banded envelope: per-cell getLogF matches TS', () => {
        if (!wasmAvailable()) return;
        const params = makeTestParams();
        const hmm = new TKF92JointPairHMM(params, 0.3);
        const x = deltaPSWM([0, 1, 2, 0, 1], 4);
        const y = deltaPSWM([0, 1, 1, 0], 4);
        const guide = new PairwiseAlignment([[0, 0], [1, 1], [2, 2], [4, 3]], x.length, y.length);
        const K = 3;

        const wasm = makeSmideForward(hmm, x, y, guide, K, null);
        setForceTsFallback(true);
        const ts = makeSmideForward(hmm, x, y, guide, K, null);

        for (let i = 0; i <= x.length; i++) {
            for (let j = 0; j <= y.length; j++) {
                for (let s = 0; s < 5; s++) {
                    const w = wasm.getLogF(i, j, s);
                    const t = ts.getLogF(i, j, s);
                    if (Number.isFinite(t) && Number.isFinite(w)) {
                        expect(w).toBeCloseTo(t, 12);
                    } else {
                        expect(Number.isFinite(w)).toBe(Number.isFinite(t));
                    }
                }
            }
        }
    });

    it('banded envelope: traceback produces valid path matching TS distribution', () => {
        if (!wasmAvailable()) return;
        const params = makeTestParams();
        const hmm = new TKF92JointPairHMM(params, 0.3);
        const x = deltaPSWM([0, 1, 2, 0], 4);
        const y = deltaPSWM([0, 1, 0], 4);
        const guide = new PairwiseAlignment([[0, 0], [1, 1], [3, 2]], x.length, y.length);
        const K = 2;

        const seq = [0.1, 0.5, 0.9, 0.3, 0.7];
        let idx = 0;
        const rng = () => seq[(idx++) % seq.length];

        const wasm = makeSmideForward(hmm, x, y, guide, K, null);
        idx = 0;
        const r1 = wasm.traceback(rng);

        setForceTsFallback(true);
        const ts = makeSmideForward(hmm, x, y, guide, K, null);
        idx = 0;
        const r2 = ts.traceback(rng);

        expect(r1.path).toEqual(r2.path);
        expect(r1.logProb).toBe(r2.logProb);
    });

    it('local envelope: log-Forward matches TS', () => {
        if (!wasmAvailable()) return;
        const params = makeTestParams();
        const hmm = new TKF92JointPairHMM(params, 0.3);
        const x = deltaPSWM([0, 1, 2, 0, 1, 3, 2, 0], 4);
        const y = deltaPSWM([0, 1, 2, 0, 3, 2, 0], 4);
        const guide = new PairwiseAlignment([
            [0, 0], [1, 1], [2, 2], [3, 3], [5, 4], [6, 5], [7, 6],
        ], x.length, y.length);
        const K = 2;
        // Local sub-region: x ∈ [2, 6), y ∈ [2, 5).
        const envCoords: [[number, number], [number, number]] = [[2, 2], [6, 5]];

        const wasm = makeSmideForward(hmm, x, y, guide, K, envCoords);
        setForceTsFallback(true);
        const ts = makeSmideForward(hmm, x, y, guide, K, envCoords);
        expect(wasm.getLogForward()).toBeCloseTo(ts.getLogForward(), 10);
    });
});
