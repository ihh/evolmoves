/**
 * Diagnostic: WASM vs TS parity on getLogF(Lx, Ly, E) — the odds-internal
 * Forward normalizer that logAlignNodesProb's CPU path subtracts.  The shim
 * test only verifies getLogForward() (= internal + delTotal + insTotal); if
 * WASM's internal is shifted relative to TS's with a compensating offset in
 * delTotal+insTotal, getLogForward stays in parity but getLogF(Lx,Ly,E) does
 * not — which exactly matches the mcmc.test.ts AlignNodes/SplitAndAlign 8-nat
 * symptom.
 */
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { PairwiseAlignment } from '../pairalign';
import { makeSmideForward, setForceTsFallback, wasmAvailable } from '../wasm/smide-wasm';
import { LogProfile } from '../hmm';
import { SmideStateIndex } from '../smide';

function makeTestParams(): TKF92Params {
    const alphabet = ['A', 'C', 'G', 'T'];
    const mapping = createDummyAlphabetMapping(alphabet);
    const rate = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) rate.setRate(i, j, 1 / 3);
    rate.setNegativeDiagonal();
    return { sub: rate, indel: { lambda: 0.05, mu: 0.08, r: 0.3 } };
}

function deltaPSWM(symbols: number[], A: number): LogProfile {
    return symbols.map((s) => {
        const row = Array(A).fill(-Infinity);
        row[s] = 0;
        return row;
    });
}

describe('WASM vs TS getLogF parity diagnostic', () => {
    afterEach(() => setForceTsFallback(false));

    it('full envelope: getLogF(Lx, Ly, E) matches TS', () => {
        if (!wasmAvailable()) return;
        const params = makeTestParams();
        const hmm = new TKF92JointPairHMM(params, 0.3);
        const x = deltaPSWM([0, 1, 2, 0, 1], 4);
        const y = deltaPSWM([0, 1, 1, 0], 4);
        const guide = new PairwiseAlignment([], x.length, y.length);

        setForceTsFallback(false);
        const wasm = makeSmideForward(hmm, x, y, guide, Infinity, null);
        const wasmFull = wasm.getLogForward();
        const wasmE = wasm.getLogF(x.length, y.length, SmideStateIndex.SmideStateE);

        setForceTsFallback(true);
        const ts = makeSmideForward(hmm, x, y, guide, Infinity, null);
        const tsFull = ts.getLogForward();
        const tsE = ts.getLogF(x.length, y.length, SmideStateIndex.SmideStateE);

        console.error(`WASM  getLogForward=${wasmFull.toFixed(6)}  getLogF(E)=${wasmE.toFixed(6)}  diff=${(wasmFull - wasmE).toFixed(6)}`);
        console.error(`TS    getLogForward=${tsFull.toFixed(6)}  getLogF(E)=${tsE.toFixed(6)}  diff=${(tsFull - tsE).toFixed(6)}`);
        expect(wasmFull).toBeCloseTo(tsFull, 9);
        expect(wasmE).toBeCloseTo(tsE, 9);
    });
});
