/**
 * Parity check for `makeSmideForwardAsync` — confirms the WGSL > WASM
 * > TS selector produces the same final-cell log-Forward as the sync
 * `makeSmideForward` (WASM path) on a fixture sized to exceed the
 * workload-size heuristic.
 */
import { TKF92JointPairHMM, TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';
import { PairwiseAlignment } from '../../pairalign';
import {
    makeSmideForward,
    makeSmideForwardAsync,
} from '../../wasm/smide-wasm';
import { LogProfile } from '../../hmm';

function makeParams(): TKF92Params {
    const alphabet = ['A', 'C', 'G', 'T'];
    const mapping = createDummyAlphabetMapping(alphabet);
    const rate = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) if (i !== j) rate.setRate(i, j, 1 / 3);
    }
    rate.setNegativeDiagonal();
    return { sub: rate, indel: { lambda: 0.05, mu: 0.08, r: 0.3 } };
}

function deltaPSWM(symbols: number[], A: number): LogProfile {
    return symbols.map((s) => {
        const row = new Array<number>(A).fill(-Infinity);
        row[s] = 0;
        return row;
    });
}

async function main(): Promise<void> {
    const params = makeParams();
    const hmm = new TKF92JointPairHMM(params, 0.3);

    // L = 80 cells per axis — well above the 64-cell workload-size
    // heuristic.  Inputs random-ish but reproducible.
    const Lx = 80;
    const Ly = 80;
    const xSyms: number[] = [];
    const ySyms: number[] = [];
    let seed = 12345;
    const rand = () => {
        seed = (seed * 1664525 + 1013904223) & 0xffffffff;
        return ((seed >>> 0) / 0x100000000);
    };
    for (let i = 0; i < Lx; i++) xSyms.push(Math.floor(rand() * 4));
    for (let j = 0; j < Ly; j++) ySyms.push(Math.floor(rand() * 4));
    const x = deltaPSWM(xSyms, 4);
    const y = deltaPSWM(ySyms, 4);
    const guide = new PairwiseAlignment([], x.length, y.length);

    const syncFwd = makeSmideForward(hmm, x, y, guide, Infinity, null);
    const syncLZ = syncFwd.getLogForward();
    console.log(`sync (WASM) log Z = ${syncLZ}`);

    const asyncFwd = await makeSmideForwardAsync(hmm, x, y, guide, Infinity, null);
    const asyncLZ = asyncFwd.getLogForward();
    console.log(`async log Z = ${asyncLZ}`);

    const diff = Math.abs(syncLZ - asyncLZ);
    console.log(`|diff| = ${diff.toExponential(2)}`);
    if (diff < 1e-3) {
        console.log('PASS: async path agrees with sync WASM at atol=1e-3');
        process.exit(0);
    } else {
        console.error(`FAIL: |diff| = ${diff} exceeds 1e-3`);
        process.exit(1);
    }
}

main().catch((e) => {
    console.error('FAIL: unhandled exception:', e);
    process.exit(1);
});
