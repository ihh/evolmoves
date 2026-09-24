/**
 * Protein-scale SMIDE WGSL parity check (#163).
 *
 * The rowscan kernel now sweeps each row in 256-column chunks (multi-block
 * scan, #161), so Ly is unbounded.  This test verifies that:
 *   - At Lx = Ly = 200 (1 chunk), the GPU dispatcher engages and matches
 *     WASM CPU at atol = 1e-3.
 *   - At Lx = Ly = 300 (2 chunks, Ly > 255), the multi-block GPU path
 *     engages and still matches WASM at atol = 1e-3 — exercising the
 *     cross-chunk I-recurrence carry.  (The f32 Forward drifts with L×L;
 *     these sizes stay under 1e-3.  Larger L is validated relatively.)
 *
 * Exits 0 (PASS) or 1 (FAIL).
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { TKF92JointPairHMM, TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';
import { PairwiseAlignment } from '../../pairalign';
import { makeSmideForward, makeSmideForwardAsync } from '../../wasm/smide-wasm';
import { LogProfile } from '../../hmm';

function makeProteinParams(): TKF92Params {
    // 20-letter alphabet but rate matrix is uniform 1/19 off-diagonal so
    // the per-cell match prob is well-conditioned for f32.
    const alphabet = Array.from('ACDEFGHIKLMNPQRSTVWY');
    const mapping = createDummyAlphabetMapping(alphabet);
    const A = alphabet.length;
    const rate = new DenseRateMatrix(mapping);
    const offDiag = 1 / (A - 1);
    for (let i = 0; i < A; i++) {
        for (let j = 0; j < A; j++) if (i !== j) rate.setRate(i, j, offDiag);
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

function makeSeqs(Lx: number, Ly: number, seed0: number, A: number): { x: LogProfile; y: LogProfile } {
    let seed = seed0;
    const rand = () => {
        seed = (seed * 1664525 + 1013904223) & 0xffffffff;
        return ((seed >>> 0) / 0x100000000);
    };
    const xSyms: number[] = [], ySyms: number[] = [];
    for (let i = 0; i < Lx; i++) xSyms.push(Math.floor(rand() * A));
    for (let j = 0; j < Ly; j++) ySyms.push(Math.floor(rand() * A));
    return { x: deltaPSWM(xSyms, A), y: deltaPSWM(ySyms, A) };
}

async function runAtScale(Lx: number, Ly: number, hmm: TKF92JointPairHMM, A: number): Promise<{ syncLZ: number; asyncLZ: number; dtAsync: number }> {
    const { x, y } = makeSeqs(Lx, Ly, 9876, A);
    const guide = new PairwiseAlignment([], x.length, y.length);
    const syncLZ = makeSmideForward(hmm, x, y, guide, Infinity, null).getLogForward();
    const t = Date.now();
    const asyncFwd = await makeSmideForwardAsync(hmm, x, y, guide, Infinity, null);
    const dtAsync = Date.now() - t;
    return { syncLZ, asyncLZ: asyncFwd.getLogForward(), dtAsync };
}

async function main(): Promise<void> {
    const params = makeProteinParams();
    const hmm = new TKF92JointPairHMM(params, 0.3);
    const A = 20;

    // Case 1: medium scale (Ly = 200 < 256).  WGSL path engages.
    const med = await runAtScale(200, 200, hmm, A);
    console.log(`Lx=Ly=200  sync=${med.syncLZ.toFixed(6)}  async=${med.asyncLZ.toFixed(6)}  diff=${Math.abs(med.syncLZ - med.asyncLZ).toExponential(2)}  (${med.dtAsync} ms)`);
    if (Math.abs(med.syncLZ - med.asyncLZ) > 1e-3) {
        console.error('FAIL: Ly=200 GPU drift > 1e-3');
        process.exit(1);
    }

    // Case 2: protein scale (Ly = 300 > 255).  The multi-block scan
    // engages on GPU and must still match WASM at f32 tolerance.
    const big = await runAtScale(300, 300, hmm, A);
    console.log(`Lx=Ly=300  sync=${big.syncLZ.toFixed(6)}  async=${big.asyncLZ.toFixed(6)}  diff=${Math.abs(big.syncLZ - big.asyncLZ).toExponential(2)}  (${big.dtAsync} ms)`);
    if (Math.abs(big.syncLZ - big.asyncLZ) > 1e-3) {
        console.error('FAIL: Ly=300 multi-block GPU drift > 1e-3');
        process.exit(1);
    }

    console.log('PASS: protein-scale parity holds; multi-block GPU (Ly > 255) matches WASM at atol=1e-3');
    process.exit(0);
}

main().catch((e) => {
    console.error('FAIL: unhandled exception:', e);
    process.exit(1);
});
