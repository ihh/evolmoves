/**
 * Parity check for `makeSmideForwardAsync` — confirms the threshold-driven
 * selector (CPU vs GPU; row-scan vs anti-diagonal) produces the same final-cell
 * log-Forward as the sync `makeSmideForward` (WASM path).
 *
 * Both GPU routes are exercised at a small (fast) 80² fixture by overriding the
 * thresholds (ts/forward-thresholds.ts): once with the anti-diag threshold above
 * 80 (→ row-scan GPU) and once below it (→ anti-diagonal GPU).  On a host with
 * no WebGPU adapter both fall back to WASM, so the check still passes (the GPU
 * kernels' own correctness is covered by run-smide-{parity,antidiag-parity}).
 *
 * Run: node-gpu --import tsx ts/webgpu/scripts/run-smide-async-parity.ts
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { TKF92JointPairHMM, TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';
import { PairwiseAlignment } from '../../pairalign';
import {
    makeSmideForward,
    makeSmideForwardAsync,
} from '../../wasm/smide-wasm';
import { setForwardThresholds, resetForwardThresholds } from '../../forward-thresholds';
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

async function checkRoute(
    label: string,
    hmm: TKF92JointPairHMM,
    x: LogProfile,
    y: LogProfile,
    guide: PairwiseAlignment,
    syncLZ: number,
): Promise<boolean> {
    const asyncFwd = await makeSmideForwardAsync(hmm, x, y, guide, Infinity, null);
    const asyncLZ = asyncFwd.getLogForward();
    const diff = Math.abs(syncLZ - asyncLZ);
    const ok = diff < 1e-3;
    console.log(`  ${label}: async log Z = ${asyncLZ.toFixed(6)}, |diff|=${diff.toExponential(2)} ${ok ? 'OK' : 'FAIL'}`);
    return ok;
}

async function main(): Promise<void> {
    const params = makeParams();
    const hmm = new TKF92JointPairHMM(params, 0.3);

    // 80² fixture (small + fast); inputs random-ish but reproducible.
    const Lx = 80, Ly = 80;
    const xSyms: number[] = [], ySyms: number[] = [];
    let seed = 12345;
    const rand = () => { seed = (seed * 1664525 + 1013904223) & 0xffffffff; return ((seed >>> 0) / 0x100000000); };
    for (let i = 0; i < Lx; i++) xSyms.push(Math.floor(rand() * 4));
    for (let j = 0; j < Ly; j++) ySyms.push(Math.floor(rand() * 4));
    const x = deltaPSWM(xSyms, 4);
    const y = deltaPSWM(ySyms, 4);
    const guide = new PairwiseAlignment([], x.length, y.length);

    const syncLZ = makeSmideForward(hmm, x, y, guide, Infinity, null).getLogForward();
    console.log(`sync (WASM) log Z = ${syncLZ.toFixed(6)}`);

    let ok = true;
    try {
        // Route via row-scan GPU (default policy 'both' ⇒ Forward on GPU; no
        // length cutoff): geo-mean 80 < antidiag threshold 1e9 ⇒ row-scan.
        setForwardThresholds({ rowscanAntidiagGeoMean: 1e9 });
        ok = (await checkRoute('row-scan GPU route', hmm, x, y, guide, syncLZ)) && ok;
        // Route via anti-diagonal GPU: antidiag threshold dropped below geo-mean 80.
        setForwardThresholds({ rowscanAntidiagGeoMean: 0 });
        ok = (await checkRoute('anti-diag GPU route', hmm, x, y, guide, syncLZ)) && ok;
    } finally {
        resetForwardThresholds();
    }

    if (ok) {
        console.log('PASS: makeSmideForwardAsync selector (row-scan + anti-diag routes) agrees with sync WASM at atol=1e-3');
        process.exit(0);
    } else {
        console.error('FAIL: async selector disagrees with sync WASM');
        process.exit(1);
    }
}

main().catch((e) => {
    console.error('FAIL: unhandled exception:', e);
    process.exit(1);
});
