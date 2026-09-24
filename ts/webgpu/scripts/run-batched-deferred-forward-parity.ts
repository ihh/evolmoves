/**
 * GPU-vs-TS parity for the M3b Phase-B batched pendant Forward (\secref{deferredpendant}).
 * `gpuBatchDeferredForward` (inc-5 batched dispatch, shared descendant, length-bucketed) must match
 * the TS reference `tsBatchDeferredForward` (the loop) over N candidates with VARYING ancestor lengths
 * and soft PSWMs — the deferred move's actual scoring workload.  f32 + log-rescale ⇒ statistical
 * (maxAbs < 1e-3).  SKIPs cleanly (exit 0) when no GPU host (bare node ⇒ WASM/TS only).
 *
 *   npx tsx ts/webgpu/scripts/run-batched-deferred-forward-parity.ts   (via node-gpu for the GPU path)
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { LogProfile } from '../../felsenstein';
import { TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { Alphabet, createDummyAlphabetMapping } from '../../sequence';
import { tryGetHost } from '../host';
import { tsBatchDeferredForward, gpuBatchDeferredForward } from '../dispatchers/batched-deferred-forward';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    const ex = [[0, 1, 0.3, 0.4], [1, 0, 0.5, 0.2], [0.3, 0.5, 0, 0.9], [0.4, 0.2, 0.9, 0]];
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, ex[i][j] * 0.25);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.05, mu: 0.055, r: 0.4 } };
}
// A deterministic LCG so the fixture is reproducible.
function mkLCG(seed: number): () => number { let s = (seed >>> 0) || 1; return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; }; }
function softProfile(L: number, rng: () => number): LogProfile {
    return Array.from({ length: L }, () => {
        const r = [rng() + 0.05, rng() + 0.05, rng() + 0.05, rng() + 0.05];
        const z = Math.log(r.reduce((a, b) => a + b, 0));
        return r.map(v => Math.log(v) - z);
    });
}

async function main() {
    const host = await tryGetHost();
    if (host === null) { console.log('SKIP run-batched-deferred-forward-parity: no GPU host (bare node ⇒ WASM/TS).'); process.exit(0); }
    console.log('GPU host OK:', host.device.label);
    const p = params();
    const rng = mkLCG(7);
    const N = 24;
    const seqx = softProfile(9, rng);                              // SHARED descendant (fixed)
    const seqms = Array.from({ length: N }, () => softProfile(3 + Math.floor(rng() * 10), rng));  // varying ancestor lengths 3..12
    const l_mxs = Array.from({ length: N }, () => 0.2 + rng() * 0.8);

    const ts = await tsBatchDeferredForward(seqms, seqx, l_mxs, p);
    const gpu = await gpuBatchDeferredForward(seqms, seqx, l_mxs, p);
    let maxAbs = 0;
    for (let k = 0; k < N; k++) maxAbs = Math.max(maxAbs, Math.abs(ts[k] - gpu[k]));
    console.log(`N=${N}  Lx range=[${Math.min(...seqms.map(s => s.length))},${Math.max(...seqms.map(s => s.length))}]  maxAbs(ts−gpu)=${maxAbs.toExponential(3)}`);
    if (!(maxAbs < 1e-3)) { console.error(`FAIL: maxAbs ${maxAbs} >= 1e-3`); process.exit(1); }
    console.log('PASS run-batched-deferred-forward-parity');
    process.exit(0);   // Dawn teardown hangs — force exit.
}
main();
