/**
 * SMIDE Forward perf benchmark: WGSL (smideForwardWebGPU) vs WASM
 * (makeSmideForward), FULL envelope, across DNA/protein sizes.
 *
 * Goal: find where the WGSL path's time goes (host precompute vs GPU
 * dispatch/submit vs readback) so the optimization is data-driven.
 *
 * Run: node-gpu --import tsx ts/webgpu/scripts/bench-smide.ts
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { tryGetHost } from '../host';
import { smideForwardWebGPU } from '../dispatchers/smide';
import { makeSmideForward, setForceTsFallback } from '../../wasm/smide-wasm';
import { TKF92JointPairHMM, TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';
import { PairwiseAlignment } from '../../pairalign';
import { LogProfile } from '../../hmm';

function makeParams(A: number): TKF92Params {
    const alphabet = Array.from({ length: A }, (_, i) => String.fromCharCode(65 + i));
    const mapping = createDummyAlphabetMapping(alphabet);
    const rate = new DenseRateMatrix(mapping);
    for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) rate.setRate(i, j, 1 / A);
    rate.setNegativeDiagonal();
    return { sub: rate, indel: { lambda: 0.05, mu: 0.07, r: 0.4 } };
}
function seq(n: number, A: number, sd: number): number[] {
    const out: number[] = []; let s = sd >>> 0;
    for (let i = 0; i < n; i++) { s = (s * 1103515245 + 12345) & 0x7fffffff; out.push(s % A); }
    return out;
}
function deltaPSWM(symbols: number[], A: number): LogProfile {
    return symbols.map((s) => { const r = new Array(A).fill(-Infinity); r[s] = 0; return r; });
}
const now = () => Number(process.hrtime.bigint()) / 1e6;
function median(a: number[]): number { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; }

// Replicate the host-side logMatch precompute cost in isolation (O(Lx*Ly*A) lse in JS).
function hostPrecomputeCost(x: LogProfile, y: LogProfile, A: number): number {
    const t0 = now();
    const lse = (arr: number[]) => { let m = -Infinity; for (const v of arr) if (v > m) m = v; if (m === -Infinity) return -Infinity; let s = 0; for (const v of arr) s += Math.exp(v - m); return m + Math.log(s); };
    let acc = 0;
    for (let i = 0; i < x.length; i++) for (let j = 0; j < y.length; j++) {
        const terms = new Array(A); for (let k = 0; k < A; k++) terms[k] = x[i][k] + y[j][k]; acc += lse(terms);
    }
    if (acc === 12345) console.log('noop');
    return now() - t0;
}

async function bench(Lx: number, Ly: number, A: number, N: number) {
    const p = makeParams(A);
    const hmm = new TKF92JointPairHMM(p, 0.3);
    const x = deltaPSWM(seq(Lx, A, 11), A);
    const y = deltaPSWM(seq(Ly, A, 29), A);
    const pairs: [number, number][] = [];
    for (let k = 0; k < Math.min(Lx, Ly); k++) pairs.push([k, k]);
    const guide = new PairwiseAlignment(pairs, Lx, Ly);

    // WGSL (force GPU via minLength=0), full envelope.
    setForceTsFallback(false);
    let gpuOk = true;
    const warm = await smideForwardWebGPU(hmm, x, y, 0);
    if (!warm) { gpuOk = false; }
    const tg: number[] = [];
    if (gpuOk) for (let n = 0; n < N; n++) { const t0 = now(); const f = await smideForwardWebGPU(hmm, x, y, 0); f!.getLogForward(); tg.push(now() - t0); }

    // WASM (full envelope: K=Infinity, envCoords=null).
    const tw: number[] = [];
    for (let n = 0; n < N; n++) { const t0 = now(); const f = makeSmideForward(hmm, x, y, guide, Infinity, null); f.getLogForward(); (f as any).free?.(); tw.push(now() - t0); }

    const hp = hostPrecomputeCost(x, y, A);
    const wgsl = gpuOk ? median(tg) : NaN;
    const wasm = median(tw);
    console.log(
        `Lx=${Lx} Ly=${Ly} A=${A} full | WGSL=${wgsl.toFixed(2)}ms WASM=${wasm.toFixed(2)}ms ratio=${(wgsl / wasm).toFixed(2)} | host-logMatch≈${hp.toFixed(2)}ms (${(100 * hp / wgsl).toFixed(0)}% of WGSL)`
    );
}

async function main() {
    const host = await tryGetHost();
    console.log(host ? 'WebGPU adapter: OK' : 'WebGPU adapter: NULL (WGSL will be N/A)');
    const N = 20;
    console.log(`\n=== SMIDE Forward bench (median of ${N}, full envelope) ===`);
    await bench(100, 100, 4, N);   // DNA-ish
    await bench(150, 150, 20, N);  // protein medium
    await bench(300, 300, 20, N);  // protein large
    await bench(500, 500, 20, N);  // protein large+
    process.exit(0);
}
main().catch((e) => { console.error(e); process.exit(1); });
