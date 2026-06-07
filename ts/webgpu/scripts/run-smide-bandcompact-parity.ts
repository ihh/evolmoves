/**
 * Parity for the WGSL BAND-COMPACT analytic-delete Forward
 * (smide_forward_bandcompact.wgsl) vs the TS oracle SmideForwardMatrix.
 *
 * Transposed kernel: outer scan over descendant rows j, inner over the
 * ancestor band i, D as the within-row affine scan; materializes only the
 * band; staircase D cells are the closed-form geometric continuation.  This
 * script does the dispatch inline (upload band descriptor + x_odds + y, run,
 * read back the compact Fsparse + log_dseed, rebuild getLogF) and compares
 * every cell + the log-Forward to the materialize-everything TS oracle over
 * the SAME banded envelope.
 *
 * Run: node-gpu --import tsx ts/webgpu/scripts/run-smide-bandcompact-parity.ts
 * Judge by the printed PASS/FAIL sentinel (teardown may SIGSEGV post-success).
 */
import { tryGetHost, storageBuffer, emptyStorageBuffer, readBufferF32, loadShaderAsync, WebGPUHost } from '../host';
import { SmideForwardMatrix, SmideStateIndex } from '../../smide';
import { MakeEnvelope } from '../../history';
import { TKF92JointPairHMM, TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';
import { PairwiseAlignment } from '../../pairalign';
import { LogProfile } from '../../hmm';
import { seededRNG } from '../../rng';

const NEG_INF_F32 = -3.402823466e+38;
const M = SmideStateIndex.SmideStateM, I = SmideStateIndex.SmideStateI, D = SmideStateIndex.SmideStateD,
    S = SmideStateIndex.SmideStateS, E = SmideStateIndex.SmideStateE;

function makeParams(A: number): TKF92Params {
    const alphabet = Array.from({ length: A }, (_, i) => String.fromCharCode(65 + i));
    const mapping = createDummyAlphabetMapping(alphabet);
    const rate = new DenseRateMatrix(mapping);
    for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) rate.setRate(i, j, 1 / A);
    rate.setNegativeDiagonal();
    return { sub: rate, indel: { lambda: 0.05, mu: 0.07, r: 0.4 } };
}
function deltaPSWM(symbols: number[], A: number): LogProfile {
    return symbols.map((s) => { const r = new Array(A).fill(-Infinity); r[s] = 0; return r; });
}
function lse(arr: number[]): number {
    let mx = -Infinity; for (const v of arr) if (v > mx) mx = v;
    if (mx === -Infinity) return -Infinity;
    let s = 0; for (const v of arr) s += Math.exp(v - mx); return mx + Math.log(s);
}
function indelGuide(Lx: number, Ly: number, seed: number): PairwiseAlignment {
    const rng = seededRNG(seed);
    const pairs: [number, number][] = [];
    let i = 0, j = 0;
    while (i < Lx && j < Ly) { const r = rng(); if (r < 0.7) { pairs.push([i, j]); i++; j++; } else if (r < 0.85) { i++; } else { j++; } }
    return new PairwiseAlignment(pairs, Lx, Ly);
}

interface BandCompactResult {
    getLogF: (i: number, j: number, s: number) => number;
    getLogForward: () => number;
    W: number;
}

async function dispatchBandCompact(
    host: WebGPUHost, jointHMM: TKF92JointPairHMM, x: LogProfile, y: LogProfile,
    xbegin: number[], xend: number[],
): Promise<BandCompactResult | null> {
    const A = jointHMM.getAlphabet().length;
    const Lx = x.length, Ly = y.length;
    const logTrans = jointHMM.getLogTransitionMatrix();
    const logEmit = jointHMM.getLogEmissionFunction();

    // logOdds, xOdds, logDel/InsTotal (host f64) — same convention as SmideForwardMatrix.
    const logSub: number[][] = [], logIns = new Array<number>(A), logDel = new Array<number>(A);
    for (let a = 0; a < A; a++) {
        logSub.push(new Array(A));
        for (let b = 0; b < A; b++) logSub[a][b] = logEmit(M, a, b);
        logIns[a] = logEmit(I, null, a); logDel[a] = logEmit(D, a, null);
    }
    const logOdds: number[][] = [];
    for (let a = 0; a < A; a++) { logOdds.push(new Array(A)); for (let b = 0; b < A; b++) logOdds[a][b] = logSub[a][b] - logDel[a] - logIns[b]; }
    let logDelTotal = 0; for (let a = 0; a < Lx; a++) logDelTotal += lse(x[a].map((v, k) => v + logDel[k]));
    let logInsTotal = 0; for (let b = 0; b < Ly; b++) logInsTotal += lse(y[b].map((v, k) => v + logIns[k]));
    const xOddsFlat = new Float32Array(Math.max(1, Lx * A));
    for (let a = 0; a < Lx; a++) for (let k = 0; k < A; k++) xOddsFlat[a * A + k] = lse(x[a].map((v, b) => v + logOdds[b][k]));
    const yFlat = new Float32Array(Math.max(1, Ly * A));
    for (let b = 0; b < Ly; b++) for (let k = 0; k < A; k++) yFlat[b * A + k] = y[b][k];

    // W = next pow2 ≥ max band width, capped at 256.
    let maxBand = 1;
    for (let j = 0; j <= Ly; j++) maxBand = Math.max(maxBand, Math.min(xend[j], Lx + 1) - xbegin[j]);
    let W = 1; while (W < maxBand) W *= 2;
    if (W > 256) return null; // fall back to rowscan for wide bands/full

    const logTransFlat = new Float32Array(25);
    for (let a = 0; a < 5; a++) for (let b = 0; b < 5; b++) logTransFlat[a * 5 + b] = logTrans[a][b];

    const fsparseLen = W * (Ly + 1) * 3;
    const logTransBuf = storageBuffer(host, 'lt', logTransFlat);
    const xOddsBuf = storageBuffer(host, 'xo', xOddsFlat);
    const yBuf = storageBuffer(host, 'yp', yFlat);
    const xbeginBuf = storageBuffer(host, 'xb', new Uint32Array(xbegin));
    const xendBuf = storageBuffer(host, 'xe', new Uint32Array(xend));
    const fsparseBuf = emptyStorageBuffer(host, 'fs', fsparseLen * 4);
    const dseedBuf = emptyStorageBuffer(host, 'ds', (Ly + 1) * 4);

    const code = await loadShaderAsync('smide_forward_bandcompact.wgsl');
    const module = host.device.createShaderModule({ label: 'bc', code });
    const pipeline = host.device.createComputePipeline({
        label: 'bc', layout: 'auto',
        compute: { module, entryPoint: 'main', constants: { LX: Lx, LY: Ly, A, W } },
    });
    const bg = host.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: logTransBuf } },
            { binding: 1, resource: { buffer: xOddsBuf } },
            { binding: 2, resource: { buffer: yBuf } },
            { binding: 3, resource: { buffer: xbeginBuf } },
            { binding: 4, resource: { buffer: xendBuf } },
            { binding: 5, resource: { buffer: fsparseBuf } },
            { binding: 6, resource: { buffer: dseedBuf } },
        ],
    });
    const enc = host.device.createCommandEncoder();
    { const p = enc.beginComputePass(); p.setPipeline(pipeline); p.setBindGroup(0, bg); p.dispatchWorkgroups(1, 1, 1); p.end(); }
    host.queue.submit([enc.finish()]);
    const fsparse = await readBufferF32(host, fsparseBuf, fsparseLen);
    const dseed = await readBufferF32(host, dseedBuf, Ly + 1);
    for (const b of [logTransBuf, xOddsBuf, yBuf, xbeginBuf, xendBuf, fsparseBuf, dseedBuf]) b.destroy();

    const gpu = (v: number) => (v < -1e30 ? -Infinity : v);
    const internalF = (i: number, j: number, sm1: number): number => {
        if (j < 0 || j > Ly || i < 0 || i > Lx) return -Infinity;
        const xb = xbegin[j], xe = xend[j];
        if (i >= xb && i < xe) { const tt = i - xb; if (tt < W) return gpu(fsparse[j * W * 3 + tt * 3 + sm1]); return -Infinity; }
        if (i >= xe && sm1 === 2) { const seed = gpu(dseed[j]); if (seed === -Infinity) return -Infinity; return seed + (i - xe) * logTrans[D][D]; }
        return -Infinity;
    };
    const logForwardInternal = (() => {
        const terms = [internalF(Lx, Ly, 0) + logTrans[M][E], internalF(Lx, Ly, 1) + logTrans[I][E], internalF(Lx, Ly, 2) + logTrans[D][E]];
        if (Lx === 0 && Ly === 0) terms.push(logTrans[S][E]);
        return lse(terms);
    })();
    return {
        W,
        getLogF: (i, j, s) => {
            if (i < 0 || i > Lx || j < 0 || j > Ly) return -Infinity;
            if (s === S) return i === 0 && j === 0 ? 0 : -Infinity;
            if (s === E) return i === Lx && j === Ly ? logForwardInternal : -Infinity;
            return internalF(i, j, s - 1);
        },
        getLogForward: () => logForwardInternal + logDelTotal + logInsTotal,
    };
}

async function runCase(host: WebGPUHost, label: string, A: number, Lx: number, Ly: number, K: number): Promise<boolean> {
    const hmm = new TKF92JointPairHMM(makeParams(A), 0.35);
    const rng = seededRNG(label.length + Lx + Ly + K);
    const x = deltaPSWM(Array.from({ length: Lx }, () => Math.floor(rng() * A)), A);
    const y = deltaPSWM(Array.from({ length: Ly }, () => Math.floor(rng() * A)), A);
    const guide = indelGuide(Lx, Ly, 999 + K);
    const env = MakeEnvelope(Lx, Ly, hmm, guide, K, null);
    if (!env.coordBounds) { console.log(`SKIP ${label}: no coordBounds`); return true; }
    const oracle = new SmideForwardMatrix(hmm, x, y, env);
    const bc = await dispatchBandCompact(host, hmm, x, y, env.coordBounds.xbegin, env.coordBounds.xend);
    if (!bc) { console.log(`SKIP ${label}: band too wide (W>256)`); return true; }

    let maxAbs = 0, nBad = 0, first = '';
    for (let i = 0; i <= Lx; i++) for (let j = 0; j <= Ly; j++) for (const s of [M, I, D]) {
        const a = oracle.getLogF(i, j, s), b = bc.getLogF(i, j, s);
        const af = Number.isFinite(a), bf = Number.isFinite(b);
        if (af !== bf) { nBad++; if (!first) first = `finiteness@(${i},${j},${s}) o=${a} g=${b}`; continue; }
        if (af) { const d = Math.abs(a - b); if (d > maxAbs) maxAbs = d; if (d > 1e-3) { nBad++; if (!first) first = `val@(${i},${j},${s}) o=${a} g=${b} d=${d}`; } }
    }
    const lzO = oracle.getLogForward(), lzB = bc.getLogForward();
    const lzD = Math.abs(lzO - lzB);
    const ok = nBad === 0 && lzD < 1e-3;
    console.log(`  ${label} (W=${bc.W}): ${ok ? 'OK' : 'MISMATCH'} maxAbsCell=${maxAbs.toExponential(2)} logZ d=${lzD.toExponential(2)} (o=${lzO.toFixed(6)})${ok ? '' : ' ' + first}`);
    return ok;
}

async function main() {
    const host = await tryGetHost();
    if (!host) { console.log('SKIP: no WebGPU adapter'); return; }
    let ok = true;
    ok = (await runCase(host, 'DNA 40x38 K=4', 4, 40, 38, 4)) && ok;
    ok = (await runCase(host, 'DNA 40x38 K=8', 4, 40, 38, 8)) && ok;
    ok = (await runCase(host, 'DNA 60x55 K=6', 4, 60, 55, 6)) && ok;
    ok = (await runCase(host, 'PRO 80x70 K=10', 20, 80, 70, 10)) && ok;
    ok = (await runCase(host, 'PRO 120x110 K=16', 20, 120, 110, 16)) && ok;
    ok = (await runCase(host, 'DNA 25x25 K=3', 4, 25, 25, 3)) && ok;
    if (ok) console.log('PASS: WGSL band-compact Forward matches TS oracle (atol 1e-3, every cell + logZ)');
    else { console.log('FAIL: WGSL band-compact parity mismatch'); process.exitCode = 1; }
}
main().then(() => process.exit(process.exitCode ?? 0)).catch((e) => { console.error('FAIL:', e); process.exit(1); });
