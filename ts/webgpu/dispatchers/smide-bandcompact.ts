/**
 * Production WGSL dispatcher for the BAND-COMPACT analytic-delete SMIDE
 * Forward (smide_forward_bandcompact.wgsl).  Materializes only the coordinate
 * band; the trailing-delete staircase is the closed-form geometric
 * D-continuation.  Returns a {@link SmideForwardLike} (getLogF / getLogForward
 * / traceback), or null when it doesn't apply (no coordBounds, or band width
 * W > 256) so the caller can fall back to the full-matrix rowscan / WASM / TS.
 *
 * Validated cell-for-cell vs the TS oracle by run-smide-bandcompact-parity.ts.
 */
import { tryGetHost, storageBuffer, emptyStorageBuffer, readBufferF32, loadShaderAsync, WebGPUHost } from '../host';
import { Real, RandomNumberGenerator, Integer } from '../../mathutil';
import { LogProfile, StatePath } from '../../hmm';
import { TKF92JointPairHMM } from '../../tkf';
import { PairwiseAlignment } from '../../pairalign';
import { SmideStateIndex, smideTraceback } from '../../smide';
import { MakeEnvelope, PairwiseEnvelopeCoordinates } from '../../history';
import { SmideForwardLike } from '../../wasm/smide-wasm';

const M = SmideStateIndex.SmideStateM, I = SmideStateIndex.SmideStateI, D = SmideStateIndex.SmideStateD,
    S = SmideStateIndex.SmideStateS, E = SmideStateIndex.SmideStateE;

interface BcPipelineCacheEntry { module: GPUShaderModule; pipelines: Map<string, GPUComputePipeline>; }
const bcPipelineCache: WeakMap<GPUDevice, BcPipelineCacheEntry> = new WeakMap();

async function getCachedBcPipeline(host: WebGPUHost, lx: number, ly: number, a: number, w: number): Promise<GPUComputePipeline> {
    let entry = bcPipelineCache.get(host.device);
    if (!entry) {
        const code = await loadShaderAsync('smide_forward_bandcompact.wgsl');
        const module = host.device.createShaderModule({ label: 'smide-bandcompact', code });
        entry = { module, pipelines: new Map() };
        bcPipelineCache.set(host.device, entry);
    }
    const key = `${lx},${ly},${a},${w}`;
    let p = entry.pipelines.get(key);
    if (!p) {
        p = host.device.createComputePipeline({
            label: `smide-bc-${key}`, layout: 'auto',
            compute: { module: entry.module, entryPoint: 'main', constants: { LX: lx, LY: ly, A: a, W: w } },
        });
        entry.pipelines.set(key, p);
    }
    return p;
}

function lse(arr: number[]): number {
    let mx = -Infinity; for (const v of arr) if (v > mx) mx = v;
    if (mx === -Infinity) return -Infinity;
    let s = 0; for (const v of arr) s += Math.exp(v - mx); return mx + Math.log(s);
}

/** Band-compact WGSL SMIDE Forward.  Returns null to signal fall-back. */
export async function smideForwardBandCompactWebGPU(
    jointHMM: TKF92JointPairHMM,
    x: LogProfile,
    y: LogProfile,
    guidepair: PairwiseAlignment,
    K: Integer,
    envCoords: PairwiseEnvelopeCoordinates,
    minLength = 64,
): Promise<SmideForwardLike | null> {
    if (x.length < minLength && y.length < minLength) return null;
    const env = MakeEnvelope(x.length, y.length, jointHMM, guidepair, K, envCoords);
    if (!env.coordBounds) return null; // local/path envelope ⇒ no band descriptor
    const host = await tryGetHost();
    if (!host) return null;

    const A = jointHMM.getAlphabet().length;
    const Lx = x.length, Ly = y.length;
    const { xbegin, xend } = env.coordBounds;

    // W = next pow2 ≥ max band width, capped at 256 (single-chunk band scan).
    let maxBand = 1;
    for (let j = 0; j <= Ly; j++) maxBand = Math.max(maxBand, Math.min(xend[j], Lx + 1) - xbegin[j]);
    let W = 1; while (W < maxBand) W *= 2;
    if (W > 256) return null; // wide band / full ⇒ fall back to rowscan

    const logTrans = jointHMM.getLogTransitionMatrix();
    const logEmit = jointHMM.getLogEmissionFunction();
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
    const logTransFlat = new Float32Array(25);
    for (let a = 0; a < 5; a++) for (let b = 0; b < 5; b++) logTransFlat[a * 5 + b] = logTrans[a][b];

    const fsparseLen = W * (Ly + 1) * 3;
    const logTransBuf = storageBuffer(host, 'bc-lt', logTransFlat);
    const xOddsBuf = storageBuffer(host, 'bc-xo', xOddsFlat);
    const yBuf = storageBuffer(host, 'bc-yp', yFlat);
    const xbeginBuf = storageBuffer(host, 'bc-xb', new Uint32Array(xbegin));
    const xendBuf = storageBuffer(host, 'bc-xe', new Uint32Array(xend));
    const fsparseBuf = emptyStorageBuffer(host, 'bc-fs', fsparseLen * 4);
    const dseedBuf = emptyStorageBuffer(host, 'bc-ds', (Ly + 1) * 4);

    const pipeline = await getCachedBcPipeline(host, Lx, Ly, A, W);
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

    const wrapper: SmideForwardLike = {
        getLogF(i: Integer, j: Integer, state: SmideStateIndex): Real {
            if (i < 0 || i > Lx || j < 0 || j > Ly) return -Infinity;
            if (state === S) return i === 0 && j === 0 ? 0 : -Infinity;
            if (state === E) return i === Lx && j === Ly ? logForwardInternal : -Infinity;
            if (state === M || state === I || state === D) return internalF(i, j, state - 1);
            return -Infinity;
        },
        getLogForward(): Real { return logForwardInternal + logDelTotal + logInsTotal; },
        traceback(rng: RandomNumberGenerator): { path: StatePath; logProb: Real } {
            return smideTraceback(Lx, Ly, (i, j, s) => this.getLogF(i, j, s), logTrans, rng);
        },
    };
    return wrapper;
}
