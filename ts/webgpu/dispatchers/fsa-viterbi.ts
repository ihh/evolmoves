/**
 * WebGPU dispatcher for the FSA pair-HMM linear-space (Hirschberg) Viterbi.
 *
 * The GPU runs the two heavy strip DPs (forward-max + backward-max over a
 * column window) via `fsa_viterbi_forward_strip.wgsl` /
 * `fsa_viterbi_backward_strip.wgsl`; the host does the cheap Hirschberg
 * recursion (argmax crossing over {M,D}) and the small base-case traceback on
 * the CPU, reusing the exact code path of the TS reference
 * `ts/fsa/viterbi_linspace.ts` (`viterbiBaseSubrectTraceback`).  This is the
 * max-plus analogue of the FB dispatcher `fsa-pair-fb.ts` and gives a
 * GPU-accelerated, linear-space most-probable alignment for long sequences.
 *
 * f32 + log-rescale precision: the strip readbacks are f32, so the logJoint is
 * within ~1e-3 of the f64 reference and the recovered alignment is optimal for
 * generic (non-near-tie) params.  Convention: standard one-hot probability
 * (matching ts/fsa/viterbi_sl.ts and rust/src/fsa/viterbi.rs).
 *
 * Returns `null` when no WebGPU adapter is available; callers fall back to the
 * WASM/TS Viterbi.
 */
import {
    storageBuffer, emptyStorageBuffer, uniformBuffer, readBufferF32,
    loadShaderAsync, tryGetHost, WebGPUHost,
} from '../host';
import { Real } from '../../mathutil';
import { PairHMMParams } from '../../fsa/pair_fb';
import { ViterbiResult } from '../../fsa/viterbi_sl';
import {
    ViterbiLinCtx, makeViterbiLinCtx, viterbiBaseSubrectTraceback, statePathToColumns,
} from '../../fsa/viterbi_linspace';

const NEG_INF = -Infinity;
const S = 0, M = 1, I = 2, D = 3, E = 4;
const F32_NEG_INF = -3.402823466e+38;
const gpuF = (v: number): Real => (v <= F32_NEG_INF * 0.5 ? NEG_INF : v);

interface VitCacheEntry {
    forwardModule: GPUShaderModule;
    backwardModule: GPUShaderModule;
    pipelines: Map<string, GPUComputePipeline>;
}
const vitCache: WeakMap<GPUDevice, VitCacheEntry> = new WeakMap();

async function getCacheEntry(host: WebGPUHost): Promise<VitCacheEntry> {
    let entry = vitCache.get(host.device);
    if (entry) return entry;
    const [fwdCode, revCode] = await Promise.all([
        loadShaderAsync('fsa_viterbi_forward_strip.wgsl'),
        loadShaderAsync('fsa_viterbi_backward_strip.wgsl'),
    ]);
    entry = {
        forwardModule: host.device.createShaderModule({ label: 'fsa-vit-fwd-strip', code: fwdCode }),
        backwardModule: host.device.createShaderModule({ label: 'fsa-vit-bwd-strip', code: revCode }),
        pipelines: new Map(),
    };
    vitCache.set(host.device, entry);
    return entry;
}

async function getForwardPipeline(host: WebGPUHost, ly: number): Promise<GPUComputePipeline> {
    const entry = await getCacheEntry(host);
    const key = `fwd,${ly}`;
    let pipe = entry.pipelines.get(key);
    if (!pipe) {
        pipe = host.device.createComputePipeline({
            label: `fsa-vit-fwd-pipe-${ly}`, layout: 'auto',
            compute: { module: entry.forwardModule, entryPoint: 'main', constants: { LY: ly } },
        });
        entry.pipelines.set(key, pipe);
    }
    return pipe;
}

async function getBackwardPipeline(host: WebGPUHost, lx: number, ly: number): Promise<GPUComputePipeline> {
    const entry = await getCacheEntry(host);
    const key = `bwd,${lx},${ly}`;
    let pipe = entry.pipelines.get(key);
    if (!pipe) {
        pipe = host.device.createComputePipeline({
            label: `fsa-vit-bwd-pipe-${lx}-${ly}`, layout: 'auto',
            compute: { module: entry.backwardModule, entryPoint: 'main', constants: { LX: lx, LY: ly } },
        });
        entry.pipelines.set(key, pipe);
    }
    return pipe;
}

interface CommonUploads {
    logChiBuf: GPUBuffer;
    logEmitMBuf: GPUBuffer;
    logEmitIBuf: GPUBuffer;
    logEmitDBuf: GPUBuffer;
}

function uploadCommon(host: WebGPUHost, X: number[], Y: number[], params: PairHMMParams): CommonUploads {
    const Lx = X.length, Ly = Y.length;
    const logChiFlat = new Float32Array(25);
    for (let s = 0; s < 5; s++) for (let t = 0; t < 5; t++) {
        const v = params.chi[s][t] > 0 ? Math.log(params.chi[s][t]) : -Infinity;
        logChiFlat[s * 5 + t] = v <= -Infinity ? F32_NEG_INF : v;
    }
    const logEmitIF32 = new Float32Array(Math.max(1, Ly));
    for (let j = 0; j < Ly; j++) logEmitIF32[j] = Math.log(params.pi[Y[j]]);
    const logEmitDF32 = new Float32Array(Math.max(1, Lx));
    for (let i = 0; i < Lx; i++) logEmitDF32[i] = Math.log(params.pi[X[i]]);
    const logEmitMF32 = new Float32Array(Math.max(1, Lx * Ly));
    for (let i = 0; i < Lx; i++) {
        const xi = X[i];
        for (let j = 0; j < Ly; j++) logEmitMF32[i * Ly + j] = Math.log(params.pi[xi] * params.P[xi][Y[j]]);
    }
    return {
        logChiBuf: storageBuffer(host, 'vit-log-chi', logChiFlat),
        logEmitMBuf: storageBuffer(host, 'vit-log-emit-m', logEmitMF32),
        logEmitIBuf: storageBuffer(host, 'vit-log-emit-i', logEmitIF32),
        logEmitDBuf: storageBuffer(host, 'vit-log-emit-d', logEmitDF32),
    };
}
function destroyCommon(u: CommonUploads): void {
    u.logChiBuf.destroy(); u.logEmitMBuf.destroy(); u.logEmitIBuf.destroy(); u.logEmitDBuf.destroy();
}

interface StripBundle {
    host: WebGPUHost;
    common: CommonUploads;
    fwdPipe: GPUComputePipeline;
    bwdPipe: GPUComputePipeline;
}

/** Flat Cn*3 readback → `[rj][0/1/2]` = [M,I,D] with the f32 -Inf sentinel mapped. */
function toRows(flat: Float32Array, cn: number): Real[][] {
    const out: Real[][] = new Array(cn);
    for (let rj = 0; rj < cn; rj++) out[rj] = [gpuF(flat[rj * 3 + 0]), gpuF(flat[rj * 3 + 1]), gpuF(flat[rj * 3 + 2])];
    return out;
}

async function dispatchForwardStrip(b: StripBundle, i0: number, j0: number, s0: number, iCut: number, j1: number): Promise<Real[][]> {
    const cn = j1 - j0 + 1;
    // Pad to 8 u32 (32 bytes) — uniform buffer bindings must be a 16-byte multiple.
    const paramsBuf = uniformBuffer(b.host, 'vit-fwd-params', new Uint32Array([i0, j0, s0, iCut, j1, 0, 0, 0]));
    const rowsBuf = emptyStorageBuffer(b.host, 'vit-fwd-rows', 2 * cn * 3 * 4);
    const outBuf = emptyStorageBuffer(b.host, 'vit-fwd-out', cn * 3 * 4);
    const bg = b.host.device.createBindGroup({
        label: 'vit-fwd-bg', layout: b.fwdPipe.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: paramsBuf } },
            { binding: 1, resource: { buffer: b.common.logChiBuf } },
            { binding: 2, resource: { buffer: b.common.logEmitMBuf } },
            { binding: 3, resource: { buffer: b.common.logEmitIBuf } },
            { binding: 4, resource: { buffer: b.common.logEmitDBuf } },
            { binding: 5, resource: { buffer: rowsBuf } },
            { binding: 6, resource: { buffer: outBuf } },
        ],
    });
    const enc = b.host.device.createCommandEncoder({ label: 'vit-fwd-enc' });
    const pass = enc.beginComputePass({ label: 'vit-fwd-pass' });
    pass.setPipeline(b.fwdPipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
    b.host.device.queue.submit([enc.finish()]);
    const out = await readBufferF32(b.host, outBuf, cn * 3);
    paramsBuf.destroy(); rowsBuf.destroy(); outBuf.destroy();
    return toRows(out, cn);
}

async function dispatchBackwardStrip(b: StripBundle, iCut: number, j0: number, i1: number, j1: number, s1: number): Promise<Real[][]> {
    const cn = j1 - j0 + 1;
    const paramsBuf = uniformBuffer(b.host, 'vit-bwd-params', new Uint32Array([iCut, j0, i1, j1, s1, 0, 0, 0]));
    const rowsBuf = emptyStorageBuffer(b.host, 'vit-bwd-rows', 2 * cn * 3 * 4);
    const outBuf = emptyStorageBuffer(b.host, 'vit-bwd-out', cn * 3 * 4);
    const bg = b.host.device.createBindGroup({
        label: 'vit-bwd-bg', layout: b.bwdPipe.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: paramsBuf } },
            { binding: 1, resource: { buffer: b.common.logChiBuf } },
            { binding: 2, resource: { buffer: b.common.logEmitMBuf } },
            { binding: 3, resource: { buffer: b.common.logEmitIBuf } },
            { binding: 4, resource: { buffer: b.common.logEmitDBuf } },
            { binding: 5, resource: { buffer: rowsBuf } },
            { binding: 6, resource: { buffer: outBuf } },
        ],
    });
    const enc = b.host.device.createCommandEncoder({ label: 'vit-bwd-enc' });
    const pass = enc.beginComputePass({ label: 'vit-bwd-pass' });
    pass.setPipeline(b.bwdPipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
    b.host.device.queue.submit([enc.finish()]);
    const out = await readBufferF32(b.host, outBuf, cn * 3);
    paramsBuf.destroy(); rowsBuf.destroy(); outBuf.destroy();
    return toRows(out, cn);
}

/** Hirschberg recursion: same as the TS `viterbiLinSpaceRec`, but the two cut
 *  strips run on the GPU; leaves + crossing argmax stay on the CPU. */
async function recurse(c: ViterbiLinCtx, b: StripBundle, i0: number, j0: number, s0: number, i1: number, j1: number, s1: number, budget: number): Promise<number[]> {
    const cells = (i1 - i0 + 1) * (j1 - j0 + 1);
    if (cells <= budget || i1 - i0 <= 1) {
        return viterbiBaseSubrectTraceback(c, i0, j0, s0, i1, j1, s1);
    }
    const cut = (i0 + i1) >> 1;
    const [Fr, Rr] = await Promise.all([
        dispatchForwardStrip(b, i0, j0, s0, cut, j1),
        dispatchBackwardStrip(b, cut, j0, i1, j1, s1),
    ]);
    let bestJ = -1, bestS = -1, bestScore = NEG_INF;
    for (let j = j0; j <= j1; j++) {
        const rj = j - j0;
        for (const s of [M, D]) {
            const lf = Fr[rj][s - 1], lr = Rr[rj][s - 1];
            if (lf > NEG_INF && lr > NEG_INF) {
                const score = lf + lr;
                if (score > bestScore) { bestScore = score; bestJ = j; bestS = s; }
            }
        }
    }
    if (bestS < 0) throw new Error('pairViterbiLinearSpaceWgsl: no crossing at cut row');
    const upper = await recurse(c, b, i0, j0, s0, cut, bestJ, bestS, budget);
    const lower = await recurse(c, b, cut, bestJ, bestS, i1, j1, s1, budget);
    return upper.concat(lower);
}

export interface PairViterbiLinearSpaceWgslOpts { budgetCells?: number; }

/**
 * Linear-space (Hirschberg) Viterbi on the GPU.  Same `ViterbiResult`
 * (`columns`, `logJoint`) as the CPU {@link pairViterbiLinearSpace}, with the
 * strip DPs on the GPU at f32 precision.  Returns `null` if no WebGPU adapter
 * is available.
 */
export async function pairViterbiLinearSpaceWgsl(
    X: number[], Y: number[], params: PairHMMParams, opts: PairViterbiLinearSpaceWgslOpts = {},
): Promise<ViterbiResult | null> {
    const host = await tryGetHost();
    if (!host) return null;
    const Lx = X.length, Ly = Y.length;
    const c = makeViterbiLinCtx(X, Y, params);
    if (Lx === 0 && Ly === 0) return { columns: [], logJoint: c.logChi[S][E] };
    const budget = opts.budgetCells ?? Math.max(256, 8 * (Ly + 1));

    const common = uploadCommon(host, X, Y, params);
    const fwdPipe = await getForwardPipeline(host, Ly);
    const bwdPipe = await getBackwardPipeline(host, Lx, Ly);
    const bundle: StripBundle = { host, common, fwdPipe, bwdPipe };

    // logJoint via one GPU forward strip over the whole rectangle, then → E.
    const lastRow = await dispatchForwardStrip(bundle, 0, 0, S, Lx, Ly);
    const end = lastRow[Ly];
    const logJoint = Math.max(
        end[M - 1] + c.logChi[M][E],
        end[I - 1] + c.logChi[I][E],
        end[D - 1] + c.logChi[D][E],
    );

    const states = await recurse(c, bundle, 0, 0, S, Lx, Ly, E, budget);
    destroyCommon(common);
    return { columns: statePathToColumns(states), logJoint };
}
