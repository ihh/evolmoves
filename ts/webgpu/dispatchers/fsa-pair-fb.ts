/**
 * WebGPU dispatcher for the FSA pair-HMM linear-space Forward-Backward.
 *
 * First-cut: single-pair Forward-only path via the
 * `fsa_pair_fb_forward_strip.wgsl` kernel.  Computes log P(X, Y) — exactly
 * the dense {@link forwardBackward}'s `logZ`, at f32 precision — by
 * dispatching a single strip from row 0 to row Lx and reading off the
 * absorbing-state mass on the host.
 *
 * Convention: STANDARD probability (M emits π_a·P_ab, I emits π_b, D
 * emits π_a).  Same as the CPU references in ts/fsa/pair_fb.ts and
 * rust/src/fsa/pair_fb.rs, NOT the odds-ratio convention of the SMIDE
 * WGSL strips.  The strip kernel mirrors the row-by-row recurrence of
 * `stripForward` in ts/fsa/pair_fb.ts so its output is directly
 * comparable.
 *
 * Subsequent commits will add: a Backward strip kernel, a "materialise
 * F+B over a small strip" base-case kernel, and host-side D&C
 * orchestration to deliver the full PairFBResult (N, W, sparse
 * matchPost) under the linear-space memory budget.
 *
 * Returns `null` when no WebGPU adapter is available; callers should
 * fall back to the WASM/TS path.
 */
import {
    storageBuffer,
    emptyStorageBuffer,
    uniformBuffer,
    readBufferF32,
    loadShaderAsync,
    tryGetHost,
    WebGPUHost,
} from '../host';
import { Real } from '../../mathutil';
import {
    PairHMMParams, PairFBResult, ForwardBackwardLinearSpaceOpts,
    FBLinCtx, StateRow,
    buildFBLinCtx, buildBoundaryF_atFirstRow, buildBoundaryB_atLastRow,
    fbBaseCase,
} from '../../fsa/pair_fb';

const NEG_INF = -Infinity;
const S = 0, M = 1, I = 2, D = 3, E = 4;
const F32_NEG_INF = -3.402823466e+38;

const gpuF = (v: number): Real => (v <= F32_NEG_INF * 0.5 ? NEG_INF : v);

// Per-device cache: shader modules + per-(direction, LY, A) pipelines.
interface FbCacheEntry {
    forwardModule: GPUShaderModule;
    backwardModule: GPUShaderModule;
    pipelines: Map<string, GPUComputePipeline>;
}
const fbCache: WeakMap<GPUDevice, FbCacheEntry> = new WeakMap();

async function getCacheEntry(host: WebGPUHost): Promise<FbCacheEntry> {
    let entry = fbCache.get(host.device);
    if (entry) return entry;
    const [fwdCode, revCode] = await Promise.all([
        loadShaderAsync('fsa_pair_fb_forward_strip.wgsl'),
        loadShaderAsync('fsa_pair_fb_backward_strip.wgsl'),
    ]);
    entry = {
        forwardModule:  host.device.createShaderModule({ label: 'fsa-fb-fwd-strip', code: fwdCode }),
        backwardModule: host.device.createShaderModule({ label: 'fsa-fb-bwd-strip', code: revCode }),
        pipelines: new Map(),
    };
    fbCache.set(host.device, entry);
    return entry;
}

async function getForwardStripPipeline(host: WebGPUHost, ly: number, a: number): Promise<GPUComputePipeline> {
    const entry = await getCacheEntry(host);
    const key = `fwd,${ly},${a}`;
    let pipe = entry.pipelines.get(key);
    if (!pipe) {
        pipe = host.device.createComputePipeline({
            label: `fsa-fb-fwd-pipe-${ly}-${a}`,
            layout: 'auto',
            compute: { module: entry.forwardModule, entryPoint: 'main', constants: { LY: ly, A: a } },
        });
        entry.pipelines.set(key, pipe);
    }
    return pipe;
}

async function getBackwardStripPipeline(host: WebGPUHost, lx: number, ly: number, a: number): Promise<GPUComputePipeline> {
    const entry = await getCacheEntry(host);
    const key = `bwd,${lx},${ly},${a}`;
    let pipe = entry.pipelines.get(key);
    if (!pipe) {
        pipe = host.device.createComputePipeline({
            label: `fsa-fb-bwd-pipe-${lx}-${ly}-${a}`,
            layout: 'auto',
            compute: { module: entry.backwardModule, entryPoint: 'main', constants: { LX: lx, LY: ly, A: a } },
        });
        entry.pipelines.set(key, pipe);
    }
    return pipe;
}

/** Build the `(Ly+1)·5` F-boundary row at i = 0: F[0][0][S] = 0, the rest
 *  via the within-row I-affine recurrence.  Mirrors
 *  `buildBoundaryF_atFirstRow` in ts/fsa/pair_fb.ts.  Done on the host so
 *  the strip kernel doesn't need to handle the S/I boundary specially. */
function buildBoundaryF0(
    ly: number,
    logChi: Real[][],
    logEmitI: Real[],
): Float32Array {
    const row = new Float32Array((ly + 1) * 5).fill(F32_NEG_INF);
    row[0 * 5 + S] = 0;
    for (let j = 1; j <= ly; j++) {
        // F[0][j][I] = lse_s ( F[0][j-1][s] + log_chi[s][I] ) + log_emit_i[j-1]
        let m = -Infinity;
        const xs: number[] = [];
        for (let s = 0; s < 5; s++) {
            const v = row[(j - 1) * 5 + s] + logChi[s][I];
            xs.push(v);
            if (v > m) m = v;
        }
        let acc = -Infinity;
        if (m > -Infinity) {
            let sum = 0;
            for (const v of xs) sum += Math.exp(v - m);
            acc = m + Math.log(sum);
        }
        row[j * 5 + I] = acc + logEmitI[j - 1];
    }
    return row;
}

/** Build the `(Ly+1)·5` B-boundary row at i = Lx: B[Lx][Ly][E] = 0,
 *  B[Lx][Ly][s≠E] = log_chi[s][E], propagated right-to-left through I-stays.
 *  Mirrors `buildBoundaryB_atLastRow`. */
function buildBoundaryBL(
    ly: number,
    logChi: Real[][],
    logEmitI: Real[],
): Float32Array {
    const row = new Float32Array((ly + 1) * 5).fill(F32_NEG_INF);
    row[ly * 5 + E] = 0;
    for (let s = 0; s < 5; s++) {
        if (s !== E) row[ly * 5 + s] = logChi[s][E] <= -Infinity ? F32_NEG_INF : logChi[s][E];
    }
    for (let j = ly - 1; j >= 0; j--) {
        for (let s = 0; s < 5; s++) {
            // Only s→I stays in row Lx (s→M and s→D require i+1 ≤ Lx, false).
            const right = row[(j + 1) * 5 + I];
            const v = logChi[s][I] + logEmitI[j] + (right <= F32_NEG_INF * 0.5 ? -Infinity : right);
            row[j * 5 + s] = v <= -Infinity ? F32_NEG_INF : v;
        }
    }
    return row;
}

/** logSumExp for a small array. */
function lseArr(xs: Real[]): Real {
    let m = -Infinity;
    for (const x of xs) if (x > m) m = x;
    if (m === -Infinity) return -Infinity;
    let s = 0;
    for (const x of xs) s += Math.exp(x - m);
    return m + Math.log(s);
}

interface CommonUploads {
    paramsBuf: GPUBuffer;       // re-uploaded per dispatch with current [i0, i1]
    logChiBuf: GPUBuffer;
    logEmitMBuf: GPUBuffer;
    logEmitIBuf: GPUBuffer;
    logEmitDBuf: GPUBuffer;
    logChi: Real[][];
    logEmitI: Real[];
    logEmitD: Real[];
}

/** Allocate and upload the shared per-pair tables (logChi, logEmitM/I/D)
 *  on the GPU.  The caller is responsible for destroying every buffer
 *  in the returned bundle when done. */
function uploadCommon(
    host: WebGPUHost,
    X: number[], Y: number[], params: PairHMMParams,
): CommonUploads {
    const Lx = X.length, Ly = Y.length;
    const logChi: Real[][] = params.chi.map(row => row.map(v => v > 0 ? Math.log(v) : -Infinity));
    const logChiFlat = new Float32Array(25);
    for (let s = 0; s < 5; s++) for (let t = 0; t < 5; t++) {
        const v = logChi[s][t];
        logChiFlat[s * 5 + t] = v <= -Infinity ? F32_NEG_INF : v;
    }
    const logEmitI = Y.map(y => Math.log(params.pi[y]));
    const logEmitD = X.map(x => Math.log(params.pi[x]));
    const logEmitIF32 = new Float32Array(Math.max(1, Ly));
    for (let j = 0; j < Ly; j++) logEmitIF32[j] = logEmitI[j];
    const logEmitDF32 = new Float32Array(Math.max(1, Lx));
    for (let i = 0; i < Lx; i++) logEmitDF32[i] = logEmitD[i];
    const logEmitMF32 = new Float32Array(Math.max(1, Lx * Ly));
    for (let i = 0; i < Lx; i++) {
        const xi = X[i];
        for (let j = 0; j < Ly; j++) {
            const yj = Y[j];
            logEmitMF32[i * Ly + j] = Math.log(params.pi[xi] * params.P[xi][yj]);
        }
    }
    return {
        paramsBuf: uniformBuffer(host, 'fb-params', new Uint32Array([0, 0])),
        logChiBuf: storageBuffer(host, 'fb-log-chi', logChiFlat),
        logEmitMBuf: storageBuffer(host, 'fb-log-emit-m', logEmitMF32),
        logEmitIBuf: storageBuffer(host, 'fb-log-emit-i', logEmitIF32),
        logEmitDBuf: storageBuffer(host, 'fb-log-emit-d', logEmitDF32),
        logChi, logEmitI, logEmitD,
    };
}

function destroyCommon(u: CommonUploads): void {
    u.paramsBuf.destroy();
    u.logChiBuf.destroy();
    u.logEmitMBuf.destroy();
    u.logEmitIBuf.destroy();
    u.logEmitDBuf.destroy();
}

/** Run one Forward-strip dispatch [i0..i1] given boundary F[i0] and the
 *  uploaded common tables.  Returns the cut row F[i1] as a host
 *  Float32Array. */
async function dispatchForwardStrip(
    host: WebGPUHost,
    common: CommonUploads,
    i0: number, i1: number,
    fI0: Float32Array,
    pipe: GPUComputePipeline,
    Ly: number,
): Promise<Float32Array> {
    host.device.queue.writeBuffer(common.paramsBuf, 0, new Uint32Array([i0, i1]));
    const fI0Buf = storageBuffer(host, 'fb-fwd-f-i0', fI0);
    const rowsBuf = emptyStorageBuffer(host, 'fb-fwd-rows', 2 * (Ly + 1) * 5 * 4);
    const outBuf = emptyStorageBuffer(host, 'fb-fwd-out', (Ly + 1) * 5 * 4);
    const bg = host.device.createBindGroup({
        label: 'fb-fwd-bg', layout: pipe.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: common.paramsBuf } },
            { binding: 1, resource: { buffer: common.logChiBuf } },
            { binding: 2, resource: { buffer: common.logEmitMBuf } },
            { binding: 3, resource: { buffer: common.logEmitIBuf } },
            { binding: 4, resource: { buffer: common.logEmitDBuf } },
            { binding: 5, resource: { buffer: fI0Buf } },
            { binding: 6, resource: { buffer: rowsBuf } },
            { binding: 7, resource: { buffer: outBuf } },
        ],
    });
    const enc = host.device.createCommandEncoder({ label: 'fb-fwd-enc' });
    const pass = enc.beginComputePass({ label: 'fb-fwd-pass' });
    pass.setPipeline(pipe); pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(1);
    pass.end();
    host.device.queue.submit([enc.finish()]);
    const out = await readBufferF32(host, outBuf, (Ly + 1) * 5);
    fI0Buf.destroy(); rowsBuf.destroy(); outBuf.destroy();
    return out;
}

/** Run one Backward-strip dispatch [i0..i1] given boundary B[i1].  Returns
 *  the cut row B[i0]. */
async function dispatchBackwardStrip(
    host: WebGPUHost,
    common: CommonUploads,
    i0: number, i1: number,
    bI1: Float32Array,
    pipe: GPUComputePipeline,
    Ly: number,
): Promise<Float32Array> {
    host.device.queue.writeBuffer(common.paramsBuf, 0, new Uint32Array([i0, i1]));
    const bI1Buf = storageBuffer(host, 'fb-bwd-b-i1', bI1);
    const rowsBuf = emptyStorageBuffer(host, 'fb-bwd-rows', 2 * (Ly + 1) * 5 * 4);
    const outBuf = emptyStorageBuffer(host, 'fb-bwd-out', (Ly + 1) * 5 * 4);
    const bg = host.device.createBindGroup({
        label: 'fb-bwd-bg', layout: pipe.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: common.paramsBuf } },
            { binding: 1, resource: { buffer: common.logChiBuf } },
            { binding: 2, resource: { buffer: common.logEmitMBuf } },
            { binding: 3, resource: { buffer: common.logEmitIBuf } },
            { binding: 4, resource: { buffer: common.logEmitDBuf } },
            { binding: 5, resource: { buffer: bI1Buf } },
            { binding: 6, resource: { buffer: rowsBuf } },
            { binding: 7, resource: { buffer: outBuf } },
        ],
    });
    const enc = host.device.createCommandEncoder({ label: 'fb-bwd-enc' });
    const pass = enc.beginComputePass({ label: 'fb-bwd-pass' });
    pass.setPipeline(pipe); pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(1);
    pass.end();
    host.device.queue.submit([enc.finish()]);
    const out = await readBufferF32(host, outBuf, (Ly + 1) * 5);
    bI1Buf.destroy(); rowsBuf.destroy(); outBuf.destroy();
    return out;
}

/**
 * Compute log P(X, Y) on the GPU via a single Forward-strip dispatch from
 * row 0 to row Lx.  Returns the same scalar as
 * `forwardBackwardLinearSpace(X, Y, params, ...).logZ` — at f32 precision.
 *
 * Returns `null` if no WebGPU adapter is available.
 */
export async function pairFbLogZWgsl(
    X: number[], Y: number[], params: PairHMMParams,
): Promise<Real | null> {
    const host = await tryGetHost();
    if (!host) return null;
    const Lx = X.length, Ly = Y.length, A = params.pi.length;
    const common = uploadCommon(host, X, Y, params);
    const f0 = buildBoundaryF0(Ly, common.logChi, common.logEmitI);
    const pipe = await getForwardStripPipeline(host, Ly, A);
    const fLx = await dispatchForwardStrip(host, common, 0, Lx, f0, pipe, Ly);
    destroyCommon(common);
    // F[Lx][Ly][s] is at fLx[Ly*5 + s].
    const terms: Real[] = [];
    for (let s = 0; s < 5; s++) terms.push(gpuF(fLx[Ly * 5 + s]) + common.logChi[s][E]);
    return lseArr(terms);
}

/** Compute log P(X, Y) via a single Backward-strip dispatch from row Lx
 *  down to row 0.  Returns B[0][0][S], which by construction equals logZ.
 *  Used to validate the Backward kernel against the Forward path. */
export async function pairFbLogZWgslViaBackward(
    X: number[], Y: number[], params: PairHMMParams,
): Promise<Real | null> {
    const host = await tryGetHost();
    if (!host) return null;
    const Lx = X.length, Ly = Y.length, A = params.pi.length;
    const common = uploadCommon(host, X, Y, params);
    const bL = buildBoundaryBL(Ly, common.logChi, common.logEmitI);
    const pipe = await getBackwardStripPipeline(host, Lx, Ly, A);
    const b0 = await dispatchBackwardStrip(host, common, 0, Lx, bL, pipe, Ly);
    destroyCommon(common);
    // logZ = B[0][0][S] (all paths from S at origin reach E).
    return gpuF(b0[0 * 5 + S]);
}

// ============================================================
// Full linear-space FB via host-side D&C + GPU strip primitives
// ============================================================

/** Convert a host-side StateRow[] (5-state f64 rows) to a flat
 *  f32 Float32Array suitable for upload as a strip boundary. */
function stateRowsToF32(rows: StateRow[]): Float32Array {
    const Ly_plus_1 = rows.length;
    const out = new Float32Array(Ly_plus_1 * 5);
    for (let j = 0; j < Ly_plus_1; j++) {
        const r = rows[j];
        for (let s = 0; s < 5; s++) {
            const v = r[s];
            out[j * 5 + s] = v <= -Infinity ? F32_NEG_INF : v;
        }
    }
    return out;
}

/** Convert a flat (Ly+1)·5 Float32Array (a GPU boundary readback) back to
 *  a host StateRow[].  Maps the f32 -Inf sentinel back to true -Infinity. */
function f32ToStateRows(flat: Float32Array, Ly: number): StateRow[] {
    const out: StateRow[] = new Array(Ly + 1);
    for (let j = 0; j <= Ly; j++) {
        const r: StateRow = new Array(5);
        for (let s = 0; s < 5; s++) r[s] = gpuF(flat[j * 5 + s]);
        out[j] = r;
    }
    return out;
}

interface WgslStripBundle {
    host: WebGPUHost;
    common: CommonUploads;
    fwdPipe: GPUComputePipeline;
    bwdPipe: GPUComputePipeline;
    Ly: number;
}

/** Recursive D&C — same shape as the CPU `fbRecurse`, but the inter-leaf
 *  cuts call GPU strip kernels for F[iCut] and B[iCut], and leaves
 *  delegate to the CPU `fbBaseCase` so we don't have to re-implement the
 *  aggregation logic.  Boundaries cross the CPU↔GPU boundary as
 *  StateRow[] (f64) ↔ Float32Array (f32) — the GPU strips are at f32
 *  precision; the aggregation runs at f64 once the boundaries are back
 *  on the host. */
async function fbRecurseWgsl(
    ctx: FBLinCtx,
    i0: number, i1: number,
    fI0: StateRow[], bI1: StateRow[],
    logZ: Real, threshold: Real, budgetCells: number,
    N: Real[][], W: Real[][], matchPost: Map<string, Real>,
    bundle: WgslStripBundle,
): Promise<void> {
    const nCells = (i1 - i0 + 1) * (ctx.Ly + 1);
    if (nCells <= budgetCells || (i1 - i0) <= 1) {
        // Leaf: full FB on CPU using the GPU-provided boundaries.
        fbBaseCase(ctx, i0, i1, fI0, bI1, logZ, threshold, N, W, matchPost);
        return;
    }
    const iCut = (i0 + i1) >> 1;
    const fI0Flat = stateRowsToF32(fI0);
    const bI1Flat = stateRowsToF32(bI1);
    // The two strips have no data dependency — dispatch in parallel.
    const [fCutFlat, bCutFlat] = await Promise.all([
        dispatchForwardStrip (bundle.host, bundle.common, i0,   iCut, fI0Flat, bundle.fwdPipe, bundle.Ly),
        dispatchBackwardStrip(bundle.host, bundle.common, iCut, i1,   bI1Flat, bundle.bwdPipe, bundle.Ly),
    ]);
    const fAtCut = f32ToStateRows(fCutFlat, ctx.Ly);
    const bAtCut = f32ToStateRows(bCutFlat, ctx.Ly);
    await fbRecurseWgsl(ctx, i0, iCut, fI0, bAtCut, logZ, threshold, budgetCells, N, W, matchPost, bundle);
    await fbRecurseWgsl(ctx, iCut, i1, fAtCut, bI1, logZ, threshold, budgetCells, N, W, matchPost, bundle);
}

/**
 * Full linear-space Forward-Backward on the GPU.  Same outputs as the CPU
 * {@link forwardBackwardLinearSpace} (logZ, N, W, sparse matchPost) — at
 * f32 precision for the strip readbacks; the per-leaf aggregation runs on
 * the CPU in f64 from those f32 boundaries.
 *
 * D&C is on the host; GPU does the strip work (rolling-row F/B propagation
 * across the cut).  Leaves delegate to the existing CPU `fbBaseCase` to
 * keep the aggregation logic in one place.  Convention: standard
 * probability, matching the CPU references.
 *
 * Returns `null` if no WebGPU adapter is available; callers should fall
 * back to {@link forwardBackwardLinearSpaceWasm} or the pure-TS path.
 *
 * f32 + log-rescale tolerance: typical |Δ logZ| ~ 1e-5 ... 1e-4 depending on
 * Lx · Ly; expected counts within a few ulps of f32 precision.
 */
export async function forwardBackwardLinearSpaceWgsl(
    X: number[],
    Y: number[],
    params: PairHMMParams,
    threshold: Real = 1e-2,
    opts: ForwardBackwardLinearSpaceOpts = {},
): Promise<PairFBResult | null> {
    const host = await tryGetHost();
    if (!host) return null;

    // Same Ly > Lx transpose as the CPU version — keeps the strip width
    // (Ly+1) as small as possible.  Reversible-Q caveat applies.
    if (!opts.noTranspose && Y.length > X.length) {
        const transposeParams = (p: PairHMMParams): PairHMMParams => {
            const swap = (s: number): number => (s === I ? D : (s === D ? I : s));
            const chi: Real[][] = Array.from({ length: 5 }, () => Array<Real>(5).fill(0));
            for (let s = 0; s < 5; s++) for (let t = 0; t < 5; t++) chi[swap(s)][swap(t)] = p.chi[s][t];
            return { chi, P: p.P, pi: p.pi };
        };
        const innerOpts: ForwardBackwardLinearSpaceOpts = { ...opts, noTranspose: true };
        const inner = await forwardBackwardLinearSpaceWgsl(Y, X, transposeParams(params), threshold, innerOpts);
        if (!inner) return null;
        // Untranspose.
        const swap = (s: number): number => (s === I ? D : (s === D ? I : s));
        const Nt: Real[][] = Array.from({ length: 5 }, () => Array<Real>(5).fill(0));
        for (let s = 0; s < 5; s++) for (let t = 0; t < 5; t++) Nt[swap(s)][swap(t)] = inner.N[s][t];
        const A = params.pi.length;
        const Wt: Real[][] = Array.from({ length: A }, () => Array<Real>(A).fill(0));
        for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) Wt[b][a] = inner.W[a][b];
        const mp = new Map<string, Real>();
        for (const [k, p] of inner.matchPost) {
            const [iStr, jStr] = k.split(',');
            mp.set(`${jStr},${iStr}`, p);
        }
        return { logZ: inner.logZ, N: Nt, W: Wt, matchPost: mp };
    }

    const Lx = X.length, Ly = Y.length, A = params.pi.length;
    const budgetCells = opts.budgetCells ?? Math.max(256, 8 * (Ly + 1));

    const ctx = buildFBLinCtx(X, Y, params);
    const f0 = buildBoundaryF_atFirstRow(ctx);
    const bL = buildBoundaryB_atLastRow(ctx);

    const common = uploadCommon(host, X, Y, params);
    const fwdPipe = await getForwardStripPipeline(host, Ly, A);
    const bwdPipe = await getBackwardStripPipeline(host, Lx, Ly, A);

    // logZ via one GPU forward sweep over the whole [0..Lx] strip.
    const f0Flat = stateRowsToF32(f0);
    const fLxFlat = await dispatchForwardStrip(host, common, 0, Lx, f0Flat, fwdPipe, Ly);
    const fLx = f32ToStateRows(fLxFlat, Ly);
    // logZ = lse_s ( F[Lx][Ly][s] + logChi[s][E] )
    let logZ: Real;
    {
        const terms: Real[] = [];
        for (let s = 0; s < 5; s++) terms.push(fLx[Ly][s] + ctx.logChi[s][E]);
        logZ = lseArr(terms);
    }

    const N: Real[][] = Array.from({ length: 5 }, () => Array<Real>(5).fill(0));
    const W: Real[][] = Array.from({ length: A }, () => Array<Real>(A).fill(0));
    const matchPost = new Map<string, Real>();

    const bundle: WgslStripBundle = { host, common, fwdPipe, bwdPipe, Ly };
    await fbRecurseWgsl(ctx, 0, Lx, f0, bL, logZ, threshold, budgetCells, N, W, matchPost, bundle);

    destroyCommon(common);

    return { logZ, N, W, matchPost };
}
