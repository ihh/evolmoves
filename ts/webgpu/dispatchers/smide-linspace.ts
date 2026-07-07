/**
 * WebGPU dispatcher for the SMIDE linear-space stochastic traceback (#172
 * part 3) — and, crucially, its detailed-balance-grade reverse-cut-replay
 * density (LaTeX §linspace, "Scoring a path: reverse-cut replay").
 *
 * This is the f32 realisation of option (A): pair an f32 sample with an f32
 * score computed from the SAME (deterministic) GPU strip evaluations, so the
 * proposal density used in a Metropolis–Hastings ratio equals the true law of
 * the mechanism that drew the sample (`Q_used == Q_actual`) to the last bit.
 * Both the sampler and the scorer route through the ONE shared recursion
 * `linSpaceSampleOrScore` in ../../smide; this module only supplies the f32
 * strip provider (forward/reverse rolling-row strips on the GPU) and reuses the
 * f64 CPU base case from {@link makeCpuStripProvider}.  Because the strips are
 * the only thing that differs between CPU and GPU, the GPU path inherits the
 * correctness already proven for the CPU provider in smide.test.ts.
 *
 * Determinism note: detailed-balance exactness here relies on the strip kernels
 * being deterministic for fixed inputs (no atomics / no inter-invocation
 * races — the I-recurrence is a Hillis–Steele scan), so re-evaluating a strip
 * while scoring the reverse path reproduces, bit-for-bit, the value the forward
 * sample read.
 *
 * Scope: full envelope only (the strip kernels do not yet carry the #158
 * envelope mask).  TRUE linear space at genome scale: emissions are computed
 * on the fly from the xOdds/yProf profiles (O((Lx+Ly)·A) upload, never an
 * O(Lx·Ly) log_match table) — the uploaded profiles carry the −logExD/−logEyI
 * single-sequence backgrounds folded in, so the kernel's lse gives the
 * profile-level odds[E] emission — and the GPU rolls only two rows in a storage
 * buffer (O(SMIDE·Ly)).  Ly is unbounded — each strip sweeps the row in
 * 256-column chunks, threading the I-recurrence carry across chunks (the
 * #161 rowscan technique), so the former Ly ≤ 255 single-workgroup cap is gone.
 */
import {
    storageBuffer,
    emptyStorageBuffer,
    uniformBuffer,
    readBufferF32,
    loadShaderAsync,
    WebGPUHost,
} from '../host';
import { Real, Integer, RandomNumberGenerator } from '../../mathutil';
import { ForkedRng } from '../../rng';
import { LogProfile } from '../../felsenstein';
import { StatePath } from '../../hmm';
import { AlignmentEnvelope } from '../../envelope';
import {
    SmidePairHMM,
    SmideStateIndex,
    SmideStatePath,
    SmideLinSpaceCtx,
    LinSpaceStripProvider,
    makeCpuStripProvider,
    makeSmideLinSpaceCtx,
    smideForwardTracebackLinearSpaceWithProvider,
    smideLinearSpaceScoreWithProvider,
} from '../../smide';

// Strip kernels emit this f32 sentinel for log 0; map it back to -Infinity.
const gpuF = (v: number): Real => (v < -1e30 ? -Infinity : v);

// ---- per-device shader-module + pipeline cache --------------------------
interface StripCacheEntry {
    fwdModule: GPUShaderModule;
    revModule: GPUShaderModule;
    pipelines: Map<string, GPUComputePipeline>;   // key = `${kind},${ly}`
}
const stripCache: WeakMap<GPUDevice, StripCacheEntry> = new WeakMap();

async function getStripPipelines(host: WebGPUHost, ly: number, a: number): Promise<{ fwd: GPUComputePipeline, rev: GPUComputePipeline }> {
    let entry = stripCache.get(host.device);
    if (!entry) {
        const [fwdCode, revCode] = await Promise.all([
            loadShaderAsync('smide_forward_strip.wgsl'),
            loadShaderAsync('smide_reverse_strip.wgsl'),
        ]);
        entry = {
            fwdModule: host.device.createShaderModule({ label: 'linspace-fwd-strip', code: fwdCode }),
            revModule: host.device.createShaderModule({ label: 'linspace-rev-strip', code: revCode }),
            pipelines: new Map(),
        };
        stripCache.set(host.device, entry);
    }
    const fwdKey = `fwd,${ly},${a}`, revKey = `rev,${ly},${a}`;
    let fwd = entry.pipelines.get(fwdKey);
    if (!fwd) {
        fwd = host.device.createComputePipeline({
            label: `linspace-fwd-pipe-${ly}`, layout: 'auto',
            compute: { module: entry.fwdModule, entryPoint: 'main', constants: { LY: ly, A: a } },
        });
        entry.pipelines.set(fwdKey, fwd);
    }
    let rev = entry.pipelines.get(revKey);
    if (!rev) {
        rev = host.device.createComputePipeline({
            label: `linspace-rev-pipe-${ly}`, layout: 'auto',
            compute: { module: entry.revModule, entryPoint: 'main', constants: { LY: ly, A: a } },
        });
        entry.pipelines.set(revKey, rev);
    }
    return { fwd, rev };
}

// ---- per-traceback GPU strip context (buffers uploaded once) -------------
interface GpuStripContext {
    host: WebGPUHost;
    Lx: Integer; Ly: Integer;
    ltBuf: GPUBuffer;
    xBuf: GPUBuffer;
    yBuf: GPUBuffer;
    rowsBuf: GPUBuffer;
    outBuf: GPUBuffer;
    fwd: GPUComputePipeline;
    rev: GPUComputePipeline;
}

async function buildGpuStripContext(host: WebGPUHost, c: SmideLinSpaceCtx): Promise<GpuStripContext> {
    const { Lx, Ly, A } = c;
    const ltFlat = new Float32Array(25);
    for (let a = 0; a < 5; a++) for (let b = 0; b < 5; b++) ltFlat[a * 5 + b] = c.lt[a][b];
    // On-the-fly emission inputs (O((Lx+Ly)·A), not O(Lx·Ly)).  The strip kernels
    // compute lm(i,j) = lse_k(xFlat[i,k] + yFlat[j,k]); for the profile-level odds
    // (odds[E], matching SmideForwardMatrix) they must carry the single-sequence
    // backgrounds.  We fold −logExD[i] into xFlat and −logEyI[j] into yFlat (each
    // constant across k ⇒ factors out of the lse), so the kernel needs no change:
    //   lm(i,j) = lse_k(xOdds[i,k]+y[j,k]) − logExD[i] − logEyI[j].
    // (The ctx interface flags this: "GPU strips MUST subtract these too.")
    const xFlat = new Float32Array(Math.max(1, Lx * A));
    for (let i = 0; i < Lx; i++) {
        const exd = c.logExD[i];
        for (let k = 0; k < A; k++) {
            const xv = c.xOdds[i][k];
            xFlat[i * A + k] = xv === -Infinity ? xv : xv - exd;
        }
    }
    const yFlat = new Float32Array(Math.max(1, Ly * A));
    for (let j = 0; j < Ly; j++) {
        const eyi = c.logEyI[j];
        for (let k = 0; k < A; k++) {
            const yv = c.yProf[j][k];
            yFlat[j * A + k] = yv === -Infinity ? yv : yv - eyi;
        }
    }
    const ltBuf = storageBuffer(host, 'linspace-lt', ltFlat);
    const xBuf = storageBuffer(host, 'linspace-xodds', xFlat);
    const yBuf = storageBuffer(host, 'linspace-y', yFlat);
    // Two rolling rows (O(SMIDE·Ly)); 256-wide output so all threads write in-bounds.
    const rowsBuf = emptyStorageBuffer(host, 'linspace-rows', 2 * (Ly + 1) * 3 * 4);
    const outBuf = emptyStorageBuffer(host, 'linspace-out', Math.max(Ly + 1, 256) * 3 * 4);
    const { fwd, rev } = await getStripPipelines(host, Ly, A);
    return { host, Lx, Ly, ltBuf, xBuf, yBuf, rowsBuf, outBuf, fwd, rev };
}

// Forward strip: cut-row `iCut` of the Forward DP over [i0,iCut]×[j0,j1],
// seeded s0@(i0,j0).  Returns (j-j0)-indexed rows: row[rj] = [M,I,D].
async function gpuForwardStripRow(g: GpuStripContext, i0: Integer, j0: Integer, s0: SmideStateIndex, iCut: Integer, j1: Integer): Promise<Real[][]> {
    const paramsBuf = uniformBuffer(g.host, 'linspace-fstrip-params', new Uint32Array([i0, iCut, j0, j1, s0]));
    const bg = g.host.device.createBindGroup({
        layout: g.fwd.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: paramsBuf } }, { binding: 1, resource: { buffer: g.ltBuf } },
            { binding: 2, resource: { buffer: g.xBuf } }, { binding: 3, resource: { buffer: g.yBuf } },
            { binding: 4, resource: { buffer: g.rowsBuf } }, { binding: 5, resource: { buffer: g.outBuf } },
        ],
    });
    const enc = g.host.device.createCommandEncoder();
    { const p = enc.beginComputePass(); p.setPipeline(g.fwd); p.setBindGroup(0, bg); p.dispatchWorkgroups(1, 1, 1); p.end(); }
    g.host.queue.submit([enc.finish()]);
    const flat = await readBufferF32(g.host, g.outBuf, (g.Ly + 1) * 3);
    const row: Real[][] = [];
    for (let j = j0; j <= j1; j++) { const k = j * 3; row.push([gpuF(flat[k]), gpuF(flat[k + 1]), gpuF(flat[k + 2])]); }
    return row;
}

// Reverse strip: cut-row `iCut` of the backward DP over [iCut,i1]×[j0,j1],
// ending s1@(i1,j1).  Returns (j-j0)-indexed rows: row[rj] = [M,I,D].
async function gpuReverseStripRow(g: GpuStripContext, iCut: Integer, j0: Integer, i1: Integer, j1: Integer, s1: SmideStateIndex): Promise<Real[][]> {
    const paramsBuf = uniformBuffer(g.host, 'linspace-rstrip-params', new Uint32Array([iCut, i1, j0, j1, s1, g.Lx, g.Ly, 0]));
    const bg = g.host.device.createBindGroup({
        layout: g.rev.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: paramsBuf } }, { binding: 1, resource: { buffer: g.ltBuf } },
            { binding: 2, resource: { buffer: g.xBuf } }, { binding: 3, resource: { buffer: g.yBuf } },
            { binding: 4, resource: { buffer: g.rowsBuf } }, { binding: 5, resource: { buffer: g.outBuf } },
        ],
    });
    const enc = g.host.device.createCommandEncoder();
    { const p = enc.beginComputePass(); p.setPipeline(g.rev); p.setBindGroup(0, bg); p.dispatchWorkgroups(1, 1, 1); p.end(); }
    g.host.queue.submit([enc.finish()]);
    const flat = await readBufferF32(g.host, g.outBuf, (g.Ly + 1) * 3);
    const row: Real[][] = [];
    for (let j = j0; j <= j1; j++) { const k = j * 3; row.push([gpuF(flat[k]), gpuF(flat[k + 1]), gpuF(flat[k + 2])]); }
    return row;
}

/**
 * GPU (f32) strip provider factory.  Returns the async `(c) => provider` form
 * consumed by {@link smideForwardTracebackLinearSpaceWithProvider}: the strips
 * run on the GPU; the base case reuses the f64 CPU `smideForwardSubrect` via
 * {@link makeCpuStripProvider} (identical in sample and score modes, so it does
 * not perturb detailed balance).
 */
export function makeGpuStripProvider(host: WebGPUHost): (c: SmideLinSpaceCtx) => Promise<LinSpaceStripProvider> {
    return async (c: SmideLinSpaceCtx): Promise<LinSpaceStripProvider> => {
        const cpu = makeCpuStripProvider(c);
        const g = await buildGpuStripContext(host, c);
        return {
            forwardRow: (i0, j0, s0, iCut, j1) => gpuForwardStripRow(g, i0, j0, s0, iCut, j1),
            reverseRow: (iCut, j0, i1, j1, s1) => gpuReverseStripRow(g, iCut, j0, i1, j1, s1),
            baseForward: cpu.baseForward,
        };
    };
}

/**
 * Sample a SMIDE state path via the linear-space traceback with GPU (f32)
 * strips.  Returns the path (S…E) and its proposal log-density, both from the
 * f32 strips — so the density is the genuine law of this sampler.
 */
export async function smideForwardTracebackLinearSpaceWebGPU(
    host: WebGPUHost, hmm: SmidePairHMM, x: LogProfile, y: LogProfile, envelope: AlignmentEnvelope,
    rng: ForkedRng, memoryBudget: Real,
): Promise<{ path: StatePath, logProb: Real }> {
    return smideForwardTracebackLinearSpaceWithProvider(hmm, x, y, envelope, rng, memoryBudget, makeGpuStripProvider(host));
}

/**
 * Reverse-cut-replay density: the log probability that the GPU (f32)
 * linear-space sampler produces `path`.  Computed from the SAME f32 strip
 * evaluations as {@link smideForwardTracebackLinearSpaceWebGPU}, so
 * `score(sampled path) === sampled logProb` to the last bit — the
 * detailed-balance-exact reverse density for an MH proposal.  Returns −∞ for a
 * path the sampler cannot produce.
 */
export async function smideLinearSpaceScoreWebGPU(
    host: WebGPUHost, hmm: SmidePairHMM, x: LogProfile, y: LogProfile, envelope: AlignmentEnvelope,
    path: SmideStatePath, memoryBudget: Real,
): Promise<Real> {
    return smideLinearSpaceScoreWithProvider(hmm, x, y, envelope, path, memoryBudget, makeGpuStripProvider(host));
}

// Re-export to silence unused-import lint when only types are consumed.
export { makeSmideLinSpaceCtx };
