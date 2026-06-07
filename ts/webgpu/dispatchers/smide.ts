/**
 * Production WGSL dispatcher for SMIDE Pattern B Forward DP.
 *
 * Same WGSL kernel as the Phase 1 parity test
 * (`webgpu/kernels/wgsl/smide_forward_rowscan.wgsl`); this module
 * wraps the dispatch + readback + result-marshalling into a callable
 * function with the same SmideForwardLike interface the TS code uses
 * elsewhere.
 *
 * Returns null when WGSL isn't available or the inputs fall outside
 * the supported envelope/length range (caller falls back to WASM).
 */
import {
    tryGetHost,
    storageBuffer,
    emptyStorageBuffer,
    uniformBuffer,
    readBufferF32,
    loadShaderAsync,
    WebGPUHost,
} from '../host';
import { Real, RandomNumberGenerator, Integer } from '../../mathutil';
import { LogProfile, StatePath } from '../../hmm';
import { TKF92JointPairHMM } from '../../tkf';
import { PairwiseAlignment } from '../../pairalign';
import { SmideStateIndex, smideTraceback } from '../../smide';
import { MakeEnvelope, PairwiseEnvelopeCoordinates } from '../../history';
import { SmideForwardLike } from '../../wasm/smide-wasm';

const NEG_INF_F32 = -3.402823466e+38;

// ============================================================
// Pipeline + shader-module cache (#159)
// ============================================================
//
// Pipeline compilation costs ~10-50 ms per call.  MCMC chains issue
// thousands of SMIDE Forward calls — without caching, every call would
// rebuild the same pipeline.  The shader module is reused across all
// sizes; pipelines are bucketed by (LX, LY) since those are the override
// constants baked at pipeline-creation time.
//
// The cache is keyed by the WebGPU device too, since the device
// outlives this module (in tests we recreate the device between runs).

interface PipelineCacheEntry {
    module: GPUShaderModule;
    pipelines: Map<string, GPUComputePipeline>;
}

const pipelineCache: WeakMap<GPUDevice, PipelineCacheEntry> = new WeakMap();

/** Choose the subgroup row-scan fast path when the device exposes the
 *  'subgroups' feature (validated cell-for-cell by the parity suite).  The
 *  env escape hatch EVOLMOVES_DISABLE_SUBGROUPS=1 forces the portable barrier
 *  kernel (debugging / hosts whose subgroup impl misbehaves). */
function useSubgroupKernel(host: WebGPUHost): boolean {
    if (typeof process !== 'undefined' && process.env.EVOLMOVES_DISABLE_SUBGROUPS === '1') return false;
    return host.device.features.has('subgroups');
}

async function getCachedPipeline(
    host: WebGPUHost,
    lx: number,
    ly: number,
): Promise<GPUComputePipeline> {
    let entry = pipelineCache.get(host.device);
    if (!entry) {
        const sg = useSubgroupKernel(host);
        const shaderFile = sg ? 'smide_forward_rowscan_sg.wgsl' : 'smide_forward_rowscan.wgsl';
        const shaderCode = await loadShaderAsync(shaderFile);
        const module = host.device.createShaderModule({ label: sg ? 'smide-rowscan-sg' : 'smide-rowscan', code: shaderCode });
        entry = { module, pipelines: new Map() };
        pipelineCache.set(host.device, entry);
    }
    const key = `${lx},${ly}`;
    let pipeline = entry.pipelines.get(key);
    if (!pipeline) {
        pipeline = host.device.createComputePipeline({
            label: `smide-rowscan-pipeline-${key}`,
            layout: 'auto',
            compute: {
                module: entry.module,
                entryPoint: 'main',
                // The kernel uses a fixed 256-thread workgroup that sweeps
                // the row in 256-column chunks (multi-block scan), so Ly is
                // unbounded — only LX, LY are baked as override constants.
                constants: { LX: lx, LY: ly },
            },
        });
        entry.pipelines.set(key, pipeline);
    }
    return pipeline;
}

// ------------------------------------------------------------
// log_match precompute pipeline cache (smide_logmatch.wgsl)
// ------------------------------------------------------------
// The O(Lx·Ly·A) emission log-sum-exp used to run host-side in JS and
// dominated the WGSL Forward wall-clock (bench-smide.ts).  It now runs as
// a separate GPU pass before the row-scan.  Keyed by (Lx, Ly, A) — the
// override constants baked at pipeline creation (A is constant per model
// but included for correctness across alphabets).

interface LogMatchPipelineCacheEntry {
    module: GPUShaderModule;
    pipelines: Map<string, GPUComputePipeline>;
}

const logMatchPipelineCache: WeakMap<GPUDevice, LogMatchPipelineCacheEntry> = new WeakMap();

async function getCachedLogMatchPipeline(
    host: WebGPUHost,
    lx: number,
    ly: number,
    a: number,
): Promise<GPUComputePipeline> {
    let entry = logMatchPipelineCache.get(host.device);
    if (!entry) {
        const shaderCode = await loadShaderAsync('smide_logmatch.wgsl');
        const module = host.device.createShaderModule({ label: 'smide-logmatch', code: shaderCode });
        entry = { module, pipelines: new Map() };
        logMatchPipelineCache.set(host.device, entry);
    }
    const key = `${lx},${ly},${a}`;
    let pipeline = entry.pipelines.get(key);
    if (!pipeline) {
        pipeline = host.device.createComputePipeline({
            label: `smide-logmatch-pipeline-${key}`,
            layout: 'auto',
            compute: {
                module: entry.module,
                entryPoint: 'main',
                constants: { LX: lx, LY: ly, A: a },
            },
        });
        entry.pipelines.set(key, pipeline);
    }
    return pipeline;
}

// ------------------------------------------------------------
// xOdds precompute pipeline cache (smide_xodds.wgsl)
// ------------------------------------------------------------
// xOdds[i,k] = lse_b(x[i,b] + logOdds[b,k]) — used to run host-side in JS
// (O(Lx·A²), ~1.5 ms at protein 300²).  Now a GPU pass before logMatch.

const xOddsPipelineCache: WeakMap<GPUDevice, LogMatchPipelineCacheEntry> = new WeakMap();

async function getCachedXOddsPipeline(
    host: WebGPUHost,
    lx: number,
    ly: number,
    a: number,
): Promise<GPUComputePipeline> {
    let entry = xOddsPipelineCache.get(host.device);
    if (!entry) {
        const shaderCode = await loadShaderAsync('smide_xodds.wgsl');
        const module = host.device.createShaderModule({ label: 'smide-xodds', code: shaderCode });
        entry = { module, pipelines: new Map() };
        xOddsPipelineCache.set(host.device, entry);
    }
    const key = `${lx},${ly},${a}`;
    let pipeline = entry.pipelines.get(key);
    if (!pipeline) {
        pipeline = host.device.createComputePipeline({
            label: `smide-xodds-pipeline-${key}`,
            layout: 'auto',
            compute: {
                module: entry.module,
                entryPoint: 'main',
                constants: { LX: lx, LY: ly, A: a },
            },
        });
        entry.pipelines.set(key, pipeline);
    }
    return pipeline;
}

// NOTE: there used to be a defensive `MAX_LEN` cap here (100 on macOS,
// nominally to dodge a "Dawn segfaults above ~110" failure).  That crash
// was NOT a kernel/length limit — it was a use-after-free of the Dawn
// instance: `host.ts` cached only `{device, queue}` and let the
// `create([])` instance be garbage-collected, after which the scheduled
// `InstanceBase::ProcessEvents()` faulted.  GC was triggered by the heavy
// synchronous odds-ratio precompute below, which is why it correlated with
// length.  Fixed by retaining the instance in `host.ts`; the cap is gone.
// Ly is now unbounded too: the kernel's multi-block scan (a fixed
// 256-thread workgroup that sweeps the row in 256-column chunks, carrying
// the I-recurrence state across chunks) replaced the old single-workgroup
// Ly+1 ≤ 256 limit.  (At very large Lx·Ly the f32 Forward drifts past
// ~1e-3 vs the f64 reference — a precision matter for the planned
// log-rescale, not a stability one.)

/** Convert a non-finite GPU value (WGSL NEG_INF sentinel) to JS
 *  -Infinity for downstream consumers. */
function gpuFloat(v: number): number {
    return v < -1e30 ? -Infinity : v;
}

/** SMIDE Forward via WGSL Pattern B.  Handles full, banded AND local
 *  envelopes (#158): full keeps the use_mask=0 fast path (no mask reads);
 *  banded/local build an exact per-(i,j,state) mask from MakeEnvelope
 *  (parity: run-smide-envelope-parity.ts).  Returns null when WGSL is
 *  unavailable or the workload is below the dispatch-amortisation
 *  threshold (per webgpu-port.md §8), so the caller falls back to WASM/TS.
 *
 *  `scalarOnly`: when true, read back ONLY the final DP cell (3 floats)
 *  rather than the whole (Lx+1)(Ly+1)×3 matrix.  This is the dominant cost
 *  of prob-only callers (`logAlignNodesProb`, which reads just
 *  `getLogF(Lx,Ly,E)`): the full-matrix readback is a multi-MB blocking
 *  transfer (~3 ms at protein 300²) vs ~0.9 ms for 3 floats.  In this mode
 *  the returned wrapper supports `getLogForward()` and `getLogF` at the
 *  final cell / the (0,0) S boundary; any other cell access or `traceback()`
 *  throws (those callers must pass scalarOnly=false). */
export async function smideForwardWebGPU(
    jointHMM: TKF92JointPairHMM,
    x: LogProfile,
    y: LogProfile,
    guidepair: PairwiseAlignment,
    K: Integer,
    envCoords: PairwiseEnvelopeCoordinates,
    minLength: number = 64,
    scalarOnly: boolean = false,
): Promise<SmideForwardLike | null> {
    const debug = typeof process !== 'undefined' && process.env.EVOLMOVES_DEBUG_WGSL === '1';
    if (debug) console.error(`[wgpu smide] entry Lx=${x.length} Ly=${y.length} K=${K} envCoords=${envCoords === null ? 'null' : 'present'}`);
    // #158: banded/local envelopes now run on GPU via an envelope mask (built
    // below from MakeEnvelope — exact parity with the TS per-(i,j,state)
    // `visits` gating).  Full envelope keeps use_mask=0, the prior fast path
    // byte-for-byte (no mask reads).
    // Workload-size heuristic: WGSL dispatch overhead amortises only
    // above ~64 cells per axis on the user's hardware.  Below that,
    // CPU (WASM) is faster.
    if (x.length < minLength && y.length < minLength) return null;
    // No length cap: the former MAX_LEN crash was a host.ts instance
    // use-after-free (now fixed), and the multi-block scan kernel removes
    // the old Ly ≤ 255 single-workgroup limit, so any Lx, Ly runs on GPU.

    const host = await tryGetHost();
    if (!host) return null;

    // TEMP profiling (env SMIDE_PROF=1); revert after.
    const _PROF = typeof process !== 'undefined' && process.env.SMIDE_PROF === '1';
    const _pn = (): number => (globalThis as { performance?: { now(): number } }).performance?.now?.() ?? Date.now();
    const _ta = _PROF ? _pn() : 0;

    const alphabetSize = jointHMM.getAlphabet().length;
    const Lx = x.length;
    const Ly = y.length;

    // Flat 5×5 log-transition.
    const logTrans = jointHMM.getLogTransitionMatrix();
    const logTransFlat = new Float32Array(25);
    for (let i = 0; i < 5; i++) {
        for (let j = 0; j < 5; j++) {
            logTransFlat[i * 5 + j] = logTrans[i][j];
        }
    }
    const logEmit = jointHMM.getLogEmissionFunction();

    // logOdds[b][k] = logSub[b][k] - logDel[b] - logIns[k].
    const logSub: number[][] = [];
    const logIns = new Array<number>(alphabetSize);
    const logDel = new Array<number>(alphabetSize);
    for (let i = 0; i < alphabetSize; i++) {
        logSub.push(new Array(alphabetSize));
        for (let j = 0; j < alphabetSize; j++) {
            logSub[i][j] = logEmit(SmideStateIndex.SmideStateM, i, j);
        }
        logIns[i] = logEmit(SmideStateIndex.SmideStateI, null, i);
        logDel[i] = logEmit(SmideStateIndex.SmideStateD, i, null);
    }
    const logOdds: number[][] = [];
    for (let b = 0; b < alphabetSize; b++) {
        logOdds.push(new Array(alphabetSize));
        for (let k = 0; k < alphabetSize; k++) {
            logOdds[b][k] = logSub[b][k] - logDel[b] - logIns[k];
        }
    }

    function lse(arr: number[]): number {
        let mx = -Infinity;
        for (const v of arr) if (v > mx) mx = v;
        if (mx === -Infinity) return -Infinity;
        let s = 0;
        for (const v of arr) s += Math.exp(v - mx);
        return mx + Math.log(s);
    }

    // GPU emission precompute inputs.  Both the xOdds reduction
    // (xOdds[i,k] = lse_b(x[i,b] + logOdds[b,k]), O(Lx·A²)) and the log_match
    // reduction (log_match[i,j] = lse_k(xOdds[i,k] + y[j,k]), O(Lx·Ly·A)) run
    // ON-GPU now (smide_xodds.wgsl → smide_logmatch.wgsl), as passes before
    // the row-scan.  They used to run in interpreted JS and dominated the WGSL
    // Forward wall-clock (see bench-smide.ts / SMIDE_PROF).  The host now only
    // flattens the small inputs: x (Lx·A), logOdds (A·A), y (Ly·A).
    const xInFlat = new Float32Array(Math.max(1, Lx * alphabetSize));
    for (let i = 0; i < Lx; i++) {
        const base = i * alphabetSize;
        for (let b = 0; b < alphabetSize; b++) xInFlat[base + b] = x[i][b];
    }
    const logOddsFlat = new Float32Array(alphabetSize * alphabetSize);
    for (let b = 0; b < alphabetSize; b++) {
        const base = b * alphabetSize;
        for (let k = 0; k < alphabetSize; k++) logOddsFlat[base + k] = logOdds[b][k];
    }
    const yFlat = new Float32Array(Math.max(1, Ly * alphabetSize));
    for (let j = 0; j < Ly; j++) {
        const base = j * alphabetSize;
        for (let k = 0; k < alphabetSize; k++) yFlat[base + k] = y[j][k];
    }
    const xOddsSize = Math.max(1, Lx * alphabetSize);
    const logMatchSize = Math.max(1, Lx * Ly);
    const _t1 = _PROF ? _pn() : 0; // after input flatten

    // logDelTotal / logInsTotal — needed for getLogForward().
    let logDelTotal = 0;
    for (let i = 0; i < Lx; i++) {
        const terms: number[] = [];
        for (let k = 0; k < alphabetSize; k++) terms.push(x[i][k] + logDel[k]);
        logDelTotal += lse(terms);
    }
    let logInsTotal = 0;
    for (let j = 0; j < Ly; j++) {
        const terms: number[] = [];
        for (let k = 0; k < alphabetSize; k++) terms.push(y[j][k] + logIns[k]);
        logInsTotal += lse(terms);
    }

    // #158 envelope mask.  Full envelope ⇒ use_mask=0 + a dummy buffer the
    // kernel never reads.  Banded/local ⇒ build the per-(i,j,state) mask from
    // the real envelope so GPU gating is exactly the TS recurrence's.  (The
    // log_match values are computed on-GPU for ALL cells in [0,Lx)×[0,Ly);
    // out-of-band ones are simply never read by the gated row-scan, so no
    // band-limiting of the emission precompute is needed.)
    const _t2 = _PROF ? _pn() : 0; // after del/ins totals
    const isFullEnvelope = K === Infinity && envCoords === null;
    const useMask = isFullEnvelope ? 0 : 1;
    let envMaskArr: Uint32Array;
    if (isFullEnvelope) {
        envMaskArr = new Uint32Array(3); // dummy; unused when use_mask=0
    } else {
        const env = MakeEnvelope(Lx, Ly, jointHMM, guidepair, K, envCoords);
        envMaskArr = new Uint32Array((Lx + 1) * (Ly + 1) * 3);
        for (let i = 0; i <= Lx; i++) {
            for (let j = 0; j <= Ly; j++) {
                const base = (i * (Ly + 1) + j) * 3;
                envMaskArr[base + 0] = env.visits(i, j, SmideStateIndex.SmideStateM) ? 1 : 0;
                envMaskArr[base + 1] = env.visits(i, j, SmideStateIndex.SmideStateI) ? 1 : 0;
                envMaskArr[base + 2] = env.visits(i, j, SmideStateIndex.SmideStateD) ? 1 : 0;
            }
        }
    }

    const _t3 = _PROF ? _pn() : 0; // after envMask build
    // Allocate dp buffer (NEG_INF-initialised).
    const dpSize = (Lx + 1) * (Ly + 1) * 3;
    const dpInit = new Float32Array(dpSize).fill(NEG_INF_F32);
    const dpBuf = storageBuffer(host, 'smide-dp', dpInit);
    const logTransBuf = storageBuffer(host, 'smide-log-trans', logTransFlat);
    // log_match and x_odds are GPU-resident outputs of the precompute passes
    // (smide_xodds → smide_logmatch, below) — allocate empty; the kernels
    // write every cell.  x_in / log_odds / y_prof are the small uploads.
    const logMatchBuf = emptyStorageBuffer(host, 'smide-log-match', logMatchSize * 4);
    const xInBuf = storageBuffer(host, 'smide-xin', xInFlat);
    const logOddsBuf = storageBuffer(host, 'smide-logodds', logOddsFlat);
    const xOddsBuf = emptyStorageBuffer(host, 'smide-xodds', xOddsSize * 4);
    const yProfBuf = storageBuffer(host, 'smide-yprof', yFlat);
    const envMaskBuf = storageBuffer(host, 'smide-envmask', envMaskArr);

    const pipeline = await getCachedPipeline(host, Lx, Ly);
    const xoPipeline = await getCachedXOddsPipeline(host, Lx, Ly, alphabetSize);
    const lmPipeline = await getCachedLogMatchPipeline(host, Lx, Ly, alphabetSize);

    const _tb = _PROF ? _pn() : 0;
    // Pass X (smide_xodds.wgsl): fill x_odds[Lx×A] on-GPU from x, logOdds.
    const xoBg = host.device.createBindGroup({
        label: 'smide-xo-bg',
        layout: xoPipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: xInBuf } },
            { binding: 1, resource: { buffer: logOddsBuf } },
            { binding: 2, resource: { buffer: xOddsBuf } },
        ],
    });
    // Pass A (smide_logmatch.wgsl): fill log_match[Lx×Ly] on-GPU from xOdds, y.
    const lmBg = host.device.createBindGroup({
        label: 'smide-lm-bg',
        layout: lmPipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: xOddsBuf } },
            { binding: 1, resource: { buffer: yProfBuf } },
            { binding: 2, resource: { buffer: logMatchBuf } },
        ],
    });
    // Pass B (row-scan): one workgroup sweeps ALL rows internally (one
    // queue.submit).  params carries only use_mask, padded to 16 bytes.
    const paramsBuf = uniformBuffer(host, 'smide-params', new Uint32Array([useMask, 0, 0, 0]));
    const bg = host.device.createBindGroup({
        label: 'smide-bg',
        layout: pipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: paramsBuf } },
            { binding: 1, resource: { buffer: logTransBuf } },
            { binding: 2, resource: { buffer: logMatchBuf } },
            { binding: 3, resource: { buffer: dpBuf } },
            { binding: 4, resource: { buffer: envMaskBuf } },
        ],
    });
    const enc = host.device.createCommandEncoder({ label: 'smide-enc' });
    // Pass X: x_odds precompute (Lx·A threads).  Skipped when Lx==0 (no
    // ancestor positions ⇒ no M cells read x_odds).  Separate compute passes
    // in one encoder are implicitly ordered with a memory barrier, so X's
    // writes are visible to A's reads, and A's to B's, with no explicit barrier.
    if (Lx > 0) {
        const passX = enc.beginComputePass({ label: 'smide-xo-pass' });
        passX.setPipeline(xoPipeline);
        passX.setBindGroup(0, xoBg);
        passX.dispatchWorkgroups(Math.ceil((Lx * alphabetSize) / 256), 1, 1);
        passX.end();
    }
    // Pass A: log_match precompute.  Skipped when degenerate (Lx==0 || Ly==0):
    // no M cells exist, the row-scan never reads log_match, and a
    // dispatchWorkgroups(0) would be invalid.
    if (Lx > 0 && Ly > 0) {
        const passA = enc.beginComputePass({ label: 'smide-lm-pass' });
        passA.setPipeline(lmPipeline);
        passA.setBindGroup(0, lmBg);
        passA.dispatchWorkgroups(Math.ceil((Lx * Ly) / 256), 1, 1);
        passA.end();
    }
    // Pass B: row-scan.
    {
        const passB = enc.beginComputePass({ label: 'smide-pass' });
        passB.setPipeline(pipeline);
        passB.setBindGroup(0, bg);
        passB.dispatchWorkgroups(1, 1, 1);
        passB.end();
    }
    host.queue.submit([enc.finish()]);

    const _tc = _PROF ? _pn() : 0;
    // Final DP cell base index (Lx, Ly, M).  scalarOnly reads just these 3
    // floats (the E-normaliser source) instead of the whole matrix — the
    // multi-MB full readback is the dominant cost of prob-only callers.
    const lastCellBase = (Lx * (Ly + 1) + Ly) * 3;
    const dpOut = scalarOnly
        ? await readBufferF32(host, dpBuf, 3, lastCellBase)
        : await readBufferF32(host, dpBuf, dpSize);
    if (_PROF) console.error(`[prof Lx=${Lx} Ly=${Ly} A=${alphabetSize}${scalarOnly ? ' scalar' : ''}] xOdds=${(_t1 - _ta).toFixed(1)} delIns=${(_t2 - _t1).toFixed(1)} envMask=${(_t3 - _t2).toFixed(1)} bufs=${(_tb - _t3).toFixed(1)} | precompute+bufs=${(_tb - _ta).toFixed(1)} dispatch=${(_tc - _tb).toFixed(1)} readback=${(_pn() - _tc).toFixed(1)} ms`);

    // Deterministic GPU-buffer free: don't rely on GC/FinalizationRegistry to
    // reclaim per-proposal buffers (keeps GPU memory + GC churn flat across a
    // long MCMC run).  dpOut is a JS copy, so every GPU buffer is now dead.
    dpBuf.destroy();
    logTransBuf.destroy();
    logMatchBuf.destroy();
    xInBuf.destroy();
    logOddsBuf.destroy();
    xOddsBuf.destroy();
    yProfBuf.destroy();
    envMaskBuf.destroy();
    paramsBuf.destroy();

    // SmideForwardLike implementation backed by the marshalled DP.  In
    // scalarOnly mode `dpOut` holds ONLY the 3-float final cell (index 0/1/2
    // = M/I/D); otherwise it is the full matrix and dpIdx addresses it.
    const dpIdx = (i: number, j: number, s: number): number =>
        (i * (Ly + 1) + j) * 3 + s;
    const fmFinal = gpuFloat(dpOut[scalarOnly ? 0 : lastCellBase + 0]);
    const fiFinal = gpuFloat(dpOut[scalarOnly ? 1 : lastCellBase + 1]);
    const fdFinal = gpuFloat(dpOut[scalarOnly ? 2 : lastCellBase + 2]);

    const logForwardInternal = (() => {
        // Sum over M/I/D at (Lx, Ly), each with their E-transition.
        // Plus S→E shortcut when both are 0.
        const lt = logTrans;
        const terms = [
            fmFinal + lt[SmideStateIndex.SmideStateM][SmideStateIndex.SmideStateE],
            fiFinal + lt[SmideStateIndex.SmideStateI][SmideStateIndex.SmideStateE],
            fdFinal + lt[SmideStateIndex.SmideStateD][SmideStateIndex.SmideStateE],
        ];
        if (Lx === 0 && Ly === 0) {
            terms.push(lt[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateE]);
        }
        return lse(terms);
    })();

    const finalCellMID = (state: SmideStateIndex): Real =>
        state === SmideStateIndex.SmideStateM ? fmFinal
            : state === SmideStateIndex.SmideStateI ? fiFinal : fdFinal;

    const wrapper: SmideForwardLike = {
        getLogF(i: Integer, j: Integer, state: SmideStateIndex): Real {
            if (i < 0 || i > Lx || j < 0 || j > Ly) return -Infinity;
            if (scalarOnly) {
                // Only the final cell (M/I/D/E) and the (0,0) S boundary are
                // recoverable from a 3-float readback.
                switch (state) {
                    case SmideStateIndex.SmideStateS:
                        return i === 0 && j === 0 ? 0 : -Infinity;
                    case SmideStateIndex.SmideStateE:
                        return i === Lx && j === Ly ? logForwardInternal : -Infinity;
                    case SmideStateIndex.SmideStateM:
                    case SmideStateIndex.SmideStateI:
                    case SmideStateIndex.SmideStateD:
                        if (i === Lx && j === Ly) return finalCellMID(state);
                        throw new Error(
                            'smideForwardWebGPU(scalarOnly): only final-cell / (0,0) getLogF is available; pass scalarOnly=false for arbitrary cells',
                        );
                    default:
                        return -Infinity;
                }
            }
            switch (state) {
                case SmideStateIndex.SmideStateS:
                    return i === 0 && j === 0 ? 0 : -Infinity;
                case SmideStateIndex.SmideStateM:
                    return gpuFloat(dpOut[dpIdx(i, j, 0)]);
                case SmideStateIndex.SmideStateI:
                    return gpuFloat(dpOut[dpIdx(i, j, 1)]);
                case SmideStateIndex.SmideStateD:
                    return gpuFloat(dpOut[dpIdx(i, j, 2)]);
                case SmideStateIndex.SmideStateE:
                    return i === Lx && j === Ly ? logForwardInternal : -Infinity;
                default:
                    return -Infinity;
            }
        },
        getLogForward(): Real {
            return logForwardInternal + logDelTotal + logInsTotal;
        },
        traceback(rng: RandomNumberGenerator): { path: StatePath; logProb: Real } {
            if (scalarOnly) {
                throw new Error(
                    'smideForwardWebGPU(scalarOnly): traceback unavailable; pass scalarOnly=false',
                );
            }
            return smideTraceback(
                Lx,
                Ly,
                (i, j, s) => this.getLogF(i, j, s),
                logTrans,
                rng,
            );
        },
    };
    return wrapper;
}

// Reference WebGPUHost to silence unused-import lint (re-exported for
// callers that want to share a host instance).
export { tryGetHost };
export type { WebGPUHost };
