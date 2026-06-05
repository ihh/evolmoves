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
import { PairwiseEnvelopeCoordinates } from '../../history';
import { SmideForwardLike } from '../../wasm/smide-wasm';

const NEG_INF_F32 = -3.402823466e+38;

// ============================================================
// Pipeline + shader-module cache (#159)
// ============================================================
//
// Pipeline compilation costs ~10-50 ms per call.  MCMC chains issue
// thousands of SMIDE Forward calls — without caching, every call would
// rebuild the same pipeline.  The shader module is reused across all
// sizes; pipelines are bucketed by (LX, LY, LY_PADDED) since those are
// override constants baked at pipeline-creation time.
//
// The cache is keyed by the WebGPU device too, since the device
// outlives this module (in tests we recreate the device between runs).

interface PipelineCacheEntry {
    module: GPUShaderModule;
    pipelines: Map<string, GPUComputePipeline>;
}

const pipelineCache: WeakMap<GPUDevice, PipelineCacheEntry> = new WeakMap();

async function getCachedPipeline(
    host: WebGPUHost,
    lx: number,
    ly: number,
    lyPadded: number,
): Promise<GPUComputePipeline> {
    let entry = pipelineCache.get(host.device);
    if (!entry) {
        const shaderCode = await loadShaderAsync('smide_forward_rowscan.wgsl');
        const module = host.device.createShaderModule({ label: 'smide-rowscan', code: shaderCode });
        entry = { module, pipelines: new Map() };
        pipelineCache.set(host.device, entry);
    }
    const key = `${lx},${ly},${lyPadded}`;
    let pipeline = entry.pipelines.get(key);
    if (!pipeline) {
        pipeline = host.device.createComputePipeline({
            label: `smide-rowscan-pipeline-${key}`,
            layout: 'auto',
            compute: {
                module: entry.module,
                entryPoint: 'main',
                // WG_SIZE = LY_PADDED: one thread per j-column.  Must
                // be ≤ device.limits.maxComputeInvocationsPerWorkgroup.
                constants: { LX: lx, LY: ly, LY_PADDED: lyPadded },
            },
        });
        entry.pipelines.set(key, pipeline);
    }
    return pipeline;
}

/** Hard cap on LY_PADDED.  The kernel uses a single workgroup of 256
 *  threads with 256-element shared scan arrays; Ly + 1 > 256 requires
 *  multi-workgroup scan (deferred — #161 follow-up). */
const MAX_LY_PADDED = 256;

// NOTE: there used to be a defensive `MAX_LEN` cap here (100 on macOS,
// nominally to dodge a "Dawn segfaults above ~110" failure).  That crash
// was NOT a kernel/length limit — it was a use-after-free of the Dawn
// instance: `host.ts` cached only `{device, queue}` and let the
// `create([])` instance be garbage-collected, after which the scheduled
// `InstanceBase::ProcessEvents()` faulted.  GC was triggered by the heavy
// synchronous odds-ratio precompute below, which is why it correlated with
// length.  Fixed by retaining the instance in `host.ts`; the cap is gone.
// The only remaining hard limit is `Ly ≤ MAX_LY_PADDED-1` (single-workgroup
// scan), enforced via `lyPadded` below.  (At very large Lx·Ly the f32
// Forward drifts past ~1e-3 vs the f64 reference — a precision matter for
// the planned log-rescale, not a stability one.)

/** Convert a non-finite GPU value (WGSL NEG_INF sentinel) to JS
 *  -Infinity for downstream consumers. */
function gpuFloat(v: number): number {
    return v < -1e30 ? -Infinity : v;
}

/** SMIDE Forward via WGSL Pattern B.  Full envelope only (banded/local
 *  fall through to the WASM path).  Returns null when WGSL is
 *  unavailable, the workload is below the dispatch-amortisation
 *  threshold (per webgpu-port.md §8), or the envelope is banded/local. */
export async function smideForwardWebGPU(
    jointHMM: TKF92JointPairHMM,
    x: LogProfile,
    y: LogProfile,
    guidepair: PairwiseAlignment,
    K: Integer,
    envCoords: PairwiseEnvelopeCoordinates,
    minLength: number = 64,
): Promise<SmideForwardLike | null> {
    const debug = typeof process !== 'undefined' && process.env.EVOLMOVES_DEBUG_WGSL === '1';
    if (debug) console.error(`[wgpu smide] entry Lx=${x.length} Ly=${y.length} K=${K} envCoords=${envCoords === null ? 'null' : 'present'}`);
    void guidepair; // banded fallback handled by caller
    if (envCoords !== null) { if (debug) console.error('[wgpu smide] skip: envCoords present (local)'); return null; }
    if (K !== Infinity) { if (debug) console.error('[wgpu smide] skip: K finite (banded)'); return null; }
    // Workload-size heuristic: WGSL dispatch overhead amortises only
    // above ~64 cells per axis on the user's hardware.  Below that,
    // CPU (WASM) is faster.
    if (x.length < minLength && y.length < minLength) return null;
    // No length cap: the former MAX_LEN crash was a host.ts instance
    // use-after-free, now fixed.  Ly is still bounded to a single workgroup
    // (Ly+1 ≤ MAX_LY_PADDED) — enforced via lyPadded below (Ly > limit
    // falls through to WASM until the multi-block scan lands).

    const host = await tryGetHost();
    if (!host) return null;

    const alphabetSize = jointHMM.getAlphabet().length;
    const Lx = x.length;
    const Ly = y.length;
    // Ly+1 > MAX_LY_PADDED is handled below, after we compute lyPadded.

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

    // xOdds[i][k] = lse_b(x[i][b] + logOdds[b][k]).
    const xOdds: number[][] = [];
    for (let i = 0; i < Lx; i++) {
        const row: number[] = [];
        for (let k = 0; k < alphabetSize; k++) {
            const terms: number[] = [];
            for (let b = 0; b < alphabetSize; b++) terms.push(x[i][b] + logOdds[b][k]);
            row.push(lse(terms));
        }
        xOdds.push(row);
    }

    // log_match[i, j] = lse_k(xOdds[i][k] + y[j][k]).
    const logMatchSize = Math.max(1, Lx * Ly);
    const logMatch = new Float32Array(logMatchSize);
    for (let i = 0; i < Lx; i++) {
        for (let j = 0; j < Ly; j++) {
            const terms: number[] = [];
            for (let k = 0; k < alphabetSize; k++) terms.push(xOdds[i][k] + y[j][k]);
            logMatch[i * Ly + j] = lse(terms);
        }
    }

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

    // Allocate dp buffer (NEG_INF-initialised).
    const dpSize = (Lx + 1) * (Ly + 1) * 3;
    const dpInit = new Float32Array(dpSize).fill(NEG_INF_F32);
    const dpBuf = storageBuffer(host, 'smide-dp', dpInit);
    const logTransBuf = storageBuffer(host, 'smide-log-trans', logTransFlat);
    const logMatchBuf = storageBuffer(host, 'smide-log-match', logMatch);

    let lyPadded = 1;
    while (lyPadded < Ly + 1) lyPadded *= 2;
    if (lyPadded < 1) lyPadded = 1;
    if (lyPadded > MAX_LY_PADDED) {
        if (typeof process !== 'undefined' && process.env.EVOLMOVES_DEBUG_WGSL === '1') {
            console.error(`[wgpu smide] skip: lyPadded=${lyPadded} > MAX_LY_PADDED=${MAX_LY_PADDED}; Ly > 255 requires multi-workgroup scan (#161 follow-up)`);
        }
        return null;
    }

    const pipeline = await getCachedPipeline(host, Lx, Ly, lyPadded);

    for (let i = 0; i <= Lx; i++) {
        const paramsBuf = uniformBuffer(host, 'smide-row-params', new Uint32Array([i]));
        const bg = host.device.createBindGroup({
            label: 'smide-row-bg',
            layout: pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: paramsBuf } },
                { binding: 1, resource: { buffer: logTransBuf } },
                { binding: 2, resource: { buffer: logMatchBuf } },
                { binding: 3, resource: { buffer: dpBuf } },
            ],
        });
        const enc = host.device.createCommandEncoder({ label: 'smide-row-enc' });
        {
            const pass = enc.beginComputePass({ label: 'smide-row-pass' });
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, bg);
            pass.dispatchWorkgroups(1, 1, 1);
            pass.end();
        }
        host.queue.submit([enc.finish()]);
    }

    const dpOut = await readBufferF32(host, dpBuf, dpSize);

    // SmideForwardLike implementation backed by the marshalled DP.
    const dpIdx = (i: number, j: number, s: number): number =>
        (i * (Ly + 1) + j) * 3 + s;

    const logForwardInternal = (() => {
        // Sum over M/I/D at (Lx, Ly), each with their E-transition.
        // Plus S→E shortcut when both are 0.
        const lt = logTrans;
        const fm = gpuFloat(dpOut[dpIdx(Lx, Ly, 0)]);
        const fi = gpuFloat(dpOut[dpIdx(Lx, Ly, 1)]);
        const fd = gpuFloat(dpOut[dpIdx(Lx, Ly, 2)]);
        const terms = [
            fm + lt[SmideStateIndex.SmideStateM][SmideStateIndex.SmideStateE],
            fi + lt[SmideStateIndex.SmideStateI][SmideStateIndex.SmideStateE],
            fd + lt[SmideStateIndex.SmideStateD][SmideStateIndex.SmideStateE],
        ];
        if (Lx === 0 && Ly === 0) {
            terms.push(lt[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateE]);
        }
        return lse(terms);
    })();

    const wrapper: SmideForwardLike = {
        getLogF(i: Integer, j: Integer, state: SmideStateIndex): Real {
            if (i < 0 || i > Lx || j < 0 || j > Ly) return -Infinity;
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
