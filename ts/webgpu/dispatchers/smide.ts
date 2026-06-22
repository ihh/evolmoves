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
    readBufferF32,
    loadShaderAsync,
    WebGPUHost,
} from '../host';
import { Real, RandomNumberGenerator, Integer } from '../../mathutil';
import { LogProfile, StatePath } from '../../hmm';
import { TKF92JointPairHMM } from '../../tkf';
import { SmideStateIndex, smideTraceback } from '../../smide';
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
// xOdds[i,k] = lse_κ(x[i,κ] + logSub[κ,k]) — used to run host-side in JS
// (O(Lx·A²), ~1.5 ms at protein 300²).  Now a GPU pass before logMatch.

const xOddsPipelineCache: WeakMap<GPUDevice, LogMatchPipelineCacheEntry> = new WeakMap();

async function getCachedXOddsPipeline(
    host: WebGPUHost,
    lx: number,
    ly: number,
    a: number,
    bs: number,
): Promise<GPUComputePipeline> {
    let entry = xOddsPipelineCache.get(host.device);
    if (!entry) {
        const shaderCode = await loadShaderAsync('smide_xodds.wgsl');
        const module = host.device.createShaderModule({ label: 'smide-xodds', code: shaderCode });
        entry = { module, pipelines: new Map() };
        xOddsPipelineCache.set(host.device, entry);
    }
    const key = `${lx},${ly},${a},${bs}`;
    let pipeline = entry.pipelines.get(key);
    if (!pipeline) {
        pipeline = host.device.createComputePipeline({
            label: `smide-xodds-pipeline-${key}`,
            layout: 'auto',
            compute: {
                module: entry.module,
                entryPoint: 'main',
                constants: { LX: lx, LY: ly, A: a, BS: bs },
            },
        });
        entry.pipelines.set(key, pipeline);
    }
    return pipeline;
}

// ------------------------------------------------------------
// anti-diagonal pipeline cache (smide_forward_antidiag.wgsl)
// ------------------------------------------------------------
// One compute pass per anti-diagonal, dispatched across many SMs.  Unlike the
// row-scan (auto layout), the per-pass `d` uniform uses a DYNAMIC OFFSET, which
// requires an EXPLICIT bind-group layout (`hasDynamicOffset: true`) — so this
// cache holds the explicit BGL + pipeline layout per device, and the pipeline
// per (LX, LY, WG).  WG=64 engages ~14% more SMs than 256 (findings doc).
const ANTIDIAG_WG = 64;        // workgroup size (64 engages more SMs than 256)
const ANTIDIAG_ALIGN = 256;    // minUniformBufferOffsetAlignment for the per-d dynamic offset

interface AntidiagPipelineCacheEntry {
    module: GPUShaderModule;
    layout: GPUBindGroupLayout;
    pipelineLayout: GPUPipelineLayout;
    pipelines: Map<string, GPUComputePipeline>;
}

const antidiagPipelineCache: WeakMap<GPUDevice, AntidiagPipelineCacheEntry> = new WeakMap();

async function getCachedAntidiagPipeline(
    host: WebGPUHost,
    lx: number,
    ly: number,
    wg: number,
): Promise<{ pipeline: GPUComputePipeline; layout: GPUBindGroupLayout }> {
    let entry = antidiagPipelineCache.get(host.device);
    if (!entry) {
        const shaderCode = await loadShaderAsync('smide_forward_antidiag.wgsl');
        const module = host.device.createShaderModule({ label: 'smide-antidiag', code: shaderCode });
        const layout = host.device.createBindGroupLayout({
            label: 'smide-antidiag-bgl',
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            ],
        });
        const pipelineLayout = host.device.createPipelineLayout({ label: 'smide-antidiag-pl', bindGroupLayouts: [layout] });
        entry = { module, layout, pipelineLayout, pipelines: new Map() };
        antidiagPipelineCache.set(host.device, entry);
    }
    const key = `${lx},${ly},${wg}`;
    let pipeline = entry.pipelines.get(key);
    if (!pipeline) {
        pipeline = host.device.createComputePipeline({
            label: `smide-antidiag-pipeline-${key}`,
            layout: entry.pipelineLayout,
            compute: { module: entry.module, entryPoint: 'main', constants: { LX: lx, LY: ly, WG: wg } },
        });
        entry.pipelines.set(key, pipeline);
    }
    return { pipeline, layout: entry.layout };
}

/** Per-anti-diagonal DiagParams uniform array (one ANTIDIAG_ALIGN-byte slot per
 *  d): [d, i_lo, count, _pad].  The kernel reads its slot via dynamic offset
 *  d*ANTIDIAG_ALIGN; the binding size is one DiagParams (16 bytes). */
function buildDiagParams(Lx: number, Ly: number): Uint32Array {
    const nd = Lx + Ly + 1;
    const stride = ANTIDIAG_ALIGN / 4; // u32s per slot
    const u = new Uint32Array(nd * stride);
    for (let d = 0; d < nd; d++) {
        const iLo = Math.max(0, d - Ly);
        const iHi = Math.min(Lx, d);
        const count = Math.max(0, iHi - iLo + 1);
        const base = d * stride;
        u[base + 0] = d;
        u[base + 1] = iLo;
        u[base + 2] = count;
        u[base + 3] = 0;
    }
    return u;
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

/** A DP-pass strategy for the full-envelope GPU SMIDE Forward.  Called by
 *  {@link smideForwardWebGPUCore} AFTER the xOdds + logMatch precompute passes
 *  have been encoded into `enc`; it encodes the Forward DP that fills `dpBuf`
 *  into the SAME encoder (separate compute passes in one encoder are implicitly
 *  ordered, so its first log_match read sees the precompute's writes).  Returns
 *  any extra GPU buffers it allocated (e.g. a per-diagonal params buffer) for
 *  the core to destroy after readback.  Two strategies exist: `encodeRowscanDP`
 *  (one workgroup sweeps all rows; best for short sequences) and
 *  `encodeAntidiagDP` (one compute pass per anti-diagonal across many SMs; best
 *  for long sequences). */
type SmideDPPass = (
    host: WebGPUHost,
    enc: GPUCommandEncoder,
    res: { logTransBuf: GPUBuffer; logMatchBuf: GPUBuffer; dpBuf: GPUBuffer; Lx: number; Ly: number },
) => Promise<GPUBuffer[]>;

/** Shared core for the full-envelope GPU SMIDE Forward.  Handles the emission
 *  precompute (xOdds → logMatch on-GPU), DP-buffer alloc, readback, the
 *  SmideForwardLike wrapper, and deterministic buffer free.  The DP traversal
 *  itself is supplied by `dpPass` (row-scan for short sequences, anti-diagonal
 *  for long).  `label` names the strategy in debug/error messages.  Banded/
 *  local envelopes are NOT handled here — they go to the CPU (WASM band-compact)
 *  per doc/findings/gpu-smide-forward-benchmarks. */
async function smideForwardWebGPUCore(
    jointHMM: TKF92JointPairHMM,
    x: LogProfile,
    y: LogProfile,
    minLength: number,
    scalarOnly: boolean,
    label: string,
    dpPass: SmideDPPass,
): Promise<SmideForwardLike | null> {
    const debug = typeof process !== 'undefined' && process.env.EVOLMOVES_DEBUG_WGSL === '1';
    if (debug) console.error(`[wgpu ${label}] entry Lx=${x.length} Ly=${y.length} (full envelope)`);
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

    // Profile-level odds match emission (matches SmideForwardMatrix / the
    // TS+rust reference exactly): the M emission at (i,j) is the profile-level
    // odds[E] = E_M(i,j)/(E_D(i)·E_I(j)), NOT the per-residue E[odds] (the two
    // agree only for one-hot profiles or uniform π; they diverge ~5 nats/match
    // for soft Felsenstein-CLV profiles at non-uniform π — the bug that froze
    // protein alignment mixing; see doc/findings/alignment-mixing-conclusion.md).
    // We upload (block-packed) logSub so the xOdds pass premultiplies the
    // ancestral PSWM by the substitution matrix, then fold the two
    // single-sequence backgrounds host-side: −logExD[i] into x_in and −logEyI[j]
    // into y_prof.  Each is constant across the axis the kernel reduces over, so
    // it factors out of the log-sum-exp — algebraically identical to subtracting
    // them in logMatch, but needs no shader change.
    //
    // The M-emission is BLOCK-DIAGONAL (a residue substitutes only within its
    // site class), so we take it block-packed from the HMM (C contiguous bs×bs
    // blocks, C·bs² total — never the dense (C·bs)²) rather than materialising
    // the augmented A×A matrix.  Ins/del backgrounds stay O(A) vectors over the
    // full augmented alphabet.
    const subLogBlocks = jointHMM.getSubLogBlocks();
    const bs = jointHMM.getSubBlockSize();
    const numBlocks = alphabetSize / bs;
    const logIns = new Array<number>(alphabetSize);
    const logDel = new Array<number>(alphabetSize);
    for (let i = 0; i < alphabetSize; i++) {
        logIns[i] = logEmit(SmideStateIndex.SmideStateI, null, i);
        logDel[i] = logEmit(SmideStateIndex.SmideStateD, i, null);
    }

    function lse(arr: number[]): number {
        let mx = -Infinity;
        for (const v of arr) if (v > mx) mx = v;
        if (mx === -Infinity) return -Infinity;
        let s = 0;
        for (const v of arr) s += Math.exp(v - mx);
        return mx + Math.log(s);
    }

    // Per-ancestor / per-descendant single-sequence backgrounds (summed over the
    // whole profile, the profile-level quantity — NOT a per-residue ratio):
    //   logExD[i] = log Σ_κ x[i][κ] e_D(κ);   logEyI[j] = log Σ_k y[j][k] e_I(k).
    const logExD: number[] = new Array(x.length);
    for (let i = 0; i < x.length; i++) {
        const terms: number[] = [];
        for (let k = 0; k < alphabetSize; k++) terms.push(x[i][k] + logDel[k]);
        logExD[i] = lse(terms);
    }
    const logEyI: number[] = new Array(y.length);
    for (let j = 0; j < y.length; j++) {
        const terms: number[] = [];
        for (let k = 0; k < alphabetSize; k++) terms.push(y[j][k] + logIns[k]);
        logEyI[j] = lse(terms);
    }

    // GPU emission precompute inputs.  Both the xOdds reduction
    // (xOdds[i,k] = lse_κ(x[i,κ] + logSub[κ,k]), O(Lx·A²)) and the log_match
    // reduction (log_match[i,j] = lse_k(xOdds[i,k] + y[j,k]), O(Lx·Ly·A)) run
    // ON-GPU now (smide_xodds.wgsl → smide_logmatch.wgsl), as passes before
    // the row-scan.  They used to run in interpreted JS and dominated the WGSL
    // Forward wall-clock (see bench-smide.ts / SMIDE_PROF).  The host now only
    // flattens the small inputs: x (Lx·A, with −logExD folded), logSub (A·A),
    // y (Ly·A, with −logEyI folded).
    //
    // x_in carries −logExD[i] folded in.  Since logExD[i] is constant across the
    // residue index b that the xOdds pass reduces over, it factors straight out:
    //   x_odds[i,k] = lse_κ((x[i,κ]−logExD[i]) + logSub[κ,k])
    //              = log Σ_κ x[i][κ] e_M(κ,k) − logExD[i].
    const xInFlat = new Float32Array(Math.max(1, Lx * alphabetSize));
    for (let i = 0; i < Lx; i++) {
        const base = i * alphabetSize;
        const exd = logExD[i];
        for (let b = 0; b < alphabetSize; b++) {
            const xv = x[i][b];
            // Dead residue (−∞) stays −∞ (−∞ − finite background would be −∞
            // anyway); guarding avoids a −∞ − (−∞) = NaN on a degenerate column.
            xInFlat[base + b] = xv === -Infinity ? xv : xv - exd;
        }
    }
    // Block-packed: C contiguous bs×bs blocks (C·bs² total).  Class c occupies
    // logSubFlat[c·bs² + bl·bs + kl] (bl = ancestor-local, kl = descendant-local);
    // single class (bs=A, C=1) reproduces the old dense row-major layout that the
    // xOdds shader read before this refactor.  Matches the WASM shim packing.
    const logSubFlat = new Float32Array(numBlocks * bs * bs);
    for (let c = 0; c < numBlocks; c++) {
        const off = c * bs * bs;
        const blk = subLogBlocks[c];
        for (let bl = 0; bl < bs; bl++) {
            for (let kl = 0; kl < bs; kl++) logSubFlat[off + bl * bs + kl] = blk[bl][kl];
        }
    }
    // y_prof carries −logEyI[j] folded in (constant across k ⇒ factors out of the
    // logMatch lse), completing the profile-level odds together with x_odds's
    // −logExD[i]: log_match[i,j] = lse_k(xOdds[i,k]+y[j,k]) − logExD[i] − logEyI[j].
    const yFlat = new Float32Array(Math.max(1, Ly * alphabetSize));
    for (let j = 0; j < Ly; j++) {
        const base = j * alphabetSize;
        const eyi = logEyI[j];
        for (let k = 0; k < alphabetSize; k++) {
            const yv = y[j][k];
            yFlat[base + k] = yv === -Infinity ? yv : yv - eyi;
        }
    }
    const xOddsSize = Math.max(1, Lx * alphabetSize);
    const logMatchSize = Math.max(1, Lx * Ly);
    const _t1 = _PROF ? _pn() : 0; // after input flatten

    // logDelTotal / logInsTotal — needed for getLogForward().  These are exactly
    // Σ_i logExD[i] and Σ_j logEyI[j] (the per-position backgrounds folded above).
    let logDelTotal = 0;
    for (let i = 0; i < Lx; i++) logDelTotal += logExD[i];
    let logInsTotal = 0;
    for (let j = 0; j < Ly; j++) logInsTotal += logEyI[j];

    const _t2 = _PROF ? _pn() : 0; // after del/ins totals
    // Allocate dp buffer (NEG_INF-initialised).
    const dpSize = (Lx + 1) * (Ly + 1) * 3;
    const dpInit = new Float32Array(dpSize).fill(NEG_INF_F32);
    const dpBuf = storageBuffer(host, 'smide-dp', dpInit);
    const logTransBuf = storageBuffer(host, 'smide-log-trans', logTransFlat);
    // log_match and x_odds are GPU-resident outputs of the precompute passes
    // (smide_xodds → smide_logmatch, below) — allocate empty; the kernels
    // write every cell.  x_in / log_sub / y_prof are the small uploads.
    const logMatchBuf = emptyStorageBuffer(host, 'smide-log-match', logMatchSize * 4);
    const xInBuf = storageBuffer(host, 'smide-xin', xInFlat);
    const logSubBuf = storageBuffer(host, 'smide-logsub', logSubFlat);
    const xOddsBuf = emptyStorageBuffer(host, 'smide-xodds', xOddsSize * 4);
    const yProfBuf = storageBuffer(host, 'smide-yprof', yFlat);

    // The emission precompute (xOdds → logMatch) is needed ONLY when there are
    // M cells, i.e. Lx>0 && Ly>0.  Skip BOTH pipelines/bind groups/passes for a
    // degenerate axis: log_match is an Lx×Ly grid, so compiling smide_logmatch
    // with LY=0 is a WGSL compile-time `idx / LY` div-by-zero (and xOdds is only
    // ever consumed by logMatch).  The DP still runs correctly — with no M cells
    // it reads no log_match.
    const needEmission = Lx > 0 && Ly > 0;
    const xoPipeline = needEmission ? await getCachedXOddsPipeline(host, Lx, Ly, alphabetSize, bs) : null;
    const lmPipeline = needEmission ? await getCachedLogMatchPipeline(host, Lx, Ly, alphabetSize) : null;

    const _tb = _PROF ? _pn() : 0;
    // Pass X (smide_xodds.wgsl): fill x_odds[Lx×A] on-GPU from x, logSub.
    const xoBg = xoPipeline ? host.device.createBindGroup({
        label: 'smide-xo-bg',
        layout: xoPipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: xInBuf } },
            { binding: 1, resource: { buffer: logSubBuf } },
            { binding: 2, resource: { buffer: xOddsBuf } },
        ],
    }) : null;
    // Pass A (smide_logmatch.wgsl): fill log_match[Lx×Ly] on-GPU from xOdds, y.
    const lmBg = lmPipeline ? host.device.createBindGroup({
        label: 'smide-lm-bg',
        layout: lmPipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: xOddsBuf } },
            { binding: 1, resource: { buffer: yProfBuf } },
            { binding: 2, resource: { buffer: logMatchBuf } },
        ],
    }) : null;
    const enc = host.device.createCommandEncoder({ label: 'smide-enc' });
    // Pass X: x_odds precompute (Lx·A threads).  Separate compute passes in one
    // encoder are implicitly ordered with a memory barrier, so X's writes are
    // visible to A's reads, and A's to B's, with no explicit barrier.
    if (xoPipeline && xoBg) {
        const passX = enc.beginComputePass({ label: 'smide-xo-pass' });
        passX.setPipeline(xoPipeline);
        passX.setBindGroup(0, xoBg);
        passX.dispatchWorkgroups(Math.ceil((Lx * alphabetSize) / 256), 1, 1);
        passX.end();
    }
    // Pass A: log_match precompute.
    if (lmPipeline && lmBg) {
        const passA = enc.beginComputePass({ label: 'smide-lm-pass' });
        passA.setPipeline(lmPipeline);
        passA.setBindGroup(0, lmBg);
        passA.dispatchWorkgroups(Math.ceil((Lx * Ly) / 256), 1, 1);
        passA.end();
    }
    // Pass B: the Forward DP traversal (row-scan or anti-diagonal), encoded by
    // the chosen strategy into the same encoder.  Returns extra buffers to free.
    const extraBufs = await dpPass(host, enc, { logTransBuf, logMatchBuf, dpBuf, Lx, Ly });
    host.queue.submit([enc.finish()]);

    const _tc = _PROF ? _pn() : 0;
    // Final DP cell base index (Lx, Ly, M).  scalarOnly reads just these 3
    // floats (the E-normaliser source) instead of the whole matrix — the
    // multi-MB full readback is the dominant cost of prob-only callers.
    const lastCellBase = (Lx * (Ly + 1) + Ly) * 3;
    const dpOut = scalarOnly
        ? await readBufferF32(host, dpBuf, 3, lastCellBase)
        : await readBufferF32(host, dpBuf, dpSize);
    if (_PROF) console.error(`[prof Lx=${Lx} Ly=${Ly} A=${alphabetSize}${scalarOnly ? ' scalar' : ''}] xOdds=${(_t1 - _ta).toFixed(1)} delIns=${(_t2 - _t1).toFixed(1)} bufs=${(_tb - _t2).toFixed(1)} | precompute+bufs=${(_tb - _ta).toFixed(1)} dispatch=${(_tc - _tb).toFixed(1)} readback=${(_pn() - _tc).toFixed(1)} ms`);

    // Deterministic GPU-buffer free: don't rely on GC/FinalizationRegistry to
    // reclaim per-proposal buffers (keeps GPU memory + GC churn flat across a
    // long MCMC run).  dpOut is a JS copy, so every GPU buffer is now dead.
    dpBuf.destroy();
    logTransBuf.destroy();
    logMatchBuf.destroy();
    xInBuf.destroy();
    logSubBuf.destroy();
    xOddsBuf.destroy();
    yProfBuf.destroy();
    for (const b of extraBufs) b.destroy();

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
                            `${label}(scalarOnly): only final-cell / (0,0) getLogF is available; pass scalarOnly=false for arbitrary cells`,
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
                    `${label}(scalarOnly): traceback unavailable; pass scalarOnly=false`,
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

// ============================================================
// DP-pass strategies + public dispatchers
// ============================================================

/** Row-scan strategy: ONE workgroup of 256 threads sweeps every row i ∈ [0,LX]
 *  in a single dispatch (the affine I-recurrence solved by an in-row scan).
 *  Best when the diagonal is too short to fill the GPU — i.e. short sequences. */
const encodeRowscanDP: SmideDPPass = async (host, enc, { logTransBuf, logMatchBuf, dpBuf, Lx, Ly }) => {
    const pipeline = await getCachedPipeline(host, Lx, Ly);
    const bg = host.device.createBindGroup({
        label: 'smide-rowscan-bg',
        layout: pipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: logTransBuf } },
            { binding: 1, resource: { buffer: logMatchBuf } },
            { binding: 2, resource: { buffer: dpBuf } },
        ],
    });
    const pass = enc.beginComputePass({ label: 'smide-rowscan-pass' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(1, 1, 1);
    pass.end();
    return [];
};

/** Anti-diagonal strategy: one compute pass per anti-diagonal d = i+j, each
 *  dispatched across many workgroups (→ many SMs); diagonals are sequential via
 *  the compute-pass boundary.  No within-line scan (cells on a diagonal are
 *  independent).  Per-pass d/i_lo/count come from a dynamic-offset uniform so
 *  the whole sweep is one submit + one pipeline.  Wins for long sequences where
 *  the diagonal is wide enough to saturate the GPU (≈ L ≳ 1000 on a 2080 Ti);
 *  see doc/findings/gpu-smide-forward-benchmarks. */
const encodeAntidiagDP: SmideDPPass = async (host, enc, { logTransBuf, logMatchBuf, dpBuf, Lx, Ly }) => {
    const { pipeline, layout } = await getCachedAntidiagPipeline(host, Lx, Ly, ANTIDIAG_WG);
    const paramsU = buildDiagParams(Lx, Ly);
    const paramsBuf = host.device.createBuffer({
        label: 'smide-ad-params',
        size: paramsU.byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    host.queue.writeBuffer(paramsBuf, 0, paramsU.buffer, paramsU.byteOffset, paramsU.byteLength);
    const bg = host.device.createBindGroup({
        label: 'smide-ad-bg',
        layout,
        entries: [
            { binding: 0, resource: { buffer: paramsBuf, offset: 0, size: 16 } },
            { binding: 1, resource: { buffer: logTransBuf } },
            { binding: 2, resource: { buffer: logMatchBuf } },
            { binding: 3, resource: { buffer: dpBuf } },
        ],
    });
    const nd = Lx + Ly + 1;
    for (let d = 0; d < nd; d++) {
        const iLo = Math.max(0, d - Ly);
        const iHi = Math.min(Lx, d);
        const count = Math.max(0, iHi - iLo + 1);
        if (count === 0) continue;
        const pass = enc.beginComputePass({ label: 'smide-ad-pass' });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bg, [d * ANTIDIAG_ALIGN]);
        pass.dispatchWorkgroups(Math.ceil(count / ANTIDIAG_WG), 1, 1);
        pass.end();
    }
    return [paramsBuf];
};

/** SMIDE Forward via the WGSL row-scan kernel, FULL envelope only.  See
 *  {@link smideForwardWebGPUCore} for the precompute/readback contract and the
 *  `scalarOnly` semantics.  Returns null when WGSL is unavailable or below the
 *  dispatch-amortisation threshold (caller falls back to WASM/TS).
 *
 *  `scalarOnly`: read back ONLY the final DP cell (3 floats) — the dominant cost
 *  of prob-only callers (`logAlignNodesProb`, which reads just `getLogF(Lx,Ly,E)`):
 *  the full-matrix readback is a multi-MB blocking transfer (~3 ms at protein
 *  300²) vs ~0.9 ms for 3 floats.  In that mode getLogForward() and the
 *  final-cell / (0,0) getLogF work; other cells or traceback() throw. */
export async function smideForwardWebGPU(
    jointHMM: TKF92JointPairHMM,
    x: LogProfile,
    y: LogProfile,
    minLength: number = 64,
    scalarOnly: boolean = false,
): Promise<SmideForwardLike | null> {
    return smideForwardWebGPUCore(jointHMM, x, y, minLength, scalarOnly, 'smideForwardWebGPU', encodeRowscanDP);
}

/** SMIDE Forward via the WGSL anti-diagonal kernel, FULL envelope only.  Same
 *  interface and `scalarOnly` semantics as {@link smideForwardWebGPU}; this
 *  variant spreads each anti-diagonal's cells across many SMs and wins for long
 *  sequences.  The rowscan↔antidiag choice is made by the caller (C-finish
 *  threshold on √(Lx·Ly)). */
export async function smideForwardAntidiagWebGPU(
    jointHMM: TKF92JointPairHMM,
    x: LogProfile,
    y: LogProfile,
    minLength: number = 64,
    scalarOnly: boolean = false,
): Promise<SmideForwardLike | null> {
    return smideForwardWebGPUCore(jointHMM, x, y, minLength, scalarOnly, 'smideForwardAntidiagWebGPU', encodeAntidiagDP);
}

// Reference WebGPUHost to silence unused-import lint (re-exported for
// callers that want to share a host instance).
export { tryGetHost };
export type { WebGPUHost };
