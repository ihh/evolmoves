/**
 * WebGPU dispatcher for the BMTR batched SCALAR linear-space Forward
 * (\secref{batchforward}) — computes N candidates' full Forward log-likelihoods in ONE
 * dispatch, each in O(SMIDE·Ly) rolling-row memory (kernel:
 * webgpu/kernels/wgsl/smide_forward_scalar_batched.wgsl).  BMTR's per-candidate weight
 * needs only the SCALAR realign-marginal Forward (no traceback), so this is the batched
 * form of ts/smide.ts `forwardLikelihoodLinearSpace` — the whole point of linear space:
 * N scales ~Lx× larger than a quadratic-dp batch (ts/webgpu/probe-batch-capacity.ts).
 *
 * LEDGER TIER (hard constraint): f32 (the gpu-f32 STATISTICAL tier).  The M-H acceptance
 * arithmetic stays f64 on the host — this kernel only produces the N selection/accept-sum
 * weights.  Under bitExactMode() the caller uses the WASM-f64 batch instead (this module
 * is never on the audit path).
 *
 * Scope: FULL envelope only (K=Infinity, no CoordEnvelope) — the same scope as the single
 * smide-linspace GPU strips.  Candidates are padded to the bin dims (LX,LY) = the max over
 * the batch so one compiled pipeline covers them; padding cells are never read (the row
 * loop bound is each candidate's true Lx_b and the absorbing state is read at (Lx_b,Ly_b)).
 * Sub-batching a mixed-bin set into per-bin dispatches is the caller's job (group by bin).
 */
import {
    storageBuffer,
    emptyStorageBuffer,
    readBufferF32,
    loadShaderAsync,
    WebGPUHost,
} from '../host';
import { Real } from '../../mathutil';
import { SmideLinSpaceCtx } from '../../smide';

const gpuF = (v: number): Real => (v < -1e30 ? -Infinity : v);

interface BatchedCacheEntry { module: GPUShaderModule; pipelines: Map<string, GPUComputePipeline>; }
const batchedCache: WeakMap<GPUDevice, BatchedCacheEntry> = new WeakMap();

// ---- Stage 1: ctxBuild-on-GPU (the xOdds substitution premultiply) ----
const xoddsCache: WeakMap<GPUDevice, BatchedCacheEntry> = new WeakMap();

async function getXOddsPipeline(host: WebGPUHost, lx: number, a: number): Promise<GPUComputePipeline> {
    let entry = xoddsCache.get(host.device);
    if (!entry) {
        const code = await loadShaderAsync('smide_xodds_batched.wgsl');
        entry = { module: host.device.createShaderModule({ label: 'bmtr-xodds', code }), pipelines: new Map() };
        xoddsCache.set(host.device, entry);
    }
    const key = `${lx},${a}`;
    let pipe = entry.pipelines.get(key);
    if (!pipe) {
        pipe = host.device.createComputePipeline({
            label: `bmtr-xodds-${key}`, layout: 'auto',
            compute: { module: entry.module, entryPoint: 'main', constants: { LX: lx, A: a } },
        });
        entry.pipelines.set(key, pipe);
    }
    return pipe;
}

/** Raw per-candidate inputs to the on-GPU ctxBuild: the ancestor log-profile, the per-candidate
 *  log match-emission matrix (A×A, = `exp(Q·ℓ_mx)` in log space, i.e. `subLogBlocks[0]`), and the
 *  candidate's true (Lx, Ly).  `logDel` (D-emission, A-vector) is SHARED across the batch. */
export interface RawXOddsCandidate { xRaw: Real[][]; logEm: Real[][]; Lx: number; Ly: number; }

/**
 * Stage 1 ctxBuild-on-GPU: compute each candidate's FOLDED `x_odds` strip
 * (`lse_κ(x[i][κ]+logEm[κ][k]) − logExD[i]`) + deletion background `bg_del[b]=Σ_i logExD[i]` in
 * ONE dispatch, on-device — the O(N·Lx·A²) premultiply that was the CPU ctxBuild wall.  Returns
 * the flattened `x_odds` (N·LX·A, bin-padded) + `bgDel` (N) so a parity harness can check them
 * against {@link makeSmideLinSpaceCtx}; the production Forward path keeps the buffer device-side.
 */
export async function smideXOddsBatchedWebGPU(
    host: WebGPUHost, cands: RawXOddsCandidate[], logDel: Real[],
): Promise<{ xOddsFlat: Float32Array; bgDel: Float64Array; LX: number }> {
    const N = cands.length;
    const A = logDel.length;
    if (N === 0) return { xOddsFlat: new Float32Array(0), bgDel: new Float64Array(0), LX: 0 };
    let LX = 0;
    for (const c of cands) LX = Math.max(LX, c.Lx);

    const xFlat = new Float32Array(Math.max(1, N * LX * A));
    const emFlat = new Float32Array(N * A * A);
    const delFlat = new Float32Array(A);
    const dims = new Uint32Array(N * 2);
    for (let k = 0; k < A; k++) delFlat[k] = logDel[k];
    for (let b = 0; b < N; b++) {
        const c = cands[b];
        const xb = b * LX * A;
        for (let i = 0; i < c.Lx; i++) for (let k = 0; k < A; k++) xFlat[xb + i * A + k] = c.xRaw[i][k];
        const eb = b * A * A;
        for (let p = 0; p < A; p++) for (let q = 0; q < A; q++) emFlat[eb + p * A + q] = c.logEm[p][q];
        dims[2 * b] = c.Lx; dims[2 * b + 1] = c.Ly;
    }

    const xBuf = storageBuffer(host, 'xodds-xraw', xFlat);
    const emBuf = storageBuffer(host, 'xodds-em', emFlat);
    const delBuf = storageBuffer(host, 'xodds-del', delFlat);
    const dimsBuf = storageBuffer(host, 'xodds-dims', dims);
    const outBuf = emptyStorageBuffer(host, 'xodds-out', Math.max(1, N * LX * A) * 4);
    const bgBuf = emptyStorageBuffer(host, 'xodds-bg', Math.max(1, N) * 4);

    const pipe = await getXOddsPipeline(host, LX, A);
    const bindGroup = host.device.createBindGroup({
        layout: pipe.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: xBuf } }, { binding: 1, resource: { buffer: emBuf } },
            { binding: 2, resource: { buffer: delBuf } }, { binding: 3, resource: { buffer: dimsBuf } },
            { binding: 4, resource: { buffer: outBuf } }, { binding: 5, resource: { buffer: bgBuf } },
        ],
    });
    const enc = host.device.createCommandEncoder();
    { const p = enc.beginComputePass(); p.setPipeline(pipe); p.setBindGroup(0, bindGroup); p.dispatchWorkgroups(1, N, 1); p.end(); }
    host.queue.submit([enc.finish()]);

    const xOddsRaw = await readBufferF32(host, outBuf, N * LX * A);
    const bgRaw = await readBufferF32(host, bgBuf, N);
    const bgDel = new Float64Array(N);
    for (let b = 0; b < N; b++) bgDel[b] = bgRaw[b];
    return { xOddsFlat: xOddsRaw, bgDel, LX };
}

async function getBatchedPipeline(host: WebGPUHost, lx: number, ly: number, a: number, sharedY = 0): Promise<GPUComputePipeline> {
    let entry = batchedCache.get(host.device);
    if (!entry) {
        const code = await loadShaderAsync('smide_forward_scalar_batched.wgsl');
        entry = { module: host.device.createShaderModule({ label: 'bmtr-fwd-scalar-batched', code }), pipelines: new Map() };
        batchedCache.set(host.device, entry);
    }
    const key = `${lx},${ly},${a},${sharedY}`;
    let pipe = entry.pipelines.get(key);
    if (!pipe) {
        pipe = host.device.createComputePipeline({
            label: `bmtr-fwd-batched-${key}`, layout: 'auto',
            compute: { module: entry.module, entryPoint: 'main', constants: { LX: lx, LY: ly, A: a, SHARED_Y: sharedY } },
        });
        entry.pipelines.set(key, pipe);
    }
    return pipe;
}

/**
 * The N candidates' full Forward log-likelihoods (f32), computed in one batched dispatch.
 * Each ctx must be a FULL-envelope linear-space context (from {@link makeSmideLinSpaceCtx}).
 * All ctxs must share the alphabet size A.  Returns `Real[]` of length N (−∞ for a
 * candidate whose Forward underflows), matching `forwardLikelihoodLinearSpace(...)` (the
 * default, NON-internal form: internal odds Forward + logDelTotal + logInsTotal) to f32
 * tolerance.
 */
export async function smideForwardScalarBatchedWebGPU(host: WebGPUHost, ctxs: SmideLinSpaceCtx[]): Promise<Real[]> {
    const N = ctxs.length;
    if (N === 0) return [];
    const A = ctxs[0].A;
    let LX = 0, LY = 0;
    for (const c of ctxs) { if (c.A !== A) throw new Error('smideForwardScalarBatchedWebGPU: mixed alphabet sizes in one batch'); LX = Math.max(LX, c.Lx); LY = Math.max(LY, c.Ly); }

    // Pack per-candidate buffers (padded to the bin dims).  x_odds/y_prof carry the folded
    // −logExD/−logEyI backgrounds (constant across k ⇒ passes through the lse), matching the
    // single smide-linspace strip path; the host adds logDelTotal+logInsTotal below.
    const ltFlat = new Float32Array(N * 25);
    const xFlat = new Float32Array(Math.max(1, N * LX * A));
    const yFlat = new Float32Array(Math.max(1, N * LY * A));
    const dims = new Uint32Array(N * 2);
    const bg = new Float64Array(N);   // logDelTotal + logInsTotal per candidate (host f64)
    for (let b = 0; b < N; b++) {
        const c = ctxs[b];
        for (let p = 0; p < 5; p++) for (let q = 0; q < 5; q++) ltFlat[b * 25 + p * 5 + q] = c.lt[p][q];
        const xBase = b * LX * A;
        for (let i = 0; i < c.Lx; i++) { const exd = c.logExD[i]; for (let k = 0; k < A; k++) { const xv = c.xOdds[i][k]; xFlat[xBase + i * A + k] = xv === -Infinity ? xv : xv - exd; } }
        const yBase = b * LY * A;
        for (let j = 0; j < c.Ly; j++) { const eyi = c.logEyI[j]; for (let k = 0; k < A; k++) { const yv = c.yProf[j][k]; yFlat[yBase + j * A + k] = yv === -Infinity ? yv : yv - eyi; } }
        dims[2 * b] = c.Lx; dims[2 * b + 1] = c.Ly;
        let logDelTotal = 0, logInsTotal = 0;
        for (let i = 0; i < c.Lx; i++) logDelTotal += c.logExD[i];
        for (let j = 0; j < c.Ly; j++) logInsTotal += c.logEyI[j];
        bg[b] = logDelTotal + logInsTotal;
    }

    const ltBuf = storageBuffer(host, 'bmtr-lt', ltFlat);
    const xBuf = storageBuffer(host, 'bmtr-xodds', xFlat);
    const yBuf = storageBuffer(host, 'bmtr-y', yFlat);
    const dimsBuf = storageBuffer(host, 'bmtr-dims', dims);
    const rowsBuf = emptyStorageBuffer(host, 'bmtr-rows', N * 2 * (LY + 1) * 3 * 4);
    const outBuf = emptyStorageBuffer(host, 'bmtr-out', Math.max(1, N) * 4);

    const pipe = await getBatchedPipeline(host, LX, LY, A);
    const bindGroup = host.device.createBindGroup({
        layout: pipe.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: ltBuf } }, { binding: 1, resource: { buffer: xBuf } },
            { binding: 2, resource: { buffer: yBuf } }, { binding: 3, resource: { buffer: dimsBuf } },
            { binding: 4, resource: { buffer: rowsBuf } }, { binding: 5, resource: { buffer: outBuf } },
        ],
    });
    const enc = host.device.createCommandEncoder();
    { const p = enc.beginComputePass(); p.setPipeline(pipe); p.setBindGroup(0, bindGroup); p.dispatchWorkgroups(1, N, 1); p.end(); }
    host.queue.submit([enc.finish()]);

    const raw = await readBufferF32(host, outBuf, N);
    const out: Real[] = new Array(N);
    for (let b = 0; b < N; b++) {
        const internal = gpuF(raw[b]);
        out[b] = internal === -Infinity ? -Infinity : internal + bg[b];
    }
    return out;
}

/** Raw per-candidate inputs to the FUSED ctxBuild+Forward path: raw ancestor profile, per-candidate
 *  log match-emission (A×A), per-candidate 5×5 log transition matrix, and true (Lx, Ly).  The
 *  descendant is SHARED (deferred move) ⇒ passed separately as a folded profile. */
export interface RawForwardCandidate { xRaw: Real[][]; logEm: Real[][]; lt: Real[][]; Lx: number; Ly: number; }

/**
 * Stage 1 — FUSED ctxBuild+Forward on GPU: run the {@link smideXOddsBatchedWebGPU} premultiply
 * (kernel A) and the scalar Forward (kernel B, `SHARED_Y`) in ONE submission, handing the folded
 * `x_odds` buffer device→device (no host round-trip between).  Only RAW per-candidate inputs cross
 * the bus (ancestor profile + A×A match emission + 5×5 transitions); the O(Lx·A²) premultiply and
 * the per-candidate `logExD` background are computed on-device, and the shared descendant `y`
 * (folded once by the caller) + shared `logInsTotal` are uploaded once — eliminating the CPU
 * `makeSmideLinSpaceCtx` per candidate.  Returns the N full-Forward scalars (`internal + logDelTotal
 * + logInsTotal`), matching {@link smideForwardScalarBatchedWebGPU} to f32.
 *
 * All candidates share the descendant length Ly (= the pruned subtree) ⇒ `yFolded` is one `Ly×A`
 * profile with `−logEyI[j]` folded in; `logInsTotal = Σ_j logEyI[j]`.
 */
export async function smideForwardScalarBatchedRawWebGPU(
    host: WebGPUHost, cands: RawForwardCandidate[], logDel: Real[],
    yFolded: Float32Array, Ly: number, logInsTotal: Real,
): Promise<Real[]> {
    const N = cands.length;
    if (N === 0) return [];
    const A = logDel.length;
    let LX = 0;
    for (const c of cands) { if (c.Ly !== Ly) throw new Error('smideForwardScalarBatchedRawWebGPU: candidate Ly must equal the shared descendant length'); LX = Math.max(LX, c.Lx); }
    const LY = Ly;

    // Pack raw inputs.
    const xFlat = new Float32Array(Math.max(1, N * LX * A));
    const emFlat = new Float32Array(N * A * A);
    const delFlat = new Float32Array(A);
    const ltFlat = new Float32Array(N * 25);
    const dims = new Uint32Array(N * 2);
    for (let k = 0; k < A; k++) delFlat[k] = logDel[k];
    for (let b = 0; b < N; b++) {
        const c = cands[b];
        const xb = b * LX * A;
        for (let i = 0; i < c.Lx; i++) for (let k = 0; k < A; k++) xFlat[xb + i * A + k] = c.xRaw[i][k];
        const eb = b * A * A;
        for (let p = 0; p < A; p++) for (let q = 0; q < A; q++) emFlat[eb + p * A + q] = c.logEm[p][q];
        for (let p = 0; p < 5; p++) for (let q = 0; q < 5; q++) ltFlat[b * 25 + p * 5 + q] = c.lt[p][q];
        dims[2 * b] = c.Lx; dims[2 * b + 1] = LY;
    }

    const xBuf = storageBuffer(host, 'rawfwd-xraw', xFlat);
    const emBuf = storageBuffer(host, 'rawfwd-em', emFlat);
    const delBuf = storageBuffer(host, 'rawfwd-del', delFlat);
    const ltBuf = storageBuffer(host, 'rawfwd-lt', ltFlat);
    const dimsBuf = storageBuffer(host, 'rawfwd-dims', dims);
    const yBuf = storageBuffer(host, 'rawfwd-y', yFolded);
    const xOddsBuf = emptyStorageBuffer(host, 'rawfwd-xodds', Math.max(1, N * LX * A) * 4);
    const bgDelBuf = emptyStorageBuffer(host, 'rawfwd-bgdel', Math.max(1, N) * 4);
    const rowsBuf = emptyStorageBuffer(host, 'rawfwd-rows', N * 2 * (LY + 1) * 3 * 4);
    const outBuf = emptyStorageBuffer(host, 'rawfwd-out', Math.max(1, N) * 4);

    const pipeA = await getXOddsPipeline(host, LX, A);
    const pipeB = await getBatchedPipeline(host, LX, LY, A, 1);
    const bgA = host.device.createBindGroup({
        layout: pipeA.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: xBuf } }, { binding: 1, resource: { buffer: emBuf } },
            { binding: 2, resource: { buffer: delBuf } }, { binding: 3, resource: { buffer: dimsBuf } },
            { binding: 4, resource: { buffer: xOddsBuf } }, { binding: 5, resource: { buffer: bgDelBuf } },
        ],
    });
    const bgB = host.device.createBindGroup({
        layout: pipeB.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: ltBuf } }, { binding: 1, resource: { buffer: xOddsBuf } },
            { binding: 2, resource: { buffer: yBuf } }, { binding: 3, resource: { buffer: dimsBuf } },
            { binding: 4, resource: { buffer: rowsBuf } }, { binding: 5, resource: { buffer: outBuf } },
        ],
    });
    const enc = host.device.createCommandEncoder();
    { const p = enc.beginComputePass(); p.setPipeline(pipeA); p.setBindGroup(0, bgA); p.dispatchWorkgroups(1, N, 1); p.end(); }
    { const p = enc.beginComputePass(); p.setPipeline(pipeB); p.setBindGroup(0, bgB); p.dispatchWorkgroups(1, N, 1); p.end(); }
    host.queue.submit([enc.finish()]);

    const rawOut = await readBufferF32(host, outBuf, N);
    const rawBg = await readBufferF32(host, bgDelBuf, N);
    const out: Real[] = new Array(N);
    for (let b = 0; b < N; b++) {
        const internal = gpuF(rawOut[b]);
        out[b] = internal === -Infinity ? -Infinity : internal + rawBg[b] + logInsTotal;
    }
    return out;
}

/**
 * Capacity-bounded FUSED raw ctxBuild+Forward: dispatch the N raw candidates in CHUNKS of at most
 * `maxPerDispatch` (the linear-space capacity bound), preserving input order.  Each chunk is an
 * independent {@link smideForwardScalarBatchedRawWebGPU} (same shared descendant `yFolded`), padded
 * to that chunk's own LX bin — so, since every candidate reads only its true (Lx_b, Ly), the scalar
 * is identical to a single all-N dispatch.  The caller should length-sort by ancestor Lx first.
 */
export async function smideForwardScalarBatchedRawChunked(
    host: WebGPUHost, cands: RawForwardCandidate[], logDel: Real[],
    yFolded: Float32Array, Ly: number, logInsTotal: Real, maxPerDispatch: number,
): Promise<Real[]> {
    const N = cands.length;
    if (N === 0) return [];
    const cap = Math.max(1, Math.floor(maxPerDispatch));
    if (cap >= N) return smideForwardScalarBatchedRawWebGPU(host, cands, logDel, yFolded, Ly, logInsTotal);
    const out: Real[] = new Array(N);
    for (let s = 0; s < N; s += cap) {
        const packed = await smideForwardScalarBatchedRawWebGPU(host, cands.slice(s, s + cap), logDel, yFolded, Ly, logInsTotal);
        for (let idx = 0; idx < packed.length; idx++) out[s + idx] = packed[idx];
    }
    return out;
}

/**
 * Capacity-bounded batched Forward: dispatch the N ctxs in CHUNKS of at most `maxPerDispatch`
 * (the `probe-batch-capacity` linear-space bound), preserving input order and concatenating the
 * results.  Each chunk is an INDEPENDENT {@link smideForwardScalarBatchedWebGPU} dispatch padded
 * to that CHUNK's own (LX,LY) bin, so — since every candidate's Forward reads only its own true
 * (Lx_b,Ly_b) and never a padding cell — the per-candidate scalar is IDENTICAL to the one it would
 * get in a single all-N dispatch (bit-identical f32: same kernel, same per-candidate inputs, no
 * cross-candidate reduction).  `maxPerDispatch ≥ N` (the common case: device buffers dwarf the
 * trial-set footprint) ⇒ one dispatch, exactly {@link smideForwardScalarBatchedWebGPU}.
 *
 * The caller should length-sort the ctxs first (as {@link gpuBatchDeferredForward} does) so each
 * chunk is length-homogeneous and wastes minimal bin padding.
 */
export async function smideForwardScalarBatchedChunked(
    host: WebGPUHost, ctxs: SmideLinSpaceCtx[], maxPerDispatch: number,
): Promise<Real[]> {
    const N = ctxs.length;
    if (N === 0) return [];
    const cap = Math.max(1, Math.floor(maxPerDispatch));
    if (cap >= N) return smideForwardScalarBatchedWebGPU(host, ctxs);
    const out: Real[] = new Array(N);
    for (let s = 0; s < N; s += cap) {
        const packed = await smideForwardScalarBatchedWebGPU(host, ctxs.slice(s, s + cap));
        for (let idx = 0; idx < packed.length; idx++) out[s + idx] = packed[idx];
    }
    return out;
}
