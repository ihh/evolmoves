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
import { PairHMMParams } from '../../fsa/pair_fb';

const NEG_INF = -Infinity;
const S = 0, M = 1, I = 2, D = 3, E = 4;
const F32_NEG_INF = -3.402823466e+38;

const gpuF = (v: number): Real => (v <= F32_NEG_INF * 0.5 ? NEG_INF : v);

// Per-device cache: shader module + per-LY/A pipeline.
interface FbCacheEntry {
    forwardModule: GPUShaderModule;
    pipelines: Map<string, GPUComputePipeline>;
}
const fbCache: WeakMap<GPUDevice, FbCacheEntry> = new WeakMap();

async function getForwardStripPipeline(host: WebGPUHost, ly: number, a: number): Promise<GPUComputePipeline> {
    let entry = fbCache.get(host.device);
    if (!entry) {
        const code = await loadShaderAsync('fsa_pair_fb_forward_strip.wgsl');
        entry = {
            forwardModule: host.device.createShaderModule({ label: 'fsa-fb-fwd-strip', code }),
            pipelines: new Map(),
        };
        fbCache.set(host.device, entry);
    }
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

/** logSumExp for a small array. */
function lseArr(xs: Real[]): Real {
    let m = -Infinity;
    for (const x of xs) if (x > m) m = x;
    if (m === -Infinity) return -Infinity;
    let s = 0;
    for (const x of xs) s += Math.exp(x - m);
    return m + Math.log(s);
}

/**
 * Compute log P(X, Y) on the GPU via a single Forward-strip dispatch from
 * row 0 to row Lx.  Returns the same scalar as
 * `forwardBackwardLinearSpace(X, Y, params, ...).logZ` — at f32 precision.
 *
 * Returns `null` if no WebGPU adapter is available.
 */
export async function pairFbLogZWgsl(
    X: number[],
    Y: number[],
    params: PairHMMParams,
): Promise<Real | null> {
    const host = await tryGetHost();
    if (!host) return null;

    const Lx = X.length;
    const Ly = Y.length;
    const A = params.pi.length;

    // ---- precompute log-emission tables on the host (f32 conversion) ----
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
    // log_emit_m[i*Ly + j] for i in [0..Lx), j in [0..Ly).
    const logEmitMF32 = new Float32Array(Math.max(1, Lx * Ly));
    for (let i = 0; i < Lx; i++) {
        const xi = X[i];
        for (let j = 0; j < Ly; j++) {
            const yj = Y[j];
            logEmitMF32[i * Ly + j] = Math.log(params.pi[xi] * params.P[xi][yj]);
        }
    }

    const f0 = buildBoundaryF0(Ly, logChi, logEmitI);

    // ---- GPU buffers ----
    const paramsBuf = uniformBuffer(host, 'fb-fwd-params', new Uint32Array([0, Lx]));
    const logChiBuf = storageBuffer(host, 'fb-log-chi', logChiFlat);
    const logEmitMBuf = storageBuffer(host, 'fb-log-emit-m', logEmitMF32);
    const logEmitIBuf = storageBuffer(host, 'fb-log-emit-i', logEmitIF32);
    const logEmitDBuf = storageBuffer(host, 'fb-log-emit-d', logEmitDF32);
    const f0Buf = storageBuffer(host, 'fb-f-i0', f0);
    const rowsBuf = emptyStorageBuffer(host, 'fb-rows', 2 * (Ly + 1) * 5 * 4);
    const outBuf = emptyStorageBuffer(host, 'fb-out', (Ly + 1) * 5 * 4);

    const pipe = await getForwardStripPipeline(host, Ly, A);
    const bg = host.device.createBindGroup({
        label: 'fb-fwd-bg', layout: pipe.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: paramsBuf } },
            { binding: 1, resource: { buffer: logChiBuf } },
            { binding: 2, resource: { buffer: logEmitMBuf } },
            { binding: 3, resource: { buffer: logEmitIBuf } },
            { binding: 4, resource: { buffer: logEmitDBuf } },
            { binding: 5, resource: { buffer: f0Buf } },
            { binding: 6, resource: { buffer: rowsBuf } },
            { binding: 7, resource: { buffer: outBuf } },
        ],
    });

    const enc = host.device.createCommandEncoder({ label: 'fb-fwd-enc' });
    const pass = enc.beginComputePass({ label: 'fb-fwd-pass' });
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(1);
    pass.end();
    host.device.queue.submit([enc.finish()]);

    const outF32 = await readBufferF32(host, outBuf, (Ly + 1) * 5);

    // Free per-call buffers.  Cached pipeline/module survive on the host.
    paramsBuf.destroy(); logChiBuf.destroy(); logEmitMBuf.destroy();
    logEmitIBuf.destroy(); logEmitDBuf.destroy(); f0Buf.destroy();
    rowsBuf.destroy(); outBuf.destroy();

    // F[Lx][Ly][s] is at outF32[Ly*5 + s].  logZ = lse_s ( F[Lx][Ly][s] + logChi[s][E] ).
    const terms: Real[] = [];
    for (let s = 0; s < 5; s++) {
        terms.push(gpuF(outF32[Ly * 5 + s]) + logChi[s][E]);
    }
    return lseArr(terms);
}
