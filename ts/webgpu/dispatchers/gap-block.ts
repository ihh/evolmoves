/**
 * Production WGSL dispatcher for the triad gap-block Pattern B kernel.
 *
 * Same WGSL kernel as the Phase 1 parity test
 * (`webgpu/kernels/wgsl/gapblock_forward_rowscan.wgsl`); this module
 * wraps the dispatch + readback into a callable function that returns
 * an object with the same `get_log_prob(d, s)` interface that the
 * production consumer (`tkf.ts: TriadGapBlockMatrix`) expects from
 * the WASM struct.
 *
 * Returns null when WGSL isn't available or the workload falls below
 * the size heuristic (caller falls back to WASM/TS).
 */
import {
    tryGetHost,
    storageBuffer,
    uniformBuffer,
    readBufferF32,
    loadShaderAsync,
    WebGPUHost,
} from '../host';
import { PairHMMStateType } from '../../hmm';
import { Real, Integer } from '../../mathutil';

const NEG_INF_F32 = -3.402823466e+38;

/** Same shape as the WASM gap-block matrix's get_log_prob API. */
export interface GapBlockMatrixLike {
    get_log_prob(d: number, s: number): number;
}

/** Map our PairHMMStateType to the u32 code the WGSL kernel expects. */
function stateTypeCode(t: PairHMMStateType): number {
    // mirror rust/src/wasm_api.rs::stateTypeCode + the kernel's
    // expected encoding: 0=S, 1=E, 2=D-emit (in TKF92 Triad: "Ins-anc"
    // direction, advancing d), 3=I-emit (advancing s).  Match the
    // parity script which uses [0,2,3,1] for [S, D, I, E].
    if (t === PairHMMStateType.start) return 0;
    if (t === PairHMMStateType.end) return 1;
    if (t === PairHMMStateType.delete) return 2; // D-emit advances d
    if (t === PairHMMStateType.insert) return 3; // I-emit advances s
    // Match (M) states are NOT permitted in the gap-block (those are
    // anchor states above).  Treat as end.
    return 1;
}

interface GapBlockCacheEntry {
    module: GPUShaderModule;
    pipelines: Map<string, GPUComputePipeline>;
}
const gapBlockCache: WeakMap<GPUDevice, GapBlockCacheEntry> = new WeakMap();

async function getCachedPipeline(
    host: WebGPUHost, K: number, kPadded: number, sMaxPlus1: number,
): Promise<GPUComputePipeline> {
    let entry = gapBlockCache.get(host.device);
    if (!entry) {
        const shaderCode = await loadShaderAsync('gapblock_forward_rowscan.wgsl');
        const module = host.device.createShaderModule({ label: 'gap-rowscan', code: shaderCode });
        entry = { module, pipelines: new Map() };
        gapBlockCache.set(host.device, entry);
    }
    const key = `${K},${kPadded},${sMaxPlus1}`;
    let pipeline = entry.pipelines.get(key);
    if (!pipeline) {
        pipeline = host.device.createComputePipeline({
            label: `gap-rowscan-pipeline-${key}`,
            layout: 'auto',
            compute: {
                module: entry.module,
                entryPoint: 'main',
                constants: {
                    K, K_PADDED: kPadded, S_MAX_PLUS_1: sMaxPlus1, D_INIT: 1,
                },
            },
        });
        entry.pipelines.set(key, pipeline);
    }
    return pipeline;
}

/** Workload-size heuristic.  GPU dispatch overhead is ~1-3 ms; only
 *  worth it when the DP grid is large enough to amortize.  Empirically
 *  the crossover is around `(d_max + 1) × (s_max + 1) ≥ 256`. */
function gpuWorthwhile(dMax: number, sMax: number): boolean {
    return (dMax + 1) * (sMax + 1) >= 256;
}

/** Build a GPU-backed gap-block matrix.  Returns null on no-GPU,
 *  small workload, or WGSL dispatch failure (caller falls through). */
export async function gapBlockForwardWebGPU(
    tLog: Real[][],
    stateTypes: PairHMMStateType[],
    dMax: Integer,
    sMax: Integer,
): Promise<GapBlockMatrixLike | null> {
    if (!gpuWorthwhile(dMax, sMax)) return null;

    const host = await tryGetHost();
    if (!host) return null;

    try {
        const N = stateTypes.length;
        const sMaxPlus1 = sMax + 1;
        const dpTotal = (dMax + 1) * sMaxPlus1 * N;

        // Flatten logT to f32 row-major (N × N).
        const logTFlat = new Float32Array(N * N);
        for (let i = 0; i < N; i++) {
            for (let j = 0; j < N; j++) {
                const v = tLog[i][j];
                logTFlat[i * N + j] = Number.isFinite(v) ? v : NEG_INF_F32;
            }
        }
        const stateTypesArr = new Uint32Array(N);
        for (let i = 0; i < N; i++) stateTypesArr[i] = stateTypeCode(stateTypes[i]);

        // Init DP buffer.  S^gap state (state 0) at cell (0, 0) is
        // log-prob 0; everything else NEG_INF.
        const dpInit = new Float32Array(dpTotal);
        dpInit.fill(NEG_INF_F32);
        dpInit[0] = 0;
        const dpBuf = storageBuffer(host, 'gap-dp', dpInit);
        const logTBuf = storageBuffer(host, 'gap-logT', logTFlat);
        const stateTypesBuf = storageBuffer(host, 'gap-state-types', stateTypesArr);

        let kPadded = 1;
        while (kPadded < N) kPadded *= 2;
        const pipeline = await getCachedPipeline(host, N, kPadded, sMaxPlus1);

        // Dispatch d=0..dMax sequentially (D-emit row dependency).
        for (let d = 0; d <= dMax; d++) {
            const paramsBuf = uniformBuffer(host, 'gap-d-params', new Uint32Array([d]));
            const bg = host.device.createBindGroup({
                label: 'gap-d-bg',
                layout: pipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: paramsBuf } },
                    { binding: 1, resource: { buffer: logTBuf } },
                    { binding: 2, resource: { buffer: stateTypesBuf } },
                    { binding: 3, resource: { buffer: dpBuf } },
                ],
            });
            const enc = host.device.createCommandEncoder({ label: 'gap-enc' });
            {
                const pass = enc.beginComputePass({ label: 'gap-pass' });
                pass.setPipeline(pipeline);
                pass.setBindGroup(0, bg);
                pass.dispatchWorkgroups(1, 1, 1);
                pass.end();
            }
            host.queue.submit([enc.finish()]);
        }
        const dp = await readBufferF32(host, dpBuf, dpTotal);

        // Find the end-state index in stateTypes (encoded as 1).
        let endStateIdx = -1;
        for (let i = 0; i < N; i++) {
            if (stateTypesArr[i] === 1) { endStateIdx = i; break; }
        }
        if (endStateIdx < 0) {
            return null; // No end state — caller falls through.
        }
        const rowSize = sMaxPlus1 * N;
        return {
            get_log_prob(d: number, s: number): number {
                if (d < 0 || d > dMax || s < 0 || s > sMax) return -Infinity;
                const v = dp[d * rowSize + s * N + endStateIdx];
                return v === NEG_INF_F32 ? -Infinity : v;
            },
        };
    } catch (e) {
        if (typeof process !== 'undefined' && process.env.EVOLMOVES_DEBUG_WGSL === '1') {
            console.error('[wgpu gap-block dispatch] failed:', e);
        }
        return null;
    }
}
