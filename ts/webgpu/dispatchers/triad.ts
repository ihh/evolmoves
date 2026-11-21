/**
 * Production WGSL dispatcher for the TKF92 triad path likelihood (#162).
 *
 * Chains two kernels on the GPU:
 *   1. `triad_transfer_build.wgsl` — per-position 13×13 log triad transition
 *      matrices from (ellY_p, ellZ_p) + TKF92 params (the f32 port of
 *      rust/src/kernels/tkf92.rs / ts/tkf.ts TriadHMM).
 *   2. `triad_prefix_scan.wgsl` — inclusive log-semiring prefix product
 *      composed[p] = M_0 ⊗ … ⊗ M_p (Hillis-Steele, double-buffered).
 *
 * Returns the L composed matrices, flat row-major [p][13][13].  The triad
 * Forward over the position schedule is then `composed[L-1][SS][EE]` (SS=0,
 * EE=12).  f32 acceleration tier — see the kernel headers for the precision
 * tiering (validated ~3e-5 per-matrix vs the f64 reference).
 */
import {
    WebGPUHost,
    storageBuffer,
    emptyStorageBuffer,
    uniformBuffer,
    readBufferF32,
    loadShaderAsync,
} from '../host';

/** Triad state count (full 13-state form: SS sI MM mI MD IM iI ID Ds Dm Di Dd EE). */
export const TRIAD_NSTATES = 13;

/**
 * Pack `triad_transfer_build.wgsl`'s `BuildParams` uniform.
 *
 * SINGLE-SOURCED because the packing carries a numerical obligation that a
 * second hand-written copy would drift away from: the fifth word is
 * **d = μ − λ, differenced HERE in f64 and rounded once**.  λ and μ reach the
 * shader already rounded to f32, so near κ = λ/μ → 1 their f32 difference has
 * lost most of its significant digits (at λ=0.2, μ=0.2000002 it is 3.1% out),
 * and d feeds log(μ−λ) in log(1−β), log(1−κ) and both γ arms — see the
 * `BuildParams` comment in the kernel for the measured error.
 *
 * Eight words, not five: the uniform address space rounds a 20-byte struct up
 * to 32, and `uniformBuffer` sizes the buffer from the array's byteLength.
 */
export function packTriadBuildParams(
    lambda: number, mu: number, r: number, tempIndel: number,
): Float32Array {
    return new Float32Array([lambda, mu, r, tempIndel, mu - lambda, 0, 0, 0]);
}

/**
 * Build + compose the per-position triad matrices on the GPU.
 *
 * @param host       resolved WebGPU host
 * @param ellPairs   length-2L Float32Array `[ellY_0, ellZ_0, ellY_1, ellZ_1, …]`
 * @param lambda,mu,r,tempIndel  TKF92 indel params (T_indel = 1 for no tempering)
 * @returns flat `L * 13 * 13` Float32Array of composed log matrices, or empty when L=0
 */
export async function triadTransferScanWebGPU(
    host: WebGPUHost,
    ellPairs: Float32Array,
    lambda: number,
    mu: number,
    r: number,
    tempIndel: number,
): Promise<Float32Array> {
    const S = TRIAD_NSTATES;
    const ss = S * S;
    const L = ellPairs.length / 2;
    if (L === 0) return new Float32Array(0);

    const device = host.device;
    const ellBuf = storageBuffer(host, 'triad-ell', ellPairs);
    const bufA = emptyStorageBuffer(host, 'triad-A', L * ss * 4);
    const bufB = emptyStorageBuffer(host, 'triad-B', L * ss * 4);
    const buildParams = uniformBuffer(host, 'triad-build-params', packTriadBuildParams(lambda, mu, r, tempIndel));

    // --- 1. transfer-build → bufA ---
    const buildMod = device.createShaderModule({ label: 'triad-transfer', code: await loadShaderAsync('triad_transfer_build.wgsl') });
    const buildPipe = device.createComputePipeline({
        label: 'triad-transfer-pipe', layout: 'auto',
        compute: { module: buildMod, entryPoint: 'main', constants: { NPOS: L } },
    });
    {
        const bg = device.createBindGroup({
            label: 'triad-transfer-bg', layout: buildPipe.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: ellBuf } },
                { binding: 1, resource: { buffer: bufA } },
                { binding: 2, resource: { buffer: buildParams } },
            ],
        });
        const enc = device.createCommandEncoder({ label: 'triad-transfer-enc' });
        { const pass = enc.beginComputePass(); pass.setPipeline(buildPipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(L / 64), 1, 1); pass.end(); }
        host.queue.submit([enc.finish()]);
    }

    // --- 2. log-semiring prefix scan (double-buffered) ---
    // Pass 0 (src=A) writes ALL of dst=B (composed for idx≥1, A[0] copy for
    // idx=0), so bufB needs no pre-seed.
    const scanMod = device.createShaderModule({ label: 'triad-prefix-scan', code: await loadShaderAsync('triad_prefix_scan.wgsl') });
    const scanPipe = device.createComputePipeline({
        label: 'triad-scan-pipe', layout: 'auto',
        compute: { module: scanMod, entryPoint: 'main', constants: { S } },
    });
    let nPasses = 0, pw = 1;
    while (pw < L) { pw *= 2; nPasses++; }
    if (nPasses === 0) nPasses = 1;
    let srcIsA = true, stride = 1;
    for (let pass = 0; pass < nPasses; pass++) {
        const src = srcIsA ? bufA : bufB;
        const dst = srcIsA ? bufB : bufA;
        const sp = uniformBuffer(host, 'triad-scan-params', new Uint32Array([L, stride]));
        const bg = device.createBindGroup({
            label: 'triad-scan-bg', layout: scanPipe.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: src } },
                { binding: 1, resource: { buffer: dst } },
                { binding: 2, resource: { buffer: sp } },
            ],
        });
        const enc = device.createCommandEncoder({ label: 'triad-scan-enc' });
        { const pe = enc.beginComputePass(); pe.setPipeline(scanPipe); pe.setBindGroup(0, bg); pe.dispatchWorkgroups(L, 1, 1); pe.end(); }
        host.queue.submit([enc.finish()]);
        srcIsA = !srcIsA; stride *= 2;
    }
    const finalBuf = srcIsA ? bufA : bufB;
    return readBufferF32(host, finalBuf, L * ss);
}
