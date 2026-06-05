/**
 * TS-in-Node WebGPU parity for the triad gap-block (Pattern B-lite)
 * kernel.  Mirrors `rust/tests/wgpu_triad_gap_block_parity.rs` —
 * 4-state HMM (S, D, I, E) over (d_max, s_max) = (3, 3), atol = 1e-3.
 */
import {
    tryGetHost,
    storageBuffer,
    uniformBuffer,
    readBufferF32,
    loadShader,
} from '../host';

async function main(): Promise<void> {
    const host = await tryGetHost();
    if (!host) {
        console.log('SKIP: no WebGPU adapter');
        process.exit(0);
    }

    // 4-state HMM: S=0, D=1, I=2, E=3.
    const N = 4;
    const sState = 0;
    const dState = 1;
    const iState = 2;
    const eState = 3;
    const dMax = 3;
    const sMax = 3;

    const logT = new Array(N * N).fill(-Infinity);
    logT[sState * N + dState] = Math.log(0.4);
    logT[sState * N + iState] = Math.log(0.3);
    logT[sState * N + eState] = Math.log(0.1);
    logT[dState * N + dState] = Math.log(0.3);
    logT[dState * N + iState] = Math.log(0.2);
    logT[dState * N + eState] = Math.log(0.2);
    logT[iState * N + dState] = Math.log(0.2);
    logT[iState * N + iState] = Math.log(0.3);
    logT[iState * N + eState] = Math.log(0.2);

    const stateTypes = new Uint32Array([0, 2, 3, 1]); // S, D, I, End

    // CPU oracle (mirror of rust's TriadGapBlockMatrix).
    function lse(arr: number[]): number {
        let mx = -Infinity;
        for (const v of arr) if (v > mx) mx = v;
        if (mx === -Infinity) return -Infinity;
        let s = 0;
        for (const v of arr) s += Math.exp(v - mx);
        return mx + Math.log(s);
    }
    function cpuOracle(): number[][] {
        const cellSize = N;
        const rowSize = (sMax + 1) * cellSize;
        const total = (dMax + 1) * rowSize;
        const F = new Array(total).fill(-Infinity);
        F[0] = 0; // S^gap at (0, 0)
        const dStates = [dState];
        const iStates = [iState];
        for (let d = 0; d <= dMax; d++) {
            for (let s = 0; s <= sMax; s++) {
                const cellBase = d * rowSize + s * cellSize;
                if (d > 0) {
                    const prevBase = (d - 1) * rowSize + s * cellSize;
                    for (const k of dStates) {
                        const incoming = new Array(N);
                        for (let kp = 0; kp < N; kp++) {
                            incoming[kp] = F[prevBase + kp] + logT[kp * N + k];
                        }
                        F[cellBase + k] = lse(incoming);
                    }
                }
                if (s > 0) {
                    const prevBase = d * rowSize + (s - 1) * cellSize;
                    for (const k of iStates) {
                        const incoming = new Array(N);
                        for (let kp = 0; kp < N; kp++) {
                            incoming[kp] = F[prevBase + kp] + logT[kp * N + k];
                        }
                        F[cellBase + k] = lse(incoming);
                    }
                }
                const incE = new Array(N);
                for (let kp = 0; kp < N; kp++) {
                    incE[kp] = F[cellBase + kp] + logT[kp * N + eState];
                }
                F[cellBase + eState] = lse(incE);
            }
        }
        const out: number[][] = [];
        for (let d = 0; d <= dMax; d++) {
            const row: number[] = [];
            for (let s = 0; s <= sMax; s++) {
                row.push(F[d * rowSize + s * cellSize + eState]);
            }
            out.push(row);
        }
        return out;
    }
    const cpu = cpuOracle();

    // GPU dispatch.
    const sMaxPlus1 = sMax + 1;
    const dpTotal = (dMax + 1) * sMaxPlus1 * N;
    const dpInit = new Float32Array(dpTotal);
    dpInit.fill(-3.402823466e38); // f32 NEG_INF
    dpInit[0] = 0;
    const dpBuf = storageBuffer(host, 'gap-dp', dpInit);
    const logTBuf = storageBuffer(host, 'gap-logT', new Float32Array(logT));
    const stateTypesBuf = storageBuffer(host, 'gap-state-types', stateTypes);

    let kPadded = 1;
    while (kPadded < N) kPadded *= 2;

    const shader = host.device.createShaderModule({
        label: 'gap-rowscan',
        code: loadShader('gapblock_forward_rowscan.wgsl'),
    });
    const pipeline = host.device.createComputePipeline({
        label: 'gap-rowscan-pipeline',
        layout: 'auto',
        compute: {
            module: shader,
            entryPoint: 'main',
            constants: {
                K: N,
                K_PADDED: kPadded,
                S_MAX_PLUS_1: sMaxPlus1,
                D_INIT: 1,
            },
        },
    });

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

    let maxDiff = 0;
    for (let d = 0; d <= dMax; d++) {
        for (let s = 0; s <= sMax; s++) {
            const cpuV = cpu[d][s];
            const gpuV = dp[(d * sMaxPlus1 + s) * N + eState];
            if (!isFinite(cpuV) && !isFinite(gpuV)) continue;
            const diff = Math.abs(cpuV - gpuV);
            if (diff > maxDiff) maxDiff = diff;
            console.log(`(d=${d}, s=${s}): cpu=${cpuV.toFixed(6)}, gpu=${gpuV.toFixed(6)}, diff=${diff.toExponential(2)}`);
        }
    }
    const tol = 1e-3;
    if (maxDiff < tol) {
        console.log(`PASS: TS-in-Node WebGPU gap-block matches CPU at atol=${tol} (max diff ${maxDiff.toExponential(2)})`);
        process.exit(0);
    } else {
        console.error(`FAIL: max diff ${maxDiff} exceeds ${tol}`);
        process.exit(1);
    }
}

main().catch((e) => {
    console.error('FAIL: unhandled exception:', e);
    process.exit(1);
});
