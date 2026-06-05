/**
 * TS-in-Node WebGPU parity for the triad 1D Hillis-Steele log-semiring
 * matrix prefix-scan.  Mirrors `rust/tests/wgpu_triad_prefix_scan_parity.rs`
 * with the 8×5×5 varying-matrix fixture.  atol = 1e-3.
 */
import {
    tryGetHost,
    storageBuffer,
    uniformBuffer,
    readBufferF32,
    loadShader,
} from '../host';

function lse(arr: number[]): number {
    let mx = -Infinity;
    for (const v of arr) if (v > mx) mx = v;
    if (mx === -Infinity) return -Infinity;
    let s = 0;
    for (const v of arr) s += Math.exp(v - mx);
    return mx + Math.log(s);
}

function cpuPrefixLog(mats: Float64Array, L: number, S: number): Float64Array {
    const ss = S * S;
    const out = new Float64Array(L * ss);
    out.set(mats.slice(0, ss), 0);
    const acc = new Array<number>(S);
    for (let p = 1; p < L; p++) {
        const leftBase = (p - 1) * ss;
        const rightBase = p * ss;
        const dstBase = p * ss;
        for (let i = 0; i < S; i++) {
            for (let k = 0; k < S; k++) {
                for (let j = 0; j < S; j++) {
                    acc[j] = out[leftBase + i * S + j] + mats[rightBase + j * S + k];
                }
                out[dstBase + i * S + k] = lse(acc);
            }
        }
    }
    return out;
}

async function main(): Promise<void> {
    const host = await tryGetHost();
    if (!host) {
        console.log('SKIP: no WebGPU adapter');
        process.exit(0);
    }

    const L = 8;
    const S = 5;
    const ss = S * S;

    // Build matrices: M_p[i][k] = log((i+1)*(k+1)/(p+1) + 0.01).
    const matsF64 = new Float64Array(L * ss);
    for (let p = 0; p < L; p++) {
        for (let i = 0; i < S; i++) {
            for (let k = 0; k < S; k++) {
                const v = Math.log(((i + 1) * (k + 1)) / (p + 1) + 0.01);
                matsF64[p * ss + i * S + k] = v;
            }
        }
    }
    const cpu = cpuPrefixLog(matsF64, L, S);
    const matsF32 = new Float32Array(matsF64.length);
    for (let i = 0; i < matsF64.length; i++) matsF32[i] = matsF64[i];

    // GPU dispatch with double-buffered ping-pong.
    const bufA = storageBuffer(host, 'scan-A', matsF32);
    const bufB = storageBuffer(host, 'scan-B', matsF32);

    const shader = host.device.createShaderModule({
        label: 'triad-prefix-scan',
        code: loadShader('triad_prefix_scan.wgsl'),
    });
    const pipeline = host.device.createComputePipeline({
        label: 'triad-prefix-scan-pipeline',
        layout: 'auto',
        compute: {
            module: shader,
            entryPoint: 'main',
            constants: { S },
        },
    });
    const bgl = pipeline.getBindGroupLayout(0);

    let nPasses = 0;
    let p = 1;
    while (p < L) {
        p *= 2;
        nPasses++;
    }
    if (nPasses === 0) nPasses = 1;

    let srcIsA = true;
    let stride = 1;
    for (let pass = 0; pass < nPasses; pass++) {
        const src = srcIsA ? bufA : bufB;
        const dst = srcIsA ? bufB : bufA;
        const paramsBuf = uniformBuffer(host, 'scan-params', new Uint32Array([L, stride]));
        const bg = host.device.createBindGroup({
            label: 'scan-bg',
            layout: bgl,
            entries: [
                { binding: 0, resource: { buffer: src } },
                { binding: 1, resource: { buffer: dst } },
                { binding: 2, resource: { buffer: paramsBuf } },
            ],
        });
        const enc = host.device.createCommandEncoder({ label: 'scan-enc' });
        {
            const passEnc = enc.beginComputePass({ label: 'scan-pass' });
            passEnc.setPipeline(pipeline);
            passEnc.setBindGroup(0, bg);
            passEnc.dispatchWorkgroups(L, 1, 1);
            passEnc.end();
        }
        host.queue.submit([enc.finish()]);
        srcIsA = !srcIsA;
        stride *= 2;
    }

    const finalBuf = srcIsA ? bufA : bufB;
    const gpu = await readBufferF32(host, finalBuf, L * ss);

    let maxDiff = 0;
    for (let idx = 0; idx < L * ss; idx++) {
        const cv = cpu[idx];
        const gv = gpu[idx];
        const d = Math.abs(cv - gv);
        if (d > maxDiff) maxDiff = d;
    }
    console.log(`Prefix-scan max |diff| over ${L * ss} entries: ${maxDiff.toExponential(2)}`);
    const tol = 1e-3;
    if (maxDiff < tol) {
        console.log(`PASS: TS-in-Node WebGPU prefix-scan matches CPU at atol=${tol}`);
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
