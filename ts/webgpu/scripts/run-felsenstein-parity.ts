/**
 * TS-in-Node WebGPU parity check for the Felsenstein WGSL kernels
 * (upward step + root PSWM extraction).  Mirrors
 * `rust/tests/wgpu_felsenstein_parity.rs` — 3-leaf JC4 tree × 5 MSA
 * columns, atol = 1e-3.
 */
import {
    tryGetHost,
    storageBuffer,
    emptyStorageBuffer,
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

    // Fixture: 3-leaf rooted tree; postorder [0, 1, 2, 3, 4];
    // parent_of = [3, 3, 4, 4, root].
    const A = 4;
    const R = 5;
    const root = 4;
    const parentOf = [3, 3, 4, 4, -1];
    const postorder = [0, 1, 2, 3, 4];

    // JC at branch length 0.5.
    const beta = Math.exp(-4.0 * 0.5 / 3.0);
    const pStay = 0.25 + 0.75 * beta;
    const pChange = 0.25 - 0.25 * beta;
    const subMatrices = new Float32Array(R * A * A);
    for (let node = 0; node < R; node++) {
        if (parentOf[node] < 0) continue; // root has no branch
        const base = node * A * A;
        for (let i = 0; i < A; i++) {
            for (let j = 0; j < A; j++) {
                subMatrices[base + i * A + j] = i === j ? pStay : pChange;
            }
        }
    }

    // MSA columns of (leaf0, leaf1, leaf2) observations.
    const cols: [number, number, number][] = [
        [0, 0, 0],
        [0, 1, 2],
        [3, 3, 0],
        [2, 0, 1],
        [1, 1, 1],
    ];
    const C = cols.length;

    // Initial likelihood: leaves with observations get one-hot;
    // internals + root get all-ones.
    const initLikelihood = new Float32Array(R * C * A);
    for (let n = 0; n < R; n++) {
        for (let c = 0; c < C; c++) {
            for (let a = 0; a < A; a++) {
                initLikelihood[n * C * A + c * A + a] = 1.0;
            }
        }
    }
    for (let colIdx = 0; colIdx < C; colIdx++) {
        for (let leaf = 0; leaf < 3; leaf++) {
            const base = leaf * C * A + colIdx * A;
            for (let a = 0; a < A; a++) initLikelihood[base + a] = 0;
            initLikelihood[base + cols[colIdx][leaf]] = 1.0;
        }
    }

    const logPi = new Float32Array(A).fill(Math.log(1.0 / A));

    // GPU dispatch.
    const likelihoodBuf = storageBuffer(host, 'fels-likelihood', initLikelihood);
    const logNormUBuf = emptyStorageBuffer(host, 'fels-logNormU', R * C * 4);
    const logPiBuf = storageBuffer(host, 'fels-logPi', logPi);
    // One A*A buffer per child (avoiding the 256-byte storage offset
    // alignment constraint when A=4 → 16 floats = 64 bytes).
    const subMatrixBufs: GPUBuffer[] = [];
    for (let child = 0; child < R; child++) {
        const slice = subMatrices.slice(child * A * A, (child + 1) * A * A);
        subMatrixBufs.push(storageBuffer(host, 'fels-sub', slice));
    }

    const upwardShader = host.device.createShaderModule({
        label: 'fels-upward',
        code: loadShader('felsenstein_upward.wgsl'),
    });
    const upwardPipeline = host.device.createComputePipeline({
        label: 'fels-upward-pipeline',
        layout: 'auto',
        compute: { module: upwardShader, entryPoint: 'main' },
    });
    const workgroups = Math.ceil(C / 64);

    for (const node of postorder) {
        if (parentOf[node] < 0) continue;
        const parent = parentOf[node];
        const params = new Uint32Array([C, A, node, parent]);
        const paramsBuf = uniformBuffer(host, 'fels-up-params', params);
        const bg = host.device.createBindGroup({
            label: 'fels-up-bg',
            layout: upwardPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: paramsBuf } },
                { binding: 1, resource: { buffer: subMatrixBufs[node] } },
                { binding: 2, resource: { buffer: likelihoodBuf } },
                { binding: 3, resource: { buffer: logNormUBuf } },
            ],
        });
        const enc = host.device.createCommandEncoder({ label: 'fels-up-enc' });
        {
            const pass = enc.beginComputePass({ label: 'fels-up-pass' });
            pass.setPipeline(upwardPipeline);
            pass.setBindGroup(0, bg);
            pass.dispatchWorkgroups(workgroups, 1, 1);
            pass.end();
        }
        host.queue.submit([enc.finish()]);
    }

    // Root-PSWM pass.
    const rootShader = host.device.createShaderModule({
        label: 'fels-root-pswm',
        code: loadShader('felsenstein_root_pswm.wgsl'),
    });
    const rootPipeline = host.device.createComputePipeline({
        label: 'fels-root-pswm-pipeline',
        layout: 'auto',
        compute: { module: rootShader, entryPoint: 'main' },
    });
    const logColProbBuf = emptyStorageBuffer(host, 'fels-logColProb', C * 4);
    const logRootPswmBuf = emptyStorageBuffer(host, 'fels-logRootPSWM', C * A * 4);
    // All columns share the chain root here (synthetic 3-leaf fixture
    // with all leaves present in every column).
    const colSubtreeRoots = new Uint32Array(C);
    for (let c = 0; c < C; c++) colSubtreeRoots[c] = root;
    const colSubtreeRootsBuf = storageBuffer(host, 'fels-col-sr', colSubtreeRoots);
    const rootParams = new Uint32Array([C, A]);
    const rootParamsBuf = uniformBuffer(host, 'fels-root-pswm-params', rootParams);
    const rootBg = host.device.createBindGroup({
        label: 'fels-root-pswm-bg',
        layout: rootPipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: rootParamsBuf } },
            { binding: 1, resource: { buffer: likelihoodBuf } },
            { binding: 2, resource: { buffer: logNormUBuf } },
            { binding: 3, resource: { buffer: logPiBuf } },
            { binding: 4, resource: { buffer: colSubtreeRootsBuf } },
            { binding: 5, resource: { buffer: logColProbBuf } },
            { binding: 6, resource: { buffer: logRootPswmBuf } },
        ],
    });
    const rootEnc = host.device.createCommandEncoder({ label: 'fels-root-enc' });
    {
        const pass = rootEnc.beginComputePass({ label: 'fels-root-pass' });
        pass.setPipeline(rootPipeline);
        pass.setBindGroup(0, rootBg);
        pass.dispatchWorkgroups(Math.ceil(C / 64), 1, 1);
        pass.end();
    }
    host.queue.submit([rootEnc.finish()]);

    const gpuLogColProb = await readBufferF32(host, logColProbBuf, C);

    // CPU oracle: simple direct Felsenstein in log-space.
    function lse(arr: number[]): number {
        let mx = -Infinity;
        for (const v of arr) if (v > mx) mx = v;
        if (mx === -Infinity) return -Infinity;
        let s = 0;
        for (const v of arr) s += Math.exp(v - mx);
        return mx + Math.log(s);
    }
    const logBranch = new Array<number[]>(A);
    for (let i = 0; i < A; i++) {
        logBranch[i] = [];
        for (let j = 0; j < A; j++) {
            logBranch[i].push(Math.log(i === j ? pStay : pChange));
        }
    }
    const childrenOf: number[][] = [[], [], [], [0, 1], [2, 3]];
    function cpuColProb(col: [number, number, number]): number {
        // Felsenstein matrix in log space.
        const F: number[][] = Array.from({ length: R }, () => new Array(A).fill(0));
        // Leaves with observations get -Inf for non-observed, 0 for obs.
        for (let leaf = 0; leaf < 3; leaf++) {
            for (let a = 0; a < A; a++) F[leaf][a] = -Infinity;
            F[leaf][col[leaf]] = 0;
        }
        for (const node of postorder) {
            const ch = childrenOf[node];
            if (ch.length === 0) continue;
            for (let s = 0; s < A; s++) {
                let logLik = 0;
                for (const child of ch) {
                    const terms: number[] = [];
                    for (let t = 0; t < A; t++) {
                        terms.push(F[child][t] + logBranch[s][t]);
                    }
                    logLik += lse(terms);
                }
                F[node][s] += logLik;
            }
        }
        const acc: number[] = [];
        for (let s = 0; s < A; s++) acc.push(Math.log(1.0 / A) + F[root][s]);
        return lse(acc);
    }

    let maxDiff = 0;
    for (let c = 0; c < C; c++) {
        const cpu = cpuColProb(cols[c]);
        const gpu = gpuLogColProb[c];
        const d = Math.abs(cpu - gpu);
        if (d > maxDiff) maxDiff = d;
        console.log(`col ${c}: cpu=${cpu.toFixed(10)}, gpu=${gpu.toFixed(10)}, diff=${d.toExponential(2)}`);
    }
    const tol = 1e-3;
    if (maxDiff < tol) {
        console.log(`PASS: TS-in-Node WebGPU Felsenstein matches CPU at atol=${tol} (max diff ${maxDiff.toExponential(2)})`);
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
