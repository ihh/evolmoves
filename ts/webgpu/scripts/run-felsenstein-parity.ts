/**
 * TS-in-Node WebGPU parity check for the Felsenstein WGSL kernels
 * (upward step + root PSWM extraction).
 *
 * Case A (single class): 3-leaf JC4 tree × 5 MSA columns, A=4 — mirrors
 * `rust/tests/wgpu_felsenstein_parity.rs`.
 * Case B (site-class mixture, #site-classes=2): the SAME tree over an
 * augmented A=8 (two blocks of 4) block-diagonal substitution model with
 * class weights — exercises the block-confined inner loop + the observed→
 * all-classes leaf expansion (Phase 4).  Both at atol = 1e-3.
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import {
    tryGetHost,
    storageBuffer,
    emptyStorageBuffer,
    uniformBuffer,
    readBufferF32,
    loadShader,
    WebGPUHost,
} from '../host';

interface FelsCase {
    label: string;
    A: number;            // augmented alphabet size
    blockSize: number;    // per-class block (== A for a single class)
    R: number;            // node count
    root: number;
    parentOf: number[];   // parent_of[node], -1 for root
    postorder: number[];
    childrenOf: number[][];
    nLeaves: number;
    subMatrices: Float32Array;   // R*A*A linear-space per-child branch matrix (block-diagonal)
    cols: number[][];            // [col][leaf] observed residue in [0, blockSize)
    logPi: Float32Array;         // A: log(w_c · π_c) over the augmented alphabet
}

function lse(arr: number[]): number {
    let mx = -Infinity;
    for (const v of arr) if (v > mx) mx = v;
    if (mx === -Infinity) return -Infinity;
    let s = 0;
    for (const v of arr) s += Math.exp(v - mx);
    return mx + Math.log(s);
}

async function runCase(host: WebGPUHost, k: FelsCase): Promise<number> {
    const { A, blockSize, R, root, parentOf, postorder, subMatrices, cols, logPi } = k;
    const C = cols.length;
    const nBlocks = A / blockSize;

    // Initial likelihood: leaves get the observed residue's state in EVERY class
    // block (mixture leaf expansion); internals/root all-ones.
    const initLikelihood = new Float32Array(R * C * A).fill(1.0);
    for (let colIdx = 0; colIdx < C; colIdx++) {
        for (let leaf = 0; leaf < k.nLeaves; leaf++) {
            const base = leaf * C * A + colIdx * A;
            for (let a = 0; a < A; a++) initLikelihood[base + a] = 0;
            for (let blk = 0; blk < nBlocks; blk++) initLikelihood[base + blk * blockSize + cols[colIdx][leaf]] = 1.0;
        }
    }

    const likelihoodBuf = storageBuffer(host, 'fels-likelihood', initLikelihood);
    const logNormUBuf = emptyStorageBuffer(host, 'fels-logNormU', R * C * 4);
    const logPiBuf = storageBuffer(host, 'fels-logPi', logPi);
    // Block-pack the per-child fixture matrices to match the production
    // dispatcher + shader: numBlocks contiguous bs×bs blocks (the block
    // diagonal), not the dense A×A.  Single-class (bs==A) is identical.
    const nBlk = A / blockSize;
    const perNode = nBlk * blockSize * blockSize;
    const subMatrixBufs: GPUBuffer[] = [];
    for (let child = 0; child < R; child++) {
        const packed = new Float32Array(perNode);
        for (let blk = 0; blk < nBlk; blk++) {
            const off = blk * blockSize;
            for (let i = 0; i < blockSize; i++)
                for (let j = 0; j < blockSize; j++)
                    packed[blk * blockSize * blockSize + i * blockSize + j] =
                        subMatrices[child * A * A + (off + i) * A + (off + j)];
        }
        subMatrixBufs.push(storageBuffer(host, 'fels-sub', packed));
    }

    const upwardPipeline = host.device.createComputePipeline({
        label: 'fels-upward-pipeline', layout: 'auto',
        compute: { module: host.device.createShaderModule({ label: 'fels-upward', code: loadShader('felsenstein_upward.wgsl') }), entryPoint: 'main' },
    });
    const workgroups = Math.ceil(C / 64);
    for (const node of postorder) {
        if (parentOf[node] < 0) continue;
        const params = new Uint32Array([C, A, node, parentOf[node], blockSize]);
        const paramsBuf = uniformBuffer(host, 'fels-up-params', params);
        const bg = host.device.createBindGroup({
            layout: upwardPipeline.getBindGroupLayout(0), entries: [
                { binding: 0, resource: { buffer: paramsBuf } }, { binding: 1, resource: { buffer: subMatrixBufs[node] } },
                { binding: 2, resource: { buffer: likelihoodBuf } }, { binding: 3, resource: { buffer: logNormUBuf } },
            ],
        });
        const enc = host.device.createCommandEncoder();
        { const p = enc.beginComputePass(); p.setPipeline(upwardPipeline); p.setBindGroup(0, bg); p.dispatchWorkgroups(workgroups, 1, 1); p.end(); }
        host.queue.submit([enc.finish()]);
    }

    const rootPipeline = host.device.createComputePipeline({
        label: 'fels-root-pswm-pipeline', layout: 'auto',
        compute: { module: host.device.createShaderModule({ label: 'fels-root-pswm', code: loadShader('felsenstein_root_pswm.wgsl') }), entryPoint: 'main' },
    });
    const logColProbBuf = emptyStorageBuffer(host, 'fels-logColProb', C * 4);
    const logRootPswmBuf = emptyStorageBuffer(host, 'fels-logRootPSWM', C * A * 4);
    const colSubtreeRoots = new Uint32Array(C).fill(root);
    const colSubtreeRootsBuf = storageBuffer(host, 'fels-col-sr', colSubtreeRoots);
    const rootParamsBuf = uniformBuffer(host, 'fels-root-pswm-params', new Uint32Array([C, A]));
    const rootBg = host.device.createBindGroup({
        layout: rootPipeline.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: rootParamsBuf } }, { binding: 1, resource: { buffer: likelihoodBuf } },
            { binding: 2, resource: { buffer: logNormUBuf } }, { binding: 3, resource: { buffer: logPiBuf } },
            { binding: 4, resource: { buffer: colSubtreeRootsBuf } }, { binding: 5, resource: { buffer: logColProbBuf } },
            { binding: 6, resource: { buffer: logRootPswmBuf } },
        ],
    });
    const rootEnc = host.device.createCommandEncoder();
    { const p = rootEnc.beginComputePass(); p.setPipeline(rootPipeline); p.setBindGroup(0, rootBg); p.dispatchWorkgroups(workgroups, 1, 1); p.end(); }
    host.queue.submit([rootEnc.finish()]);
    const gpuLogColProb = await readBufferF32(host, logColProbBuf, C);

    // CPU oracle: log-space Felsenstein over the augmented alphabet (block-diagonal
    // logBranch ⇒ cross-class terms are −∞ ⇒ block-aware automatically).
    const logBranch: number[][][] = [];
    for (let n = 0; n < R; n++) {
        const m: number[][] = [];
        for (let s = 0; s < A; s++) { const row: number[] = []; for (let t = 0; t < A; t++) { const v = subMatrices[n * A * A + s * A + t]; row.push(v > 0 ? Math.log(v) : -Infinity); } m.push(row); }
        logBranch.push(m);
    }
    const cpuColProb = (col: number[]): number => {
        const F: number[][] = Array.from({ length: R }, () => new Array(A).fill(0));
        for (let leaf = 0; leaf < k.nLeaves; leaf++) {
            for (let a = 0; a < A; a++) F[leaf][a] = -Infinity;
            for (let blk = 0; blk < nBlocks; blk++) F[leaf][blk * blockSize + col[leaf]] = 0;
        }
        for (const node of postorder) {
            const ch = k.childrenOf[node];
            if (ch.length === 0) continue;
            for (let s = 0; s < A; s++) {
                let logLik = 0;
                for (const child of ch) {
                    const terms: number[] = [];
                    for (let t = 0; t < A; t++) terms.push(F[child][t] + logBranch[child][s][t]);
                    logLik += lse(terms);
                }
                F[node][s] += logLik;
            }
        }
        const acc: number[] = [];
        for (let s = 0; s < A; s++) acc.push(logPi[s] + F[root][s]);
        return lse(acc);
    };

    let maxDiff = 0;
    for (let c = 0; c < C; c++) {
        const cpu = cpuColProb(cols[c]);
        const d = Math.abs(cpu - gpuLogColProb[c]);
        if (d > maxDiff) maxDiff = d;
        console.log(`  [${k.label}] col ${c}: cpu=${cpu.toFixed(8)}, gpu=${gpuLogColProb[c].toFixed(8)}, diff=${d.toExponential(2)}`);
    }
    return maxDiff;
}

// JC-like A_block×A_block linear-space transition (pStay on diagonal, pChange off).
function jcBlock(aBlock: number, t: number): { pStay: number, pChange: number } {
    const beta = Math.exp(-aBlock * t / (aBlock - 1));
    return { pStay: 1 / aBlock + (1 - 1 / aBlock) * beta, pChange: 1 / aBlock - (1 / aBlock) * beta };
}

function singleClassCase(): FelsCase {
    const A = 4, R = 5, root = 4;
    const parentOf = [3, 3, 4, 4, -1], postorder = [0, 1, 2, 3, 4], childrenOf = [[], [], [], [0, 1], [2, 3]];
    const { pStay, pChange } = jcBlock(4, 0.5);
    const subMatrices = new Float32Array(R * A * A);
    for (let n = 0; n < R; n++) { if (parentOf[n] < 0) continue; for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) subMatrices[n * A * A + i * A + j] = i === j ? pStay : pChange; }
    const cols = [[0, 0, 0], [0, 1, 2], [3, 3, 0], [2, 0, 1], [1, 1, 1]];
    const logPi = new Float32Array(A).fill(Math.log(1 / A));
    return { label: 'C=1', A, blockSize: 4, R, root, parentOf, postorder, childrenOf, nLeaves: 3, subMatrices, cols, logPi };
}

function mixtureCase(): FelsCase {
    // 2 classes, block size 4 ⇒ augmented A=8.  Distinct per-class rates + weights.
    const bs = 4, nClasses = 2, A = bs * nClasses, R = 5, root = 4;
    const parentOf = [3, 3, 4, 4, -1], postorder = [0, 1, 2, 3, 4], childrenOf = [[], [], [], [0, 1], [2, 3]];
    const rates = [0.5, 1.2];
    const subMatrices = new Float32Array(R * A * A);
    for (let n = 0; n < R; n++) {
        if (parentOf[n] < 0) continue;
        for (let cl = 0; cl < nClasses; cl++) {
            const { pStay, pChange } = jcBlock(bs, rates[cl]);
            const o = cl * bs;
            for (let i = 0; i < bs; i++) for (let j = 0; j < bs; j++) subMatrices[n * A * A + (o + i) * A + (o + j)] = i === j ? pStay : pChange;
        }
    }
    const cols = [[0, 0, 0], [0, 1, 2], [3, 3, 0], [2, 0, 1], [1, 1, 1]];
    // class weights 0.3, 0.7; uniform within-class equilibrium.
    const w = [0.3, 0.7];
    const logPi = new Float32Array(A);
    for (let cl = 0; cl < nClasses; cl++) for (let i = 0; i < bs; i++) logPi[cl * bs + i] = Math.log(w[cl] / bs);
    return { label: 'C=2 mixture', A, blockSize: bs, R, root, parentOf, postorder, childrenOf, nLeaves: 3, subMatrices, cols, logPi };
}

async function main(): Promise<void> {
    const host = await tryGetHost();
    if (!host) { console.log('SKIP: no WebGPU adapter'); process.exit(0); }
    const tol = 1e-3;
    let maxDiff = 0;
    for (const k of [singleClassCase(), mixtureCase()]) {
        maxDiff = Math.max(maxDiff, await runCase(host, k));
    }
    if (maxDiff < tol) {
        console.log(`PASS: TS-in-Node WebGPU Felsenstein (single-class + site-class mixture) matches CPU at atol=${tol} (max diff ${maxDiff.toExponential(2)})`);
        process.exit(0);
    }
    console.error(`FAIL: max diff ${maxDiff} exceeds ${tol}`);
    process.exit(1);
}

main().catch((e) => { console.error('FAIL: unhandled exception:', e); process.exit(1); });
