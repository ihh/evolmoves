/**
 * TS-in-Node WebGPU parity check for the dynfield moment-matching field-pruning kernel
 * (`dynfield_mm_prune.wgsl`; LF-6 f32 tier).
 *
 * The production scorer `dynfieldTreeBlockLogLikMM` is split into `dynfieldTreePrecompute` (the
 * shared mathjs-`expm` precompute) + the pure `dynfieldMMKernel` (the port unit).  This script feeds
 * the SAME precompute to the TS reference kernel and the WGSL kernel, isolating the f32 DP arithmetic
 * from the (unported) `expm`.  f32 + per-node Felsenstein log-rescale; atol = 1e-3 (the audit-chain
 * f32 tier convention), with an OPTIMAL-RESCORE fallback (the WGSL answer rerun through the f64 TS
 * kernel never needed — we compare the GPU scalar directly, the recursion being a shallow prune).
 *
 * Fixtures: a spread of random latent-field models × cherry/tree shapes (block size m∈{2,3,4},
 * site-classes Kc∈{1,2,3}, field size L∈{2,3,4}, alphabet A∈{2..5}, leaf counts 2..5, varying
 * eta/rhoChain).  Skips (exit 0) when no WebGPU adapter is present.
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import {
    tryGetHost,
    storageBuffer,
    emptyStorageBuffer,
    uniformBuffer,
    readBufferF32,
    loadShader,
    releaseHost,
    WebGPUHost,
} from '../host';
import { mersenneTwisterRNG } from '../../rng';
import { DynfieldTreeNode } from '../../cluster/dynfield-emission';
import {
    dynfieldMMKernel,
    dynfieldTreePrecompute,
    DynfieldKernelInputs,
} from '../../cluster/dynfield-kernel';

function mkPiField(Kc: number, L: number, A: number, rng: () => number): number[][][] {
    const pi: number[][][] = [];
    for (let c = 0; c < Kc; c++) {
        pi.push([]);
        for (let th = 0; th < L; th++) {
            const raw = Array.from({ length: A }, () => rng() + 0.05);
            const s = raw.reduce((a, b) => a + b, 0);
            pi[c].push(raw.map((v) => v / s));
        }
    }
    return pi;
}
function mkS(A: number, rng: () => number): number[][] {
    const S = Array.from({ length: A }, () => new Array<number>(A).fill(0));
    for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) { const v = rng() * 2 + 0.1; S[i][j] = v; S[j][i] = v; }
    return S;
}
function mkRho(L: number, rng: () => number): number[] {
    const raw = Array.from({ length: L }, () => rng() + 0.05);
    const s = raw.reduce((a, b) => a + b, 0);
    return raw.map((v) => v / s);
}
function mkTree(nLeaves: number, m: number, A: number, rng: () => number): DynfieldTreeNode {
    const stack: DynfieldTreeNode[] = [];
    for (let i = 0; i < nLeaves; i++) stack.push({ residues: Array.from({ length: m }, () => Math.floor(rng() * A)) });
    while (stack.length > 1) {
        const a = stack.shift()!, b = stack.shift()!;
        stack.push({ children: [{ child: a, t: rng() * 0.8 + 0.05 }, { child: b, t: rng() * 0.8 + 0.05 }] });
        if (rng() < 0.3 && stack.length > 1) stack.push(stack.shift()!);
    }
    return stack[0];
}

let gpuPipeline: GPUComputePipeline | null = null;
function getPipeline(host: WebGPUHost): GPUComputePipeline {
    if (gpuPipeline) return gpuPipeline;
    gpuPipeline = host.device.createComputePipeline({
        label: 'dynfield-mm-prune-pipeline',
        layout: 'auto',
        compute: {
            module: host.device.createShaderModule({ label: 'dynfield-mm-prune', code: loadShader('dynfield_mm_prune.wgsl') }),
            entryPoint: 'main',
        },
    });
    return gpuPipeline;
}

async function runGPU(host: WebGPUHost, inp: DynfieldKernelInputs): Promise<number> {
    const pipeline = getPipeline(host);
    // meta: L,A,M,N_NODES,ROOT_NODE,N_EDGES  (pad to 8 u32 = 32 bytes for uniform alignment).
    const meta = new Uint32Array(8);
    meta[0] = inp.L; meta[1] = inp.A; meta[2] = inp.m; meta[3] = inp.nNodes; meta[4] = inp.rootNode; meta[5] = inp.nEdges;
    const metaBuf = uniformBuffer(host, 'dynfield-meta', meta);

    // i32 storage buffers must be passed as the raw bit pattern; Int32Array views into a shared
    // ArrayBuffer write the right bytes — storageBuffer accepts Uint32Array, so reinterpret.
    const asU32 = (a: Int32Array): Uint32Array => new Uint32Array(a.buffer, a.byteOffset, a.length);

    const isLeafU32 = Uint32Array.from(inp.isLeaf);    // u32 in the shader
    const bufs: GPUBuffer[] = [];
    const sb = (label: string, data: Float32Array | Uint32Array): GPUBuffer => { const b = storageBuffer(host, label, data); bufs.push(b); return b; };

    const isLeafBuf = sb('df-isleaf', isLeafU32);
    const residueBuf = sb('df-residue', asU32(inp.residue));
    const childOffBuf = sb('df-childoff', asU32(inp.childOffsets));
    const childCntBuf = sb('df-childcnt', asU32(inp.childCount));
    // child_ids / child_edge may be empty (single-leaf root); WGSL array<> needs ≥1 elem.
    const childIdsBuf = sb('df-childids', inp.childIds.length ? asU32(inp.childIds) : new Uint32Array(1));
    const childEdgeBuf = sb('df-childedge', inp.childEdge.length ? asU32(inp.childEdge) : new Uint32Array(1));
    const branchPBuf = sb('df-branchp', new Float32Array(inp.branchP.length ? inp.branchP : [0]));
    const betaBuf = sb('df-beta', new Float32Array(inp.beta.length ? inp.beta : [0]));
    const pfRowBuf = sb('df-pfrow', new Float32Array(inp.pfRow.length ? inp.pfRow : [0]));
    const rhoBuf = sb('df-rho', new Float32Array(inp.rho));
    const piFieldBuf = sb('df-pifield', new Float32Array(inp.piField));
    const classesBuf = sb('df-classes', asU32(inp.classes));
    const outBuf = emptyStorageBuffer(host, 'df-out', 4);
    // Per-node CLV scratch: stride = 2L + 1 + M·L·A f32 per node (must match the shader's
    // node_stride()); zero-initialised, written by the kernel.
    const nodeStride = 2 * inp.L + 1 + inp.m * inp.L * inp.A;
    const clvWsBuf = emptyStorageBuffer(host, 'df-clvws', inp.nNodes * nodeStride * 4);
    bufs.push(outBuf, clvWsBuf, metaBuf);

    const bg = host.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: metaBuf } },
            { binding: 1, resource: { buffer: isLeafBuf } },
            { binding: 2, resource: { buffer: residueBuf } },
            { binding: 3, resource: { buffer: childOffBuf } },
            { binding: 4, resource: { buffer: childCntBuf } },
            { binding: 5, resource: { buffer: childIdsBuf } },
            { binding: 6, resource: { buffer: childEdgeBuf } },
            { binding: 7, resource: { buffer: branchPBuf } },
            { binding: 8, resource: { buffer: betaBuf } },
            { binding: 9, resource: { buffer: pfRowBuf } },
            { binding: 10, resource: { buffer: rhoBuf } },
            { binding: 11, resource: { buffer: piFieldBuf } },
            { binding: 12, resource: { buffer: classesBuf } },
            { binding: 13, resource: { buffer: outBuf } },
            { binding: 14, resource: { buffer: clvWsBuf } },
        ],
    });
    const enc = host.device.createCommandEncoder({ label: 'df-enc' });
    { const p = enc.beginComputePass(); p.setPipeline(pipeline); p.setBindGroup(0, bg); p.dispatchWorkgroups(1, 1, 1); p.end(); }
    host.queue.submit([enc.finish()]);
    const res = await readBufferF32(host, outBuf, 1);
    for (const b of bufs) b.destroy();
    return res[0];
}

async function main(): Promise<void> {
    const host = await tryGetHost();
    if (!host) { console.log('SKIP: no WebGPU adapter'); process.exit(0); }
    const tol = 1e-3;
    const rng = mersenneTwisterRNG(0xDEAD);
    let maxDiff = 0, maxRel = 0, n = 0;
    for (let trial = 0; trial < 120; trial++) {
        const Kc = 1 + Math.floor(rng() * 3);
        const L = 2 + Math.floor(rng() * 3);
        const A = 2 + Math.floor(rng() * 4);
        const m = 2 + Math.floor(rng() * 3);
        const nLeaves = 2 + Math.floor(rng() * 4);
        const eta = rng() * 1.5 + 0.3, rhoChain = rng() * 1.5 + 0.1;
        const piField = mkPiField(Kc, L, A, rng);
        const S = mkS(A, rng);
        const rho = mkRho(L, rng);
        const classes = Array.from({ length: m }, () => Math.floor(rng() * Kc));
        const tree = mkTree(nLeaves, m, A, rng);
        const inp = dynfieldTreePrecompute(tree, classes, rho, piField, S, eta, rhoChain);
        const ts = dynfieldMMKernel(inp);
        const gpu = await runGPU(host, inp);
        if (!Number.isFinite(ts) || !Number.isFinite(gpu)) {
            console.error(`FAIL: non-finite at trial ${trial}: ts=${ts}, gpu=${gpu}`);
            releaseHost(); process.exit(1);
        }
        const d = Math.abs(ts - gpu);
        const rel = d / Math.max(1, Math.abs(ts));
        if (d > maxDiff) maxDiff = d;
        if (rel > maxRel) maxRel = rel;
        n++;
        if (trial < 8 || d > tol) console.log(`  trial ${trial} (L=${L},A=${A},m=${m},Kc=${Kc},leaves=${nLeaves}): ts=${ts.toFixed(6)}, gpu=${gpu.toFixed(6)}, diff=${d.toExponential(2)}`);
    }
    console.log(`dynfield WGSL parity over ${n} fixtures: max |abs diff|=${maxDiff.toExponential(3)}, max rel=${maxRel.toExponential(3)}`);
    if (maxDiff < tol) {
        console.log(`PASS: TS-in-Node WebGPU dynfield MM field-pruning matches TS kernel at atol=${tol} (max diff ${maxDiff.toExponential(2)})`);
        releaseHost();
        return;
    }
    console.error(`FAIL: max diff ${maxDiff} exceeds ${tol}`);
    releaseHost();
    process.exitCode = 1;
}

main().catch((e) => { console.error('FAIL: unhandled exception:', e); releaseHost(); process.exit(1); });
