/**
 * Production WGSL dispatcher for Felsenstein pruning (upward step +
 * root-PSWM column-prob extraction).
 *
 * Same WGSL kernels as the Phase 1 parity test
 * (`webgpu/kernels/wgsl/felsenstein_{upward,root_pswm}.wgsl`); this
 * module wraps them into a callable that mirrors the WASM shim's
 * `felsensteinMSALogLikelihood` signature, so production callers can
 * route through it directly.
 *
 * Returns null when:
 *   - WGSL isn't available;
 *   - Any column's SubtreeRoot differs from the chain root (the WGSL
 *     kernel reads logColProb at chain root, but the CPU oracle reads
 *     at SubtreeRoot for columns missing the chain root);
 *   - The workload is too small to amortize GPU overhead.
 *
 * In all those cases the caller falls through to WASM/TS.
 */
import {
    tryGetHost,
    storageBuffer,
    emptyStorageBuffer,
    uniformBuffer,
    readBufferF32,
    loadShaderAsync,
    WebGPUHost,
} from '../host';
import { Real } from '../../mathutil';
import { History } from '../../history';
import { Node, makeBranchKey } from '../../tree';
import { MSAColumn, ColumnNodes, ColumnResidues } from '../../msa';
import { RateMatrix } from '../../submat';
import { PrecomputedFelsensteinParams, buildObservationMap } from '../../felsenstein';
import { SubtreeRoot } from '../../tree';

interface FelsensteinCacheEntry {
    upwardModule: GPUShaderModule;
    rootModule: GPUShaderModule;
    upwardPipeline: GPUComputePipeline;
    rootPipeline: GPUComputePipeline;
}
const felsCache: WeakMap<GPUDevice, FelsensteinCacheEntry> = new WeakMap();

async function getCachedPipelines(host: WebGPUHost): Promise<FelsensteinCacheEntry> {
    let entry = felsCache.get(host.device);
    if (entry) return entry;
    const [upwardCode, rootCode] = await Promise.all([
        loadShaderAsync('felsenstein_upward.wgsl'),
        loadShaderAsync('felsenstein_root_pswm.wgsl'),
    ]);
    const upwardModule = host.device.createShaderModule({ label: 'fels-upward', code: upwardCode });
    const rootModule = host.device.createShaderModule({ label: 'fels-root-pswm', code: rootCode });
    const upwardPipeline = host.device.createComputePipeline({
        label: 'fels-upward-pipeline',
        layout: 'auto',
        compute: { module: upwardModule, entryPoint: 'main' },
    });
    const rootPipeline = host.device.createComputePipeline({
        label: 'fels-root-pswm-pipeline',
        layout: 'auto',
        compute: { module: rootModule, entryPoint: 'main' },
    });
    entry = { upwardModule, rootModule, upwardPipeline, rootPipeline };
    felsCache.set(host.device, entry);
    return entry;
}

/** GPU dispatch threshold: only worth it when the column count × node
 *  count × alphabet exceeds a CPU-comparable cost. */
function gpuWorthwhile(nNodes: number, nCols: number, alphabetSize: number): boolean {
    return nCols * nNodes * alphabetSize >= 4096;
}

/**
 * Run Felsenstein upward + root-PSWM via WGSL, return Σ_c logColProb.
 * Returns null on no-GPU, small workload, or any column whose
 * SubtreeRoot differs from the chain root.
 */
export async function felsensteinMSALogLikelihoodWebGPU(
    history: History,
    rateMatrix: RateMatrix,
    root: Node,
    msa: MSAColumn[],
    fels: PrecomputedFelsensteinParams,
    columnMultipliers?: number[],
): Promise<Real | null> {
    const alphabetSize = rateMatrix.getSize();
    // Site-class block size: augmented alphabet = C equal contiguous blocks.
    // Single class ⇒ blockSize == alphabetSize (kernel inner loop covers all A).
    const blockSize = alphabetSize / rateMatrix.getConnectedComponents().length;
    const nNodes = fels.maxNode + 1;
    const nCols = msa.length;

    const debug = typeof process !== 'undefined' && process.env.EVOLMOVES_DEBUG_WGSL === '1';
    if (!gpuWorthwhile(nNodes, nCols, alphabetSize)) {
        if (debug) console.error(`[wgpu felsenstein] skip: small workload (nNodes=${nNodes}, nCols=${nCols}, A=${alphabetSize})`);
        return null;
    }

    // Per-column subtree root (matches ts/felsenstein.ts:ColumnLogProfile
    // semantics: when an MSA column lacks the chain's nominal root, the
    // column log-prob is read at the highest node whose subtree spans
    // the column's present nodes — see ts/tree.ts:SubtreeRoot).  The
    // WGSL root_pswm shader takes this as a per-column storage buffer.
    const colSubtreeRoots = new Uint32Array(nCols);
    for (let c = 0; c < nCols; c++) {
        colSubtreeRoots[c] = SubtreeRoot(ColumnNodes(msa[c]), root, history.tree);
    }

    const host = await tryGetHost();
    if (!host) return null;

    try {
        const cache = await getCachedPipelines(host);

        // Build per-child sub-matrix in prob space, BLOCK-PACKED: numBlocks
        // contiguous bs×bs blocks per node (row-major) — the block diagonal of
        // the augmented matrix, never the dense (C·A)².  Root has no parent →
        // zeros (never read).  Single-class (numBlocks=1, bs=A) reproduces the
        // dense A² per-node layout.
        const numBlocks = alphabetSize / blockSize;
        const perNode = numBlocks * blockSize * blockSize;
        const subMatricesAll = new Float32Array(nNodes * perNode);
        const parentOf = new Array<number>(nNodes).fill(-1);
        for (const [parent, children] of fels.parentToChildrenMap) {
            for (const child of children) parentOf[child] = parent;
        }
        for (let c = 0; c < nNodes; c++) {
            if (parentOf[c] < 0) continue;
            const blocks = fels.branchMatrixLogExponentials.get(makeBranchKey(parentOf[c], c));
            if (!blocks) continue;
            const base = c * perNode;
            for (let b = 0; b < numBlocks; b++) {
                const bm = blocks[b];
                const bb = base + b * blockSize * blockSize;
                for (let i = 0; i < blockSize; i++) {
                    for (let j = 0; j < blockSize; j++) {
                        subMatricesAll[bb + i * blockSize + j] = Math.exp(bm.get([i, j]) as number);
                    }
                }
            }
        }

        // Initial likelihood buffer: leaves with observed residues get
        // one-hot; everything else (internals + absent leaves in a
        // given column) gets all-ones.  Densified to (nNodes × nCols ×
        // A), matching the kernel's layout.
        const likelihoodInit = new Float32Array(nNodes * nCols * alphabetSize);
        likelihoodInit.fill(1.0);
        // IUPAC-aware leaf init: a leaf observing `s` lights up exactly the
        // augmented states `obsMap.get(s)` — the site-class replicates plus any
        // IUPAC degeneracy (a degenerate code maps to the union of its bases'
        // states).  Same `buildObservationMap` as the TS reference + WASM kernel,
        // so all three tiers agree.  For canonical residues this is identical to
        // the old `{s, s+blockSize, …}` block replication.
        const obsMap = buildObservationMap(rateMatrix.getAlphabetMapping());
        for (let c = 0; c < nCols; c++) {
            const residues = ColumnResidues(msa[c], history.seqs);
            for (const [n, s] of residues) {
                const base = n * nCols * alphabetSize + c * alphabetSize;
                for (let a = 0; a < alphabetSize; a++) likelihoodInit[base + a] = 0;
                for (const aug of obsMap.get(s) ?? [s]) likelihoodInit[base + aug] = 1.0;
            }
        }

        // logPi (equilibrium log-frequencies)
        const logPi = new Float32Array(alphabetSize);
        for (let a = 0; a < alphabetSize; a++) logPi[a] = fels.logPi[a];

        // GPU buffers.
        const likelihoodBuf = storageBuffer(host, 'fels-likelihood', likelihoodInit);
        const logNormUBuf = emptyStorageBuffer(host, 'fels-logNormU', nNodes * nCols * 4);
        const logPiBuf = storageBuffer(host, 'fels-logPi', logPi);
        // Per-child sub-matrix buffer (one per child to avoid 256-byte
        // storage offset alignment hassle at A=4).
        const subMatrixBufs: GPUBuffer[] = new Array(nNodes);
        for (let n = 0; n < nNodes; n++) {
            const slice = subMatricesAll.slice(n * perNode, (n + 1) * perNode);
            subMatrixBufs[n] = storageBuffer(host, 'fels-sub', slice);
        }

        const workgroupsC = Math.ceil(nCols / 64);

        // Upward pass — one dispatch per non-root node in postorder.
        for (const node of fels.postorderNodes) {
            if (parentOf[node] < 0) continue; // root has no upward step
            const parent = parentOf[node];
            const params = new Uint32Array([nCols, alphabetSize, node, parent, blockSize]);
            const paramsBuf = uniformBuffer(host, 'fels-up-params', params);
            const bg = host.device.createBindGroup({
                label: 'fels-up-bg',
                layout: cache.upwardPipeline.getBindGroupLayout(0),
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
                pass.setPipeline(cache.upwardPipeline);
                pass.setBindGroup(0, bg);
                pass.dispatchWorkgroups(workgroupsC, 1, 1);
                pass.end();
            }
            host.queue.submit([enc.finish()]);
        }

        // Root-PSWM + logColProb extraction.  Per-column subtree-root
        // buffer is the new (#160 + per-col SR support) binding.
        const logColProbBuf = emptyStorageBuffer(host, 'fels-logColProb', nCols * 4);
        const logRootPswmBuf = emptyStorageBuffer(host, 'fels-logRootPSWM', nCols * alphabetSize * 4);
        const colSubtreeRootsBuf = storageBuffer(host, 'fels-col-sr', colSubtreeRoots);
        const rootParams = new Uint32Array([nCols, alphabetSize]);
        const rootParamsBuf = uniformBuffer(host, 'fels-root-pswm-params', rootParams);
        const rootBg = host.device.createBindGroup({
            label: 'fels-root-pswm-bg',
            layout: cache.rootPipeline.getBindGroupLayout(0),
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
            pass.setPipeline(cache.rootPipeline);
            pass.setBindGroup(0, rootBg);
            pass.dispatchWorkgroups(workgroupsC, 1, 1);
            pass.end();
        }
        host.queue.submit([rootEnc.finish()]);

        const gpuLogColProb = await readBufferF32(host, logColProbBuf, nCols);
        let logL = 0;
        if (columnMultipliers) {
            for (let c = 0; c < nCols; c++) logL += columnMultipliers[c] * gpuLogColProb[c];
        } else {
            for (let c = 0; c < nCols; c++) logL += gpuLogColProb[c];
        }

        // Defensive: if any column produced NaN or -Inf-saturated f32,
        // fall back rather than poison the chain.
        if (!Number.isFinite(logL)) return null;

        return logL;
    } catch (e) {
        if (typeof process !== 'undefined' && process.env.EVOLMOVES_DEBUG_WGSL === '1') {
            console.error('[wgpu felsenstein dispatch] failed:', e);
        }
        return null;
    }
}
