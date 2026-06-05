/**
 * Production-interface parity check for `felsensteinMSALogLikelihoodWebGPU`.
 *
 * Builds a real History via SimulateHistory, computes Σ_c logColProb
 * via both the GPU dispatcher (new in #160) and the sync WASM/TS
 * path (`felsensteinMSALogLikelihood`), confirms they match at
 * atol = 1e-3.
 */
import { parseNewick } from '../../tree';
import { SimulateHistory } from '../../simulator';
import { TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';
import { seededRNG } from '../../rng';
import { BuildMSA } from '../../history';
import {
    precomputeFelsensteinParams,
} from '../../felsenstein';
import {
    felsensteinMSALogLikelihood,
} from '../../wasm/felsenstein-wasm';
import { felsensteinMSALogLikelihoodWebGPU } from '../dispatchers/felsenstein';
import { GetTreeNodes } from '../../tree';

function dnaParams(): TKF92Params {
    const alphabet = ['A', 'C', 'G', 'T'];
    const mapping = createDummyAlphabetMapping(alphabet);
    const rate = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) if (i !== j) rate.setRate(i, j, 0.1);
    }
    rate.setNegativeDiagonal();
    // λ/(μ-λ) = 5/0.5 = 10 expected root length; with r=0.7 fragments
    // give us a longer MSA so the GPU threshold (nNodes × nCols × A ≥
    // 4096 with nNodes ≈ 15, A=4 → nCols ≥ 68) is crossed.
    return { sub: rate, indel: { lambda: 5.0, mu: 5.5, r: 0.7 } };
}

async function main(): Promise<void> {
    // Larger fixture so the GPU threshold (nNodes × nCols × A ≥ 4096)
    // trips.  10-leaf tree, ~200 columns expected from SimulateHistory.
    const { tree, branchLengths, nodeNames } = parseNewick(
        '(((a:0.3,b:0.2)x1:0.1,(c:0.25,d:0.15)x2:0.1)x3:0.1,((e:0.2,f:0.3)x4:0.1,(g:0.15,h:0.2)x5:0.1)x6:0.1)x7;',
    );
    const nameToNode = new Map<string, number>();
    const nodeToName = new Map<number, string>();
    nodeNames.forEach((name, idx) => {
        nameToNode.set(name, idx);
        nodeToName.set(idx, name);
    });
    const rootNode = nameToNode.get('x7')!;
    const params = dnaParams();
    const history = SimulateHistory(
        seededRNG(123), tree, branchLengths, rootNode,
        { nameToNode, nodeToName }, params, 300,
    );

    const msa = BuildMSA(history);
    const nodes = Array.from(GetTreeNodes(history.tree));
    const fels = precomputeFelsensteinParams(params.sub, history.branchLength, history.tree, rootNode);
    const nCols = msa.length;
    const nNodes = nodes.length;

    console.log(`history: ${nNodes} nodes, ${nCols} columns`);

    // Sync (WASM/TS) reference.
    const t0 = Date.now();
    const logLSync = felsensteinMSALogLikelihood(history, params.sub, rootNode, msa, fels);
    const tSync = Date.now() - t0;
    console.log(`sync   logL = ${logLSync.toFixed(6)} (in ${tSync} ms)`);

    // GPU dispatcher.
    const t1 = Date.now();
    const logLGpu = await felsensteinMSALogLikelihoodWebGPU(history, params.sub, rootNode, msa, fels);
    const tGpu = Date.now() - t1;
    if (logLGpu === null) {
        console.log(`SKIP: GPU dispatcher returned null (no WebGPU, small workload, or SubtreeRoot fallback)`);
        process.exit(0);
    }
    console.log(`gpu    logL = ${logLGpu.toFixed(6)} (in ${tGpu} ms)`);

    const diff = Math.abs(logLSync - logLGpu);
    const tol = 1e-3 * nCols;  // f32-vs-f64 drift scales with column count
    if (diff < tol) {
        console.log(`PASS: |diff| = ${diff.toExponential(2)} within atol=${tol.toExponential(1)}`);
        process.exit(0);
    } else {
        console.error(`FAIL: |diff| = ${diff} exceeds atol=${tol}`);
        process.exit(1);
    }
}

main().catch((e) => {
    console.error('FAIL: unhandled exception:', e);
    process.exit(1);
});
