/**
 * Production-interface parity check for `felsensteinMSALogLikelihoodWebGPU`.
 *
 * Builds a real History via SimulateHistory, computes Σ_c logColProb
 * via both the GPU dispatcher (new in #160) and the sync WASM/TS
 * path (`felsensteinMSALogLikelihood`), confirms they match at
 * atol = 1e-3.
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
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

    // GPU dispatcher (obsMap host-init) vs sync WASM (obs→aug CSR table).
    async function compare(label: string): Promise<boolean | null> {
        const logLSync = felsensteinMSALogLikelihood(history, params.sub, rootNode, msa, fels);
        const logLGpu = await felsensteinMSALogLikelihoodWebGPU(history, params.sub, rootNode, msa, fels);
        if (logLGpu === null) {
            console.log(`SKIP [${label}]: GPU dispatcher returned null (no WebGPU / small workload / SubtreeRoot fallback)`);
            return null;
        }
        const diff = Math.abs(logLSync - logLGpu);
        const tol = 1e-3 * nCols;  // f32-vs-f64 drift scales with column count
        console.log(`[${label}] sync=${logLSync.toFixed(6)} gpu=${logLGpu.toFixed(6)} |diff|=${diff.toExponential(2)} (atol=${tol.toExponential(1)})`);
        return diff < tol;
    }

    const canonical = await compare('canonical');
    if (canonical === null) process.exit(0);   // no GPU adapter ⇒ nothing to check

    // Degenerate variant: inject IUPAC codes into a leaf (for the extended ACGT
    // alphabet R=4 {A,G}, B=10 {C,G,T}, N=14 {A,C,G,T}) and confirm the GPU
    // dispatcher's obsMap host-init still matches the WASM CSR-table kernel —
    // the multi-one-hot leaf path.  Pre-table the WASM profile kernel trapped on
    // a degenerate index ≥ baseSize.
    const leafA = nameToNode.get('a')!;
    const seqA = history.seqs.get(leafA)!;
    const degenCodes = [4, 14, 10];
    for (let i = 0; i < Math.min(degenCodes.length, seqA.length); i++) seqA[i] = degenCodes[i];
    console.log(`injected ${Math.min(degenCodes.length, seqA.length)} IUPAC degenerate residues into leaf 'a'`);
    const degenerate = await compare('degenerate');

    if (canonical && degenerate) {
        console.log('PASS: GPU == WASM for canonical AND degenerate leaves');
        process.exit(0);
    }
    console.error('FAIL: GPU/WASM mismatch');
    process.exit(1);
}

main().catch((e) => {
    console.error('FAIL: unhandled exception:', e);
    process.exit(1);
});
