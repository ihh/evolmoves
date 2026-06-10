/**
 * Test-infrastructure sanity check for the PGA-only SBC failure.
 *
 * Probes:
 *   (1) Leaf sequences preserved across chain iterations.
 *   (2) Branch lengths tracked consistently (each sample has a
 *       valid map; sums conserved across PG/PGA moves).
 *   (3) Topology samples are distinct objects (not references to
 *       the same mutated history).
 *   (4) Posterior samples genuinely vary (distinct keys count).
 *   (5) Truth's logLikelihood computed via the same code path.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseNewick, GetTreeNodes, degree } from '../tree';
import { SimulateHistory } from '../simulator';
import { runMCMC, MCMCConfig } from '../mcmc-runner';
import { makeTKFLogLikelihood } from '../mcmc';
import { History, BuildMSA } from '../history';
import { seededRNG } from '../rng';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];
const mapping = createDummyAlphabetMapping(dnaAlphabet);
const matrix = new DenseRateMatrix(mapping);
for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
matrix.setNegativeDiagonal();
const params: TKF92Params = { sub: matrix, indel: { lambda: 0.3, mu: 0.4, r: 0.5 } };

const { tree, branchLengths, nodeNames } = parseNewick('((a:1.0,b:0.8)e:0.6,(c:1.2,d:0.9)f:0.5)g;');
const nameToNode = new Map<string, number>();
const nodeToName = new Map<number, string>();
nodeNames.forEach((name, idx) => { nameToNode.set(name, idx); nodeToName.set(idx, name); });
const rootNode = nameToNode.get('g')!;

const truthSeed = 20260531;
const mcmcSeed = 20260532;
const historyTrue = SimulateHistory(seededRNG(truthSeed), tree, branchLengths, rootNode, { nameToNode, nodeToName }, params);

console.log('=== Sanity check 1: truth history ===');
console.log(`leaves' sequence content (truth):`);
const leafNames = ['a', 'b', 'c', 'd'];
const leafSeqs = new Map<string, string>();
for (const name of leafNames) {
    const node = historyTrue.nodeName.nameToNode.get(name)!;
    const seq = historyTrue.seqs.get(node) ?? [];
    const s = (seq as number[]).map(c => dnaAlphabet[c]).join('');
    leafSeqs.set(name, s);
    console.log(`  ${name}: "${s}" (len=${s.length})`);
}

console.log(`\ntruth's tree (set of branch keys):`);
const truthBranches = [...historyTrue.tree].sort();
for (const bk of truthBranches) {
    const l = historyTrue.branchLength.get(bk)!;
    console.log(`  ${bk}: length=${l.toFixed(4)}`);
}
const truthTotalLen = [...historyTrue.branchLength.values()].reduce((a, b) => a + b, 0);
console.log(`  total branch length: ${truthTotalLen.toFixed(4)}`);

const logLikFn = makeTKFLogLikelihood(params);
const truthLogL = await logLikFn(historyTrue);
console.log(`truth's logLikelihood = ${truthLogL.toFixed(4)}`);

// Run PGA-only chain
const mcmcConfig: MCMCConfig = {
    seed: mcmcSeed,
    numIterations: 5000,
    params,
    moveWeights: { alignSubtree: 0.0, pruneGraftAlign: 1.0, pruneGraft: 0.0, treeScale: 0.0, branchSlide: 0.0 },
    subtreeExpansionProb: 0.6,
    bandWidth: 20,
    thinning: 100,
    logScaleBound: 0.0,
    burnIn: 1000,
};

console.log('\n=== Running PGA-only chain ===');
const mcmcResult = await runMCMC(historyTrue, mcmcConfig);
const samples = mcmcResult.trace.sampledHistories;
console.log(`# posterior samples: ${samples.length}`);

// Check 1: leaf sequences preserved?
console.log('\n=== Sanity check 2: leaf sequences across posterior samples ===');
let leafMutations = 0;
const distinctLeafSets = new Set<string>();
for (const h of samples) {
    const seqsKey: string[] = [];
    for (const name of leafNames) {
        const node = h.nodeName.nameToNode.get(name);
        if (node === undefined) { seqsKey.push(`${name}=MISSING`); continue; }
        const seq = h.seqs.get(node) ?? [];
        const s = (seq as number[]).map(c => dnaAlphabet[c]).join('');
        seqsKey.push(`${name}=${s}`);
        if (s !== leafSeqs.get(name)) leafMutations++;
    }
    distinctLeafSets.add(seqsKey.join(','));
}
console.log(`distinct leaf-sequence sets across posterior: ${distinctLeafSets.size} (expected: 1)`);
console.log(`leaf-mutation count (leaf_chars × samples): ${leafMutations} (expected: 0)`);

// Check 2: branch length total conserved?
console.log('\n=== Sanity check 3: total branch length across posterior samples ===');
const totals: number[] = [];
for (const h of samples) {
    const t = [...h.branchLength.values()].reduce((a, b) => a + b, 0);
    totals.push(t);
}
const totalMin = Math.min(...totals);
const totalMax = Math.max(...totals);
const totalMean = totals.reduce((a, b) => a + b, 0) / totals.length;
console.log(`total branch length: truth=${truthTotalLen.toFixed(4)}, samples min=${totalMin.toFixed(4)}, max=${totalMax.toFixed(4)}, mean=${totalMean.toFixed(4)}`);

// Check 3: posterior samples are distinct objects?
console.log('\n=== Sanity check 4: posterior samples are distinct objects ===');
const refIds = new Set<History>();
for (const h of samples) refIds.add(h);
console.log(`distinct sample object identities: ${refIds.size} (expected: ${samples.length})`);

// Check 4: posterior samples have varied configs?
console.log('\n=== Sanity check 5: posterior sample variety ===');
const configKeys = new Set<string>();
const logLs: number[] = [];
for (const h of samples) {
    const msa = BuildMSA(h);
    const colsCount = msa.length;
    const internalLens: string[] = [];
    for (const n of GetTreeNodes(h.tree)) {
        if (degree(n, h.tree) === 1) continue;
        internalLens.push(`${n}:${(h.seqLen.get(n) ?? 0)}`);
    }
    const tb = [...h.tree].sort().join(';');
    configKeys.add(`${tb}|cols=${colsCount}|${internalLens.sort().join(',')}`);
    logLs.push(await logLikFn(h));
}
console.log(`distinct (tree, MSA cols, internal seqLen) configs: ${configKeys.size}`);
const logLMin = Math.min(...logLs);
const logLMax = Math.max(...logLs);
const logLMean = logLs.reduce((a, b) => a + b, 0) / logLs.length;
console.log(`posterior logL: min=${logLMin.toFixed(4)}, max=${logLMax.toFixed(4)}, mean=${logLMean.toFixed(4)}`);
console.log(`truth logL: ${truthLogL.toFixed(4)}`);
console.log(`truth's logL position in sorted posterior: ${logLs.filter(l => l < truthLogL).length}/${logLs.length}`);

// Check 5: truth's logL via same code path?
console.log('\n=== Sanity check 6: truth logL recomputed ===');
const truthLogL2 = await logLikFn(historyTrue);
console.log(`truth logL (recompute): ${truthLogL2.toFixed(4)} (delta: ${(truthLogL2 - truthLogL).toExponential(2)})`);
