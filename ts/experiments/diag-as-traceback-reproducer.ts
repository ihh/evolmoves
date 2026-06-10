/**
 * Minimum reproducer for the AlignSubtree traceback dead-end.
 *
 * Drives the long-SBC fixture's r=4 replicate to iter 878 (the first
 * failing iter) and dumps the AlignSubtree inputs that trigger the
 * "No valid traceback path found" failure.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseNewick, GetTreeNodes, degree } from '../tree';
import { SimulateHistory } from '../simulator';
import { runMCMC, MCMCConfig } from '../mcmc-runner';
import { BuildMSA } from '../history';
import { historyToCigarTree } from '../cigartree';
import { seededRNG } from '../rng';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];
const mapping = createDummyAlphabetMapping(dnaAlphabet);
const Q = new DenseRateMatrix(mapping);
for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.1);
Q.setNegativeDiagonal();
const params: TKF92Params = { sub: Q, indel: { lambda: 0.3, mu: 0.4, r: 0.5 } };

const { tree, branchLengths, nodeNames } = parseNewick(
    '((a:1.0,b:0.8)e:0.6,(c:1.2,d:0.9)f:0.5)g;',
);
const nameToNode = new Map<string, number>();
const nodeToName = new Map<number, string>();
nodeNames.forEach((name, idx) => {
    nameToNode.set(name, idx);
    nodeToName.set(idx, name);
});
const rootNode = nameToNode.get('g')!;

const truthSeed = 20260540;
const mcmcSeed = 20260541;

const truthRng = seededRNG(truthSeed);
const historyTrue = SimulateHistory(truthRng, tree, branchLengths, rootNode,
    { nameToNode, nodeToName }, params);

console.log('=== TRUTH HISTORY ===');
console.log(`Seed: truthSeed=${truthSeed}, mcmcSeed=${mcmcSeed}`);
console.log(`Tree: ${historyTrue.tree.size} branches`);
console.log('Node-name → seqLen:');
for (const n of GetTreeNodes(historyTrue.tree)) {
    const name = nodeToName.get(n) ?? `#${n}`;
    const len = historyTrue.seqLen.get(n) ?? 0;
    const deg = degree(n, historyTrue.tree);
    console.log(`  ${name}: len=${len}, degree=${deg}`);
}
console.log(`MSA columns: ${BuildMSA(historyTrue).length}`);

let preFailHistory: typeof historyTrue | null = null;
let preFailIter = -1;
let preFailMove = '';

const mcmcConfig: MCMCConfig = {
    seed: mcmcSeed,
    numIterations: 5000,
    params,
    moveWeights: {
        alignSubtree: 1.0, pruneGraftAlign: 0.0, pruneGraft: 0.0,
        treeScale: 0.0, branchSlide: 0.0,
    },
    subtreeExpansionProb: 0.6,
    bandWidth: 20,
    thinning: 100,
    logScaleBound: 0.0,
    burnIn: 0,
    onIterStart: (iter, mt, h) => {
        preFailIter = iter;
        preFailMove = mt;
        preFailHistory = h;
    },
};

try {
    await runMCMC(historyTrue, mcmcConfig);
    console.log('No failure (run completed).');
} catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    console.log(`\n=== FAILURE at iter=${preFailIter} move=${preFailMove} ===`);
    console.log(`Error: ${msg}`);
    if (preFailHistory) {
        console.log('Pre-iter history:');
        const h = preFailHistory as typeof historyTrue;
        console.log(`  branches: ${h.tree.size}`);
        for (const n of GetTreeNodes(h.tree)) {
            const name = (h.nodeName.nodeToName as Map<number, string>).get(n) ?? `#${n}`;
            const len = h.seqLen.get(n) ?? 0;
            const deg = degree(n, h.tree);
            console.log(`    ${name} (node #${n}): len=${len}, degree=${deg}`);
        }
        console.log(`  MSA columns: ${BuildMSA(h).length}`);
        console.log('  Cigar-tree:');
        console.log(JSON.stringify(historyToCigarTree(h, rootNode, dnaAlphabet), null, 2));
        console.log('  Sequences:');
        for (const [n, s] of h.seqs.entries()) {
            const name = (h.nodeName.nodeToName as Map<number, string>).get(n) ?? `#${n}`;
            console.log(`    ${name}: ${(s as number[]).map(c => dnaAlphabet[c]).join('')}`);
        }
        console.log('  Pairwise alignments:');
        for (const [bk, _ignored] of h.tree.entries()) {
            const [a, b] = bk.split(',').map(Number);
            const an = (h.nodeName.nodeToName as Map<number, string>).get(a) ?? `#${a}`;
            const bn = (h.nodeName.nodeToName as Map<number, string>).get(b) ?? `#${b}`;
            const pair = h.pairwise.get(a, b);
            if (pair) {
                const pairs = pair.getPairs();
                console.log(`    (${an}, ${bn}): pairs=${JSON.stringify(pairs)}`);
            } else {
                console.log(`    (${an}, ${bn}): MISSING`);
            }
        }
    } else {
        console.log('(no pre-iter history captured)');
    }
}
