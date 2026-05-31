/**
 * Quick diagnostic: what are the actual truth values that SBC sees
 * for `totalInternalSeqLength` and `msaColumnCount`?  If they cluster
 * at small integers, SBC rank computation will fail by construction
 * (the posterior also clusters; rank computation can't span [0,1]).
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseNewick, GetTreeNodes, degree } from '../tree';
import { SimulateHistory } from '../simulator';
import { BuildMSA } from '../history';
import { seededRNG } from '../rng';

const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
const mapping = createDummyAlphabetMapping(alphabet);
const Q = new DenseRateMatrix(mapping);
for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.1);
Q.setNegativeDiagonal();
const params: TKF92Params = { sub: Q, indel: { lambda: 0.05, mu: 0.07, r: 0.3 } };

const { tree, branchLengths, nodeNames } = parseNewick(
    '((a:0.3,b:0.2)e:0.1,(c:0.25,d:0.15)f:0.1)g;',
);
const nameToNode = new Map<string, number>();
const nodeToName = new Map<number, string>();
nodeNames.forEach((name, idx) => {
    nameToNode.set(name, idx);
    nodeToName.set(idx, name);
});
const rootNode = nameToNode.get('g')!;

console.log('R=30 truth simulations from the prior:');
console.log('seqLen_internal  msaColCount');
const internalLens: number[] = [];
const msaCols: number[] = [];
for (let i = 0; i < 30; i++) {
    const rng = seededRNG(20260511 * 1000 + i);
    const history = SimulateHistory(rng, tree, branchLengths, rootNode, { nameToNode, nodeToName }, params);
    let totalInternal = 0;
    for (const n of GetTreeNodes(history.tree)) {
        if (degree(n, history.tree) === 1) continue;
        totalInternal += history.seqLen.get(n) ?? 0;
    }
    const msa = BuildMSA(history);
    internalLens.push(totalInternal);
    msaCols.push(msa.length);
    console.log(`  ${totalInternal.toString().padStart(5)}             ${msa.length}`);
}

function summary(name: string, xs: number[]) {
    const sorted = [...xs].sort((a, b) => a - b);
    const mean = xs.reduce((s, x) => s + x, 0) / xs.length;
    const median = sorted[Math.floor(sorted.length / 2)];
    const counts = new Map<number, number>();
    for (const x of xs) counts.set(x, (counts.get(x) ?? 0) + 1);
    const top = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5);
    console.log(`\n${name}: min=${sorted[0]} max=${sorted[sorted.length-1]} mean=${mean.toFixed(2)} median=${median}`);
    console.log(`  Top-5 by count:`);
    for (const [v, n] of top) console.log(`    value=${v}: ${n}/${xs.length}`);
}

summary('totalInternalSeqLength', internalLens);
summary('msaColumnCount', msaCols);
