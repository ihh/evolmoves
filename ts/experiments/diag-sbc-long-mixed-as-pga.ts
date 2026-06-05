/**
 * Localization diagnostic: SBC long with AS + PGA (no PG).
 *
 * If this passes (vs the AS+PGA+PG cocktail's failure), then PG
 * is the source of the bias.  If this also fails, then PGA (or
 * AS+PGA interaction) is the source.
 */
import {
    collectSBC, ranksByScalar, histogramRanks, chiSquaredUniformity, richScalars,
} from '../experiments/sbc';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseNewick } from '../tree';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
            if (i !== j) matrix.setRate(i, j, 0.1);
        }
    }
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda, mu, r } };
}

const params = dnaParams(0.3, 0.4, 0.5);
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

console.log('Running SBC long with AS + PGA (no PG)...');
const result = await collectSBC({
    R: 30,
    numIterations: 5000,
    burnIn: 1000,
    thinning: 100,
    tree,
    branchLength: branchLengths,
    nodeName: { nameToNode, nodeToName },
    rootNode,
    params,
    moveWeights: {
        alignSubtree: 1.0,
        pruneGraftAlign: 1.0,
        pruneGraft: 0.0,
        treeScale: 0.0,
        branchSlide: 0.0,
    },
    subtreeExpansionProb: 0.6,
    bandWidth: 20,
    logScaleBound: 0.0,
    seedBase: 20260602,
    scalars: richScalars(params),
});

const ranksMap = ranksByScalar(result);
const K = 5;
const chi2Crit = 14.86;
console.log(`\nSBC AS+PGA summary (R=30, K=${K}, χ²_crit=${chi2Crit}, elapsed=${(result.elapsedMs/1000).toFixed(1)}s):`);
for (const [scalarName, ranks] of ranksMap) {
    const counts = histogramRanks(ranks, K);
    const chi2 = chiSquaredUniformity(counts);
    const verdict = chi2 < chi2Crit ? 'PASS' : 'FAIL';
    console.log(`  ${verdict} scalar="${scalarName}" chi2=${chi2.toFixed(2)} bins=${JSON.stringify(counts)} (n=${ranks.length})`);
}
