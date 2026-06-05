/**
 * PG-only SBC.  Tests whether PG has an internal DB bias when run
 * as the sole move kernel.
 *
 * Caveat: PG preserves alignment structure (only proposes
 * topology changes with the same alignment).  On the 4-leaf
 * fixture this may not fully explore the chain's state space,
 * making SBC ranks degenerate.  Watch for distinct-state count
 * and effective sample sizes.
 */
import {
    collectSBC, ranksByScalar, histogramRanks, chiSquaredUniformity, richScalars,
} from '../experiments/sbc';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseNewick } from '../tree';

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

const SEED = 20260531;
console.log(`# PG-only SBC, seedBase=${SEED}, R=30, N=5000, burnIn=1000, thinning=100`);
const t0 = Date.now();
const result = await collectSBC({
    R: 30,
    numIterations: 5000,
    burnIn: 1000,
    thinning: 100,
    tree, branchLength: branchLengths, nodeName: { nameToNode, nodeToName }, rootNode, params,
    moveWeights: { alignSubtree: 0.0, pruneGraftAlign: 0.0, pruneGraft: 1.0, treeScale: 0.0, branchSlide: 0.0 },
    subtreeExpansionProb: 0.6, bandWidth: 20, logScaleBound: 0.0,
    seedBase: SEED,
    scalars: richScalars(params),
});

const ranksMap = ranksByScalar(result);
const K = 5;
const chi2Crit = 14.86;
console.log(`# Elapsed=${((Date.now()-t0)/1000).toFixed(1)}s`);
for (const [scalarName, ranks] of ranksMap) {
    const counts = histogramRanks(ranks, K);
    const chi2 = chiSquaredUniformity(counts);
    const verdict = chi2 < chi2Crit ? 'PASS' : 'FAIL';
    console.log(`  ${verdict} scalar="${scalarName}" chi2=${chi2.toFixed(2)} bins=${JSON.stringify(counts)} (n=${ranks.length})`);
}
console.log('# References (N=5000):');
console.log('#   AS-only:    logLikelihood chi2=3.00  bins=[5,8,6,8,3]');
console.log('#   PGA-only:   logLikelihood chi2=13.33 bins=[12,8,6,4,0]');
console.log('#   AS+PG:      logLikelihood chi2=9.67  bins=[10,8,5,7,0]');
