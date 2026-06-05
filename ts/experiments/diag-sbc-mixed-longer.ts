/**
 * Mixing-vs-bias test: re-run the mixed AS+PG+PGA SBC with the
 * SAME seedBase as the original failing run (20260531) but 2x the
 * chain length per replicate (N=10000 vs 5000, burnIn=2000 vs
 * 1000, thinning 100).
 *
 * If chi²(logLikelihood) drops significantly from 19.0, the
 * original run was under-mixed at N=5000.  If it stays near 17,
 * the bias is real and we need to narrow further.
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
console.log(`# Mixed AS+PG+PGA SBC at 2x chain length, seedBase=${SEED}, R=30, N=10000, burnIn=2000, thinning=100`);
const t0 = Date.now();
const result = await collectSBC({
    R: 30,
    numIterations: 10000,
    burnIn: 2000,
    thinning: 100,
    tree, branchLength: branchLengths, nodeName: { nameToNode, nodeToName }, rootNode, params,
    moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 1.0, pruneGraft: 1.0, treeScale: 0.0, branchSlide: 0.0 },
    subtreeExpansionProb: 0.6, bandWidth: 20, logScaleBound: 0.0,
    seedBase: SEED,
    scalars: richScalars(params),
});

const ranksMap = ranksByScalar(result);
const K = 5;
const chi2Crit = 14.86;
console.log(`# Elapsed=${((Date.now()-t0)/1000).toFixed(1)}s (sum across replicates ${(result.elapsedMs/1000).toFixed(1)}s)`);
for (const [scalarName, ranks] of ranksMap) {
    const counts = histogramRanks(ranks, K);
    const chi2 = chiSquaredUniformity(counts);
    const verdict = chi2 < chi2Crit ? 'PASS' : 'FAIL';
    console.log(`  ${verdict} scalar="${scalarName}" chi2=${chi2.toFixed(2)} bins=${JSON.stringify(counts)} (n=${ranks.length})`);
}
console.log(`# Reference (N=5000): logLikelihood chi2=19.00 bins=[14,8,5,3,0]`);
