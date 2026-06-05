/**
 * PGA-only SBC with the sum-preserving simplex bl-resampling toggle.
 *
 * Runs the same fixture/sizing as `diag-sbc-pga-only.ts` twice:
 *   (a) `sampleBranchLengthsPerReplicate: false` — original setup
 *       (truth at fixed bl corner; chain wanders constant-T simplex).
 *   (b) `sampleBranchLengthsPerReplicate: true`  — truth and chain both
 *       cover the constant-T simplex.
 *
 * If (b) drops chi²(logLikelihood) below 14.86 (α=0.005, df=4) while
 * (a) reproduces the prior failure (~13-17), we have evidence the SBC
 * failure was a manifold mismatch, not a kernel bias.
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
const K = 5;
const chi2Crit = 14.86;

function runPga(simplex: boolean) {
    const t0 = Date.now();
    const result = await collectSBC({
        R: 30,
        numIterations: 5000,
        burnIn: 1000,
        thinning: 100,
        tree, branchLength: branchLengths, nodeName: { nameToNode, nodeToName }, rootNode, params,
        moveWeights: { alignSubtree: 0.0, pruneGraftAlign: 1.0, pruneGraft: 0.0, treeScale: 0.0, branchSlide: 0.0 },
        subtreeExpansionProb: 0.6, bandWidth: 20, logScaleBound: 0.0,
        seedBase: SEED,
        scalars: richScalars(params),
        sampleBranchLengthsPerReplicate: simplex,
    });
    const ranksMap = ranksByScalar(result);
    console.log(`# PGA-only SBC, simplex=${simplex}, elapsed=${((Date.now()-t0)/1000).toFixed(1)}s`);
    for (const [scalarName, ranks] of ranksMap) {
        const counts = histogramRanks(ranks, K);
        const chi2 = chiSquaredUniformity(counts);
        const verdict = chi2 < chi2Crit ? 'PASS' : 'FAIL';
        console.log(`  ${verdict} scalar="${scalarName}" chi2=${chi2.toFixed(2)} bins=${JSON.stringify(counts)} (n=${ranks.length})`);
    }
}

console.log(`# PGA-only SBC simplex-bl comparison`);
console.log(`# seedBase=${SEED}, R=30, N=5000, burnIn=1000, thinning=100, χ²_crit=${chi2Crit}`);
console.log('');
console.log('## (a) Without simplex bl-resampling (original setup):');
runPga(false);
console.log('');
console.log('## (b) With simplex bl-resampling (sum-preserving prior):');
runPga(true);
