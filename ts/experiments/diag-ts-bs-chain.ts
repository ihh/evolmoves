// Standalone diagnostic for the TS+BS chain on the all-equal initial
// configuration, with the K=1 TS H-R fix in place.  Reports:
//   - mean and KS distance of one branch's marginal vs Exp(rate) and Exp(n*rate)
//   - fraction of samples where all bls are within 1% of each other
//     (an empirical measure of "is the chain still on the diagonal?")
//   - TS / BS acceptance rates.
//
// Run with:
//   ./node_modules/.bin/tsx ts/experiments/diag-ts-bs-chain.ts

import { runMCMC, MCMCConfig } from '../mcmc-runner';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseNewick, BranchLengthMap } from '../tree';
import { History } from '../history';
import { exponentialBranchLengthPrior } from '../priors';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];
function jc(rate: number) {
    const m = createDummyAlphabetMapping(dnaAlphabet);
    const Q = new DenseRateMatrix(m);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rate);
    Q.setNegativeDiagonal();
    return Q;
}

const params: TKF92Params = { sub: jc(0.001), indel: { lambda: 1e-9, mu: 2e-9, r: 0 } };
const { tree, nodeNames } = parseNewick('((a:1.0,b:1.0)e:1.0,(c:1.0,d:1.0)f:0.0)g;');
const nameToNode = new Map<string, number>();
const nodeToName = new Map<number, string>();
nodeNames.forEach((n, i) => { nameToNode.set(n, i); nodeToName.set(i, n); });
let rootNode = -1;
for (const v of nameToNode.values()) if (v > rootNode) rootNode = v;

const branchKeys = Array.from(tree).sort((a, b) => a - b);
const branchLength: BranchLengthMap = new Map();
for (const bk of branchKeys) branchLength.set(bk, 2.0);

const seqLen = new Map<number, number>();
const seqs = new Map<number, number[]>();
for (const [, n] of nameToNode) { seqLen.set(n, 0); seqs.set(n, []); }
const pairwise = new PairwiseAlignmentMap();
for (const bk of tree) {
    const i = bk >>> 26;
    const j = bk & ((1 << 26) - 1);
    pairwise.set(i, j, new PairwiseAlignment([], 0, 0));
}

const history: History = { tree, branchLength, pairwise, nodeName: { nameToNode, nodeToName }, seqs, seqLen };
const rate = 0.5;
const n = branchKeys.length;
const expPrior = exponentialBranchLengthPrior(rate);

const cfg: MCMCConfig = {
    seed: 42, numIterations: 100000, params,
    moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0.5, branchSlide: 0.5 },
    subtreeExpansionProb: 0, bandWidth: 0, thinning: 50, logScaleBound: 0.5, burnIn: 20000,
    terms: [expPrior],
};
const t0 = Date.now();
const result = await runMCMC(history, cfg);
const elapsed = (Date.now() - t0) / 1000;

const probeKey = branchKeys[0];
const oneBl: number[] = [];
let allEqualCount = 0;
let totalSamples = 0;
const totals: number[] = [];
for (const h of result.trace.sampledHistories) {
    totalSamples++;
    const bls = Array.from(h.branchLength.values());
    oneBl.push(h.branchLength.get(probeKey)!);
    totals.push(bls.reduce((s, v) => s + v, 0));
    const max = Math.max(...bls);
    const min = Math.min(...bls);
    if (max - min < 0.05 * max) allEqualCount++;
}
const mean = oneBl.reduce((s, v) => s + v, 0) / oneBl.length;
const meanTotal = totals.reduce((s, v) => s + v, 0) / totals.length;

console.log(`Elapsed: ${elapsed.toFixed(1)} s for ${cfg.numIterations} iter (${totalSamples} thinned)`);
console.log(`Probe branch mean: ${mean.toFixed(4)}`);
console.log(`  (Exp(rate=0.5) mean = ${(1/rate).toFixed(3)}; Exp(n*rate=3) mean = ${(1/(n*rate)).toFixed(3)})`);
console.log(`Total BL mean: ${meanTotal.toFixed(4)}`);
console.log(`  (sum-of-n-iid-Exp(rate) mean = ${(n/rate).toFixed(3)}; sum-of-n-equal-Exp(n*rate) mean = ${(1/rate).toFixed(3)})`);
console.log(`Fraction of samples where all bls within 5% of each other: ${(allEqualCount/totalSamples).toFixed(3)}`);
console.log(`TS accept: ${JSON.stringify(result.trace.acceptanceRates.get('treeScale'))}`);
console.log(`BS accept: ${JSON.stringify(result.trace.acceptanceRates.get('branchSlide'))}`);
