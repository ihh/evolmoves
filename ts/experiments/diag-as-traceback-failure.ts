/**
 * Find which (replicate, iteration) of the long-SBC fixture triggers
 * the "No valid traceback path found" failure inside
 * AlignSubtree→SplitAndAlign→AlignNodes.
 *
 * Strategy: replicate the SBC outer loop, but wrap each runMCMC with
 * onIterStart counting, and try/catch around it.  When the failure
 * fires, log (replicate, iter, history dump) and continue to the next
 * replicate.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseNewick } from '../tree';
import { SimulateHistory } from '../simulator';
import { runMCMC, MCMCConfig } from '../mcmc-runner';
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

const seedBase = 20260530;
const R = 30;
// 5000 was the original long-SBC value.  After the envelope-endpoint
// fix, the first traceback dead-end now appears later in the chain;
// keep 5000 here so we can find it.
const numIterations = 5000;

for (let r = 0; r < R; r++) {
    const truthSeed = seedBase + 2 * r;
    const mcmcSeed = seedBase + 2 * r + 1;
    const truthRng = seededRNG(truthSeed);
    const historyTrue = SimulateHistory(truthRng, tree, branchLengths, rootNode,
        { nameToNode, nodeToName }, params);

    let lastIter = -1;
    let lastMove = '';
    const mcmcConfig: MCMCConfig = {
        seed: mcmcSeed,
        numIterations,
        params,
        moveWeights: {
            alignSubtree: 1.0, pruneGraftAlign: 0.0, pruneGraft: 0.0,
            treeScale: 0.0, branchSlide: 0.0,
        },
        subtreeExpansionProb: 0.6,
        bandWidth: 20,
        thinning: 100,
        logScaleBound: 0.0,
        burnIn: 1000,
        onIterStart: (iter, mt) => { lastIter = iter; lastMove = mt; },
    };

    const t0 = Date.now();
    try {
        await runMCMC(historyTrue, mcmcConfig);
        console.log(`r=${r}: OK in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
    } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        console.log(`r=${r}: FAILED at iter=${lastIter} move=${lastMove} (t=${((Date.now() - t0) / 1000).toFixed(1)}s): ${msg}`);
        if (msg.includes('No valid traceback')) {
            console.log(`  -- traceback failure caught; first replicate hits it.  truthSeed=${truthSeed}, mcmcSeed=${mcmcSeed}`);
            break;
        }
    }
}
